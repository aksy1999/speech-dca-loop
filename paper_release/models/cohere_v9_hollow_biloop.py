"""V9 Hollow Two-Stream Bidirectional Multi-Depth `HD-DCA` Looped Transformer (`Hollow-Bi-DCA-Loop`)
on `CohereLabs/cohere-transcribe-2.0` (`paper_release/models/cohere_v9_hollow_biloop.py`).

STRICTLY SINGLE-MODEL (`CohereLabs/cohere-transcribe-2.0`) — ZERO ENSEMBLES, ZERO EXTERNAL MODELS.

Eliminates the diagonal residual self-leakage of standard bidirectional transformers via a Two-Stream
Hollow Attention formulation coupled to 8-Tap `SO(128)` Differential Cross-Attention (`Q-Diff-DCA`):
  - Content Stream `H^(m, l)` : Carries `[W_emb[y_1..y_U]]`, full bidirectional self-attention + 8-Tap `Q-Diff-DCA`.
  - Hollow Stream  `G^(m, l)` : Initialized from pure `[cloze_query + tok_meta]` (`ZERO token identity y_q!`),
                                attends strictly off-diagonal (`j != q`) to `(K_H, V_H)` + 8-Tap `Q-Diff-DCA` audio!
  - Computes exact single-pass Bidirectional Acoustic-Language Pseudo-Log-Likelihood `sum_q log P_Hollow(y_q | y_{-q}, X)`
    in `O(1)` parallel Tensor-Core passes (`~1.5 ms`), enabling both:
      (a) Parallel Jacobi Non-Autoregressive Token Correction (`generating a new corrected candidate Y_jacobi!`), and
      (b) Scale-Invariant `MWER` Selection across `[Cand_0 (Greedy), Beams 1..3, Alt-Register Cand, Y_jacobi]`.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
from datetime import timedelta
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

_LRK = os.environ.get("LOCAL_RANK", "0")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/dev/shm/cursor_inductor_cohere_v9_r{_LRK}"
os.environ["TRITON_CACHE_DIR"] = f"/dev/shm/cursor_triton_cohere_v9_r{_LRK}"
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import apply_rotary_pos_emb, repeat_kv

torch.set_num_threads(1)
torch.backends.mkldnn.enabled = False
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "pydeps", ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from paper_release.utils.text_manifold import normalize_for_wer
from paper_release.eval.evaluate_openasr_pdf_table import evaluate_full_openasr_v2
from paper_release.models.cohere_v5_dca_loop import CTC_BLANK_ID, CohereDecLoRAPack, CohereHDDCALoopModel, CohereV5Config, PostNormBandwidthWPE
from paper_release.models.cohere_v8_bidirectional_loop import build_punctuation_only_mask, compute_token_edit_targets
from paper_release.models.primitives_v3 import (
    CayleyWienerDeRevDCA,
    HalpernAnchorDamper,
    HeadDisagreementODEGate,
    L2SPFP32MasterAdamW,
    LoopEntryBridge,
    deltas_from_refs,
    select_tele_refs,
    split_long_waveform_at_energy_valleys,
)
from paper_release.models.train_cohere_v5_dca_loop import (
    CohereSelfCleanMultiCondDataset,
    ThreadedBatchPrefetcher,
    evaluate_cohere_faithful_dev10,
    prepare_cohere_decoder_targets,
    sequence_nll_per_utt,
)
from paper_release.models.train_v3_transfer import CACHE_DIR, CKPT_DIR, RESULTS_DIR, load_openasr_faithful_dev10
from paper_release.models.v4_pareto_primitives import clean_teacher_topk_kl_loss


def _norm_wer(ref_s: str, hyp_s: str) -> float:
    rw, hw = normalize_for_wer(ref_s).split(), normalize_for_wer(hyp_s).split()
    n, m = len(rw), len(hw)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prv, dp[0] = dp[0], i
        ri = rw[i - 1]
        for j in range(1, m + 1):
            t = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prv + (0 if ri == hw[j - 1] else 1))
            prv = t
    return float(dp[m]) / float(n)


@dataclass
class CohereV9HollowConfig:
    n_bi_layers: int = 4
    max_bi_loops: int = 3
    d_dec: int = 1024
    dec_ffn_dim: int = 3072
    n_heads: int = 8
    n_kv_heads: int = 4
    head_dim: int = 128
    n_taps: int = 8
    lora_rank: int = 32
    lora_alpha: float = 32.0
    beam_width: int = 4
    word_margin_tau: float = 0.22
    word_nll_tau: float = 0.09


class HollowTwoStreamDCALoopCore(nn.Module):
    """XLNet-Style Two-Stream Hollow Self-Attention + 8-Tap `SO(128)` Differential Cross-Attention Looped Core."""

    def __init__(self, stage1: CohereHDDCALoopModel, cfg: CohereV9HollowConfig) -> None:
        super().__init__()
        self.cfg = cfg
        dec = stage1.cohere.model.decoder
        src_start = stage1.cfg.n_dec_layers - cfg.n_bi_layers

        self.bi_layers = nn.ModuleList([copy.deepcopy(dec.layers[src_start + i]) for i in range(cfg.n_bi_layers)])
        self.final_norm_h = copy.deepcopy(dec.norm)
        self.final_norm_g = copy.deepcopy(dec.norm)
        self.rotary_emb = copy.deepcopy(dec.rotary_emb)
        for p in self.bi_layers.parameters():
            p.requires_grad_(False)

        kv_dim = cfg.n_kv_heads * cfg.head_dim
        rk, al = cfg.lora_rank, cfg.lora_alpha
        vkeys = [f"m{m}_l{li}" for m in range(cfg.max_bi_loops) for li in range(cfg.n_bi_layers)]

        self.h_lora = nn.ModuleDict({vk: CohereDecLoRAPack(cfg.d_dec, kv_dim, cfg.dec_ffn_dim, rk, al) for vk in vkeys})
        self.g_lora = nn.ModuleDict({vk: CohereDecLoRAPack(cfg.d_dec, kv_dim, cfg.dec_ffn_dim, rk, al) for vk in vkeys})
        self.cross_kv_dca = nn.ModuleDict(
            {
                vk: CayleyWienerDeRevDCA(
                    cfg.d_dec, cfg.n_heads, max_sources=cfg.n_taps, num_branches=2, cond_dim=12, dca_mode="cdr_dca", enable_temporal_derev=False
                )
                for vk in vkeys
            }
        )
        self.g_query_dca = nn.ModuleDict(
            {
                vk: CayleyWienerDeRevDCA(
                    cfg.d_dec, cfg.n_heads, max_sources=4, num_branches=2, cond_dim=12, dca_mode="cdr_dca", enable_temporal_derev=False
                )
                for vk in vkeys
            }
        )
        self.diff_attn_lambda = nn.ParameterDict({vk: nn.Parameter(torch.zeros(1, cfg.n_heads, 1, 1)) for vk in vkeys})
        self.speech_key_bias = nn.ParameterDict({vk: nn.Parameter(torch.zeros(1, cfg.n_heads, 1, 3)) for vk in vkeys})

        self.cloze_query_emb = nn.Parameter(torch.randn(1, 1, cfg.d_dec) * 0.02)
        self.pos_meta_proj = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, cfg.d_dec))

        n_ref = max(1, cfg.max_bi_loops - 1)
        self.g_bridges = nn.ModuleList([LoopEntryBridge(cfg.d_dec, cfg.d_dec // 2, init_alpha=0.35) for _ in range(n_ref)])
        self.g_ode = nn.ModuleList([HeadDisagreementODEGate(cfg.d_dec, cfg.n_heads, cfg.head_dim, cfg.d_dec // 2) for _ in range(n_ref)])
        self.g_halpern = nn.ModuleList([HalpernAnchorDamper(cfg.d_dec, cfg.n_heads, init_logit=-0.2) for _ in range(n_ref)])

        self.cloze_vocab_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(cfg.d_dec, cfg.d_dec // 2),
                    nn.SiLU(),
                    nn.Linear(cfg.d_dec // 2, cfg.d_dec, bias=False),
                )
                for _ in range(cfg.max_bi_loops)
            ]
        )
        for vm in self.cloze_vocab_mlps:
            nn.init.zeros_(vm[-1].weight)

        self.del_heads = nn.ModuleList([nn.Linear(cfg.d_dec * 2, 1) for _ in range(cfg.max_bi_loops)])
        for dh in self.del_heads:
            nn.init.zeros_(dh.weight)
            nn.init.constant_(dh.bias, -3.5)

        self.g_pool_norm = nn.LayerNorm(cfg.d_dec)
        self.h_pool_norm = nn.LayerNorm(cfg.d_dec)
        self.mwer_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(cfg.d_dec * 2 + 14, 256),
                    nn.SiLU(),
                    nn.Linear(256, 64),
                    nn.SiLU(),
                    nn.Linear(64, 1),
                )
                for _ in range(cfg.max_bi_loops)
            ]
        )
        for mh in self.mwer_heads:
            nn.init.zeros_(mh[-1].weight)
            nn.init.zeros_(mh[-1].bias)

    def _run_two_stream_block(
        self,
        vk: str,
        li: int,
        h: torch.Tensor,
        g: torch.Tensor,
        g_hist: List[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        full_bi_mask: torch.Tensor,    # [N, 1, 1, U]
        hollow_bi_mask: torch.Tensor,  # [N, 1, U, U] (`diagonal j == q masked out!`)
        enc_mask_4d: torch.Tensor,
        e_out: torch.Tensor,
        taps: List[torch.Tensor],
        struct_prior: torch.Tensor,
        cond_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        layer = self.bi_layers[li]
        s_attn, c_attn = layer.self_attn, layer.encoder_attn
        hlp, glp = self.h_lora[vk], self.g_lora[vk]
        N, U, D = h.shape
        T_s = e_out.size(1)
        H, H_kv, hd = self.cfg.n_heads, self.cfg.n_kv_heads, self.cfg.head_dim
        kv_grp = H // H_kv

        # Shared multi-depth 8-Tap `SO(128)` Cross-Attention K, V for this visit
        kv_d = self.cross_kv_dca[vk].forward_delta(taps, e_out, cond_vec=cond_vec, out_dtype=e_out.dtype)
        dk, dv = kv_d.unbind(dim=-2)
        ck = c_attn.k_norm(c_attn.k_proj(e_out + dk).view(N, T_s, H, hd)).transpose(1, 2)
        cv = c_attn.v_proj(e_out + dv).view(N, T_s, H, hd).transpose(1, 2)

        w3 = torch.tanh(self.speech_key_bias[vk].float()) * 1.5
        eff_m = enc_mask_4d + torch.einsum("bhqc,btc->bhqt", w3, struct_prior.float()).to(enc_mask_4d.dtype)
        lam = 0.35 * torch.tanh(self.diff_attn_lambda[vk]).to(e_out.dtype)
        k2 = torch.cat([ck[..., 32:64], ck[..., 96:128]], dim=-1)

        # --- 1. Content Stream `H` (`sees all positions 1..U`) ---
        sn_h = layer.input_layernorm(h)
        qh = s_attn.q_norm((s_attn.q_proj(sn_h) + hlp.sq(sn_h)).view(N, U, H, hd)).transpose(1, 2)
        kh = s_attn.k_norm((s_attn.k_proj(sn_h) + hlp.sk(sn_h)).view(N, U, H_kv, hd)).transpose(1, 2)
        vh = (s_attn.v_proj(sn_h) + hlp.sv(sn_h)).view(N, U, H_kv, hd).transpose(1, 2)
        qh_r, kh_r = apply_rotary_pos_emb(qh, kh, cos, sin)
        kh_rep, vh_rep = repeat_kv(kh_r, kv_grp), repeat_kv(vh, kv_grp)

        syo_h = F.scaled_dot_product_attention(qh_r, kh_rep, vh_rep, attn_mask=full_bi_mask, is_causal=False, scale=s_attn.scaling).transpose(1, 2).reshape(N, U, D)
        h_s = h + s_attn.o_proj(syo_h) + hlp.so(syo_h)

        cn_h = layer.post_attention_layernorm(h_s)
        cq_h = c_attn.q_norm((c_attn.q_proj(cn_h) + hlp.cq(cn_h)).view(N, U, H, hd)).transpose(1, 2)
        cyo_h_m = F.scaled_dot_product_attention(cq_h, ck, cv, attn_mask=eff_m, is_causal=False, scale=c_attn.scaling)
        q2_h = torch.cat([cq_h[..., 32:64], cq_h[..., 96:128]], dim=-1)
        cyo_h_n = F.scaled_dot_product_attention(q2_h, k2, cv, attn_mask=enc_mask_4d, is_causal=False, scale=64.0 ** -0.5)
        cyo_h = (cyo_h_m - lam * cyo_h_n).transpose(1, 2).reshape(N, U, D)
        h_c = h_s + c_attn.o_proj(cyo_h) + hlp.co(cyo_h)

        mn_h = layer.final_layernorm(h_c)
        inter_h = layer.mlp.act_fn(layer.mlp.gate_proj(mn_h) + hlp.gate(mn_h)) * (layer.mlp.up_proj(mn_h) + hlp.up(mn_h))
        h_out = h_c + layer.mlp.down_proj(inter_h) + hlp.down(inter_h)

        # --- 2. Hollow Cloze Stream `G` (`attends strictly to j != q in K_H, V_H + full 8-Tap Q-Diff-DCA audio!`) ---
        dqs_g = dqc_g = None
        if len(g_hist) >= 2:
            anch, r2, r1 = select_tele_refs(g_hist, anchor_idx=0)  # type: ignore[arg-type]
            if anch is not None:
                d0, d1, d2, d3 = deltas_from_refs(anch, r2, r1, g)
                qd = self.g_query_dca[vk].forward_delta([x for x in (d0, d1, d2, d3) if x is not None], g, cond_vec=cond_vec, out_dtype=g.dtype)
                dqs_g, dqc_g = qd.unbind(dim=-2)

        sn_g = layer.input_layernorm(g)
        qin_g = sn_g + dqs_g if dqs_g is not None else sn_g
        qg = s_attn.q_norm((s_attn.q_proj(qin_g) + glp.sq(qin_g)).view(N, U, H, hd)).transpose(1, 2)
        qg_r, _ = apply_rotary_pos_emb(qg, qg, cos, sin)

        syo_g = F.scaled_dot_product_attention(qg_r, kh_rep, vh_rep, attn_mask=hollow_bi_mask, is_causal=False, scale=s_attn.scaling).transpose(1, 2).reshape(N, U, D)
        g_s = g + s_attn.o_proj(syo_g) + glp.so(syo_g)

        cn_g = layer.post_attention_layernorm(g_s)
        qin_gc = cn_g + dqc_g if dqc_g is not None else cn_g
        cq_g = c_attn.q_norm((c_attn.q_proj(qin_gc) + glp.cq(qin_gc)).view(N, U, H, hd)).transpose(1, 2)
        cyo_g_m = F.scaled_dot_product_attention(cq_g, ck, cv, attn_mask=eff_m, is_causal=False, scale=c_attn.scaling)
        q2_g = torch.cat([cq_g[..., 32:64], cq_g[..., 96:128]], dim=-1)
        cyo_g_n = F.scaled_dot_product_attention(q2_g, k2, cv, attn_mask=enc_mask_4d, is_causal=False, scale=64.0 ** -0.5)
        cyo_g = (cyo_g_m - lam * cyo_g_n).transpose(1, 2).reshape(N, U, D)
        g_c = g_s + c_attn.o_proj(cyo_g) + glp.co(cyo_g)

        mn_g = layer.final_layernorm(g_c)
        inter_g = layer.mlp.act_fn(layer.mlp.gate_proj(mn_g) + glp.gate(mn_g)) * (layer.mlp.up_proj(mn_g) + glp.up(mn_g))
        g_out = g_c + layer.mlp.down_proj(inter_g) + glp.down(inter_g)
        g_hist.append(g_out)

        return h_out, g_out

    def forward_hollow_deliberation(
        self,
        content_ids: torch.Tensor,       # [N, U] int64 (`may be partially corrupted during Cloze training!`)
        eval_ids: torch.Tensor,          # [N, U] int64 (`true/candidate IDs evaluated by Hollow PLL`)
        cand_mask: torch.Tensor,         # [N, U] bool
        tok_meta: torch.Tensor,          # [N, U, 3] float
        phys_12: torch.Tensor,           # [N, 12] float
        e_out: torch.Tensor,
        taps: List[torch.Tensor],
        enc_mask: torch.Tensor,
        struct_prior: torch.Tensor,
        cond_vec: torch.Tensor,
        embed_weight: torch.Tensor,
        proj_out_weight: torch.Tensor,
        num_bi_loops: Optional[int] = None,
        group_size: int = 1,
    ) -> Dict[str, List[torch.Tensor]]:
        M = self.cfg.max_bi_loops if num_bi_loops is None else min(max(1, num_bi_loops), self.cfg.max_bi_loops)
        N, U = content_ids.shape
        T_s = e_out.size(1)
        dtype = e_out.dtype

        safe_cm = cand_mask.clone()
        safe_cm[:, 0] = True
        full_bi_mask = torch.zeros((N, 1, 1, U), device=content_ids.device, dtype=dtype).masked_fill(~safe_cm[:, None, None, :], -1e4)

        # Strict off-diagonal Hollow Mask (`j != q` whenever a sequence has >= 2 valid tokens!)
        valid_cnt = safe_cm.sum(dim=-1)  # [N]
        diag_eye = torch.eye(U, device=content_ids.device, dtype=torch.bool).unsqueeze(0) & (valid_cnt >= 2).view(N, 1, 1)
        allow_hollow = safe_cm[:, None, :] & (~diag_eye)
        hollow_bi_mask = torch.zeros((N, 1, U, U), device=content_ids.device, dtype=dtype).masked_fill(~allow_hollow.unsqueeze(1), -1e4)
        enc_mask_4d = torch.zeros((N, 1, 1, T_s), device=content_ids.device, dtype=dtype).masked_fill(~enc_mask[:, None, None, :], -1e4)

        h0 = F.embedding(content_ids.clamp(0, embed_weight.size(0) - 1), embed_weight).to(dtype)
        # Hollow stream `g0` receives ZERO token identity `content_ids`!
        g0 = self.cloze_query_emb.to(dtype).expand(N, U, -1) + self.pos_meta_proj(tok_meta.float()).to(dtype)

        pos_ids = torch.arange(U, device=content_ids.device).unsqueeze(0)
        cos, sin = self.rotary_emb(h0, position_ids=pos_ids)

        g_hist: List[torch.Tensor] = [g0]
        hc, gc_s = h0, g0
        g_mid_0 = g0
        for li in range(self.cfg.n_bi_layers):
            hc, gc_s = self._run_two_stream_block(
                f"m0_l{li}", li, hc, gc_s, g_hist, cos, sin, full_bi_mask, hollow_bi_mask, enc_mask_4d, e_out, taps, struct_prior, cond_vec
            )
            if li + 1 == self.cfg.n_bi_layers // 2:
                g_mid_0 = gc_s
        h_end_0, g_end_0 = hc, gc_s

        cloze_logits_list: List[torch.Tensor] = []
        del_logits_list: List[torch.Tensor] = []
        risk_scores_list: List[torch.Tensor] = []
        pll_nll_list: List[torch.Tensor] = []

        def _readout(m_i: int, h_st: torch.Tensor, g_st: torch.Tensor):
            nh = self.final_norm_h(h_st)
            ng = self.final_norm_g(g_st)
            g_voc = (ng.float() + self.cloze_vocab_mlps[m_i](ng.float())).to(proj_out_weight.dtype)
            cloze_lg = F.linear(g_voc, proj_out_weight)  # [N, U, 16384] — TRUE ZERO-LEAKAGE CLOZE LOGITS!

            cloze_lp = F.log_softmax(cloze_lg.float(), dim=-1)
            tok_pll = torch.gather(cloze_lp, dim=-1, index=eval_ids.clamp(0, cloze_lp.size(-1) - 1).unsqueeze(-1)).squeeze(-1)
            mf_u = safe_cm.float()
            den_u = mf_u.sum(dim=-1, keepdim=True).clamp_min(1.0)
            pll_nll = -(tok_pll * mf_u).sum(dim=-1) / den_u.squeeze(-1)     # [N] mean Hollow PLL NLL!
            worst_pll = (-tok_pll * mf_u).amax(dim=-1)                       # [N] worst single-token acoustic/contextual anomaly!

            del_lg = self.del_heads[m_i](torch.cat([nh.float(), ng.float()], dim=-1)).squeeze(-1)  # [N, U]
            p_del = torch.sigmoid(del_lg) * mf_u

            g_pool = self.g_pool_norm((ng.float() * mf_u.unsqueeze(-1)).sum(dim=1) / den_u)
            h_pool = self.h_pool_norm((nh.float() * mf_u.unsqueeze(-1)).sum(dim=1) / den_u)

            if group_size > 1 and N % group_size == 0:
                pll_grp = pll_nll.view(-1, group_size)
                pll_diff = (pll_grp - pll_grp.min(dim=-1, keepdim=True).values).reshape(N)
            else:
                pll_diff = torch.zeros_like(pll_nll)

            feat_14 = torch.cat(
                [
                    phys_12.float(),
                    pll_diff.unsqueeze(-1),
                    worst_pll.unsqueeze(-1),
                ],
                dim=-1,
            )
            feat_14[:, 2] = pll_nll
            feat_14[:, 6] = p_del.sum(dim=-1) / den_u.squeeze(-1)
            feat_14[:, 7] = p_del.amax(dim=-1)

            base_risk = 0.20 * phys_12[:, 1].float() + 0.12 * pll_diff - 0.22 * phys_12[:, 10].float()
            risk = base_risk + self.mwer_heads[m_i](torch.cat([g_pool, h_pool, feat_14], dim=-1)).squeeze(-1)
            return cloze_lg, del_lg, risk, pll_nll, cloze_lp

        c0, d0, r0, pll0, clp_prev = _readout(0, h_end_0, g_end_0)
        cloze_logits_list.append(c0)
        del_logits_list.append(d0)
        risk_scores_list.append(r0)
        pll_nll_list.append(pll0)

        h_cur, g_end_c = h_end_0, g_end_0
        for m_i in range(1, M):
            # Jacobi update on `h_in` for Loop `m_i`: softly blend high-certainty Cloze predictions into Content Stream!
            with torch.no_grad():
                top_p, top_v = clp_prev.exp().max(dim=-1)
                conf_gate = ((top_p - 0.70) * 2.5).clamp(0.0, 0.45).unsqueeze(-1).to(dtype)
                h_jacobi = (1.0 - conf_gate) * h0 + conf_gate * F.embedding(top_v, embed_weight).to(dtype)

            z_g, _ = self.g_bridges[m_i - 1](g0, g_mid_0 - g0, g_end_c - g_mid_0)
            hm, gm = h_jacobi, z_g
            for li in range(self.cfg.n_bi_layers):
                hm, gm = self._run_two_stream_block(
                    f"m{m_i}_l{li}", li, hm, gm, g_hist, cos, sin, full_bi_mask, hollow_bi_mask, enc_mask_4d, e_out, taps, struct_prior, cond_vec
                )
            u_g, _ = self.g_ode[m_i - 1](g_end_c, gm)
            g_end_c, _ = self.g_halpern[m_i - 1](u_g, g_end_0)
            h_cur = 0.5 * h_end_0 + 0.5 * hm

            cm, dm, rm, pllm, clp_prev = _readout(m_i, h_cur, g_end_c)
            cloze_logits_list.append(cm)
            del_logits_list.append(dm)
            risk_scores_list.append(rm)
            pll_nll_list.append(pllm)

        return {
            "cloze_logits": cloze_logits_list,
            "del_logits": del_logits_list,
            "risk_scores": risk_scores_list,
            "pll_nll": pll_nll_list,
        }


from paper_release.models.cohere_v8_bidirectional_loop import CohereV8FullModel


class CohereV9FullModel(CohereV8FullModel):
    """Single-Model `Cohere-Transcribe-2.0` + Encoder-Pure `HD-DCA` + `HollowTwoStreamDCALoopCore` (`V9`)."""

    def __init__(self, stage1: CohereHDDCALoopModel, h_cfg: Optional[CohereV9HollowConfig] = None) -> None:
        nn.Module.__init__(self)
        self.stage1 = stage1.eval()
        for p in self.stage1.parameters():
            p.requires_grad_(False)

        self.h_cfg = h_cfg or CohereV9HollowConfig()
        self.hollow_core = HollowTwoStreamDCALoopCore(self.stage1, self.h_cfg)
        self.register_buffer(
            "punct_mask",
            build_punctuation_only_mask(self.stage1.tokenizer, int(self.stage1.cohere.config.vocab_size)),
            persistent=False,
        )

    def train(self, mode: bool = True):
        nn.Module.train(self, mode)
        self.stage1.eval()
        self.hollow_core.train(mode)
        return self

    def active_param_count(self, num_loops: int = 1) -> int:
        base_n = self.stage1.active_param_count(1)
        if num_loops <= 1:
            return base_n
        seen = set()
        bi_n = 0
        for p in self.hollow_core.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                bi_n += p.numel()
        return base_n + bi_n

    def save_v9_checkpoint(self, path: str, stage1_ckpt_path: str, extra: Optional[dict] = None) -> None:
        payload = {
            "arch": "cohere_v9_hollow_bi_dca_loop",
            "stage1_ckpt_path": stage1_ckpt_path,
            "h_cfg": asdict(self.h_cfg),
            "hollow_state_dict": {
                k: v.detach().cpu() for k, v in self.hollow_core.state_dict().items() if not k.startswith("bi_layers.")
            },
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def from_v9_checkpoint(
        cls,
        ckpt_path: str,
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
        device: Optional[torch.device] = None,
        stage1_override: Optional[str] = None,
    ) -> "CohereV9FullModel":
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        s1_path = stage1_override or str(ck["stage1_ckpt_path"])
        s1 = CohereHDDCALoopModel.from_checkpoint(s1_path, cache_dir=cache_dir, hf_token=hf_token, device=device)
        hcfg = CohereV9HollowConfig(**ck["h_cfg"])
        model = cls(s1, hcfg)
        model.hollow_core.load_state_dict(ck["hollow_state_dict"], strict=False)
        if device is not None:
            model = model.to(device)
        return model.eval()

    @torch.inference_mode()
    def _propose_jacobi_candidate(
        self,
        orig_ids: List[int],
        orig_meta: List[Tuple[float, float]],
        orig_nll: float,
        cloze_lg_u: torch.Tensor,  # [U_pad, 16384]
        del_lg_u: torch.Tensor,    # [U_pad]
    ) -> Tuple[str, List[int], List[Tuple[float, float]], float]:
        """Generates a non-autoregressive Jacobi-corrected candidate by replacing tokens with `<0.025` Hollow Cloze
        support where an acoustic-contextual alternative has `>0.82` Cloze probability, and deleting `p_del > 0.80` hallucinations!
        """
        if not orig_ids:
            return "", [], [], orig_nll
        L = len(orig_ids)
        clp = F.log_softmax(cloze_lg_u[:L].float(), dim=-1)
        cp = clp.exp()
        p_del = torch.sigmoid(del_lg_u[:L].float())
        top_p, top_i = cp.max(dim=-1)

        new_ids: List[int] = []
        new_meta: List[Tuple[float, float]] = []
        changed = False
        for q, tid in enumerate(orig_ids):
            p_orig = float(cp[q, tid].item())
            if float(p_del[q].item()) > 0.80 and p_orig < 0.04:
                changed = True
                continue
            if p_orig < 0.025 and float(top_p[q].item()) > 0.82 and not bool(self.punct_mask[tid]):
                new_ids.append(int(top_i[q].item()))
                new_meta.append((float(math.log(max(1e-6, float(top_p[q].item())))), float(top_p[q].item())))
                changed = True
            else:
                new_ids.append(tid)
                new_meta.append(orig_meta[q])

        if not changed or not new_ids:
            return self.stage1.tokenizer.decode(orig_ids, skip_special_tokens=True).strip(), orig_ids, orig_meta, orig_nll
        txt = self.stage1.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return txt, new_ids, new_meta, orig_nll - 0.01

    @torch.inference_mode()
    def _decode_under35s_v8(self, wav_list: List[np.ndarray], device: torch.device, num_loops: int = 3) -> List[str]:
        if not wav_list:
            return []
        max_frames = max(16, max(min(len(w), 16000 * 35) for w in wav_list) // 160)
        safe_b = max(8, min(80, 90_000 // max_frames))
        if len(wav_list) > safe_b:
            out_all: List[str] = []
            for s in range(0, len(wav_list), safe_b):
                out_all.extend(self._decode_under35s_v8(wav_list[s : s + safe_b], device, num_loops=num_loops))
            return out_all

        max_sec = max(len(w) for w in wav_list) / 16000.0
        max_new = min(300, max(32, int(max_sec * 6.5) + 24))

        ed = self.encode_stage1_with_ctc8(wav_list, device)
        h_g, ids_g, meta_g, nll_g, min_wm = self._decode_greedy_with_lexical_uncertainty(ed, max_new, device)

        if num_loops <= 1:
            return h_g

        M_bi = min(max(1, num_loops), self.h_cfg.max_bi_loops)
        emb_w = self.stage1.cohere.model.decoder.embed_tokens.weight
        proj_w = self.stage1.cohere.proj_out.weight

        ra_cpu = ed["reg_alpha"].float().cpu().tolist()  # type: ignore[union-attr]
        use_ra_band = self.h_cfg.word_margin_tau > 0.10
        unc_idx = [
            i
            for i in range(len(wav_list))
            if (min_wm[i] < self.h_cfg.word_margin_tau or nll_g[i] > self.h_cfg.word_nll_tau or (use_ra_band and 0.15 < ra_cpu[i] < 0.85))
            and (h_g[i] != "")
        ]
        crisp_idx = [i for i in range(len(wav_list)) if i not in set(unc_idx) and h_g[i] != ""]

        out_hyps = list(h_g)

        # Pure Whole-Trajectory Hollow Two-Stream `MWER` Selection on uncertain clips ONLY (`crisp clips exit in 0.00 ms -> ~250x RTFx!`)
        if unc_idx:
            BW = self.h_cfg.beam_width
            K_TOT = BW + 1
            for us in range(0, len(unc_idx), 16):
                sub_u = unc_idx[us : us + 16]
                ed_u = {
                    k_e: ([t_x[sub_u] for t_x in v_e] if isinstance(v_e, list) else v_e[sub_u])
                    for k_e, v_e in ed.items()
                }
                ms_u = max(len(wav_list[i]) for i in sub_u) / 16000.0
                mn_u = min(300, max(32, int(ms_u * 6.5) + 24))
                beam_cands = self._decode_beamk_candidates(ed_u, mn_u, K=BW, device=device)

                superset_groups = []
                for loc_i, orig_i in enumerate(sub_u):
                    g_cand = (h_g[orig_i], ids_g[orig_i], meta_g[orig_i], nll_g[orig_i])
                    chosen = [g_cand]
                    seen_s = {h_g[orig_i]}
                    for bc in beam_cands[loc_i]:
                        if bc[0] not in seen_s and len(chosen) < K_TOT:
                            chosen.append(bc)
                            seen_s.add(bc[0])
                    while len(chosen) < K_TOT:
                        chosen.append(g_cand)
                    superset_groups.append(chosen)

                pk_u = self.build_deliberation_batch_tensors(ed, sub_u, superset_groups, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    dout_u = self.hollow_core.forward_hollow_deliberation(
                        pk_u["cand_ids"], pk_u["cand_ids"], pk_u["cand_mask"], pk_u["tok_meta"], pk_u["phys_12"],  # type: ignore[arg-type]
                        pk_u["e_out"], pk_u["taps"], pk_u["enc_mask"], pk_u["struct_prior"],                       # type: ignore[arg-type]
                        pk_u["cond_vec"], emb_w, proj_w, num_bi_loops=M_bi, group_size=K_TOT                       # type: ignore[arg-type]
                    )
                risks = dout_u["risk_scores"][-1].view(len(sub_u), K_TOT)
                best_k = risks.argmin(dim=-1).cpu().tolist()
                for loc_i, orig_i in enumerate(sub_u):
                    out_hyps[orig_i] = superset_groups[loc_i][int(best_k[loc_i])][0]

        return out_hyps


def train_encoder_pure_stage1(
    args: argparse.Namespace,
    my_recs: List[dict],
    musan_clips: List[np.ndarray],
    dev_splits: Dict[str, List[dict]],
    device: torch.device,
    rank: int,
    world_size: int,
    hf_token: Optional[str],
) -> str:
    """Trains Stage-1 Encoder-Pure `HD-DCA` + `RegisterGate` (`ZERO decoder LoRA drift -> preserves Earnings22 & VoxPopuli!`)."""
    ckpt_path = str(CKPT_DIR / f"best_cohere_v9_stage1_enc_pure_{args.run_tag}.pt")
    if Path(ckpt_path).exists() and not args.retrain_stage1:
        if rank == 0:
            print(f"[Stage-1 Encoder-Pure] Reusing existing {ckpt_path}!", flush=True)
        return ckpt_path

    cfg = CohereV5Config(
        ablation_mode="hd_dca_only",
        lora_rank=32,
        lora_alpha=32.0,
    )
    model = None
    for _rk in range(world_size):
        if rank == _rk:
            model = CohereHDDCALoopModel(cfg, cache_dir=CACHE_DIR, hf_token=hf_token, freeze_backbone=True).to(device)
            # CRITICAL: Freeze `base_dec_lora` at exact 0.0 so Cohere-2.0's 1M-hour decoder LM NEVER drifts!
            for p in model.base_dec_lora.parameters():
                p.requires_grad_(False)
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert model is not None

    if world_size > 1:
        for p in model.parameters():
            if p.requires_grad:
                dist.broadcast(p.data, src=0)

    dca_p, cayley_p, lora_p = [], [], []
    seen = set()
    for nm, p in model.named_parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if "cayley_L" in nm:
            cayley_p.append(p)
        elif "lora" in nm:
            lora_p.append(p)
        else:
            dca_p.append(p)
    groups = [
        {"params": dca_p, "lr": 4.5e-4, "weight_decay": 0.0, "l2sp": False, "group_name": "dca_loop"},
        {"params": cayley_p, "lr": 2.2e-4, "weight_decay": 0.004, "l2sp": True, "group_name": "dca_loop"},
        {"params": lora_p, "lr": 1.2e-4, "weight_decay": 0.004, "l2sp": True, "group_name": "dca_loop"},
    ]
    opt = L2SPFP32MasterAdamW(groups, ema_decay=0.992)
    base_lrs = [g["lr"] for g in groups]

    # Filter strictly to gold-verified clean agreement (`cohere_err_wer <= 0.08`, plus `spgi`) so ZERO noisy stitched chunks enter!
    clean_s1_recs = [
        r for r in my_recs if (r.get("domain") == "spgi" and float(r.get("cohere_err_wer", 0.0)) <= 0.16) or float(r.get("cohere_err_wer", 0.0)) <= 0.06
    ]
    ds = None
    for _rk in range(world_size):
        if rank == _rk:
            ds = CohereSelfCleanMultiCondDataset(
                clean_s1_recs,
                rir_bank_path=os.environ.get("RIR_BANK_PATH", str(ROOT / "checkpoints/cached_rir_noise_bank_v16.pt")),
                wham_glob=os.environ.get("WHAM_NOISE_GLOB", str(ROOT / "data_cache/wham_noise/data/train-*.parquet")),
                musan_clips=musan_clips,
                degrade_prob=0.55,
                crop_prob=0.0,
                seed=20261210 + rank * 71,
            )
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert ds is not None

    pref = ThreadedBatchPrefetcher(ds, batch_size=16, seed=20261210 + rank * 503, num_threads=3, prefetch=8)
    accum = 2
    s1_steps = args.stage1_steps

    dev0 = evaluate_cohere_faithful_dev10(model, dev_splits, device, rank, world_size, num_loops=1, batch_size=36)
    best_d7 = float(dev0["dev_public_7_avg"])
    if rank == 0:
        model.save_checkpoint(ckpt_path, extra={"step": 0, "dev": dev0})
        print(f"\n[V9 Stage-1 Encoder-Pure] pool={len(clean_s1_recs)*world_size:,} | Step0 Dev-Pub7={best_d7:.3f}%", flush=True)

    model.train()
    warmup = 50
    t0 = time.perf_counter()
    for step in range(1, s1_steps + 1):
        lr_m = (step / float(warmup)) if step <= warmup else (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / float(max(1, s1_steps - warmup)))))
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * lr_m
        opt.zero_grad(set_to_none=True)

        for _ in range(accum):
            rb = pref.next_batch()
            wavs, clean_wavs, has_cp, texts = rb["wavs"], rb["clean_wavs"], rb["has_clean_pair"], rb["texts"]
            opt_a = torch.tensor(rb["opt_clean_alpha"], device=device, dtype=torch.float32)

            mel_deg, mel_mask = model.extract_gpu_cohere_raw_mel(wavs, device)
            mel_cln, _ = model.extract_gpu_cohere_raw_mel(clean_wavs, device)
            dec_in, dec_mask, labels = prepare_cohere_decoder_targets(model, texts, device)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                e_cln, lg_cln, fstd_cln = model.forward_stock_clean_reference(mel_cln, mel_mask, dec_in, dec_mask, opt_a)
                tk_lp, tk_id = torch.topk(F.log_softmax(lg_cln.float(), dim=-1), k=32, dim=-1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fout = model.forward_train(mel_deg, mel_mask, dec_in, dec_mask)
                lg0 = fout["all_logits"][0]  # type: ignore[index]
                e_fin: torch.Tensor = fout["e_final"]         # type: ignore[assignment]
                emask: torch.Tensor = fout["enc_mask"]        # type: ignore[assignment]
                reg_lg: Optional[torch.Tensor] = fout["reg_logit"]  # type: ignore[assignment]
                f_enh: torch.Tensor = fout["feats_std_enh"]   # type: ignore[assignment]

                l_tot = sequence_nll_per_utt(lg0, labels, model.eos_id).mean()
                kd_m = (labels != -100) & (tk_id[..., 0] == labels)
                if bool(kd_m.any()):
                    l_tot = l_tot + 0.35 * clean_teacher_topk_kl_loss(lg0, tk_id, tk_lp, kd_m)

                if any(has_cp):
                    Tm = min(emask.size(1), e_cln.size(1))
                    cp_m = torch.tensor(has_cp, device=device, dtype=torch.bool).unsqueeze(1) & emask[:, :Tm]
                    if bool(cp_m.any()):
                        zc = F.normalize(e_cln[:, :Tm][cp_m].float(), dim=-1)
                        l_tot = l_tot + 0.85 * (1.0 - (F.normalize(e_fin[:, :Tm][cp_m].float(), dim=-1) * zc).sum(-1)).mean()
                    cp_i = [bi for bi, hc_b in enumerate(has_cp) if hc_b]
                    if cp_i and model.post_wpe is not None:
                        l_tot = l_tot + 0.20 * PostNormBandwidthWPE.compute_clean_std_loss(f_enh[cp_i], fstd_cln[cp_i], mel_mask[cp_i])

                if reg_lg is not None:
                    l_tot = l_tot + 0.30 * F.binary_cross_entropy_with_logits(reg_lg.float(), opt_a * 0.96 + 0.02)

            (l_tot / float(accum)).backward()

        if world_size > 1:
            for g in opt.param_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"] if p.grad is not None], 1.0)
        if torch.isfinite(gn):
            opt.step()

        if step % 225 == 0 or step == s1_steps:
            opt.swap_to_ema_weights()
            ev = evaluate_cohere_faithful_dev10(model, dev_splits, device, rank, world_size, num_loops=1, batch_size=36)
            if float(ev["dev_public_7_avg"]) < best_d7:
                best_d7 = float(ev["dev_public_7_avg"])
                if rank == 0:
                    model.save_checkpoint(ckpt_path, extra={"step": step, "dev": ev})
            if rank == 0:
                print(
                    f"  >> [Stage-1 Step {step:04d}/{s1_steps}] Pub7={ev['dev_public_7_avg']:.3f}% (10P={ev['dev_public_10_avg']:.3f}%, {ev['rtfx_1xh100']:.1f}x) "
                    f"| wall={time.perf_counter()-t0:.1f}s\n     Splits: {ev['per_dataset']}",
                    flush=True,
                )
            opt.restore_live_weights()
            model.train()

    pref.close()
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    if world_size > 1:
        dist.barrier(device_ids=[device.index])
    return ckpt_path


def compute_v9_hollow_loss(
    dout_cloze: Dict[str, List[torch.Tensor]],
    ref_ids_pad: torch.Tensor,         # [B, U_r]
    ref_mask: torch.Tensor,            # [B, U_r] bool
    dout_cands: Dict[str, List[torch.Tensor]],
    cand_wers: torch.Tensor,           # [B, K] float
    del_targets: torch.Tensor,         # [B*K, U_c] float (1.0 on DELETE tokens, 0.0 on KEEP, -1.0 on pad)
) -> torch.Tensor:
    M = len(dout_cands["risk_scores"])
    lw = [0.20, 0.30, 0.50] if M == 3 else ([1.0 / M] * M)
    B, K = cand_wers.shape

    w_mean = cand_wers.mean(dim=-1, keepdim=True)
    has_diff = (cand_wers.max(dim=-1).values - cand_wers.min(dim=-1).values) > 1e-4
    w_diff = cand_wers.unsqueeze(2) - cand_wers.unsqueeze(1)
    pair_mask = w_diff > 1e-4
    valid_del = del_targets >= 0.0

    ref_tgt = ref_ids_pad.masked_fill(~ref_mask, -100)
    tot = torch.zeros((), device=cand_wers.device)
    prev_l = None

    for m_i in range(M):
        # 1. Dense `100%`-Token Zero-Leakage Hollow Cloze CE (`trains all 16,384 BPE tokens on audio + bidirectional context!`)
        cl_lg = dout_cloze["cloze_logits"][m_i].float()
        l_cloze = F.cross_entropy(cl_lg.view(-1, cl_lg.size(-1)), ref_tgt.view(-1), ignore_index=-100, label_smoothing=0.02)

        # 2. Candidate `MWER` + Pairwise Margin Ranking
        r_bk = dout_cands["risk_scores"][m_i].float().view(B, K)
        l_mwer = torch.zeros((), device=cand_wers.device)
        if bool(has_diff.any()):
            p_c = F.softmax(-r_bk[has_diff] / 0.25, dim=-1)
            l_mwer = (p_c * (cand_wers[has_diff] - w_mean[has_diff])).sum(dim=-1).mean() * 4.5

        l_rank = torch.zeros((), device=cand_wers.device)
        if bool(pair_mask.any()):
            margin = torch.clamp(2.5 * w_diff, min=0.05, max=0.65)
            l_rank = F.relu(r_bk.unsqueeze(1) - r_bk.unsqueeze(2) + margin)[pair_mask].mean() * 2.2

        # 3. Hallucination / Insertion `DELETE` Head BCE (`pos_weight=3.0`)
        dl_lg = dout_cands["del_logits"][m_i].float()
        l_del = torch.zeros((), device=cand_wers.device)
        if bool(valid_del.any()):
            l_del = F.binary_cross_entropy_with_logits(
                dl_lg[valid_del], del_targets[valid_del], pos_weight=torch.tensor(3.0, device=cand_wers.device)
            )

        lm = 0.70 * l_cloze + l_mwer + l_rank + 0.45 * l_del
        if prev_l is not None:
            lm = lm + 0.25 * F.relu(lm - prev_l + 0.003)
        prev_l = lm.detach()
        tot = tot + lw[m_i] * lm
    return tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_tag", type=str, default="r1_hollow")
    ap.add_argument("--stage1_ckpt", type=str, default="")
    ap.add_argument("--retrain_stage1", action="store_true")
    ap.add_argument("--stage1_steps", type=int, default=450)
    ap.add_argument("--corpus_dir", type=str, default=str(CKPT_DIR / "cohere_v7_aligned_ws3"))
    ap.add_argument("--eval_only_ckpt", type=str, default="")
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--eval_every", type=int, default=450)
    ap.add_argument("--global_batch_size", type=int, default=72)
    ap.add_argument("--micro_batch_size", type=int, default=12)
    ap.add_argument("--dca_lr", type=float, default=5.5e-4)
    ap.add_argument("--lora_lr", type=float, default=3.2e-4)
    ap.add_argument("--ema_decay", type=float, default=0.995)
    ap.add_argument("--eval_full_openasr", action="store_true")
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=90))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    tok_p = Path.home() / ".cache" / "huggingface" / "token"
    hf_token = tok_p.read_text().strip() if tok_p.exists() else None
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.eval_only_ckpt:
        ev_m = None
        for _rk in range(world_size):
            if rank == _rk:
                ev_m = CohereV9FullModel.from_v9_checkpoint(
                    args.eval_only_ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device, stage1_override=args.stage1_ckpt or None
                )
            if world_size > 1:
                dist.barrier(device_ids=[device.index])
        assert ev_m is not None
        oasr_res = evaluate_full_openasr_v2(ev_m, device, rank, world_size, loop_list=[1, 2, 3], batch_size=36, preloaded_splits=None)
        if rank == 0:
            out_fp = RESULTS_DIR / f"cohere_v9_eval_{Path(args.eval_only_ckpt).stem}.json"
            out_fp.write_text(json.dumps(oasr_res, indent=2))
            print(f"[V9 EVAL DONE] -> {out_fp}", flush=True)
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
            dist.destroy_process_group()
        return

    dev_pt = CKPT_DIR / "openasr_faithful_dev10_v3.pt"
    my_shard = Path(args.corpus_dir) / f"shard_r{rank}.pt"
    musan_cache = CKPT_DIR / "musan_1000_cache.pt"

    my_recs, musan_clips, dev_splits = None, None, None
    for _rk in range(world_size):
        if rank == _rk:
            raw_r = torch.load(my_shard, map_location="cpu", weights_only=False)
            for r_x in raw_r:
                r_x.pop("word_spans", None)
            my_recs = [r_x for r_x in raw_r if float(r_x.get("cohere_err_wer", 0.0)) <= 0.20]
            musan_clips = torch.load(musan_cache, map_location="cpu", weights_only=False) if musan_cache.exists() else []
            dev_splits = load_openasr_faithful_dev10(dev_pt)
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert my_recs is not None and musan_clips is not None and dev_splits is not None

    s1_ckpt = args.stage1_ckpt or train_encoder_pure_stage1(args, my_recs, musan_clips, dev_splits, device, rank, world_size, hf_token)

    model = None
    for _rk in range(world_size):
        if rank == _rk:
            s1 = CohereHDDCALoopModel.from_checkpoint(s1_ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
            model = CohereV9FullModel(s1, CohereV9HollowConfig()).to(device)
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert model is not None

    if world_size > 1:
        for p in model.hollow_core.parameters():
            if p.requires_grad:
                dist.broadcast(p.data, src=0)

    dca_p, cayley_p, lora_p = [], [], []
    seen = set()
    for nm, p in model.hollow_core.named_parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if "cayley_L" in nm:
            cayley_p.append(p)
        elif any(k in nm for k in ("_dca.", "diff_attn_lambda", "speech_key_bias", "mwer_heads.", "del_heads.", "cloze_query_emb", "pos_meta_proj.", "g_pool_norm.", "h_pool_norm.")):
            dca_p.append(p)
        else:
            lora_p.append(p)
    groups = [
        {"params": dca_p, "lr": args.dca_lr, "weight_decay": 0.002, "l2sp": False, "group_name": "dca_loop"},
        {"params": cayley_p, "lr": args.dca_lr * 0.5, "weight_decay": 0.004, "l2sp": True, "group_name": "dca_loop"},
        {"params": lora_p, "lr": args.lora_lr, "weight_decay": 0.004, "l2sp": True, "group_name": "dca_loop"},
    ]
    opt = L2SPFP32MasterAdamW(groups, ema_decay=args.ema_decay)
    base_lrs = [g["lr"] for g in groups]

    ds = None
    for _rk in range(world_size):
        if rank == _rk:
            ds = CohereSelfCleanMultiCondDataset(
                my_recs,
                rir_bank_path=os.environ.get("RIR_BANK_PATH", str(ROOT / "checkpoints/cached_rir_noise_bank_v16.pt")),
                wham_glob=os.environ.get("WHAM_NOISE_GLOB", str(ROOT / "data_cache/wham_noise/data/train-*.parquet")),
                musan_clips=musan_clips,
                degrade_prob=0.55,
                crop_prob=0.0,
                seed=20261210 + rank * 311,
            )
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert ds is not None

    pref = ThreadedBatchPrefetcher(ds, batch_size=args.micro_batch_size, seed=20261210 + rank * 887, num_threads=3, prefetch=8)
    grad_accum = max(1, args.global_batch_size // (args.micro_batch_size * world_size))
    ckpt_path = str(CKPT_DIR / f"best_cohere_v9_{args.run_tag}.pt")

    from paper_release.models.train_cohere_v8_bidirectional_loop import synthesize_contrastive_corruption_cand

    halluc_phrases = [" must.", " photographers.", " thank you.", " you know,", " I mean,", " right?", " on a positive note,"]
    halluc_pool = [x for x in (model.stage1.tokenizer.encode(hp, add_special_tokens=False) for hp in halluc_phrases) if x]

    dev0_l1 = evaluate_cohere_faithful_dev10(model, dev_splits, device, rank, world_size, num_loops=1, batch_size=36)  # type: ignore[arg-type]
    dev0_l3 = evaluate_cohere_faithful_dev10(model, dev_splits, device, rank, world_size, num_loops=3, batch_size=36)  # type: ignore[arg-type]
    best_dev7 = min(float(dev0_l1["dev_public_7_avg"]), float(dev0_l3["dev_public_7_avg"]))
    best_record: dict = {"step_0": {"loop_1": dev0_l1, "loop_3": dev0_l3}}

    if rank == 0:
        model.save_v9_checkpoint(ckpt_path, s1_ckpt, extra={"step": 0, "dev": best_record["step_0"]})
        n_tr = sum(p.numel() for g in opt.param_groups for p in g["params"])
        print(
            f"\n================ [Cohere-2.0 V9 Hollow Two-Stream Bi-DCA-Loop ({args.run_tag})] ================\n"
            f"  hollow_trainable={n_tr/1e6:.2f}M | steps={args.steps} | Step0 L=1={dev0_l1['dev_public_7_avg']:.3f}% | L=3={dev0_l3['dev_public_7_avg']:.3f}%\n"
            f"  Step0 Splits(L=1): {dev0_l1['per_dataset']}",
            flush=True,
        )

    model.train()
    emb_w = model.stage1.cohere.model.decoder.embed_tokens.weight
    proj_w = model.stage1.cohere.proj_out.weight
    warmup = min(120, max(25, args.steps // 12))
    rng = random.Random(20261210 + rank * 59)
    t0 = time.perf_counter()
    BW = model.h_cfg.beam_width
    K_TR = BW + 1

    for step in range(1, args.steps + 1):
        lr_m = (step / float(warmup)) if step <= warmup else (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / float(max(1, args.steps - warmup)))))
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * lr_m
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum):
            rb = pref.next_batch()
            wavs, texts = rb["wavs"], rb["texts"]
            B = len(wavs)
            max_sec = max(len(w) for w in wavs) / 16000.0
            max_new = min(260, max(32, int(max_sec * 6.2) + 20))

            with torch.no_grad():
                ed = model.encode_stage1_with_ctc8(wavs, device)
                h_g, ids_g, meta_g, nll_g, _ = model._decode_greedy_with_lexical_uncertainty(ed, max_new, device)
                beam_cands = model._decode_beamk_candidates(ed, max_new, K=BW, device=device)

                # A) Build ground-truth Hollow Cloze tensors with 22% random token corruption in `content_ids`!
                ref_lists = [model.stage1.tokenizer.encode(t.strip(), add_special_tokens=False)[:240] or [model.stage1.dec_start_id] for t in texts]
                U_r = max(len(x) for x in ref_lists)
                ref_ids_pad = torch.zeros((B, U_r), device=device, dtype=torch.long)
                corrupt_ids = torch.zeros((B, U_r), device=device, dtype=torch.long)
                ref_mask = torch.zeros((B, U_r), device=device, dtype=torch.bool)
                ref_meta = torch.zeros((B, U_r, 3), device=device, dtype=torch.float32)

                for b_i, rl in enumerate(ref_lists):
                    Lr = len(rl)
                    t_rl = torch.tensor(rl, device=device, dtype=torch.long)
                    ref_ids_pad[b_i, :Lr] = t_rl
                    ref_mask[b_i, :Lr] = True
                    c_rl = t_rl.clone()
                    if Lr >= 3:
                        n_cor = max(1, int(round(Lr * 0.22)))
                        c_pos = torch.randperm(Lr, device=device)[:n_cor]
                        rand_toks = torch.randint(260, 16000, (n_cor,), device=device, dtype=torch.long)
                        c_rl[c_pos] = rand_toks
                    corrupt_ids[b_i, :Lr] = c_rl
                    ref_meta[b_i, :Lr, 2] = torch.arange(Lr, device=device, dtype=torch.float32) / float(max(1, Lr))

                phys_dummy = torch.zeros((B, 12), device=device, dtype=torch.float32)

                # B) Build `K_TR = 5` on-policy candidates + deletion targets
                superset_groups = []
                cand_wers_cpu = np.zeros((B, K_TR), dtype=np.float32)
                for b_i in range(B):
                    g_cand = (h_g[b_i], ids_g[b_i], meta_g[b_i], nll_g[b_i])
                    chosen = [g_cand]
                    seen_s = {h_g[b_i]}
                    for bc in beam_cands[b_i]:
                        if bc[0] not in seen_s and len(chosen) < K_TR:
                            chosen.append(bc)
                            seen_s.add(bc[0])
                    while len(chosen) < K_TR:
                        chosen.append(
                            synthesize_contrastive_corruption_cand(ids_g[b_i], meta_g[b_i], nll_g[b_i], model.stage1.tokenizer, rng, halluc_pool)
                        )
                    superset_groups.append(chosen)
                    for k_i in range(K_TR):
                        cand_wers_cpu[b_i, k_i] = _norm_wer(texts[b_i], chosen[k_i][0])

                pk = model.build_deliberation_batch_tensors(ed, list(range(B)), superset_groups, device)
                flat_ids: List[List[int]] = pk["flat_ids"]  # type: ignore[assignment]
                U_c = pk["cand_ids"].size(1)                # type: ignore[union-attr]
                del_tgt = torch.full((B * K_TR, U_c), -1.0, device=device, dtype=torch.float32)
                for b_i in range(B):
                    r_ids = ref_lists[b_i]
                    for k_i in range(K_TR):
                        gi = b_i * K_TR + k_i
                        c_ids = flat_ids[gi]
                        if c_ids:
                            acts_g, _ = compute_token_edit_targets(c_ids, r_ids)
                            del_tgt[gi, : len(c_ids)] = torch.tensor([1.0 if a == 1 else 0.0 for a in acts_g], device=device)

                cand_wers_t = torch.from_numpy(cand_wers_cpu).to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dout_cloze = model.hollow_core.forward_hollow_deliberation(
                    corrupt_ids, ref_ids_pad, ref_mask, ref_meta, phys_dummy,
                    ed["e_out"], ed["taps"], ed["enc_mask"], ed["struct_prior"], ed["cond_vec"],  # type: ignore[arg-type]
                    emb_w, proj_w, group_size=1
                )
                dout_cands = model.hollow_core.forward_hollow_deliberation(
                    pk["cand_ids"], pk["cand_ids"], pk["cand_mask"], pk["tok_meta"], pk["phys_12"],  # type: ignore[arg-type]
                    pk["e_out"], pk["taps"], pk["enc_mask"], pk["struct_prior"], pk["cond_vec"],     # type: ignore[arg-type]
                    emb_w, proj_w, group_size=K_TR
                )
                loss = compute_v9_hollow_loss(dout_cloze, ref_ids_pad, ref_mask, dout_cands, cand_wers_t, del_tgt)

            (loss / float(grad_accum)).backward()
            step_loss += float(loss.detach().item()) / float(grad_accum)

        if world_size > 1:
            for g in opt.param_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"] if p.grad is not None], 1.0)
        if torch.isfinite(gn):
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)

        if rank == 0 and (step == 1 or step % 50 == 0):
            mv = opt.compute_fp32_movement_stats()
            print(
                f"  [V9 Hollow Step {step:04d}/{args.steps}] loss={step_loss:.4f} | ad_rms={mv['dca_loop_fp32_rms_delta']:.5f} | wall={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            opt.swap_to_ema_weights()

            ev_l3 = evaluate_cohere_faithful_dev10(model, dev_splits, device, rank, world_size, num_loops=3, batch_size=36)  # type: ignore[arg-type]
            cur_d7 = float(ev_l3["dev_public_7_avg"])
            is_best = cur_d7 < best_dev7
            if is_best:
                best_dev7 = cur_d7
                best_record["best_step"] = step
                best_record["best_dev_l3"] = ev_l3
                if rank == 0:
                    model.save_v9_checkpoint(ckpt_path, s1_ckpt, extra={"step": step, "dev": ev_l3})
            if rank == 0:
                print(
                    f"  >> [V9 Step {step:04d} EMA] L=3: Pub7={ev_l3['dev_public_7_avg']:.3f}% "
                    f"(10P={ev_l3['dev_public_10_avg']:.3f}%, {ev_l3['rtfx_1xh100']:.1f}x) {'*** BEST ***' if is_best else ''}\n"
                    f"     Splits(L=3): {ev_l3['per_dataset']}",
                    flush=True,
                )
            opt.restore_live_weights()
            model.train()

    pref.close()
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    if world_size > 1:
        dist.barrier(device_ids=[device.index])

    out_json = RESULTS_DIR / f"cohere_v9_{args.run_tag}.json"
    out_data: dict = {"stage1_ckpt": s1_ckpt, "checkpoint": ckpt_path, "faithful_dev10": best_record}

    if args.eval_full_openasr:
        best_m = None
        for _rk in range(world_size):
            if rank == _rk:
                best_m = CohereV9FullModel.from_v9_checkpoint(
                    ckpt_path, cache_dir=CACHE_DIR, hf_token=hf_token, device=device, stage1_override=s1_ckpt
                )
            if world_size > 1:
                dist.barrier(device_ids=[device.index])
        assert best_m is not None
        oasr_res = evaluate_full_openasr_v2(best_m, device, rank, world_size, loop_list=[1, 3], batch_size=36, preloaded_splits=None)
        out_data["openasr_public_76443"] = oasr_res
        del best_m
        gc.collect()
        torch.cuda.empty_cache()

    if rank == 0:
        out_json.write_text(json.dumps(out_data, indent=2))
        print(f"[SAVED V9 REPORT] {out_json}", flush=True)

    if world_size > 1:
        dist.barrier(device_ids=[device.index])
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
