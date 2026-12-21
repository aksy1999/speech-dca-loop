"""Single-Model Attention-Synchronized CTC-Coupled Looped Transformer (`AS-CLCT`) & Harmonic-Differential DCA (`HD-DCA`)
on `CohereLabs/cohere-transcribe-2.0` (`paper_release/models/cohere_v5_dca_loop.py` — V7).

STRICTLY SINGLE-MODEL (`CohereLabs/cohere-transcribe-2.0`, 2.15B Apache-2.0) — ZERO ENSEMBLES, ZERO EXTERNAL MODELS.

Supports 4 controlled single-model ablation rows inside one unified class:
  1. `ablation_mode="data_only"`        : Matched Enc+Dec LoRA + L2-SP Backbone (`NO DCA, NO Loop`, `1:1`)
  2. `ablation_mode="vanilla_dca_loop"` : + Naive Scalar Cross-Layer DCA (`dt=0`) + Naive Weight-Tied Loop (`3:3`)
  3. `ablation_mode="hd_dca_only"`      : + Proposed `HD-DCA` (`Post-Norm Bandwidth-Gated WPE + 16-Block SO(160) Conformer DCA +
                                            RoPE-Invariant Enc/Dec Differential Attention + 8-Tap SO(128) Q-Diff-DCA +
                                            Layer-8/24 Structural Boundary Prior + Right-Edge Horizon EOS Gate + Register Gate`, `1:1`)
  4. `ablation_mode="full_hd_dca_loop"` : + Proposed `HD-DCA` + `AS-CLCT` (`Single-Decode 3-Pass Predictive-CTC Conformer Apex Loop +
                                            20-Visit Collision-Free Unrolled Looped Decoder + Attention-Synchronized Tied-16384-BPE
                                            CTC Logit Fusion`, `3:3` in 1 static-KV pass at ~280-360x RTFx!)
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import apply_rotary_pos_emb, repeat_kv

from .primitives_v3 import (
    CayleyWienerDeRevDCA,
    HalpernAnchorDamper,
    HeadDisagreementODEGate,
    LoRADelta,
    LoopEntryBridge,
    PhysicalAcousticSensor12D,
    compute_spectro_temporal_differentials,
    deltas_from_refs,
    select_tele_refs,
    split_long_waveform_at_energy_valleys,
)

LOG_ZERO_GUARD = 2.0 ** -24
NORM_EPS = 1e-5
CTC_BLANK_ID = 14964
BPE_CTC_BLANK_ID = 16384


@dataclass
class CohereV5Config:
    base_model_id: str = "CohereLabs/cohere-transcribe-2.0"
    ablation_mode: str = "full_hd_dca_loop"  # "data_only" | "vanilla_dca_loop" | "hd_dca_only" | "full_hd_dca_loop"

    d_enc: int = 1280
    enc_ffn_dim: int = 3840
    n_enc_layers: int = 48
    n_enc_heads: int = 8
    enc_head_dim: int = 160
    enc_dca_layers: Tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47)
    enc_milestones: Tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)
    enc_apex_layers: int = 12
    unfreeze_enc_from: int = 12

    d_dec: int = 1024
    dec_ffn_dim: int = 3072
    n_dec_layers: int = 8
    n_dec_heads: int = 8
    n_dec_kv_heads: int = 4
    dec_head_dim: int = 128
    dec_loop_start: int = 2
    dec_loop_end: int = 8

    max_enc_loops: int = 3
    max_dec_loops: int = 3
    lora_rank: int = 48
    lora_alpha: float = 48.0
    stem_lora_rank: int = 24
    clarity_tau: float = 0.065
    clarity_single_decode: bool = True


class CohereEncLoRAPack(nn.Module):
    def __init__(self, d_enc: int = 1280, ffn_dim: int = 3840, rank: int = 48, alpha: float = 48.0) -> None:
        super().__init__()
        self.q = LoRADelta(d_enc, d_enc, rank, alpha, 0.0)
        self.k = LoRADelta(d_enc, d_enc, rank, alpha, 0.0)
        self.v = LoRADelta(d_enc, d_enc, rank, alpha, 0.0)
        self.o = LoRADelta(d_enc, d_enc, rank, alpha, 0.0)
        self.ff2_gate = LoRADelta(d_enc, ffn_dim, rank, alpha, 0.0)
        self.ff2_down = LoRADelta(ffn_dim, d_enc, rank, alpha, 0.0)


class CohereDecLoRAPack(nn.Module):
    def __init__(self, d_dec: int = 1024, kv_dim: int = 512, ffn_dim: int = 3072, rank: int = 48, alpha: float = 48.0) -> None:
        super().__init__()
        self.sq = LoRADelta(d_dec, d_dec, rank, alpha, 0.0)
        self.sk = LoRADelta(d_dec, kv_dim, rank, alpha, 0.0)
        self.sv = LoRADelta(d_dec, kv_dim, rank, alpha, 0.0)
        self.so = LoRADelta(d_dec, d_dec, rank, alpha, 0.0)
        self.cq = LoRADelta(d_dec, d_dec, rank, alpha, 0.0)
        self.co = LoRADelta(d_dec, d_dec, rank, alpha, 0.0)
        self.gate = LoRADelta(d_dec, ffn_dim, rank, alpha, 0.0)
        self.up = LoRADelta(d_dec, ffn_dim, rank, alpha, 0.0)
        self.down = LoRADelta(ffn_dim, d_dec, rank, alpha, 0.0)


class PostNormBandwidthWPE(nn.Module):
    """Post-Standardization Bandwidth-Gated De-Reverberation & Noise Suppressor."""

    TAPS: Tuple[int, ...] = (2, 4, 8, 16, 32)

    def __init__(self, n_mels: int = 128, cond_dim: int = 12, hidden: int = 128) -> None:
        super().__init__()
        self.n_mels = n_mels
        n_taps = len(self.TAPS)
        self.derev_cond = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_taps * n_mels),
        )
        self.band_mlp = nn.Sequential(
            nn.Linear(cond_dim + 2, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        self.wiener_net = nn.Sequential(
            nn.Conv1d(n_mels * 3, hidden * 2, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(hidden * 2, hidden * 2, kernel_size=5, padding=4, dilation=2, groups=4),
            nn.SiLU(),
            nn.Conv1d(hidden * 2, n_mels, kernel_size=1),
        )
        self.band_gate_scale = nn.Parameter(torch.zeros(1, 1, n_mels))
        self.out_gate = nn.Parameter(torch.zeros(1, n_mels, 1))

    def forward(
        self,
        feats_std_btm: torch.Tensor,
        mel_raw_bmt: torch.Tensor,
        mel_mask_bt: torch.Tensor,
        c_phys: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = feats_std_btm.dtype
        B, T, M = feats_std_btm.shape
        mf_b1t = mel_mask_bt.unsqueeze(1).float()
        f_lens = mel_mask_bt.sum(dim=-1, keepdim=True).clamp_min(2).float().unsqueeze(1)

        with torch.no_grad():
            rm = mel_raw_bmt.float() * mf_b1t
            r_mean = rm.sum(dim=-1, keepdim=True) / f_lens
            r_var = (((rm - r_mean) ** 2) * mf_b1t).sum(dim=-1, keepdim=True) / (f_lens - 1.0).clamp_min(1.0)
            bin_std = torch.sqrt(r_var + 1e-8).squeeze(-1).clamp(0.0, 6.0)
            low_std_flag = torch.sigmoid((0.25 - bin_std) * 10.0)

        c_exp = c_phys.float().unsqueeze(1).expand(B, M, -1)
        b_in = torch.cat([bin_std.unsqueeze(-1), low_std_flag.unsqueeze(-1), c_exp], dim=-1)
        band_att = torch.sigmoid(self.band_mlp(b_in)).transpose(1, 2)
        eff_band_gain = 1.0 - 0.5 * torch.tanh(self.band_gate_scale.float()).pow(2) * (1.0 - band_att)
        x_gated_btm = feats_std_btm.float() * eff_band_gain

        x = x_gated_btm.transpose(1, 2)
        power = F.softplus(x * 1.35) + 1e-4
        alpha = 0.30 * torch.sigmoid(self.derev_cond(c_phys.float()).view(B, len(self.TAPS), M))
        late_echo = torch.zeros_like(power)
        for idx, lag in enumerate(self.TAPS):
            if T > lag:
                late_echo = late_echo + alpha[:, idx, :].unsqueeze(-1) * F.pad(power[:, :, :-lag], (lag, 0))

        clean_power = (power - late_echo).clamp(min=1e-4)
        derev_innov = torch.log(clean_power) - torch.log(power)
        delta_t = torch.zeros_like(x)
        if T > 1:
            delta_t[:, :, 1:] = x[:, :, 1:] - x[:, :, :-1]

        wiener_corr = torch.tanh(self.wiener_net(torch.cat([x, derev_innov, delta_t], dim=1)))
        enh_bmt = (x + torch.tanh(self.out_gate.float()) * (derev_innov + wiener_corr)) * mf_b1t
        return enh_bmt.transpose(1, 2).to(orig_dtype)

    @staticmethod
    def compute_clean_std_loss(
        pred_std_btm: torch.Tensor,
        clean_std_btm: torch.Tensor,
        mel_mask_bt: torch.Tensor,
    ) -> torch.Tensor:
        mf = mel_mask_bt.unsqueeze(-1).float()
        denom = (mf.sum() * float(pred_std_btm.size(-1))).clamp_min(1.0)
        l1 = ((pred_std_btm.float() - clean_std_btm.float()).abs() * mf).sum() / denom
        dp = pred_std_btm[:, 1:, :].float() - pred_std_btm[:, :-1, :].float()
        dc = clean_std_btm[:, 1:, :].float() - clean_std_btm[:, :-1, :].float()
        mf_d = mel_mask_bt[:, 1:].unsqueeze(-1).float()
        flux = ((dp - dc).abs() * mf_d).sum() / (mf_d.sum() * float(pred_std_btm.size(-1))).clamp_min(1.0)
        return l1 + 0.45 * flux


class AcousticProsodicRegisterGate(nn.Module):
    """Continuous Acoustic-Prosodic Register Controller (`<|verbatim|>` <-> `<|clean|>` for SPGISpeech vs Conversational)."""

    def __init__(self, d_enc: int = 1280, d_dec: int = 1024, hidden: int = 256) -> None:
        super().__init__()
        in_dim = d_enc * 2 + 18
        self.norm24 = nn.LayerNorm(d_enc)
        self.norm48 = nn.LayerNorm(d_enc)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.alpha_head = nn.Linear(hidden, 1)
        self.embed_residual = nn.Linear(hidden, d_dec, bias=False)
        nn.init.zeros_(self.alpha_head.weight)
        nn.init.constant_(self.alpha_head.bias, -4.5)
        nn.init.zeros_(self.embed_residual.weight)

    def forward(
        self,
        h24: torch.Tensor,
        h48: torch.Tensor,
        enc_mask: torch.Tensor,
        p_speech: torch.Tensor,
        wb_probs: torch.Tensor,
        cond_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mf = enc_mask.float()
        denom = mf.sum(dim=-1, keepdim=True).clamp_min(1.0)
        p24 = (self.norm24(h24.float()) * mf.unsqueeze(-1)).sum(dim=1) / denom
        p48 = (self.norm48(h48.float()) * mf.unsqueeze(-1)).sum(dim=1) / denom

        ps_mean = (p_speech.float() * mf).sum(dim=-1, keepdim=True) / denom
        ps_var = (((p_speech.float() - ps_mean) ** 2) * mf).sum(dim=-1, keepdim=True) / denom
        ps_std = torch.sqrt(ps_var + 1e-6)
        act_rat = ((p_speech.float() > 0.25).float() * mf).sum(dim=-1, keepdim=True) / denom
        wb_rate = (wb_probs.float() * mf.unsqueeze(-1)).sum(dim=1) / denom
        log_dur = torch.log(denom * 0.08 + 0.1)

        feat = torch.cat([p24, p48, cond_vec.float(), ps_mean, ps_std, act_rat, wb_rate, log_dur], dim=-1)
        hid = self.trunk(feat)
        logit = self.alpha_head(hid).squeeze(-1)
        alpha = torch.sigmoid(logit)
        res = self.embed_residual(hid)
        return alpha, logit, res


class TiedVocabApexCTCHead(nn.Module):
    """Monotonic Frame-Synchronous CTC Head tied directly to Cohere-2.0's `16,384`-BPE `proj_out.weight`."""

    def __init__(self, d_dec: int = 1024) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_dec)
        self.res_mlp = nn.Sequential(
            nn.Linear(d_dec, d_dec // 2),
            nn.SiLU(),
            nn.Linear(d_dec // 2, d_dec, bias=False),
        )
        nn.init.zeros_(self.res_mlp[-1].weight)
        self.blank_head = nn.Linear(d_dec, 1)
        nn.init.zeros_(self.blank_head.weight)
        nn.init.constant_(self.blank_head.bias, 2.5)

    def forward(self, e_proj: torch.Tensor, vocab_weight: torch.Tensor) -> torch.Tensor:
        xn = self.norm(e_proj.float())
        h = (xn + self.res_mlp(xn)).to(vocab_weight.dtype)
        voc_lg = F.linear(h, vocab_weight)
        blk_lg = self.blank_head(h.float()).to(voc_lg.dtype)
        return F.log_softmax(torch.cat([voc_lg, blk_lg], dim=-1).float(), dim=-1)


class PredictiveCTCAcousticBridge(nn.Module):
    """Parallel Top-Down Lexical-to-Acoustic Predictive-Coding Bridge (`0.3 ms` GEMM — Single-Decode `AS-CLCT`!).

    Projects Pass-`k` Tied-16384-BPE CTC posteriors `P_CTC^(k)(v | t)` through `embed_tokens.weight` into exact
    expected lexical embeddings `E_lex^(k)(t) in R^{1024}` + frame entropy `u_lex^(k)(t)`, feeding top-down
    lexical expectations back into Conformer Apex `blocks 36..47` BEFORE running the autoregressive decoder ONCE!
    """

    def __init__(self, d_enc: int = 1280, d_dec: int = 1024, max_loops: int = 3) -> None:
        super().__init__()
        n_ref = max(1, max_loops - 1)
        self.norm_stem = nn.LayerNorm(d_enc)
        self.norm_top = nn.LayerNorm(d_enc)
        self.norm_lex = nn.LayerNorm(d_dec)
        self.reentry_nets = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_enc + d_dec + 17, d_enc // 2),
                    nn.SiLU(),
                    nn.Linear(d_enc // 2, d_enc, bias=False),
                )
                for _ in range(n_ref)
            ]
        )
        for net in self.reentry_nets:
            nn.init.zeros_(net[-1].weight)
        self.exit_halpern = nn.ModuleList([HalpernAnchorDamper(d_dec, 8, init_logit=-0.5) for _ in range(n_ref)])
        self.vel_restore = nn.ParameterList([nn.Parameter(torch.full((1, 1, d_dec), 0.12)) for _ in range(n_ref)])

    def compute_reentry(
        self,
        h_stem: torch.Tensor,
        h_top_cur: torch.Tensor,
        ctc_logp_cur: torch.Tensor,  # [B, T, 16385]
        embed_weight: torch.Tensor,  # [16384, 1024]
        p_speech: torch.Tensor,
        wb_probs: torch.Tensor,
        u_ctc8: torch.Tensor,
        cond_vec: torch.Tensor,
        loop_idx: int,
    ) -> torch.Tensor:
        B, T, _ = h_stem.shape
        dtype = h_stem.dtype

        with torch.no_grad():
            p_voc = ctc_logp_cur[..., :BPE_CTC_BLANK_ID].exp()
            p_sum = p_voc.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            p_cond = p_voc / p_sum
            top16, _ = torch.topk(p_cond, k=16, dim=-1)
            top16 = top16 / top16.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            u_lex = -(top16 * torch.log(top16.clamp_min(1e-8))).sum(dim=-1, keepdim=True) / math.log(16.0)
            e_lex = torch.matmul(p_cond.to(embed_weight.dtype), embed_weight)  # [B, T, 1024]

        innov = self.norm_top(h_top_cur.float()) - self.norm_stem(h_stem.float())
        nl = self.norm_lex(e_lex.float()) * p_sum.clamp(0.0, 1.0)
        c_exp = cond_vec.float().unsqueeze(1).expand(B, T, -1)
        f_in = torch.cat(
            [innov, nl, u_lex.float(), p_speech.float().unsqueeze(-1), wb_probs.float(), u_ctc8.float().unsqueeze(-1), c_exp],
            dim=-1,
        )
        delta_unit = self.reentry_nets[loop_idx](f_in)
        stem_rms = h_stem.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return h_stem + (delta_unit * stem_rms * 0.40).to(dtype)

    def contract_exit(self, e_anchor: torch.Tensor, e_cand: torch.Tensor, loop_idx: int) -> torch.Tensor:
        out, _ = self.exit_halpern[loop_idx](e_cand, e_anchor)
        if e_anchor.size(1) > 2:
            vel_a = e_anchor[:, 1:] - e_anchor[:, :-1]
            vel_o = out[:, 1:] - out[:, :-1]
            v_fix = F.pad(vel_a - vel_o, (0, 0, 1, 0))
            out = out + torch.tanh(self.vel_restore[loop_idx]).to(out.dtype) * v_fix
        return out


class CohereHDDCALoopModel(nn.Module):
    """Unified Single-Model `CohereLabs/cohere-transcribe-2.0` + `HD-DCA` + Single-Decode `AS-CLCT` (V7)."""

    def __init__(
        self,
        cfg: CohereV5Config,
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        if cfg.ablation_mode in ("data_only", "hd_dca_only"):
            cfg = copy.deepcopy(cfg)
            cfg.max_enc_loops = 1
            cfg.max_dec_loops = 1
        self.cfg = cfg

        self.processor = AutoProcessor.from_pretrained(cfg.base_model_id, cache_dir=cache_dir, token=hf_token)
        self.tokenizer = self.processor.tokenizer
        self.align_tokenizer = self.processor.alignment_tokenizer
        self.cohere = AutoModelForSpeechSeq2Seq.from_pretrained(
            cfg.base_model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_kernels=False,
            cache_dir=cache_dir,
            token=hf_token,
        )

        fe = self.processor.feature_extractor
        self.register_buffer("mel_filters", fe.mel_filters.clone().float(), persistent=False)
        self.register_buffer("hann_400", torch.hann_window(400, periodic=False, dtype=torch.float32), persistent=False)

        self.pad_id = int(self.cohere.config.pad_token_id)
        self.eos_id = int(self.cohere.config.eos_token_id)
        self.dec_start_id = int(self.cohere.config.decoder_start_token_id)

        dummy_inp = self.processor.apply_transcription_request(
            [np.zeros(16000, dtype=np.float32)], language="en", transcript_mode="verbatim", sampling_rate=16000
        )
        self.prompt_ids_verbatim = [int(x) for x in dummy_inp["decoder_input_ids"][0].tolist()]
        self.verbatim_tok_id = int(self.tokenizer.convert_tokens_to_ids("<|verbatim|>"))
        self.clean_tok_id = int(self.tokenizer.convert_tokens_to_ids("<|clean|>"))
        self.mode_slot_idx = self.prompt_ids_verbatim.index(self.verbatim_tok_id)

        rk, al = cfg.lora_rank, cfg.lora_alpha
        srk = cfg.stem_lora_rank
        kv_dim = cfg.n_dec_kv_heads * cfg.dec_head_dim
        apex_s = cfg.n_enc_layers - cfg.enc_apex_layers

        self.base_enc_lora = nn.ModuleDict(
            {
                str(li): CohereEncLoRAPack(
                    cfg.d_enc, cfg.enc_ffn_dim, srk if li < apex_s else rk, float(srk if li < apex_s else al)
                )
                for li in range(cfg.n_enc_layers)
            }
        )
        self.base_dec_lora = nn.ModuleDict(
            {str(li): CohereDecLoRAPack(cfg.d_dec, kv_dim, cfg.dec_ffn_dim, rk, al) for li in range(cfg.n_dec_layers)}
        )
        self.proj_lora = LoRADelta(cfg.d_enc, cfg.d_dec, rk, al, 0.0)

        self.has_dca = cfg.ablation_mode in ("vanilla_dca_loop", "hd_dca_only", "full_hd_dca_loop")
        self.is_hd_dca = cfg.ablation_mode in ("hd_dca_only", "full_hd_dca_loop")
        dca_kind = "cdr_dca" if self.is_hd_dca else "vanilla_scalar"

        visit_keys = [f"p0_l{li}" for li in range(cfg.n_dec_layers)]
        for p_i in range(1, cfg.max_dec_loops):
            for li in range(cfg.dec_loop_start, cfg.dec_loop_end):
                visit_keys.append(f"p{p_i}_l{li}")
        self.visit_keys = visit_keys

        if self.has_dca:
            self.sensor = PhysicalAcousticSensor12D(128) if self.is_hd_dca else None
            self.post_wpe = PostNormBandwidthWPE(128, cond_dim=12) if self.is_hd_dca else None
            self.register_gate = AcousticProsodicRegisterGate(cfg.d_enc, cfg.d_dec) if self.is_hd_dca else None

            self.enc_dca = nn.ModuleDict(
                {
                    str(li): CayleyWienerDeRevDCA(
                        cfg.d_enc, cfg.n_enc_heads, max_sources=6, num_branches=4, cond_dim=12, dca_mode=dca_kind, enable_temporal_derev=self.is_hd_dca
                    )
                    for li in cfg.enc_dca_layers
                }
            )
            self.enc_diff_lambda = (
                nn.ParameterList([nn.Parameter(torch.zeros(1, cfg.n_enc_heads, 1, 1)) for _ in range(cfg.n_enc_layers)])
                if self.is_hd_dca
                else None
            )
            self.tap_norms = nn.ModuleList(
                [copy.deepcopy(self.cohere.model.encoder.out_norm) for _ in cfg.enc_milestones]
            )
            self.cross_kv_dca = nn.ModuleDict(
                {
                    vk: CayleyWienerDeRevDCA(
                        cfg.d_dec, cfg.n_dec_heads, max_sources=len(cfg.enc_milestones), num_branches=2, cond_dim=12, dca_mode=dca_kind, enable_temporal_derev=False
                    )
                    for vk in visit_keys
                }
            )
            self.dec_query_dca = nn.ModuleDict(
                {
                    vk: CayleyWienerDeRevDCA(
                        cfg.d_dec, cfg.n_dec_heads, max_sources=4, num_branches=2, cond_dim=12, dca_mode=dca_kind, enable_temporal_derev=False
                    )
                    for vk in visit_keys
                }
            )
            self.diff_attn_lambda = (
                nn.ParameterDict({vk: nn.Parameter(torch.zeros(1, cfg.n_dec_heads, 1, 1)) for vk in visit_keys})
                if self.is_hd_dca
                else None
            )
            self.speech_key_bias = (
                nn.ParameterDict({vk: nn.Parameter(torch.zeros(1, cfg.n_dec_heads, 1, 3)) for vk in visit_keys})
                if self.is_hd_dca
                else None
            )
            if self.is_hd_dca:
                # Right-edge horizon `<|endoftext|>` MLP (`[edge_2, edge_5, bar_tau, bar_psp]` = 32D -> 1)
                self.eos_coverage_mlp = nn.Sequential(
                    nn.Linear(cfg.n_dec_heads * 4, 32),
                    nn.SiLU(),
                    nn.Linear(32, 1),
                )
                nn.init.zeros_(self.eos_coverage_mlp[-1].weight)
                nn.init.zeros_(self.eos_coverage_mlp[-1].bias)
            else:
                self.eos_coverage_mlp = None
        else:
            self.sensor = None
            self.post_wpe = None
            self.register_gate = None
            self.enc_dca = None
            self.enc_diff_lambda = None
            self.tap_norms = None
            self.cross_kv_dca = None
            self.dec_query_dca = None
            self.diff_attn_lambda = None
            self.speech_key_bias = None
            self.eos_coverage_mlp = None

        self.has_loop = cfg.ablation_mode in ("vanilla_dca_loop", "full_hd_dca_loop")
        self.is_clct_loop = cfg.ablation_mode == "full_hd_dca_loop"

        if self.is_clct_loop:
            self.apex_ctc_head = TiedVocabApexCTCHead(cfg.d_dec)
            self.apex_bridge = PredictiveCTCAcousticBridge(cfg.d_enc, cfg.d_dec, cfg.max_enc_loops)
            self.ctc_sync_gate = nn.Linear(cfg.d_dec, 1)
            self.ctc_sync_scale = nn.Parameter(torch.zeros(()))
            self.apex_enc_lora = nn.ModuleDict(
                {
                    f"p{p_i}_l{li}": CohereEncLoRAPack(cfg.d_enc, cfg.enc_ffn_dim, rk // 2, al / 2.0)
                    for p_i in range(1, cfg.max_enc_loops)
                    for li in range(apex_s, cfg.n_enc_layers)
                }
            )
            n_dref = max(0, cfg.max_dec_loops - 1)
            if n_dref > 0:
                self.dec_bridges = nn.ModuleList([LoopEntryBridge(cfg.d_dec, cfg.d_dec // 2, init_alpha=0.30) for _ in range(n_dref)])
                self.dec_ode_end = nn.ModuleList([HeadDisagreementODEGate(cfg.d_dec, cfg.n_dec_heads, cfg.dec_head_dim, cfg.d_dec // 2) for _ in range(n_dref)])
                self.dec_halpern_end = nn.ModuleList([HalpernAnchorDamper(cfg.d_dec, cfg.n_dec_heads, init_logit=-0.5) for _ in range(n_dref)])
                self.dec_loop_lora = nn.ModuleDict(
                    {
                        f"p{p_i}_l{li}": CohereDecLoRAPack(cfg.d_dec, kv_dim, cfg.dec_ffn_dim, rk // 2, al / 2.0)
                        for p_i in range(1, cfg.max_dec_loops)
                        for li in range(cfg.dec_loop_start, cfg.dec_loop_end)
                    }
                )
        else:
            self.apex_ctc_head = None
            self.apex_bridge = None
            self.ctc_sync_gate = None
            self.ctc_sync_scale = None
            self.apex_enc_lora = None

        self.set_backbone_trainable(not freeze_backbone)
        self._freeze_conformer_batchnorms()

    def _freeze_conformer_batchnorms(self) -> None:
        for m in self.cohere.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.__dict__.pop("_merged_dec_cache", None)
            self.__dict__.pop("_merged_enc_cache", None)
        self._freeze_conformer_batchnorms()
        return self

    @torch.no_grad()
    def _get_merged_enc_cache(self, device: torch.device, dtype: torch.dtype) -> dict:
        cached = self.__dict__.get("_merged_enc_cache")
        if cached is not None and cached.get("_meta") == (device, dtype):
            return cached
        enc = self.cohere.model.encoder
        out: dict = {"_meta": (device, dtype)}
        for li_s, blp in self.base_enc_lora.items():
            if blp is None:  # Already folded into this block by the WSP exporter.
                continue
            blk = enc.layers[int(li_s)]
            pairs = {
                "q": (blk.self_attn.q_proj, blp.q),
                "k": (blk.self_attn.k_proj, blp.k),
                "v": (blk.self_attn.v_proj, blp.v),
                "o": (blk.self_attn.o_proj, blp.o),
                "ff2_gate": (blk.feed_forward2.gate_proj, blp.ff2_gate),
                "ff2_down": (blk.feed_forward2.down_proj, blp.ff2_down),
            }
            md = {}
            for nm, (lin, d1) in pairs.items():
                w = lin.weight.float() + d1.scale * (d1.lora_B.weight.float() @ d1.lora_A.weight.float())
                b = lin.bias.to(device=device, dtype=dtype).contiguous() if lin.bias is not None else None
                md[nm] = (w.to(device=device, dtype=dtype).contiguous(), b)
            out[int(li_s)] = md
        pj = self.cohere.model.multi_modal_projector.linear
        wp = pj.weight.float() + self.proj_lora.scale * (
            self.proj_lora.lora_B.weight.float() @ self.proj_lora.lora_A.weight.float()
        )
        bp = pj.bias.to(device=device, dtype=dtype).contiguous() if pj.bias is not None else None
        out["proj"] = (wp.to(device=device, dtype=dtype).contiguous(), bp)
        self.__dict__["_merged_enc_cache"] = out
        return out

    def set_backbone_trainable(self, trainable: bool) -> None:
        for nm, p in self.cohere.named_parameters():
            if any(k in nm for k in ("alignment_head", "subsampler", "embed_tokens", "proj_out")):
                p.requires_grad_(False)
            elif "model.encoder.layers." in nm:
                li = int(nm.split("model.encoder.layers.")[1].split(".")[0])
                p.requires_grad_(trainable and (li >= self.cfg.unfreeze_enc_from))
            elif any(k in nm for k in ("model.encoder.out_norm", "model.multi_modal_projector", "model.decoder.")):
                p.requires_grad_(trainable)
            else:
                p.requires_grad_(False)
        self._freeze_conformer_batchnorms()

    def active_param_count(self, num_loops: int = 1) -> int:
        seen = set()
        tot = 0
        for nm, p in self.named_parameters():
            if num_loops <= 1 and any(
                nm.startswith(k)
                for k in ("apex_bridge.", "apex_enc_lora.", "dec_bridges.", "dec_ode_end.", "dec_halpern_end.", "dec_loop_lora.")
            ):
                continue
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                tot += p.numel()
        return tot

    def save_checkpoint(self, path: str, extra: Optional[dict] = None) -> None:
        req_map = {nm: p.requires_grad for nm, p in self.named_parameters()}
        trainable_sd = {
            k: (v.detach().to(torch.bfloat16).cpu() if k.startswith("cohere.") else v.detach().cpu())
            for k, v in self.state_dict().items()
            if (not k.startswith("cohere.")) or req_map.get(k, False)
        }
        payload = {
            "arch": "cohere_v7_as_clct",
            "model_cfg": asdict(self.cfg),
            "trainable_state_dict": trainable_sd,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
        device: Optional[torch.device] = None,
    ) -> "CohereHDDCALoopModel":
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mcfg = dict(ck["model_cfg"])
        for k_tup in ("enc_milestones", "enc_dca_layers"):
            if k_tup in mcfg and isinstance(mcfg[k_tup], list):
                mcfg[k_tup] = tuple(mcfg[k_tup])
        valid_fields = set(CohereV5Config.__dataclass_fields__.keys())
        mcfg = {k: v for k, v in mcfg.items() if k in valid_fields}
        model = cls(CohereV5Config(**mcfg), cache_dir=cache_dir, hf_token=hf_token, freeze_backbone=True)
        model.load_state_dict(ck["trainable_state_dict"], strict=False)
        if device is not None:
            model = model.to(device)
        return model.eval()

    @torch.no_grad()
    def extract_gpu_cohere_raw_mel(
        self, wav_list: List[np.ndarray], device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = len(wav_list)
        lens = [min(len(w), 16000 * 35) for w in wav_list]
        max_s = max(max(lens), 640)
        wt_cpu = np.zeros((B, max_s), dtype=np.float32)
        for i, w in enumerate(wav_list):
            L = lens[i]
            if L > 0:
                wt_cpu[i, :L] = w[:L]
        wt = torch.from_numpy(wt_cpu).to(device, non_blocking=True)
        a_lens = torch.tensor(lens, device=device, dtype=torch.long)

        tmask = torch.arange(max_s, device=device).unsqueeze(0) < a_lens.unsqueeze(1)
        wt = torch.cat([wt[:, :1], wt[:, 1:] - 0.97 * wt[:, :-1]], dim=1).masked_fill(~tmask, 0.0)

        stft = torch.stft(wt, n_fft=512, hop_length=160, win_length=400, window=self.hann_400, return_complex=True, pad_mode="constant")
        mag_sq = torch.view_as_real(stft).pow(2).sum(-1)
        mel_raw = torch.log(torch.matmul(self.mel_filters, mag_sq) + LOG_ZERO_GUARD)

        f_lens = torch.floor_divide(a_lens, 160).clamp(min=2, max=mel_raw.size(-1))
        mel_mask = torch.arange(mel_raw.size(-1), device=device).unsqueeze(0) < f_lens.unsqueeze(1)
        return mel_raw, mel_mask

    @staticmethod
    def standardize_cohere_mel(mel_bmt: torch.Tensor, mel_mask_bt: torch.Tensor) -> torch.Tensor:
        x = mel_bmt.transpose(1, 2).float()
        mask = mel_mask_bt.unsqueeze(-1).float()
        f_lens = mel_mask_bt.sum(dim=-1, keepdim=True).clamp_min(2).float()
        xm = x * mask
        mean = (xm.sum(dim=1) / f_lens).unsqueeze(1)
        var = (((xm - mean) ** 2) * mask).sum(dim=1) / (f_lens - 1.0).clamp_min(1.0)
        std = torch.sqrt(var + 1e-8).unsqueeze(1)
        return ((x - mean) / (std + NORM_EPS)) * mask

    def _run_enc_block(
        self,
        phys_l: int,
        h: torch.Tensor,
        anch: Optional[torch.Tensor],
        r2: Optional[torch.Tensor],
        r1: Optional[torch.Tensor],
        pos_emb: Tuple[torch.Tensor, torch.Tensor],
        attn_mask_4d: Optional[torch.Tensor],
        conv_mask_4d: Optional[torch.Tensor],
        cond_vec: Optional[torch.Tensor],
        base_lora: Optional[CohereEncLoRAPack],
        loop_lora: Optional[CohereEncLoRAPack] = None,
    ) -> torch.Tensor:
        blk = self.cohere.model.encoder.layers[phys_l]
        s_attn = blk.self_attn
        B, T, D = h.shape
        H, hd = self.cfg.n_enc_heads, self.cfg.enc_head_dim

        dq = dk = dv = d_post = None
        if self.has_dca and self.enc_dca is not None and str(phys_l) in self.enc_dca and anch is not None:
            d0, d1, d2, d3 = deltas_from_refs(anch, r2, r1, h)
            vel_s, lap_s = compute_spectro_temporal_differentials(h)
            srcs = [x for x in (d0, d1, d2, d3) if x is not None] + [vel_s, lap_s]
            dca_4 = self.enc_dca[str(phys_l)].forward_delta(srcs, h, cond_vec=cond_vec, out_dtype=h.dtype)
            dq, dk, dv, d_post = dca_4.unbind(dim=-2)

        h = h + 0.5 * blk.feed_forward1(blk.norm_feed_forward1(h))

        res = h
        xn = blk.norm_self_att(h)
        qin = xn + dq if dq is not None else xn
        kin = xn + dk if dk is not None else xn
        vin = xn + dv if dv is not None else xn

        mw_e = None
        if (not self.training) and (base_lora is not None) and (loop_lora is None):
            mw_e = self._get_merged_enc_cache(h.device, h.dtype).get(phys_l)

        if mw_e is not None:
            ql = F.linear(qin, *mw_e["q"])
            kl = F.linear(kin, *mw_e["k"])
            vl = F.linear(vin, *mw_e["v"])
        else:
            ql = s_attn.q_proj(qin)
            kl = s_attn.k_proj(kin)
            vl = s_attn.v_proj(vin)
            if base_lora is not None:
                ql = ql + base_lora.q(qin)
                kl = kl + base_lora.k(kin)
                vl = vl + base_lora.v(vin)
            if loop_lora is not None:
                ql = ql + loop_lora.q(qin)
                kl = kl + loop_lora.k(kin)
                vl = vl + loop_lora.v(vin)

        sh = (B, T, H, hd)
        q = s_attn.q_norm(ql.view(sh)).transpose(1, 2)
        k = s_attn.k_norm(kl.view(sh)).transpose(1, 2)
        v = vl.view(sh).transpose(1, 2)
        cos, sin = pos_emb
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        yo_main = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask_4d, is_causal=False, scale=s_attn.scaling)
        if self.enc_diff_lambda is not None and (self.training or float(self.enc_diff_lambda[phys_l].detach().abs().max().item()) > 8e-3):
            lam_e = 0.35 * torch.tanh(self.enc_diff_lambda[phys_l]).to(q.dtype)
            q_n = torch.cat([q[..., 40:80], q[..., 120:160]], dim=-1)
            k_n = torch.cat([k[..., 40:80], k[..., 120:160]], dim=-1)
            yo_noise = F.scaled_dot_product_attention(q_n, k_n, v, attn_mask=attn_mask_4d, is_causal=False, scale=80.0 ** -0.5)
            yo_main = yo_main - lam_e * yo_noise

        yo = yo_main.transpose(1, 2).reshape(B, T, D)
        if mw_e is not None:
            ao = F.linear(yo, *mw_e["o"])
        else:
            ao = s_attn.o_proj(yo)
            if base_lora is not None:
                ao = ao + base_lora.o(yo)
            if loop_lora is not None:
                ao = ao + loop_lora.o(yo)
        h = res + ao

        h = h + blk.conv(blk.norm_conv(h), attention_mask=conv_mask_4d)

        res2 = h
        fn2 = blk.norm_feed_forward2(h + d_post if d_post is not None else h)
        if mw_e is not None:
            g2 = F.linear(fn2, *mw_e["ff2_gate"])
            inter2 = blk.feed_forward2.act_fn(g2) * blk.feed_forward2.up_proj(fn2)
            dn2 = F.linear(inter2, *mw_e["ff2_down"])
        else:
            g2 = blk.feed_forward2.gate_proj(fn2)
            if base_lora is not None:
                g2 = g2 + base_lora.ff2_gate(fn2)
            if loop_lora is not None:
                g2 = g2 + loop_lora.ff2_gate(fn2)
            inter2 = blk.feed_forward2.act_fn(g2) * blk.feed_forward2.up_proj(fn2)
            dn2 = blk.feed_forward2.down_proj(inter2)
            if base_lora is not None:
                dn2 = dn2 + base_lora.ff2_down(inter2)
            if loop_lora is not None:
                dn2 = dn2 + loop_lora.ff2_down(inter2)
        return res2 + 0.5 * dn2

    def _project_mm(self, h_enc_normed: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return F.linear(h_enc_normed, *self._get_merged_enc_cache(h_enc_normed.device, h_enc_normed.dtype)["proj"])
        proj = self.cohere.model.multi_modal_projector
        return proj.linear(h_enc_normed) + self.proj_lora(h_enc_normed)

    def _extract_projected_taps(self, history: List[torch.Tensor]) -> List[torch.Tensor]:
        if not self.has_dca or self.tap_norms is None:
            e_top = self.cohere.model.encoder.out_norm(history[-1])
            return [self._project_mm(e_top)]
        taps_proj: List[torch.Tensor] = []
        for idx_m, li in enumerate(self.cfg.enc_milestones):
            h_norm = self.tap_norms[idx_m](history[li + 1])
            taps_proj.append(self._project_mm(h_norm))
        return taps_proj

    def encode_cohere_as_clct(
        self,
        mel_raw_bmt: torch.Tensor,
        mel_mask_bt: torch.Tensor,
        enc_loops: Optional[int] = None,
        force_all_loops: bool = False,
    ) -> Dict[str, object]:
        k_loops = (self.cfg.max_enc_loops if enc_loops is None else enc_loops) if self.has_loop else 1
        enc = self.cohere.model.encoder
        emb_w = self.cohere.model.decoder.embed_tokens.weight
        voc_w = self.cohere.proj_out.weight

        mel_scaled = mel_raw_bmt * 0.25
        cond_vec = self.sensor(mel_scaled, valid_frames=mel_mask_bt) if (self.is_hd_dca and self.sensor is not None) else None

        feats_std_raw = self.standardize_cohere_mel(mel_raw_bmt, mel_mask_bt)
        feats_std_enh = (
            self.post_wpe(feats_std_raw, mel_raw_bmt, mel_mask_bt, cond_vec)
            if (self.post_wpe is not None and cond_vec is not None)
            else feats_std_raw
        )

        feats_in = feats_std_enh
        if self.training and torch.is_grad_enabled() and feats_in.size(1) > 48 and torch.rand((), device=feats_in.device).item() < 0.45:
            f0 = int(torch.randint(0, 114, (1,), device=feats_in.device).item())
            feats_in = feats_in.clone()
            feats_in[:, :, f0 : f0 + 10] = 0.0
        feats_in = feats_in.to(torch.bfloat16)

        amask_int = mel_mask_bt.to(torch.long)
        h = enc.subsampler(feats_in, amask_int)
        B, T_sub, _ = h.shape
        pos_ids = torch.arange(T_sub, device=h.device).unsqueeze(0)
        pos_emb = enc.rotary_emb(h, pos_ids)

        out_mask = enc._get_output_attention_mask(amask_int, target_length=T_sub)
        conv_mask = out_mask[:, None, None, :]
        attn_mask_4d = torch.zeros((B, 1, 1, T_sub), device=h.device, dtype=h.dtype).masked_fill(~out_mask[:, None, None, :], -1e4)

        apex_s = self.cfg.n_enc_layers - self.cfg.enc_apex_layers
        use_ckpt = self.training and torch.is_grad_enabled()

        stem_hist: List[torch.Tensor] = [h]
        for li in range(apex_s):
            anch, r2, r1 = select_tele_refs(stem_hist, anchor_idx=0) if self.has_dca else (None, None, None)  # type: ignore[arg-type]
            blp = self.base_enc_lora[str(li)]
            if use_ckpt:
                h = grad_ckpt(self._run_enc_block, li, h, anch, r2, r1, pos_emb, attn_mask_4d, conv_mask, cond_vec, blp, None, use_reentrant=False)
            else:
                h = self._run_enc_block(li, h, anch, r2, r1, pos_emb, attn_mask_4d, conv_mask, cond_vec, blp, None)
            stem_hist.append(h)

        ctc_layer_idx = int(self.cohere.config.alignment_head_config.word_timestamp_layer)  # 8
        wb_layer_idx = int(self.cohere.config.alignment_head_config.word_boundary_layer)    # 24
        h_ctc = stem_hist[ctc_layer_idx + 1]
        h_wb = stem_hist[wb_layer_idx + 1]
        with torch.no_grad():
            ctc_head = self.cohere.alignment_head.word_timestamp_head[str(ctc_layer_idx)]
            ctc_logits = ctc_head(h_ctc.to(ctc_head.weight.dtype))
            ctc_logp = F.log_softmax(ctc_logits.float(), dim=-1)
            p_blank = ctc_logp[..., CTC_BLANK_ID].exp().clamp(0.0, 1.0)
            p_speech = (1.0 - p_blank) * out_mask.float()
            top16_p, _ = torch.topk(ctc_logp[..., :CTC_BLANK_ID].exp(), k=16, dim=-1)
            top16_n = top16_p / top16_p.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            u_ctc = -(top16_n * torch.log(top16_n.clamp_min(1e-8))).sum(dim=-1) / math.log(16.0)
            u_ctc = (p_speech * u_ctc).clamp(0.0, 1.0)

            wb_dt = self.cohere.alignment_head.word_boundary_head.classifier.weight.dtype
            wb_proj = self.cohere.alignment_head.projector(h_wb.to(wb_dt), feats_in.to(wb_dt))
            wb_10ms = torch.sigmoid(self.cohere.alignment_head.word_boundary_head(wb_proj, padding_mask=amask_int).float())
            wb_10ms = wb_10ms * mel_mask_bt.float().unsqueeze(-1)
            need_len = T_sub * 8
            wb_pad = F.pad(wb_10ms, (0, 0, 0, need_len - wb_10ms.size(1))) if wb_10ms.size(1) < need_len else wb_10ms[:, :need_len, :]
            wb_probs = wb_pad.view(B, T_sub, 8, 2).amax(dim=2) * out_mask.float().unsqueeze(-1)
            struct_prior = torch.cat([(p_speech - 0.35).unsqueeze(-1), wb_probs - 0.15], dim=-1)

        h_stem = h
        hist_p1 = list(stem_hist)
        hc = h_stem
        for li in range(apex_s, self.cfg.n_enc_layers):
            anch, r2, r1 = select_tele_refs(hist_p1, anchor_idx=0) if self.has_dca else (None, None, None)  # type: ignore[arg-type]
            blp = self.base_enc_lora[str(li)]
            if use_ckpt:
                hc = grad_ckpt(self._run_enc_block, li, hc, anch, r2, r1, pos_emb, attn_mask_4d, conv_mask, cond_vec, blp, None, use_reentrant=False)
            else:
                hc = self._run_enc_block(li, hc, anch, r2, r1, pos_emb, attn_mask_4d, conv_mask, cond_vec, blp, None)
            hist_p1.append(hc)

        h_top_cur = hist_p1[-1]
        e_p1 = self._project_mm(enc.out_norm(h_top_cur))
        taps_p1 = self._extract_projected_taps(hist_p1)
        e_passes = [e_p1]
        taps_final = taps_p1

        ctc_logps: List[torch.Tensor] = []
        if self.apex_ctc_head is not None:
            ctc_logps.append(self.apex_ctc_head(e_p1, voc_w))

        if k_loops > 1:
            utt_uncert = (u_ctc * p_speech).sum(dim=-1) / p_speech.sum(dim=-1).clamp_min(1.0)
            if self.training or force_all_loops:
                idx_u = torch.arange(B, device=h.device, dtype=torch.long)
            else:
                idx_u = (utt_uncert >= self.cfg.clarity_tau).nonzero(as_tuple=False).squeeze(-1)
                if idx_u.ndim == 0:
                    idx_u = idx_u.unsqueeze(0)

            if idx_u.numel() == B:
                for p_i in range(1, k_loops):
                    if self.is_clct_loop and self.apex_bridge is not None and self.apex_ctc_head is not None and cond_vec is not None:
                        h_in = self.apex_bridge.compute_reentry(
                            h_stem, h_top_cur, ctc_logps[-1], emb_w, p_speech, wb_probs, u_ctc, cond_vec, p_i - 1
                        )
                    else:
                        s_n = h_stem.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
                        t_n = h_top_cur.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
                        h_in = 0.5 * h_stem + 0.5 * (h_top_cur * (s_n / t_n).to(h_top_cur.dtype))

                    hist_ref = list(stem_hist[:-1]) + [h_in]
                    hr = h_in
                    for li in range(apex_s, self.cfg.n_enc_layers):
                        anch, r2, r1 = select_tele_refs(hist_ref, anchor_idx=0) if self.has_dca else (None, None, None)  # type: ignore[arg-type]
                        blp = self.base_enc_lora[str(li)]
                        llp = self.apex_enc_lora[f"p{p_i}_l{li}"] if (self.is_clct_loop and self.apex_enc_lora is not None) else None
                        if use_ckpt:
                            hr = grad_ckpt(self._run_enc_block, li, hr, anch, r2, r1, pos_emb, attn_mask_4d, conv_mask, cond_vec, blp, llp, use_reentrant=False)
                        else:
                            hr = self._run_enc_block(li, hr, anch, r2, r1, pos_emb, attn_mask_4d, conv_mask, cond_vec, blp, llp)
                        hist_ref.append(hr)

                    h_top_cur = hist_ref[-1]
                    e_cand = self._project_mm(enc.out_norm(h_top_cur))
                    e_cur = self.apex_bridge.contract_exit(e_p1, e_cand, p_i - 1) if (self.is_clct_loop and self.apex_bridge is not None) else e_cand
                    taps_final = self._extract_projected_taps(hist_ref)
                    e_passes.append(e_cur)
                    if self.apex_ctc_head is not None:
                        ctc_logps.append(self.apex_ctc_head(e_cur, voc_w))
            elif idx_u.numel() > 0:
                h_stem_u = h_stem[idx_u]
                stem_u = [st[idx_u] for st in stem_hist[:-1]]
                am4_u = attn_mask_4d[idx_u]
                cm_u = conv_mask[idx_u]
                cv_u = cond_vec[idx_u] if cond_vec is not None else None
                ps_u = p_speech[idx_u]
                wb_u = wb_probs[idx_u]
                uc_u = u_ctc[idx_u]
                ep1_u = e_p1[idx_u]
                htop_u = h_top_cur[idx_u]
                ctc_u = ctc_logps[-1][idx_u] if ctc_logps else None

                for p_i in range(1, k_loops):
                    if self.is_clct_loop and self.apex_bridge is not None and self.apex_ctc_head is not None and cv_u is not None and ctc_u is not None:
                        h_in_u = self.apex_bridge.compute_reentry(
                            h_stem_u, htop_u, ctc_u, emb_w, ps_u, wb_u, uc_u, cv_u, p_i - 1
                        )
                    else:
                        s_n = h_stem_u.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
                        t_n = htop_u.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
                        h_in_u = 0.5 * h_stem_u + 0.5 * (htop_u * (s_n / t_n).to(htop_u.dtype))

                    hist_u = list(stem_u) + [h_in_u]
                    hr_u = h_in_u
                    for li in range(apex_s, self.cfg.n_enc_layers):
                        anch, r2, r1 = select_tele_refs(hist_u, anchor_idx=0) if self.has_dca else (None, None, None)  # type: ignore[arg-type]
                        blp = self.base_enc_lora[str(li)]
                        llp = self.apex_enc_lora[f"p{p_i}_l{li}"] if (self.is_clct_loop and self.apex_enc_lora is not None) else None
                        hr_u = self._run_enc_block(li, hr_u, anch, r2, r1, pos_emb, am4_u, cm_u, cv_u, blp, llp)
                        hist_u.append(hr_u)

                    htop_u = hist_u[-1]
                    ecand_u = self._project_mm(enc.out_norm(htop_u))
                    ecur_u = self.apex_bridge.contract_exit(ep1_u, ecand_u, p_i - 1) if (self.is_clct_loop and self.apex_bridge is not None) else ecand_u

                    h_top_next = h_top_cur.clone()
                    h_top_next[idx_u] = htop_u
                    h_top_cur = h_top_next

                    e_next = e_passes[-1].clone()
                    e_next[idx_u] = ecur_u
                    e_passes.append(e_next)

                    if taps_final is not None:
                        taps_u = self._extract_projected_taps(hist_u)
                        if taps_u is not None:
                            if isinstance(taps_final, list):
                                taps_next = []
                                for tf_i, tu_i in zip(taps_final, taps_u):
                                    tn_i = tf_i.clone()
                                    tn_i[idx_u] = tu_i
                                    taps_next.append(tn_i)
                                taps_final = taps_next
                            else:
                                taps_next = taps_final.clone()
                                taps_next[:, idx_u] = taps_u
                                taps_final = taps_next

                    if self.apex_ctc_head is not None:
                        ctc_u = self.apex_ctc_head(ecur_u, voc_w)
                        ctc_next = ctc_logps[-1].clone()
                        ctc_next[idx_u] = ctc_u
                        ctc_logps.append(ctc_next)
            else:
                for _ in range(1, k_loops):
                    e_passes.append(e_passes[-1])
                    if ctc_logps:
                        ctc_logps.append(ctc_logps[-1])

        reg_alpha, reg_logit, reg_res = (None, None, None)
        if self.is_hd_dca and self.register_gate is not None and cond_vec is not None:
            reg_alpha, reg_logit, reg_res = self.register_gate(stem_hist[25], h_top_cur, out_mask, p_speech, wb_probs, cond_vec)

        ctc_voc_prob = ctc_logps[-1][..., :BPE_CTC_BLANK_ID].exp() if ctc_logps else None

        return {
            "e_out": e_passes[-1],
            "e_passes": e_passes,
            "taps": taps_final,
            "taps_p1": taps_p1,
            "enc_mask": out_mask,
            "p_speech": p_speech,
            "u_ctc": u_ctc,
            "struct_prior": struct_prior,
            "ctc_logps": ctc_logps,
            "ctc_voc_prob": ctc_voc_prob,
            "cond_vec": cond_vec,
            "reg_alpha": reg_alpha,
            "reg_logit": reg_logit,
            "reg_res": reg_res,
            "feats_std_enh": feats_std_enh,
        }

    def _compute_cross_kv(
        self,
        visit_key: str,
        phys_l: int,
        e_out: torch.Tensor,
        taps: List[torch.Tensor],
        cond_vec: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T_s, _ = e_out.shape
        H, hd = self.cfg.n_dec_heads, self.cfg.dec_head_dim
        c_attn = self.cohere.model.decoder.layers[phys_l].encoder_attn
        if self.has_dca and self.cross_kv_dca is not None and visit_key in self.cross_kv_dca and len(taps) > 1:
            kv_d = self.cross_kv_dca[visit_key].forward_delta(taps, e_out, cond_vec=cond_vec, out_dtype=e_out.dtype)
            dk, dv = kv_d.unbind(dim=-2)
            k_src, v_src = e_out + dk, e_out + dv
        else:
            k_src = v_src = e_out
        ck = c_attn.k_norm(c_attn.k_proj(k_src).view(B, T_s, H, hd)).transpose(1, 2).contiguous()
        cv = c_attn.v_proj(v_src).view(B, T_s, H, hd).transpose(1, 2).contiguous()
        return ck, cv

    def _compute_dec_query_dca_deltas(
        self,
        visit_key: str,
        dec_hist: List[torch.Tensor],
        h_cur: torch.Tensor,
        cond_vec: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.has_dca or self.dec_query_dca is None or visit_key not in self.dec_query_dca or len(dec_hist) < 2:
            return None, None
        anch, r2, r1 = select_tele_refs(dec_hist, anchor_idx=0)  # type: ignore[arg-type]
        if anch is None:
            return None, None
        d0, d1, d2, d3 = deltas_from_refs(anch, r2, r1, h_cur)
        srcs = [x for x in (d0, d1, d2, d3) if x is not None]
        qd = self.dec_query_dca[visit_key].forward_delta(srcs, h_cur, cond_vec=cond_vec, out_dtype=h_cur.dtype)
        dq_s, dq_c = qd.unbind(dim=-2)
        return dq_s, dq_c

    def _differential_cross_attn(
        self,
        visit_key: str,
        cq: torch.Tensor,
        ck: torch.Tensor,
        cv: torch.Tensor,
        enc_mask_4d: torch.Tensor,
        struct_prior: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        eff_mask = enc_mask_4d
        if self.speech_key_bias is not None and visit_key in self.speech_key_bias:
            w3 = torch.tanh(self.speech_key_bias[visit_key].float()) * 1.5
            sp_b = torch.einsum("bhqc,btc->bhqt", w3, struct_prior.float())
            eff_mask = eff_mask + sp_b.to(eff_mask.dtype)

        out_main = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=eff_mask, is_causal=False, scale=scaling)

        if self.diff_attn_lambda is not None and visit_key in self.diff_attn_lambda:
            lam = 0.35 * torch.tanh(self.diff_attn_lambda[visit_key]).to(cq.dtype)
            q2 = torch.cat([cq[..., 32:64], cq[..., 96:128]], dim=-1)
            k2 = torch.cat([ck[..., 32:64], ck[..., 96:128]], dim=-1)
            out_noise = F.scaled_dot_product_attention(q2, k2, cv, attn_mask=enc_mask_4d, is_causal=False, scale=64.0 ** -0.5)
            return out_main - lam * out_noise
        return out_main

    def _project_logits_with_ctc_and_eos(
        self,
        norm_h: torch.Tensor,                     # [B, Lq, 1024]
        e_out: torch.Tensor,                      # [B, T_s, 1024]
        enc_mask: torch.Tensor,                   # [B, T_s] bool
        struct_prior: torch.Tensor,               # [B, T_s, 3]
        ctc_voc_prob: Optional[torch.Tensor],     # [B, T_s, 16384] float
    ) -> torch.Tensor:
        logits = self.cohere.proj_out(norm_h)
        if self.eos_coverage_mlp is None and (self.ctc_sync_gate is None or ctc_voc_prob is None):
            return logits

        B, Lq, _ = norm_h.shape
        T_s = e_out.size(1)
        H, hd = self.cfg.n_dec_heads, self.cfg.dec_head_dim
        top_ca = self.cohere.model.decoder.layers[-1].encoder_attn

        with torch.no_grad():
            cq = top_ca.q_norm(top_ca.q_proj(norm_h.detach()).view(B, Lq, H, hd)).transpose(1, 2).float()
            ck = top_ca.k_norm(top_ca.k_proj(e_out.detach()).view(B, T_s, H, hd)).transpose(1, 2).float()
            m4 = torch.zeros((B, 1, 1, T_s), device=norm_h.device, dtype=torch.float32).masked_fill(~enc_mask[:, None, None, :], -1e4)
            aw = F.softmax((cq @ ck.transpose(-1, -2)) * float(top_ca.scaling) + m4, dim=-1)  # [B, H, Lq, T_s]

            # Per-utterance right-edge mask (`last 2 & last 5 valid encoder frames` -> kills mid-clause crop hallucinations!)
            valid_len = enc_mask.sum(dim=-1, keepdim=True).clamp_min(2)  # [B, 1]
            t_idx = torch.arange(T_s, device=norm_h.device, dtype=torch.long).unsqueeze(0)  # [1, T_s]
            is_edge2 = ((t_idx >= (valid_len - 2)) & enc_mask).float()  # [B, T_s]
            is_edge5 = ((t_idx >= (valid_len - 5)) & enc_mask).float()  # [B, T_s]
            edge2_h = torch.einsum("bhqt,bt->bqh", aw, is_edge2)
            edge5_h = torch.einsum("bhqt,bt->bqh", aw, is_edge5)

            psp = (struct_prior[..., 0].float() + 0.35).clamp(0.0, 1.0)
            tf = t_idx.float()
            last_sp = ((psp > 0.30).float() * tf).amax(dim=-1, keepdim=True).clamp_min(4.0)
            tau_n = (tf / last_sp).clamp(0.0, 1.5)
            bar_tau = torch.einsum("bhqt,bt->bqh", aw, tau_n)
            bar_psp = torch.einsum("bhqt,bt->bqh", aw, psp)
            cov_feat = torch.cat([edge2_h, edge5_h, bar_tau - 0.90, bar_psp - 0.30], dim=-1)  # [B, Lq, 32]
            bar_alpha = aw.mean(dim=1)  # [B, Lq, T_s]

        out = logits
        # 1. Attention-Synchronized Tied-16384-BPE CTC Logit Fusion (`0.0` at Step 0!)
        if self.ctc_sync_gate is not None and self.ctc_sync_scale is not None and ctc_voc_prob is not None:
            with torch.no_grad():
                sync_p = torch.bmm(bar_alpha, ctc_voc_prob.float()).clamp_min(1e-6)
                z_sync = torch.log(sync_p)
                z_sync = z_sync - z_sync.amax(dim=-1, keepdim=True)  # <= 0.0: suppresses acoustically unsupported words!
            beta_q = 0.40 * torch.sigmoid(self.ctc_sync_gate(norm_h.float())) * torch.tanh(self.ctc_sync_scale.float()).abs()
            out = out + (beta_q * z_sync).to(out.dtype)

        # 2. Right-Edge Horizon `<|endoftext|>` Coverage Gate (`0.0` at Step 0!)
        if self.eos_coverage_mlp is not None:
            eos_delta = 3.5 * torch.tanh(self.eos_coverage_mlp(cov_feat).squeeze(-1))
            out = out.clone()
            out[..., self.eos_id] = out[..., self.eos_id] + eos_delta.to(out.dtype)

        return out

    def _apply_register_gate_to_embeds(
        self,
        dec_input_ids: torch.Tensor,
        x_emb: torch.Tensor,
        reg_alpha: Optional[torch.Tensor],
        reg_res: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if reg_alpha is None or reg_res is None or dec_input_ids.size(1) <= self.mode_slot_idx:
            return x_emb
        emb_w = self.cohere.model.decoder.embed_tokens.weight
        e_verb = emb_w[self.verbatim_tok_id].to(x_emb.dtype)
        e_clean = emb_w[self.clean_tok_id].to(x_emb.dtype)
        if self.training:
            a = reg_alpha.to(x_emb.dtype).unsqueeze(-1)
            blended = (1.0 - a) * e_verb.unsqueeze(0) + a * e_clean.unsqueeze(0) + reg_res.to(x_emb.dtype)
        else:
            af = reg_alpha.float()
            a_eff = torch.where(af >= 0.82, af, af * 0.05).to(x_emb.dtype).unsqueeze(-1)
            r_scale = torch.where(af >= 0.82, torch.ones_like(af), torch.full_like(af, 0.15)).to(x_emb.dtype).unsqueeze(-1)
            blended = (1.0 - a_eff) * e_verb.unsqueeze(0) + a_eff * e_clean.unsqueeze(0) + r_scale * reg_res.to(x_emb.dtype)
        out = x_emb.clone()
        out[:, self.mode_slot_idx, :] = blended
        return out

    def _run_dec_layer_train(
        self,
        visit_key: str,
        phys_l: int,
        h: torch.Tensor,
        dq_self: Optional[torch.Tensor],
        dq_cross: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: torch.Tensor,
        enc_mask_4d: torch.Tensor,
        ck: torch.Tensor,
        cv: torch.Tensor,
        struct_prior: torch.Tensor,
        loop_lora: Optional[CohereDecLoRAPack] = None,
    ) -> torch.Tensor:
        layer = self.cohere.model.decoder.layers[phys_l]
        s_attn, c_attn = layer.self_attn, layer.encoder_attn
        blp = self.base_dec_lora[str(phys_l)]
        B, L, D = h.shape
        H, H_kv, hd = self.cfg.n_dec_heads, self.cfg.n_dec_kv_heads, self.cfg.dec_head_dim

        sn = layer.input_layernorm(h)
        qin_s = sn + dq_self if dq_self is not None else sn
        sq = s_attn.q_proj(qin_s) + blp.sq(qin_s)
        sk = s_attn.k_proj(sn) + blp.sk(sn)
        sv = s_attn.v_proj(sn) + blp.sv(sn)
        if loop_lora is not None:
            sq = sq + loop_lora.sq(qin_s)
            sk = sk + loop_lora.sk(sn)
            sv = sv + loop_lora.sv(sn)

        q = s_attn.q_norm(sq.view(B, L, H, hd)).transpose(1, 2)
        k = s_attn.k_norm(sk.view(B, L, H_kv, hd)).transpose(1, 2)
        v = sv.view(B, L, H_kv, hd).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        kv_grp = H // H_kv
        syo = F.scaled_dot_product_attention(
            q, repeat_kv(k, kv_grp), repeat_kv(v, kv_grp), attn_mask=causal_mask, is_causal=False, scale=s_attn.scaling
        ).transpose(1, 2).reshape(B, L, D)
        so = s_attn.o_proj(syo) + blp.so(syo)
        if loop_lora is not None:
            so = so + loop_lora.so(syo)
        h_s = h + so

        cn = layer.post_attention_layernorm(h_s)
        qin_c = cn + dq_cross if dq_cross is not None else cn
        cql = c_attn.q_proj(qin_c) + blp.cq(qin_c)
        if loop_lora is not None:
            cql = cql + loop_lora.cq(qin_c)
        cq = c_attn.q_norm(cql.view(B, L, H, hd)).transpose(1, 2)
        cyo = self._differential_cross_attn(visit_key, cq, ck, cv, enc_mask_4d, struct_prior, c_attn.scaling).transpose(1, 2).reshape(B, L, D)
        co = c_attn.o_proj(cyo) + blp.co(cyo)
        if loop_lora is not None:
            co = co + loop_lora.co(cyo)
        h_c = h_s + co

        mn = layer.final_layernorm(h_c)
        gl = layer.mlp.gate_proj(mn) + blp.gate(mn)
        ul = layer.mlp.up_proj(mn) + blp.up(mn)
        if loop_lora is not None:
            gl = gl + loop_lora.gate(mn)
            ul = ul + loop_lora.up(mn)
        inter = layer.mlp.act_fn(gl) * ul
        dl = layer.mlp.down_proj(inter) + blp.down(inter)
        if loop_lora is not None:
            dl = dl + loop_lora.down(inter)
        return h_c + dl

    def decode_logits_train(
        self,
        e_out: torch.Tensor,
        taps: List[torch.Tensor],
        enc_mask: torch.Tensor,
        struct_prior: torch.Tensor,
        ctc_voc_prob: Optional[torch.Tensor],
        cond_vec: Optional[torch.Tensor],
        reg_alpha: Optional[torch.Tensor],
        reg_res: Optional[torch.Tensor],
        dec_input_ids: torch.Tensor,
        dec_attn_mask: torch.Tensor,
        dec_loops: Optional[int] = None,
    ) -> List[torch.Tensor]:
        k_dec = (self.cfg.max_dec_loops if dec_loops is None else dec_loops) if self.has_loop else 1
        dec = self.cohere.model.decoder
        B, L = dec_input_ids.shape
        T_s = e_out.size(1)

        x_emb = dec.embed_tokens(dec_input_ids)
        x_emb = self._apply_register_gate_to_embeds(dec_input_ids, x_emb, reg_alpha, reg_res)
        pos_ids = torch.arange(L, device=dec_input_ids.device).unsqueeze(0)
        cos, sin = dec.rotary_emb(x_emb, position_ids=pos_ids)

        idx = torch.arange(L, device=dec_input_ids.device)
        allow = (idx.view(1, 1, L, 1) >= idx.view(1, 1, 1, L)) & dec_attn_mask.bool().view(B, 1, 1, L)
        causal_mask = torch.zeros((B, 1, L, L), device=dec_input_ids.device, dtype=x_emb.dtype).masked_fill(~allow, -1e4)
        enc_mask_4d = torch.zeros((B, 1, 1, T_s), device=dec_input_ids.device, dtype=x_emb.dtype).masked_fill(~enc_mask[:, None, None, :], -1e4)

        ls, le = self.cfg.dec_loop_start, self.cfg.dec_loop_end
        use_ckpt = self.training and torch.is_grad_enabled()

        ckv_map: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for li in range(self.cfg.n_dec_layers):
            ckv_map[f"p0_l{li}"] = self._compute_cross_kv(f"p0_l{li}", li, e_out, taps, cond_vec)
        for p_i in range(1, k_dec):
            for li in range(ls, le):
                vk = f"p{p_i}_l{li}"
                ckv_map[vk] = self._compute_cross_kv(vk, li, e_out, taps, cond_vec)

        def _dcall(vk: str, li: int, hc: torch.Tensor, d_hist: List[torch.Tensor], llp: Optional[CohereDecLoRAPack]) -> torch.Tensor:
            ck_v, cv_v = ckv_map[vk]
            dqs, dqc = self._compute_dec_query_dca_deltas(vk, d_hist, hc, cond_vec)
            if use_ckpt:
                out_h = grad_ckpt(
                    self._run_dec_layer_train, vk, li, hc, dqs, dqc, cos, sin, causal_mask, enc_mask_4d, ck_v, cv_v, struct_prior, llp, use_reentrant=False
                )
            else:
                out_h = self._run_dec_layer_train(vk, li, hc, dqs, dqc, cos, sin, causal_mask, enc_mask_4d, ck_v, cv_v, struct_prior, llp)
            d_hist.append(out_h)
            return out_h

        dec_hist_base: List[torch.Tensor] = [x_emb]
        h = x_emb
        for li in range(ls):
            h = _dcall(f"p0_l{li}", li, h, dec_hist_base, None)
        h_entry = h

        hw = h_entry
        h_mid_0 = h_entry
        mid_off = (le - ls) // 2
        for loc_i, li in enumerate(range(ls, le)):
            hw = _dcall(f"p0_l{li}", li, hw, dec_hist_base, None)
            if loc_i + 1 == mid_off:
                h_mid_0 = hw
        h_end_0 = hw

        hr0 = h_end_0
        for li in range(le, self.cfg.n_dec_layers):
            hr0 = _dcall(f"p0_l{li}", li, hr0, dec_hist_base, None)
        out_logits = [self._project_logits_with_ctc_and_eos(dec.norm(hr0), e_out, enc_mask, struct_prior, ctc_voc_prob)]

        if k_dec <= 1:
            return out_logits

        h_end_c = h_end_0
        loop_hist = list(dec_hist_base)
        for p_i in range(1, k_dec):
            if self.is_clct_loop:
                z_in, _ = self.dec_bridges[p_i - 1](h_entry, h_mid_0 - h_entry, h_end_c - h_mid_0)
            else:
                z_in = 0.5 * h_entry + 0.5 * h_end_c
            hc = z_in
            for li in range(ls, le):
                vk = f"p{p_i}_l{li}"
                llp = self.dec_loop_lora[vk] if self.is_clct_loop else None
                hc = _dcall(vk, li, hc, loop_hist, llp)
            if self.is_clct_loop:
                u_e, _ = self.dec_ode_end[p_i - 1](h_end_c, hc)
                h_end_c, _ = self.dec_halpern_end[p_i - 1](u_e, h_end_0)
            else:
                h_end_c = 0.5 * h_end_0 + 0.5 * hc

            hrp = h_end_c
            for li in range(le, self.cfg.n_dec_layers):
                hrp = _dcall(f"p0_l{li}", li, hrp, loop_hist, None)
            out_logits.append(self._project_logits_with_ctc_and_eos(dec.norm(hrp), e_out, enc_mask, struct_prior, ctc_voc_prob))
        return out_logits

    def forward_train(
        self,
        mel_raw_bmt: torch.Tensor,
        mel_mask_bt: torch.Tensor,
        dec_input_ids: torch.Tensor,
        dec_attn_mask: torch.Tensor,
    ) -> Dict[str, object]:
        ed = self.encode_cohere_as_clct(mel_raw_bmt, mel_mask_bt)
        e_passes: List[torch.Tensor] = ed["e_passes"]              # type: ignore[assignment]
        taps: List[torch.Tensor] = ed["taps"]                      # type: ignore[assignment]
        taps_p1: List[torch.Tensor] = ed["taps_p1"]                # type: ignore[assignment]
        emask: torch.Tensor = ed["enc_mask"]                       # type: ignore[assignment]
        sprior: torch.Tensor = ed["struct_prior"]                  # type: ignore[assignment]
        ctc_logps: List[torch.Tensor] = ed["ctc_logps"]            # type: ignore[assignment]
        ctc_vp: Optional[torch.Tensor] = ed["ctc_voc_prob"]        # type: ignore[assignment]
        cv: Optional[torch.Tensor] = ed["cond_vec"]                # type: ignore[assignment]
        ra: Optional[torch.Tensor] = ed["reg_alpha"]               # type: ignore[assignment]
        rr: Optional[torch.Tensor] = ed["reg_res"]                 # type: ignore[assignment]

        ctc_vp1 = ctc_logps[0][..., :BPE_CTC_BLANK_ID].exp() if ctc_logps else None
        all_logits: List[torch.Tensor] = [
            self.decode_logits_train(e_passes[0], taps_p1, emask, sprior, ctc_vp1, cv, ra, rr, dec_input_ids, dec_attn_mask, dec_loops=1)[0]
        ]
        for idx_m, ep_m in enumerate(e_passes[1:-1], start=2):
            vp_m = ctc_logps[min(idx_m - 1, len(ctc_logps) - 1)][..., :BPE_CTC_BLANK_ID].exp() if ctc_logps else None
            all_logits.append(
                self.decode_logits_train(
                    ep_m, taps, emask, sprior, vp_m, cv, ra, rr, dec_input_ids, dec_attn_mask, dec_loops=min(idx_m, self.cfg.max_dec_loops)
                )[-1]
            )
        fin_lgs = self.decode_logits_train(e_passes[-1], taps, emask, sprior, ctc_vp, cv, ra, rr, dec_input_ids, dec_attn_mask)
        all_logits.extend(fin_lgs if len(e_passes) > 1 else fin_lgs[1:])

        return {
            "all_logits": all_logits,
            "ctc_logps": ctc_logps,
            "e_pass1": e_passes[0],
            "e_final": e_passes[-1],
            "enc_mask": emask,
            "reg_logit": ed["reg_logit"],
            "feats_std_enh": ed["feats_std_enh"],
        }

    @torch.no_grad()
    def forward_stock_clean_reference(
        self,
        mel_clean_bmt: torch.Tensor,
        mel_mask_bt: torch.Tensor,
        dec_input_ids: torch.Tensor,
        dec_attn_mask: torch.Tensor,
        opt_clean_alpha: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats_std_clean = self.standardize_cohere_mel(mel_clean_bmt, mel_mask_bt)
        amask_int = mel_mask_bt.to(torch.long)
        enc_out = self.cohere.model.encoder(feats_std_clean.to(torch.bfloat16), attention_mask=amask_int)
        e_clean = self.cohere.model.multi_modal_projector(enc_out.last_hidden_state)

        d_ids = dec_input_ids.clone()
        if d_ids.size(1) > self.mode_slot_idx:
            use_c = opt_clean_alpha >= 0.5
            d_ids[:, self.mode_slot_idx] = torch.where(
                use_c,
                torch.full_like(d_ids[:, 0], self.clean_tok_id),
                torch.full_like(d_ids[:, 0], self.verbatim_tok_id),
            )
        dec_out = self.cohere.model.decoder(
            input_ids=d_ids,
            attention_mask=dec_attn_mask,
            encoder_hidden_states=e_clean,
            encoder_attention_mask=enc_out.attention_mask,
            use_cache=False,
        )
        logits_clean = self.cohere.proj_out(dec_out.last_hidden_state)
        return e_clean, logits_clean, feats_std_clean

    @torch.no_grad()
    def _get_merged_dec_cache(self, device: torch.device, dtype: torch.dtype) -> dict:
        cached = self.__dict__.get("_merged_dec_cache")
        if cached is not None and cached.get("_meta") == (device, dtype):
            return cached
        dec = self.cohere.model.decoder
        out: dict = {"_meta": (device, dtype)}

        def _merge(layer, blp: CohereDecLoRAPack, llp: Optional[CohereDecLoRAPack] = None) -> dict:
            pairs = {
                "sq": (layer.self_attn.q_proj, blp.sq, llp.sq if llp else None),
                "sk": (layer.self_attn.k_proj, blp.sk, llp.sk if llp else None),
                "sv": (layer.self_attn.v_proj, blp.sv, llp.sv if llp else None),
                "so": (layer.self_attn.o_proj, blp.so, llp.so if llp else None),
                "cq": (layer.encoder_attn.q_proj, blp.cq, llp.cq if llp else None),
                "co": (layer.encoder_attn.o_proj, blp.co, llp.co if llp else None),
                "gate": (layer.mlp.gate_proj, blp.gate, llp.gate if llp else None),
                "up": (layer.mlp.up_proj, blp.up, llp.up if llp else None),
                "down": (layer.mlp.down_proj, blp.down, llp.down if llp else None),
            }
            md = {}
            for nm, (lin, d1, d2) in pairs.items():
                w = lin.weight.float() + d1.scale * (d1.lora_B.weight.float() @ d1.lora_A.weight.float())
                if d2 is not None:
                    w = w + d2.scale * (d2.lora_B.weight.float() @ d2.lora_A.weight.float())
                b = lin.bias.to(device=device, dtype=dtype).contiguous() if lin.bias is not None else None
                md[nm] = (w.to(device=device, dtype=dtype).contiguous(), b)
            return md

        for li in range(self.cfg.n_dec_layers):
            out[f"p0_l{li}"] = _merge(dec.layers[li], self.base_dec_lora[str(li)], None)
        if self.has_loop and self.cfg.max_dec_loops > 1:
            for p_i in range(1, self.cfg.max_dec_loops):
                for li in range(self.cfg.dec_loop_start, self.cfg.dec_loop_end):
                    vk = f"p{p_i}_l{li}"
                    llp = self.dec_loop_lora[vk] if self.is_clct_loop else None
                    out[vk] = _merge(dec.layers[li], self.base_dec_lora[str(li)], llp)

        self.__dict__["_merged_dec_cache"] = out
        return out

    @torch.inference_mode()
    def _decode_from_encoded(
        self,
        ed: Dict[str, object],
        max_new: int,
        device: torch.device,
        dec_loops: int = 1,
        forced_clean_alpha: Optional[float] = None,
        token_trace=None,
    ) -> List[str]:
        e_out: torch.Tensor = ed["e_out"]                       # type: ignore[assignment]
        taps: List[torch.Tensor] = ed["taps"]                   # type: ignore[assignment]
        emask: torch.Tensor = ed["enc_mask"]                    # type: ignore[assignment]
        sprior: torch.Tensor = ed["struct_prior"]               # type: ignore[assignment]
        ctc_vp: Optional[torch.Tensor] = ed.get("ctc_voc_prob")  # type: ignore[assignment]
        cv: Optional[torch.Tensor] = ed["cond_vec"]             # type: ignore[assignment]
        ra: Optional[torch.Tensor] = ed["reg_alpha"]            # type: ignore[assignment]
        rr: Optional[torch.Tensor] = ed["reg_res"]              # type: ignore[assignment]

        B = e_out.size(0)
        dec = self.cohere.model.decoder
        dtype = e_out.dtype
        Lp = len(self.prompt_ids_verbatim)
        total_cap = Lp + max_new + 4
        H, H_kv, hd, D = self.cfg.n_dec_heads, self.cfg.n_dec_kv_heads, self.cfg.dec_head_dim, self.cfg.d_dec
        kv_grp = H // H_kv

        k_dec = dec_loops if self.has_loop else 1
        ls, le = self.cfg.dec_loop_start, self.cfg.dec_loop_end
        n_dloop = le - ls
        mid_off = n_dloop // 2
        tot_slots = self.cfg.n_dec_layers + max(0, k_dec - 1) * n_dloop

        sk_cache = torch.zeros((tot_slots, B, H_kv, total_cap, hd), device=device, dtype=dtype)
        sv_cache = torch.zeros((tot_slots, B, H_kv, total_cap, hd), device=device, dtype=dtype)
        merged_w = self._get_merged_dec_cache(device, dtype)

        T_s = e_out.size(1)
        enc_mask_4d = torch.zeros((B, 1, 1, T_s), device=device, dtype=dtype).masked_fill(~emask[:, None, None, :], -1e4)

        ckv_map: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for li in range(self.cfg.n_dec_layers):
            ckv_map[f"p0_l{li}"] = self._compute_cross_kv(f"p0_l{li}", li, e_out, taps, cv)
        for p_i in range(1, k_dec):
            for li in range(ls, le):
                vk = f"p{p_i}_l{li}"
                ckv_map[vk] = self._compute_cross_kv(vk, li, e_out, taps, cv)

        def _visit_step(slot_i: int, vk: str, phys_l: int, hc: torch.Tensor, d_hist: List[torch.Tensor], cos: torch.Tensor, sin: torch.Tensor, w_sl, kv_e: int, am) -> torch.Tensor:
            layer = dec.layers[phys_l]
            mw = merged_w[vk]
            Lq = hc.size(1)
            dqs, dqc = self._compute_dec_query_dca_deltas(vk, d_hist, hc, cv)
            sn = layer.input_layernorm(hc)
            qin_s = sn + dqs if dqs is not None else sn
            q = layer.self_attn.q_norm(F.linear(qin_s, *mw["sq"]).view(B, Lq, H, hd)).transpose(1, 2)
            k = layer.self_attn.k_norm(F.linear(sn, *mw["sk"]).view(B, Lq, H_kv, hd)).transpose(1, 2)
            v = F.linear(sn, *mw["sv"]).view(B, Lq, H_kv, hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            sk_cache[slot_i, :, :, w_sl, :] = k
            sv_cache[slot_i, :, :, w_sl, :] = v
            syo = F.scaled_dot_product_attention(
                q, repeat_kv(sk_cache[slot_i, :, :, :kv_e, :], kv_grp), repeat_kv(sv_cache[slot_i, :, :, :kv_e, :], kv_grp),
                attn_mask=am, is_causal=False, scale=layer.self_attn.scaling,
            ).transpose(1, 2).reshape(B, Lq, D).contiguous()
            h_s = hc + F.linear(syo, *mw["so"])
            cn = layer.post_attention_layernorm(h_s)
            qin_c = cn + dqc if dqc is not None else cn
            cq = layer.encoder_attn.q_norm(F.linear(qin_c, *mw["cq"]).view(B, Lq, H, hd)).transpose(1, 2)
            ck, cv_t = ckv_map[vk]
            cyo = self._differential_cross_attn(vk, cq, ck, cv_t, enc_mask_4d, sprior, layer.encoder_attn.scaling).transpose(1, 2).reshape(B, Lq, D).contiguous()
            h_c = h_s + F.linear(cyo, *mw["co"])
            mn = layer.final_layernorm(h_c)
            inter = layer.mlp.act_fn(F.linear(mn, *mw["gate"])) * F.linear(mn, *mw["up"])
            out_h = h_c + F.linear(inter, *mw["down"])
            d_hist.append(out_h)
            return out_h

        def _step_all(xe: torch.Tensor, p_ids: torch.Tensor, w_sl, kv_e: int, am) -> torch.Tensor:
            cos, sin = dec.rotary_emb(xe, position_ids=p_ids)
            d_hist: List[torch.Tensor] = [xe]
            hc = xe
            for li in range(ls):
                hc = _visit_step(li, f"p0_l{li}", li, hc, d_hist, cos, sin, w_sl, kv_e, am)
            h_entry = hc
            hw, h_mid_0 = h_entry, h_entry
            for loc_i, li in enumerate(range(ls, le)):
                hw = _visit_step(li, f"p0_l{li}", li, hw, d_hist, cos, sin, w_sl, kv_e, am)
                if loc_i + 1 == mid_off:
                    h_mid_0 = hw
            h_end_0 = hw
            h_end_c = h_end_0
            for p_i in range(1, k_dec):
                if self.is_clct_loop:
                    z_in, _ = self.dec_bridges[p_i - 1](h_entry, h_mid_0 - h_entry, h_end_c - h_mid_0)
                else:
                    z_in = 0.5 * h_entry + 0.5 * h_end_c
                h_cd = z_in
                for loc_i, li in enumerate(range(ls, le)):
                    sl = self.cfg.n_dec_layers + (p_i - 1) * n_dloop + loc_i
                    h_cd = _visit_step(sl, f"p{p_i}_l{li}", li, h_cd, d_hist, cos, sin, w_sl, kv_e, am)
                if self.is_clct_loop:
                    u_e, _ = self.dec_ode_end[p_i - 1](h_end_c, h_cd)
                    h_end_c, _ = self.dec_halpern_end[p_i - 1](u_e, h_end_0)
                else:
                    h_end_c = 0.5 * h_end_0 + 0.5 * h_cd
            hr = h_end_c
            for li in range(le, self.cfg.n_dec_layers):
                hr = _visit_step(li, f"p0_l{li}", li, hr, d_hist, cos, sin, w_sl, kv_e, am)
            norm_last = dec.norm(hr[:, -1:, :])
            return self._project_logits_with_ctc_and_eos(norm_last, e_out, emask, sprior, ctc_vp)[:, 0, :]

        if forced_clean_alpha is not None:
            p_list = list(self.prompt_ids_verbatim)
            p_list[self.mode_slot_idx] = self.clean_tok_id if forced_clean_alpha >= 0.5 else self.verbatim_tok_id
            pref_ids = torch.tensor(p_list, device=device, dtype=torch.long).unsqueeze(0).expand(B, Lp)
            pref_emb = dec.embed_tokens(pref_ids).to(dtype)
        else:
            pref_ids = torch.tensor(self.prompt_ids_verbatim, device=device, dtype=torch.long).unsqueeze(0).expand(B, Lp)
            pref_emb = self._apply_register_gate_to_embeds(pref_ids, dec.embed_tokens(pref_ids), ra, rr).to(dtype)

        p_pos = torch.arange(Lp, device=device).unsqueeze(0)
        idx_p = torch.arange(Lp, device=device)
        pref_mask = torch.zeros((1, 1, Lp, Lp), device=device, dtype=dtype).masked_fill(
            idx_p.view(1, 1, Lp, 1) < idx_p.view(1, 1, 1, Lp), -1e4
        )

        lg0 = _step_all(pref_emb, p_pos, slice(0, Lp), Lp, pref_mask)
        next_tok = lg0.argmax(dim=-1)
        finished = next_tok == self.eos_id
        gen_tokens = [next_tok]
        if token_trace is not None:
            probabilities = [lg0.float().softmax(-1).gather(1, next_tok[:, None]).flatten()]

        cur_pos = Lp
        for step_i in range(max_new - 1):
            if step_i % 4 == 0 and bool(finished.all()):
                break
            p_step = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
            lg_t = _step_all(dec.embed_tokens(next_tok.unsqueeze(1)).to(dtype), p_step, slice(cur_pos, cur_pos + 1), cur_pos + 1, None)
            cur_pos += 1
            cand = lg_t.argmax(dim=-1)
            if token_trace is not None:
                probabilities.append(lg_t.float().softmax(-1).gather(1, cand[:, None]).flatten())
            is_end = cand == self.eos_id
            next_tok = torch.where(finished, torch.full_like(cand, self.eos_id), cand)
            gen_tokens.append(next_tok)
            finished = finished | is_end
            if len(gen_tokens) >= 20:
                gt16 = torch.stack(gen_tokens[-16:], dim=1)
                finished = finished | (gt16[:, :8] == gt16[:, 8:]).all(dim=1)

        tok_mat = torch.stack(gen_tokens, dim=1)
        if token_trace is not None:
            token_trace(tok_mat.tolist(), torch.stack(probabilities, dim=1))
        return [t.strip() for t in self.tokenizer.batch_decode(tok_mat, skip_special_tokens=True)]

    @torch.inference_mode()
    def _decode_single_pass_as_clct(
        self,
        wav_list: List[np.ndarray],
        device: torch.device,
        num_loops: int = 1,
        token_trace=None,
    ) -> List[str]:
        """Single-Decode `AS-CLCT` Looped Inference (`~270-370x` RTFx!)."""
        if not wav_list:
            return []
        max_frames = max(16, max(min(len(w), 16000 * 35) for w in wav_list) // 160)
        safe_b = max(8, min(96, 95_000 // max_frames))
        if len(wav_list) > safe_b:
            out_all: List[str] = []
            for s in range(0, len(wav_list), safe_b):
                out_all.extend(self._decode_single_pass_as_clct(wav_list[s : s + safe_b], device, num_loops=num_loops, token_trace=token_trace))
            return out_all

        k_enc = min(max(1, num_loops), self.cfg.max_enc_loops) if self.has_loop else 1
        k_dec = 1 if self.cfg.clarity_single_decode else (min(max(1, num_loops), self.cfg.max_dec_loops) if self.has_loop else 1)
        max_sec = max(len(w) for w in wav_list) / 16000.0
        max_new = min(320, max(32, int(max_sec * 6.5) + 24))
        mel_raw, mel_mask = self.extract_gpu_cohere_raw_mel(wav_list, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ed = self.encode_cohere_as_clct(mel_raw, mel_mask, enc_loops=k_enc)
            return self._decode_from_encoded(ed, max_new, device, dec_loops=k_dec, token_trace=token_trace)

    @torch.inference_mode()
    def transcribe_dual_register(self, wav_list: List[np.ndarray], device: torch.device) -> Tuple[List[str], List[str]]:
        if not wav_list:
            return [], []
        max_frames = max(16, max(min(len(w), 16000 * 35) for w in wav_list) // 160)
        safe_b = max(8, min(96, 95_000 // max_frames))
        if len(wav_list) > safe_b:
            hv_all, hc_all = [], []
            for s in range(0, len(wav_list), safe_b):
                hv_s, hc_s = self.transcribe_dual_register(wav_list[s : s + safe_b], device)
                hv_all.extend(hv_s)
                hc_all.extend(hc_s)
            return hv_all, hc_all

        max_sec = max(len(w) for w in wav_list) / 16000.0
        max_new = min(280, max(32, int(max_sec * 6.2) + 20))
        mel_raw, mel_mask = self.extract_gpu_cohere_raw_mel(wav_list, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ed = self.encode_cohere_as_clct(mel_raw, mel_mask, enc_loops=1)
            hv = self._decode_from_encoded(ed, max_new, device, dec_loops=1, forced_clean_alpha=0.0)
            hc = self._decode_from_encoded(ed, max_new, device, dec_loops=1, forced_clean_alpha=1.0)
            return hv, hc

    @torch.inference_mode()
    def transcribe(
        self,
        wav_list: List[np.ndarray],
        device: torch.device,
        num_loops: Optional[int] = None,
    ) -> List[str]:
        nl = self.cfg.max_enc_loops if num_loops is None else num_loops
        max_samples = 16000 * 35
        if all(len(w) <= max_samples for w in wav_list):
            return self._decode_single_pass_as_clct(wav_list, device, num_loops=nl)

        out = [""] * len(wav_list)
        short_idx = [i for i, w in enumerate(wav_list) if len(w) <= max_samples]
        if short_idx:
            sp = self._decode_single_pass_as_clct([wav_list[i] for i in short_idx], device, num_loops=nl)
            for idx, p in zip(short_idx, sp):
                out[idx] = p
        for i, w in enumerate(wav_list):
            if len(w) > max_samples:
                chunks = split_long_waveform_at_energy_valleys(w, sr=16000, max_sec=33.0)
                cp = self._decode_single_pass_as_clct(chunks, device, num_loops=nl)
                out[i] = " ".join(x for x in cp if x).strip()
        return out
