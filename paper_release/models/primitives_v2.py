"""V2 Architectural Primitives (`paper_release/models/primitives_v2.py`).

Extends `audio_modeling/stsdca_hmcode/primitives.py` with three V2 capabilities:
  1. `AcousticConditionExtractor`:
     Differentiable `8`-dim per-utterance acoustic degradation signature extracted
     from log-Mel spectrograms (high/low band energy ratio for `8 kHz` narrowband
     codec detection, `P90-P10` SNR dynamic range, temporal flux, spectral flatness).
  2. `ConditionedSubspaceTransportDCA`:
     `64x64` orthogonal per-head subspace transport modulated by `AcousticConditionExtractor`
     (`zero-initialized condition projection -> exact Step-0 base-model identity`).
  3. `BidirectionalDraftCritiqueEncoder` & `AcousticDraftWERCritic`:
     2-layer bidirectional Transformer encoding Pass-`(k-1)` draft tokens + per-token
     `[prob, 1-prob, margin]` uncertainty features, providing bidirectional `(K_draft, V_draft)`
     memory for Pass-`k` deliberation and predicting normalized `kaldialign` WER risk.
"""
from __future__ import annotations

from typing import List, Optional, Tuple
import difflib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from paper_release.utils.dca_base import (
    AcousticVerifiedSubLayerGate,
    EvidenceAwareLoopBridge,
    HalpernAnchorDamper,
    HeadDisagreementODEGate,
    L2SPFP32MasterAdamW,
    LayerSignedHeadDCA,
    LoRADelta,
    LoopEntryBridge,
    SignedHeadDCA,
    TelescopingVisitDCA,
    _fused_stsdca_gate_sum,
    _triton_prenorm_sources,
    compute_spectro_temporal_differentials,
    compute_temporal_velocity,
    deltas_from_refs,
    extract_tele_deltas,
    select_tele_refs,
    split_long_waveform_at_energy_valleys,
)


class AcousticConditionExtractor(nn.Module):
    """Computes an `8`-dim physical SNR / bandwidth / modulation signature from `(B, 128, T)` log-Mel."""

    def __init__(self, n_mels: int = 128, *, duration_chunk_frames: int | None = None) -> None:
        super().__init__()
        if duration_chunk_frames is not None and duration_chunk_frames <= 0:
            raise ValueError("duration_chunk_frames must be positive")
        self.n_mels = n_mels
        self.duration_chunk_frames = duration_chunk_frames
        self.norm = nn.LayerNorm(8)

    def forward(self, log_mel_bmt: torch.Tensor, valid_frames: Optional[torch.Tensor] = None) -> torch.Tensor:
        """`log_mel_bmt`: `(B, M, T)` -> returns `(B, 8)` float32 condition vector."""
        with torch.amp.autocast("cuda", enabled=False):
            m = log_mel_bmt.float()
            B, M, T = m.shape
            half = M // 2
            q1, q3 = M // 4, (3 * M) // 4

            if valid_frames is not None:
                vm = valid_frames.to(torch.bool)
            else:
                # Exclude padded constant-minimum trailing frames automatically
                frame_e_raw = m.mean(dim=1)
                f_min = frame_e_raw.amin(dim=-1, keepdim=True)
                vm = frame_e_raw > (f_min + 0.05)
                empty_rows = ~vm.any(dim=-1)
                if bool(empty_rows.any()):
                    vm = vm.clone()
                    vm[empty_rows, : min(T, 50)] = True

            vf = vm.float()
            frame_count = vf.sum(dim=-1, keepdim=True)
            denom = frame_count.clamp_min(1.0)
            if self.duration_chunk_frames is not None:
                # Qwen pads each batch to a chunk boundary. Reproduce the
                # single-utterance ratio, independent of the longest neighbor.
                chunk = self.duration_chunk_frames
                dur_ratio = frame_count / ((denom / chunk).ceil() * chunk)
                m = m.masked_fill(~vm.unsqueeze(1), 0.0)
            else:
                dur_ratio = (denom / float(max(1, T))).clamp(0.0, 1.0)

            low_e = (m[:, :half, :].mean(dim=1) * vf).sum(dim=-1, keepdim=True) / denom
            high_e = (m[:, half:, :].mean(dim=1) * vf).sum(dim=-1, keepdim=True) / denom
            mid_e = (m[:, q1:q3, :].mean(dim=1) * vf).sum(dim=-1, keepdim=True) / denom
            bw_tilt = high_e - low_e  # Strongly negative under 8 kHz / 12 kHz narrowband codecs
            formant_prom = mid_e - 0.5 * (low_e + high_e)

            frame_e = m.mean(dim=1)
            # Masked quantiles via sorting valid positions
            fill_hi = torch.where(vm, frame_e, frame_e.amax(dim=-1, keepdim=True))
            fill_lo = torch.where(vm, frame_e, frame_e.amin(dim=-1, keepdim=True))
            s_lo, _ = torch.sort(fill_hi, dim=-1)
            s_hi, _ = torch.sort(fill_lo, dim=-1, descending=True)
            idx10 = (denom.squeeze(-1).long() * 10 // 100).clamp(0, T - 1)
            b_idx = torch.arange(B, device=m.device)
            p10 = s_lo[b_idx, idx10].unsqueeze(-1)
            p90 = s_hi[b_idx, idx10].unsqueeze(-1)
            snr_dyn = (p90 - p10).clamp(0.0, 4.0)
            noise_fl = p10

            if T > 1:
                df = (m[:, :, 1:] - m[:, :, :-1]).abs()
                vm2 = (vm[:, 1:] & vm[:, :-1]).float()
                d2 = vm2.sum(dim=-1, keepdim=True).clamp_min(1.0)
                flux_all = (df.mean(dim=1) * vm2).sum(dim=-1, keepdim=True) / d2
                flux_hi = (df[:, half:, :].mean(dim=1) * vm2).sum(dim=-1, keepdim=True) / d2
            else:
                flux_all = torch.zeros_like(low_e)
                flux_hi = torch.zeros_like(low_e)

            spec_std = (m.std(dim=1) * vf).sum(dim=-1, keepdim=True) / denom

            raw8 = torch.cat([bw_tilt, formant_prom, snr_dyn, noise_fl, flux_all, flux_hi, spec_std, dur_ratio], dim=-1)
            return self.norm(raw8)


@torch.compile(dynamic=True)
def _fused_cond_stsdca_gate_sum(
    Z_shbtkd: torch.Tensor,
    G_shbtd: torch.Tensor,
    hq_hbtd: torch.Tensor,
    u_shkd: torch.Tensor,
    v_shkd: torch.Tensor,
    bias_shk: torch.Tensor,
    c_shbk: torch.Tensor,
    gamma_shk: torch.Tensor,
    inv_S: float,
) -> torch.Tensor:
    S, H, B, T_tok, K, dh = Z_shbtkd.shape
    sc_src = (G_shbtd.unsqueeze(-2) * u_shkd.view(S, H, 1, 1, K, dh)).sum(dim=-1)
    sc_qry = (hq_hbtd.unsqueeze(0).unsqueeze(-2) * v_shkd.view(S, H, 1, 1, K, dh)).sum(dim=-1)
    amp = 0.45 * torch.tanh(gamma_shk).view(S, H, 1, 1, K)
    gate = amp * (1.0 + 0.5 * torch.tanh(sc_src + sc_qry + bias_shk.view(S, H, 1, 1, K) + c_shbk.unsqueeze(3)))
    out_hbtkd = (Z_shbtkd * gate.unsqueeze(-1)).sum(dim=0) * inv_S
    return out_hbtkd.permute(1, 2, 3, 0, 4).contiguous()


class ConditionedSubspaceTransportDCA(nn.Module):
    """SNR & Bandwidth-Conditioned `64x64` Orthogonal Subspace Transport DCA (`STS-DCA v2`).

    When `cond_vec` (`(B, 8)`) is provided, modulates per-head subspace gate biases via a
    zero-initialized projection `cond_proj` (`0.0` at Step 0 -> exact base checkpoint parity).
    """

    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        max_sources: int,
        num_branches: int = 2,
        cond_dim: int = 8,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        assert hidden_size % n_heads == 0
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads
        self.max_sources = max_sources
        self.num_branches = num_branches
        self.eps = eps
        self.inv_sqrt_dh = self.head_dim ** -0.5

        m_init = torch.empty(max_sources, n_heads, num_branches, self.head_dim, self.head_dim, dtype=torch.float32)
        for s_i in range(max_sources):
            for h_i in range(n_heads):
                for k_i in range(num_branches):
                    nn.init.orthogonal_(m_init[s_i, h_i, k_i])
        self.transport_M = nn.Parameter(
            m_init.permute(0, 1, 3, 2, 4).contiguous().view(max_sources, n_heads, self.head_dim, num_branches * self.head_dim)
        )
        self.gamma_raw = nn.Parameter(torch.zeros(max_sources, n_heads, num_branches, dtype=torch.float32))
        u_init = torch.empty(max_sources, n_heads, num_branches, self.head_dim, dtype=torch.float32)
        v_init = torch.empty(max_sources, n_heads, num_branches, self.head_dim, dtype=torch.float32)
        nn.init.normal_(u_init, mean=0.0, std=self.inv_sqrt_dh * 0.5)
        nn.init.normal_(v_init, mean=0.0, std=self.inv_sqrt_dh * 0.5)
        self.u_src = nn.Parameter(u_init)
        self.v_qry = nn.Parameter(v_init)
        self.gate_bias = nn.Parameter(torch.zeros(max_sources, n_heads, num_branches, dtype=torch.float32))

        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, 32, bias=True),
            nn.SiLU(),
            nn.Linear(32, max_sources * n_heads * num_branches, bias=False),
        )
        nn.init.zeros_(self.cond_mlp[-1].weight)  # Exact 0.0 modulation at Step 0

    def prenormalize_sources(
        self, sources: List[torch.Tensor], h_ref: torch.Tensor, out_dtype: Optional[torch.dtype] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, tuple]:
        dtype = h_ref.dtype if out_dtype is None else out_dtype
        S = len(sources)
        lead_shape = h_ref.shape[:-1]
        N = h_ref.numel() // self.hidden_size
        H, dh = self.n_heads, self.head_dim
        G = torch.stack([x.to(dtype) for x in sources], dim=-2).reshape(N, S, H, dh)
        hq = h_ref.to(dtype).reshape(N, H, dh)
        G_n, hq_n = _triton_prenorm_sources(G, hq, dh, self.eps)
        return G_n, hq_n, lead_shape

    def forward_delta_prenormed(
        self,
        G_n: torch.Tensor,
        hq_n: torch.Tensor,
        lead_shape: tuple,
        dtype: torch.dtype,
        cond_vec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        S, H, N, dh = G_n.shape
        off = self.max_sources - S
        K = self.num_branches
        M_s = self.transport_M[off:].to(dtype)
        u_s = (self.u_src[off:] * self.inv_sqrt_dh).to(dtype)
        v_s = (self.v_qry[off:] * self.inv_sqrt_dh).to(dtype)
        b_s = self.gate_bias[off:].to(dtype)
        gm_s = self.gamma_raw[off:].to(dtype)

        Z = torch.bmm(G_n.view(S * H, N, dh), M_s.view(S * H, dh, K * dh)).view(S, H, N, K, dh)
        if cond_vec is None or len(lead_shape) < 2:
            out_nkhd = _fused_stsdca_gate_sum(Z, G_n, hq_n, u_s, v_s, b_s, gm_s, 1.0 / float(S))
        else:
            B = lead_shape[0]
            T_tok = N // B
            c_mod = self.cond_mlp(cond_vec.float()).view(B, self.max_sources, H, K)[:, off:].to(dtype)
            c_shbk = c_mod.permute(1, 2, 0, 3).contiguous()
            out_nkhd = _fused_cond_stsdca_gate_sum(
                Z.view(S, H, B, T_tok, K, dh),
                G_n.view(S, H, B, T_tok, dh),
                hq_n.view(H, B, T_tok, dh),
                u_s,
                v_s,
                b_s,
                c_shbk,
                gm_s,
                1.0 / float(S),
            )

        out = out_nkhd.reshape(*lead_shape, K, self.hidden_size)
        return out[..., 0, :] if K == 1 else out

    def forward_delta(
        self,
        sources: List[torch.Tensor],
        h_ref: torch.Tensor,
        cond_vec: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        dtype = h_ref.dtype if out_dtype is None else out_dtype
        G_n, hq_n, lead_shape = self.prenormalize_sources(sources, h_ref, dtype)
        return self.forward_delta_prenormed(G_n, hq_n, lead_shape, dtype, cond_vec=cond_vec)


class BidirectionalDraftCritiqueEncoder(nn.Module):
    """2-Layer Bidirectional Transformer encoding Pass-`(k-1)` draft embeddings + token uncertainty.

    Allows Pass `k >= 2` to inspect BOTH past (`1..t`) and future (`t+1..L`) draft words alongside
    per-token `[prob, 1 - prob, top2_margin]` confidence cues, and outputs:
      1. `draft_mem`: `(B, L_draft, d_model)` bidirectional draft context for gated cross-attention,
      2. `pred_wer` : `(B,)` predicted normalized utterance WER (`Acoustic-Draft WER Critic`).
    """

    def __init__(self, d_model: int, n_heads: int, n_layers: int = 2, max_len: int = 448) -> None:
        super().__init__()
        self.d_model = d_model
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.uncert_proj = nn.Linear(3, d_model, bias=True)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.uncert_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.uncert_proj.bias)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.ln_out = nn.LayerNorm(d_model)

        # Acoustic-Draft WER Risk Critic (`pool(draft_mem) + pool(e_top_ref) -> [0, 1] predicted WER`)
        self.critic_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        draft_tok_embeds: torch.Tensor,
        draft_uncert_3: torch.Tensor,
        draft_pad_mask: torch.Tensor,
        audio_summary: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        `draft_tok_embeds`: `(B, L, D)`
        `draft_uncert_3`  : `(B, L, 3)` `[prob, 1-prob, top2_margin]`
        `draft_pad_mask`  : `(B, L)` bool (`True` where padded!)
        `audio_summary`   : `(B, D)` mean-pooled top acoustic representation
        """
        orig_dtype = draft_tok_embeds.dtype
        B, L, D = draft_tok_embeds.shape
        pos = torch.arange(min(L, self.pos_emb.num_embeddings), device=draft_tok_embeds.device)
        p_dtype = self.uncert_proj.weight.dtype
        x = draft_tok_embeds[:, : pos.numel()].to(p_dtype) + self.pos_emb(pos).unsqueeze(0) + self.uncert_proj(draft_uncert_3[:, : pos.numel()].to(p_dtype))
        pmask = draft_pad_mask[:, : pos.numel()]
        # Guard against all-masked row in TransformerEncoder
        all_pad = pmask.all(dim=-1)
        if bool(all_pad.any()):
            pmask = pmask.clone()
            pmask[all_pad, 0] = False

        mem = self.ln_out(self.encoder(x, src_key_padding_mask=pmask))
        valid_f = (~pmask).float().unsqueeze(-1)
        pooled_d = (mem * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
        pred_wer = torch.sigmoid(self.critic_head(torch.cat([pooled_d, audio_summary.to(p_dtype)], dim=-1))).squeeze(-1)
        return mem.to(orig_dtype), pred_wer.float()


class GatedDraftCrossAttention(nn.Module):
    """Zero-initialized Cross-Attention from Decoder Layer `l` onto `BidirectionalDraftCritiqueEncoder` memory."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_model = d_model
        self.ln_q = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.orthogonal_(self.q_proj.weight, gain=0.5)
        nn.init.orthogonal_(self.k_proj.weight, gain=0.5)
        nn.init.orthogonal_(self.v_proj.weight, gain=0.5)
        nn.init.zeros_(self.o_proj.weight)  # Exact 0.0 at Step 0 -> preserves Pass-1 parity!
        self.gate_logit = nn.Parameter(torch.zeros(1, n_heads, 1, 1, dtype=torch.float32))

    def precompute_kv(self, draft_mem: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, Ld, _ = draft_mem.shape
        p_dtype = self.k_proj.weight.dtype
        dm = draft_mem.to(p_dtype)
        sh = (B, Ld, self.n_heads, self.head_dim)
        k = self.k_proj(dm).view(sh).transpose(1, 2).contiguous()
        v = self.v_proj(dm).view(sh).transpose(1, 2).contiguous()
        return k, v

    def forward(
        self,
        h_dec: torch.Tensor,
        dk: torch.Tensor,
        dv: torch.Tensor,
        draft_attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_dtype = h_dec.dtype
        p_dtype = self.q_proj.weight.dtype
        B, Lq, _ = h_dec.shape
        q = self.q_proj(self.ln_q(h_dec.to(p_dtype))).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        yo = F.scaled_dot_product_attention(
            q,
            dk.to(q.dtype),
            dv.to(q.dtype),
            attn_mask=draft_attn_mask.to(q.dtype) if draft_attn_mask is not None else None,
            is_causal=False,
        )
        yo = yo * (1.0 + 0.5 * torch.tanh(self.gate_logit.to(yo.dtype)))
        return self.o_proj(yo.transpose(1, 2).reshape(B, Lq, self.d_model)).to(orig_dtype)


def lyapunov_trajectory_consensus(
    h1: str,
    r1: float,
    h2: str,
    r2: float,
    h3: str,
    r3: float,
) -> str:
    """Single-checkpoint 3-loop trajectory consensus (`Pass 1`, `Pass 2`, `Pass 3`).

    1. If `h1 == h2 == h3`, returns `h1`.
    2. If `h2 == h3` (contractive fixed-point convergence) and `min(r2, r3) <= r1`, returns `h3`.
    3. Otherwise aligns `(h1, h2, h3)` weighted by `exp(-2.0 * (r_k - r_min)) * [1.0, 1.06, 1.12]`
       via confusion-network voting so transient single-pass hallucinations are outvoted 2-to-1.
    """
    s1, s2, s3 = h1.strip(), h2.strip(), h3.strip()
    if s1 == s2 == s3:
        return s1
    if s2 == s3 and min(r2, r3) <= r1:
        return s3
    if s1 == s3 and min(r1, r3) <= r2:
        return s1
    if s1 == s2 and min(r1, r2) <= r3:
        return s2

    r_min = min(r1, r2, r3)
    cands = [
        (s1, math.exp(-max(0.0, min(6.0, 2.0 * (r1 - r_min)))) * 1.00),
        (s2, math.exp(-max(0.0, min(6.0, 2.0 * (r2 - r_min)))) * 1.06),
        (s3, math.exp(-max(0.0, min(6.0, 2.0 * (r3 - r_min)))) * 1.12),
    ]
    valid = [(t, w) for t, w in cands if t]
    if not valid:
        return s1
    valid.sort(key=lambda x: x[1], reverse=True)
    anch_txt, anch_w = valid[0]
    anch_wds = anch_txt.split()
    n = len(anch_wds)
    if n == 0:
        return s1

    slot_v = [{anch_wds[i]: anch_w} for i in range(n)]
    gap_v = [{"": anch_w} for _ in range(n + 1)]
    tot_w = sum(w for _, w in valid)

    for hyp_txt, hw in valid[1:]:
        hwds = hyp_txt.split()
        sm = difflib.SequenceMatcher(None, [x.lower() for x in anch_wds], [x.lower() for x in hwds], autojunk=False)
        touched = set()
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for off in range(i2 - i1):
                    tok = anch_wds[i1 + off]
                    slot_v[i1 + off][tok] = slot_v[i1 + off].get(tok, 0.0) + hw
            elif tag == "delete":
                for idx in range(i1, i2):
                    slot_v[idx][""] = slot_v[idx].get("", 0.0) + hw
            elif tag == "insert":
                ins = " ".join(hwds[j1:j2])
                gap_v[i1][ins] = gap_v[i1].get(ins, 0.0) + hw
                touched.add(i1)
            elif tag == "replace":
                la, lb = i2 - i1, j2 - j1
                cm = min(la, lb)
                for off in range(cm):
                    ht = hwds[j1 + off]
                    # Merge case-equivalent tokens onto existing slot key if present
                    existing_k = next((k for k in slot_v[i1 + off] if k.lower() == ht.lower()), ht)
                    slot_v[i1 + off][existing_k] = slot_v[i1 + off].get(existing_k, 0.0) + hw
                for off in range(cm, la):
                    slot_v[i1 + off][""] = slot_v[i1 + off].get("", 0.0) + hw
                if lb > la:
                    ext = " ".join(hwds[j1 + cm : j2])
                    gap_v[i2][ext] = gap_v[i2].get(ext, 0.0) + hw
                    touched.add(i2)
        for gi in range(n + 1):
            if gi not in touched:
                gap_v[gi][""] = gap_v[gi].get("", 0.0) + hw

    out_w: List[str] = []
    for i in range(n + 1):
        bg, gw = max(gap_v[i].items(), key=lambda kv: kv[1])
        if bg and gw > 0.50 * tot_w:
            out_w.extend(bg.split())
        if i < n:
            bt, _ = max(slot_v[i].items(), key=lambda kv: kv[1])
            if bt:
                out_w.append(bt)
    res = " ".join(out_w).strip()
    return res if res else anch_txt


__all__ = [
    "AcousticConditionExtractor",
    "ConditionedSubspaceTransportDCA",
    "BidirectionalDraftCritiqueEncoder",
    "GatedDraftCrossAttention",
    "lyapunov_trajectory_consensus",
    "AcousticVerifiedSubLayerGate",
    "EvidenceAwareLoopBridge",
    "HalpernAnchorDamper",
    "HeadDisagreementODEGate",
    "L2SPFP32MasterAdamW",
    "LayerSignedHeadDCA",
    "LoRADelta",
    "LoopEntryBridge",
    "SignedHeadDCA",
    "TelescopingVisitDCA",
    "compute_spectro_temporal_differentials",
    "compute_temporal_velocity",
    "deltas_from_refs",
    "extract_tele_deltas",
    "select_tele_refs",
    "split_long_waveform_at_energy_valleys",
]
