"""Self-Contained Mathematical Primitives for `STS-DCA + H-MCODE`.

Implements four core architectural components for iterative speech recognition
with exact Step-0 identity (`0.0` initial output perturbation) and full-rank `O(1)`
Step-1 gradient flow:

  1. `SubspaceTransportDCA` (`STS-DCA`):
     Unit-RMS equalized per-head orthogonal `d_h x d_h` linear subspace transport
     over orthogonal telescoping depth increments + channel-invariant `40ms` central
     velocity & `20ms` discrete Laplacian curvature (`single Tensor-Core torch.bmm`).
  2. `SignedHeadDCA` (`H-DCA`):
     Query-conditioned signed (`tanh in (-1, 1)`) per-head depth router with exact
     `[1, ..., 1]` telescoping base weights (`sum_s g_s === h_t` at Step 0).
  3. `AcousticVerifiedSubLayerGate`:
     Per-head cosine & log-energy cross-attention agreement gate applied before the
     decoder FFN to suppress unsupported causal LM grammar insertions.
  4. `H-MCODE` (`LoopEntryBridge` + `EvidenceAwareLoopBridge` + `HeadDisagreementODEGate`
     + `HalpernAnchorDamper` + pre-merged `LoRADelta`):
     Manifold-consistent, Halpern-anchored contractive ODE looping over middle decoder
     layers at single-pass encoder throughput (`Enc = 1`).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch._dynamo
import torch.nn as nn
import torch.nn.functional as F

torch._dynamo.config.cache_size_limit = 128


def select_tele_refs(
    history: List[Optional[torch.Tensor]],
    anchor_idx: int = 0,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Selects `[anchor, h_{t-2}, h_{t-1}]` from layer history without allocating extra tensors."""
    n = len(history)
    if n <= anchor_idx + 1:
        return None, None, None
    anch = history[anchor_idx]
    if n == anchor_idx + 2:
        return anch, None, None
    if n == anchor_idx + 3:
        return anch, None, history[-2]
    return anch, history[-3], history[-2]


def deltas_from_refs(
    anch: Optional[torch.Tensor],
    r2: Optional[torch.Tensor],
    r1: Optional[torch.Tensor],
    h_in: torch.Tensor,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    """Forms telescoping increments `[g_0, g_1, g_2, g_3]` whose unweighted sum equals `h_in`."""
    if not torch.is_grad_enabled():
        if anch is None:
            return None, None, None, h_in
        if r1 is None:
            return anch, None, None, h_in - anch
        if r2 is None:
            return anch, None, r1 - anch, h_in - r1
        return anch, r2 - anch, r1 - r2, h_in - r1

    hf = h_in.float()
    if anch is None:
        return None, None, None, hf
    af = anch.float()
    if r1 is None:
        return af, None, None, hf - af
    r1f = r1.float()
    if r2 is None:
        return af, None, r1f - af, hf - r1f
    r2f = r2.float()
    return af, r2f - af, r1f - r2f, hf - r1f


def extract_tele_deltas(
    history: List[torch.Tensor],
    h_cur: torch.Tensor,
    anchor_idx: int = 0,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    """Extracts telescoping increments `[g_0, g_1, g_2, g_3]` whether `h_cur` is already in `history` or next."""
    n = len(history)
    if not torch.is_grad_enabled():
        if n <= anchor_idx:
            return None, None, None, h_cur
        anch = history[anchor_idx]
        rem = n - anchor_idx
        if rem == 1:
            return (None, None, None, h_cur) if (h_cur is anch) else (anch, None, None, h_cur - anch)
        if rem == 2:
            p_last = history[-1]
            return (anch, None, None, p_last - anch) if (h_cur is p_last) else (anch, None, p_last - anch, h_cur - p_last)
        if rem == 3:
            p2, p1 = history[-2], history[-1]
            return (anch, None, p2 - anch, p1 - p2) if (h_cur is p1) else (anch, p2 - anch, p1 - p2, h_cur - p1)
        if h_cur is history[-1]:
            h_tm2, h_tm1 = history[-3], history[-2]
            return anch, h_tm2 - anch, h_tm1 - h_tm2, h_cur - h_tm1
        h_tm2, h_tm1 = history[-2], history[-1]
        return anch, h_tm2 - anch, h_tm1 - h_tm2, h_cur - h_tm1

    hc = h_cur.float()
    if n <= anchor_idx:
        return None, None, None, hc
    anch = history[anchor_idx].float()
    rem = n - anchor_idx
    if rem == 1:
        if h_cur is history[anchor_idx]:
            return None, None, None, hc
        return anch, None, None, hc - anch
    if rem == 2:
        p_last = history[-1].float()
        if h_cur is history[-1]:
            return anch, None, None, p_last - anch
        return anch, None, p_last - anch, hc - p_last
    if rem == 3:
        p2, p1 = history[-2].float(), history[-1].float()
        if h_cur is history[-1]:
            return anch, None, p2 - anch, p1 - p2
        return anch, p2 - anch, p1 - p2, hc - p1
    if h_cur is history[-1]:
        h_tm2, h_tm1 = history[-3].float(), history[-2].float()
        return anch, h_tm2 - anch, h_tm1 - h_tm2, hc - h_tm1
    h_tm2, h_tm1 = history[-2].float(), history[-1].float()
    return anch, h_tm2 - anch, h_tm1 - h_tm2, hc - h_tm1


class TelescopingGRNv3(nn.Module):
    """Orthogonal telescoping `GRN-v3` (`b = 1.0 + b_delta`, exact Step-0 identity)."""

    def __init__(self, hidden_size: int, max_sources: int = 4, num_branches: int = 1, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.max_sources = max_sources
        self.num_branches = num_branches
        self.eps = eps
        self.inv_sqrt_d = hidden_size ** -0.5

        self.b_delta = nn.Parameter(torch.zeros(num_branches, max_sources, hidden_size, dtype=torch.float32))
        w_init = torch.empty(num_branches, max_sources, hidden_size, dtype=torch.float32)
        nn.init.normal_(w_init, mean=0.0, std=self.inv_sqrt_d)
        self.w_proj = nn.Parameter(w_init)
        self.gamma = nn.Parameter(torch.zeros(num_branches, max_sources, dtype=torch.float32))

    def forward_deltas(
        self,
        d0: Optional[torch.Tensor],
        d1: Optional[torch.Tensor],
        d2: Optional[torch.Tensor],
        d3: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        if not torch.is_grad_enabled():
            terms_b = [x.to(out_dtype) for x in (d0, d1, d2, d3) if x is not None]
            S = len(terms_b)
            if S == 1:
                t0 = terms_b[0]
                return t0 if self.num_branches == 1 else t0.unsqueeze(-2).expand(*t0.shape[:-1], self.num_branches, self.hidden_size)
            G_b = torch.stack(terms_b, dim=-2)
            rms_b = G_b.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt().to(out_dtype)
            G_nb = G_b / rms_b
            off = self.max_sources - S
            b_sub = (1.0 + self.b_delta[:, off:, :]).to(out_dtype)
            w_sub = (self.w_proj[:, off:, :] * self.inv_sqrt_d).to(out_dtype)
            g_sub = self.gamma[:, off:].to(out_dtype)
            if self.num_branches == 1:
                wb = (g_sub[0] * F.relu((G_nb * w_sub[0]).sum(dim=-1))).unsqueeze(-1)
                return (G_b * (b_sub[0] + wb)).sum(dim=-2)
            dots = (G_nb.unsqueeze(-3) * w_sub).sum(dim=-1)
            wb = (g_sub * F.relu(dots)).unsqueeze(-1)
            return (G_b.unsqueeze(-3) * (b_sub + wb)).sum(dim=-2)

        with torch.amp.autocast("cuda", enabled=False):
            terms = [x.float() for x in (d0, d1, d2, d3) if x is not None]
            S = len(terms)
            if S == 1:
                t0 = terms[0].to(out_dtype)
                return t0 if self.num_branches == 1 else t0.unsqueeze(-2).expand(*t0.shape[:-1], self.num_branches, self.hidden_size)
            G_raw = torch.stack(terms, dim=-2)
            G_norm = G_raw / G_raw.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
            off = self.max_sources - S
            b_sub = 1.0 + self.b_delta[:, off:, :]
            w_sub = self.w_proj[:, off:, :] * self.inv_sqrt_d
            g_sub = self.gamma[:, off:]
            if self.num_branches == 1:
                wb = (g_sub[0] * F.relu((G_norm * w_sub[0]).sum(dim=-1))).unsqueeze(-1)
                return (G_raw * (b_sub[0] + wb)).sum(dim=-2).to(out_dtype)
            outs = []
            for k in range(self.num_branches):
                wb_k = (g_sub[k] * F.relu((G_norm * w_sub[k]).sum(dim=-1))).unsqueeze(-1)
                outs.append((G_raw * (b_sub[k] + wb_k)).sum(dim=-2).to(out_dtype))
            return torch.stack(outs, dim=-2)


class TelescopingVisitDCA(nn.Module):
    """Per-layer `(Q, K, V)` + `MLP` `TelescopingGRNv3` pack."""

    def __init__(self, hidden_size: int, max_sources: int = 4) -> None:
        super().__init__()
        self.qkv_dca = TelescopingGRNv3(hidden_size, max_sources=max_sources, num_branches=3)
        self.mlp_dca = TelescopingGRNv3(hidden_size, max_sources=max_sources, num_branches=1)

    def compose_qkv(
        self, d0: Optional[torch.Tensor], d1: Optional[torch.Tensor], d2: Optional[torch.Tensor], d3: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.qkv_dca.forward_deltas(d0, d1, d2, d3, out_dtype=d3.dtype).unbind(dim=-2)

    def compose_mlp(
        self, d0: Optional[torch.Tensor], d1_m: Optional[torch.Tensor], d2_m: Optional[torch.Tensor], attn_delta: torch.Tensor
    ) -> torch.Tensor:
        return self.mlp_dca.forward_deltas(d0, d1_m, d2_m, attn_delta, out_dtype=attn_delta.dtype)


@torch.compile(dynamic=True)
def compute_temporal_velocity(h: torch.Tensor) -> torch.Tensor:
    """Zero-parameter `40ms` central-difference velocity `0.5 * (h(t+1) - h(t-1))` along frame axis `dim=1`."""
    vel = torch.empty_like(h)
    if h.size(1) >= 3:
        vel[:, 1:-1, :] = 0.5 * (h[:, 2:, :] - h[:, :-2, :])
        vel[:, 0, :] = h[:, 1, :] - h[:, 0, :]
        vel[:, -1, :] = h[:, -1, :] - h[:, -2, :]
    else:
        vel.zero_()
    return vel


@torch.compile(dynamic=True)
def compute_spectro_temporal_differentials(h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-parameter `40ms` central velocity and `20ms` discrete Laplacian curvature along `dim=1`."""
    vel = torch.empty_like(h)
    lap = torch.empty_like(h)
    T = h.size(1)
    if T >= 3:
        vel[:, 1:-1, :] = 0.5 * (h[:, 2:, :] - h[:, :-2, :])
        vel[:, 0, :] = h[:, 1, :] - h[:, 0, :]
        vel[:, -1, :] = h[:, -1, :] - h[:, -2, :]

        lap[:, 1:-1, :] = h[:, 2:, :] - 2.0 * h[:, 1:-1, :] + h[:, :-2, :]
        lap[:, 0, :] = lap[:, 1, :]
        lap[:, -1, :] = lap[:, -2, :]
    else:
        vel.zero_()
        lap.zero_()
    return vel, lap


@torch.compile(dynamic=True)
def _triton_prenorm_sources(
    G: torch.Tensor, hq: torch.Tensor, dh: int, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    G_n = F.rms_norm(G, (dh,), eps=eps).permute(1, 2, 0, 3).contiguous()
    hq_n = F.rms_norm(hq, (dh,), eps=eps).permute(1, 0, 2).contiguous()
    return G_n, hq_n


@torch.compile(dynamic=True)
def _fused_stsdca_gate_sum(
    Z: torch.Tensor,
    G_shnd: torch.Tensor,
    hq_hnd: torch.Tensor,
    u_shkd: torch.Tensor,
    v_shkd: torch.Tensor,
    bias_shk: torch.Tensor,
    gamma_shk: torch.Tensor,
    inv_S: float,
) -> torch.Tensor:
    sc_src = (G_shnd.unsqueeze(-2) * u_shkd.unsqueeze(2)).sum(dim=-1)
    sc_qry = (hq_hnd.unsqueeze(0).unsqueeze(-2) * v_shkd.unsqueeze(2)).sum(dim=-1)
    amp = 0.45 * torch.tanh(gamma_shk).unsqueeze(2)
    gate = amp * (1.0 + 0.5 * torch.tanh(sc_src + sc_qry + bias_shk.unsqueeze(2)))
    out_hnkd = (Z * gate.unsqueeze(-1)).sum(dim=0) * inv_S
    return out_hnkd.permute(1, 2, 0, 3).contiguous()


class SubspaceTransportDCA(nn.Module):
    """muP-Scaled `STS-DCA` (`Spectro-Temporal Subspace Deep Cross-Attention`).

    Transports unit-RMS normalized source subspaces via orthogonal-initialized `d_h x d_h`
    head blocks `M_{s,h,k}` in a single batched Tensor-Core `torch.bmm`, gated by zero-init
    `gamma_raw` (`0.0` Step-0 output, full-rank `O(1)` Step-1 gradient).
    """

    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        max_sources: int,
        num_branches: int = 2,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        assert hidden_size % n_heads == 0, f"hidden_size ({hidden_size}) must be divisible by n_heads ({n_heads})"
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
        self, G_n: torch.Tensor, hq_n: torch.Tensor, lead_shape: tuple, dtype: torch.dtype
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
        out_nkhd = _fused_stsdca_gate_sum(Z, G_n, hq_n, u_s, v_s, b_s, gm_s, 1.0 / float(S))
        out = out_nkhd.reshape(*lead_shape, K, self.hidden_size)
        return out[..., 0, :] if K == 1 else out

    def forward_delta(
        self, sources: List[torch.Tensor], h_ref: torch.Tensor, out_dtype: Optional[torch.dtype] = None
    ) -> torch.Tensor:
        dtype = h_ref.dtype if out_dtype is None else out_dtype
        G_n, hq_n, lead_shape = self.prenormalize_sources(sources, h_ref, dtype)
        return self.forward_delta_prenormed(G_n, hq_n, lead_shape, dtype)


@torch.compile(dynamic=True)
def _triton_fused_hdca_infer(
    G: torch.Tensor,
    hq: torch.Tensor,
    b_tot: torch.Tensor,
    u_b: torch.Tensor,
    v_b: torch.Tensor,
    gm_b: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    G_n = F.rms_norm(G, (G.size(-1),), eps=eps)
    hq_n = F.rms_norm(hq, (hq.size(-1),), eps=eps)
    score = (G_n.unsqueeze(-4) * u_b).sum(dim=-1) + (hq_n.unsqueeze(-3).unsqueeze(-4) * v_b).sum(dim=-1)
    dyn_gate = (gm_b * torch.tanh(score)).unsqueeze(-1)
    return (G.unsqueeze(-4) * (b_tot + dyn_gate)).sum(dim=-3)


class SignedHeadDCA(nn.Module):
    """Per-head signed (`tanh`) query-conditioned telescoping depth router (`Step-0 identity`)."""

    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        max_telescoping: int = 4,
        include_velocity_band: bool = False,
        num_branches: int = 3,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads
        self.max_tele = max_telescoping
        self.include_vel = include_velocity_band
        self.tot_sources = max_telescoping + (1 if include_velocity_band else 0)
        self.num_branches = num_branches
        self.eps = eps
        self.inv_sqrt_dh = self.head_dim ** -0.5

        base_init = torch.ones(1, self.tot_sources, n_heads, self.head_dim, dtype=torch.float32)
        if include_velocity_band:
            base_init[:, -1, :, :] = 0.0
        self.register_buffer("base_ones", base_init, persistent=False)

        self.b_delta = nn.Parameter(torch.zeros(num_branches, self.tot_sources, n_heads, self.head_dim, dtype=torch.float32))
        u_init = torch.empty(num_branches, self.tot_sources, n_heads, self.head_dim, dtype=torch.float32)
        v_init = torch.empty(num_branches, self.tot_sources, n_heads, self.head_dim, dtype=torch.float32)
        nn.init.normal_(u_init, mean=0.0, std=self.inv_sqrt_dh)
        nn.init.normal_(v_init, mean=0.0, std=self.inv_sqrt_dh)
        self.u_src = nn.Parameter(u_init)
        self.v_qry = nn.Parameter(v_init)
        self.gamma = nn.Parameter(torch.zeros(num_branches, self.tot_sources, n_heads, dtype=torch.float32))

    def forward_hdca(
        self,
        tele_terms: List[torch.Tensor],
        h_ref: torch.Tensor,
        vel_term: Optional[torch.Tensor] = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        S_tele = len(tele_terms)
        off = self.max_tele - S_tele
        terms = list(tele_terms) + ([vel_term] if (self.include_vel and vel_term is not None) else [])
        S = len(terms)
        lead_shape = h_ref.shape[:-1]

        if S == 1 and not self.include_vel:
            t0 = terms[0].to(out_dtype)
            return t0 if self.num_branches == 1 else t0.unsqueeze(-2).expand(*lead_shape, self.num_branches, self.hidden_size)

        end_idx = self.max_tele + (1 if (self.include_vel and vel_term is not None) else 0)
        base_s = self.base_ones[:, off:end_idx]
        bd_s = self.b_delta[:, off:end_idx]
        u_s = self.u_src[:, off:end_idx] * self.inv_sqrt_dh
        v_s = self.v_qry[:, off:end_idx] * self.inv_sqrt_dh
        gm_s = self.gamma[:, off:end_idx]

        if not torch.is_grad_enabled():
            G = torch.stack([x.to(out_dtype) for x in terms], dim=-2).view(*lead_shape, S, self.n_heads, self.head_dim)
            hq = h_ref.to(out_dtype).view(*lead_shape, self.n_heads, self.head_dim)
            out = _triton_fused_hdca_infer(
                G, hq, (base_s + bd_s).to(out_dtype), u_s.to(out_dtype), v_s.to(out_dtype), gm_s.to(out_dtype), self.eps
            ).reshape(*lead_shape, self.num_branches, self.hidden_size)
            return out[..., 0, :] if self.num_branches == 1 else out

        with torch.amp.autocast("cuda", enabled=False):
            G = torch.stack([x.float() for x in terms], dim=-2).view(*lead_shape, S, self.n_heads, self.head_dim)
            G_n = G / G.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
            hq = h_ref.float().view(*lead_shape, 1, self.n_heads, self.head_dim)
            hq_n = hq / hq.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
            score = (G_n.unsqueeze(-4) * u_s).sum(dim=-1) + (hq_n.unsqueeze(-4) * v_s).sum(dim=-1)
            dyn_gate = (gm_s * torch.tanh(score)).unsqueeze(-1)
            out = (G.unsqueeze(-4) * ((base_s + bd_s) + dyn_gate)).sum(dim=-3).reshape(*lead_shape, self.num_branches, self.hidden_size)
            out_b = out.to(out_dtype)
            return out_b[..., 0, :] if self.num_branches == 1 else out_b


class LayerSignedHeadDCA(nn.Module):
    """Sub-layer `SignedHeadDCA` pack for `(Q, K, V)`, optional `CrossQ`, and `MLP`."""

    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        include_velocity: bool = False,
        include_cross_q: bool = False,
    ) -> None:
        super().__init__()
        self.include_vel = include_velocity
        self.qkv_hdca = SignedHeadDCA(hidden_size, n_heads, 4, include_velocity, num_branches=3)
        self.cross_q_hdca = SignedHeadDCA(hidden_size, n_heads, 4, False, num_branches=1) if include_cross_q else None
        self.mlp_hdca = SignedHeadDCA(hidden_size, n_heads, 4, include_velocity, num_branches=1)

    def compose_qkv(
        self,
        d0: Optional[torch.Tensor],
        d1: Optional[torch.Tensor],
        d2: Optional[torch.Tensor],
        d3: torch.Tensor,
        h_ref: torch.Tensor,
        vel: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        terms = [x for x in (d0, d1, d2, d3) if x is not None]
        qkv = self.qkv_hdca.forward_hdca(terms, h_ref, vel_term=vel, out_dtype=h_ref.dtype)
        return qkv.unbind(dim=-2)

    def compose_cross_q(
        self,
        d0: Optional[torch.Tensor],
        d1_m: Optional[torch.Tensor],
        d2_m: Optional[torch.Tensor],
        s_delta: torch.Tensor,
        h_ref: torch.Tensor,
    ) -> torch.Tensor:
        assert self.cross_q_hdca is not None
        terms = [x for x in (d0, d1_m, d2_m, s_delta) if x is not None]
        return self.cross_q_hdca.forward_hdca(terms, h_ref, out_dtype=h_ref.dtype)

    def compose_mlp(
        self,
        d0: Optional[torch.Tensor],
        d1_m: Optional[torch.Tensor],
        d2_m: Optional[torch.Tensor],
        attn_delta: torch.Tensor,
        h_ref: torch.Tensor,
        vel: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        terms = [x for x in (d0, d1_m, d2_m, attn_delta) if x is not None]
        return self.mlp_hdca.forward_hdca(terms, h_ref, vel_term=vel, out_dtype=h_ref.dtype)


@torch.compile(dynamic=True)
def _fused_acoustic_verify_infer(
    ds_hd: torch.Tensor,
    dc_hd: torch.Tensor,
    u_s: torch.Tensor,
    v_c: torch.Tensor,
    w_cos: torch.Tensor,
    w_er: torch.Tensor,
    bias: torch.Tensor,
    scale_plus1: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    ds_f = ds_hd.float()
    dc_f = dc_hd.float()
    ds_rms = ds_f.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    dc_rms = dc_f.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    ds_n = ds_f / ds_rms
    dc_n = dc_f / dc_rms
    cos_ag = (ds_n * dc_n).mean(dim=-1)
    log_er = torch.log(dc_rms.squeeze(-1) / ds_rms.squeeze(-1)).clamp(-4.0, 4.0)
    proj = (ds_n * u_s).sum(dim=-1) + (dc_n * v_c).sum(dim=-1)
    gate_h = torch.tanh(w_cos * cos_ag + w_er * log_er + proj + bias).unsqueeze(-1)
    return (gate_h * scale_plus1 * ds_f).to(ds_hd.dtype)


class AcousticVerifiedSubLayerGate(nn.Module):
    """Per-head Acoustic-vs-LM Agreement Gate before Decoder FFN (`0.0` at Step 0)."""

    def __init__(self, hidden_size: int, n_heads: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads
        self.eps = eps
        self.inv_sqrt_dh = self.head_dim ** -0.5

        self.u_self = nn.Parameter(torch.zeros(n_heads, self.head_dim, dtype=torch.float32))
        self.v_cross = nn.Parameter(torch.zeros(n_heads, self.head_dim, dtype=torch.float32))
        self.w_cos = nn.Parameter(torch.zeros(n_heads, dtype=torch.float32))
        self.w_eratio = nn.Parameter(torch.zeros(n_heads, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(n_heads, dtype=torch.float32))
        self.scale = nn.Parameter(torch.zeros(n_heads, self.head_dim, dtype=torch.float32))

    def forward(self, delta_self: torch.Tensor, delta_cross: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = delta_self.dtype
        lead = delta_self.shape[:-1]
        H, dh = self.n_heads, self.head_dim

        if not torch.is_grad_enabled():
            out = _fused_acoustic_verify_infer(
                delta_self.reshape(*lead, H, dh),
                delta_cross.reshape(*lead, H, dh),
                self.u_self * self.inv_sqrt_dh,
                self.v_cross * self.inv_sqrt_dh,
                self.w_cos,
                self.w_eratio,
                self.bias,
                1.0 + self.scale,
                self.eps,
            ).reshape(*lead, self.hidden_size)
            return out, delta_self.new_zeros((), dtype=torch.float32)

        ds = delta_self.float().view(*lead, H, dh)
        dc = delta_cross.float().view(*lead, H, dh)
        ds_rms = ds.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        dc_rms = dc.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        ds_n = ds / ds_rms
        dc_n = dc / dc_rms

        cos_ag = (ds_n * dc_n).mean(dim=-1)
        log_er = torch.log(dc_rms.squeeze(-1) / ds_rms.squeeze(-1)).clamp(-4.0, 4.0)
        proj = (ds_n * (self.u_self * self.inv_sqrt_dh)).sum(dim=-1) + (dc_n * (self.v_cross * self.inv_sqrt_dh)).sum(dim=-1)
        gate_h = torch.tanh(self.w_cos * cos_ag + self.w_eratio * log_er + proj + self.bias).unsqueeze(-1)
        mod = (gate_h * (1.0 + self.scale) * ds).reshape(*lead, self.hidden_size)
        return mod.to(orig_dtype), gate_h.abs().mean()


class LoRADelta(nn.Module):
    """Low-rank pass-specific adapter; algebraically merged into base weights in `eval()`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 64,
        alpha: float = 64.0,
        init_b_std: float = 0.0,
    ) -> None:
        super().__init__()
        self.scale = alpha / float(max(1, rank))
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5**0.5)
        if init_b_std > 0.0:
            nn.init.normal_(self.lora_B.weight, mean=0.0, std=init_b_std)
        else:
            nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        p_dtype = self.lora_A.weight.dtype
        xh = x.to(p_dtype) if orig_dtype != p_dtype else x
        out = self.lora_B(self.lora_A(xh)) * self.scale
        return out.to(orig_dtype) if out.dtype != orig_dtype else out


class LoopEntryBridge(nn.Module):
    """Projects `(h_entry, d_mid, d_top)` back onto the loop's entry manifold `M_entry`."""

    def __init__(self, d_model: int, bottleneck: int = 640, init_alpha: float = 0.25) -> None:
        super().__init__()
        self.rms0 = nn.RMSNorm(d_model)
        self.rms1 = nn.RMSNorm(d_model)
        self.rms2 = nn.RMSNorm(d_model)
        self.w1 = nn.Linear(3 * d_model, bottleneck, bias=True)
        self.w2 = nn.Linear(bottleneck, d_model, bias=False)
        nn.init.orthogonal_(self.w1.weight, gain=0.5)
        nn.init.zeros_(self.w1.bias)
        nn.init.orthogonal_(self.w2.weight, gain=0.5)
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

    def forward(self, h0: torch.Tensor, d1: torch.Tensor, d2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = h0.dtype
        p_dtype = self.w1.weight.dtype
        cat = torch.cat([self.rms0(h0.to(p_dtype)), self.rms1(d1.to(p_dtype)), self.rms2(d2.to(p_dtype))], dim=-1)
        delta = self.w2(F.silu(self.w1(cat))) * self.alpha.to(p_dtype)
        return h0 + delta.to(orig_dtype), self.alpha.abs().mean()


class EvidenceAwareLoopBridge(nn.Module):
    """Zero-initialized acoustic-evidence residual on top of `LoopEntryBridge`."""

    def __init__(self, hidden_size: int, bottleneck: int = 384) -> None:
        super().__init__()
        self.rms_c = nn.RMSNorm(hidden_size)
        self.rms_h2 = nn.RMSNorm(hidden_size)
        self.w1 = nn.Linear(2 * hidden_size, bottleneck, bias=True)
        self.w2 = nn.Linear(bottleneck, hidden_size, bias=False)
        nn.init.normal_(self.w1.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w1.bias)
        nn.init.zeros_(self.w2.weight)

    def forward(self, z_in_base: torch.Tensor, h2_prev: torch.Tensor, delta_cross_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = z_in_base.dtype
        p_dtype = self.w1.weight.dtype
        feat = torch.cat([self.rms_h2(h2_prev.to(p_dtype)), self.rms_c(delta_cross_prev.to(p_dtype))], dim=-1)
        return z_in_base + self.w2(F.silu(self.w1(feat))).to(orig_dtype)


class HeadDisagreementODEGate(nn.Module):
    """Manifold-consistent per-head disagreement-aware residual ODE step (`W2 = 0` at Step 0)."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int, bottleneck: int = 512) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.rms_prev = nn.RMSNorm(d_model)
        self.rms_delta = nn.RMSNorm(d_model)
        self.w1 = nn.Linear(2 * d_model + 2 * n_heads, bottleneck, bias=True)
        self.w2 = nn.Linear(bottleneck, d_model, bias=True)
        nn.init.normal_(self.w1.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w1.bias)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def forward(self, h_prev: torch.Tensor, h_cand: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = h_prev.dtype
        p_dtype = self.w1.weight.dtype
        hp = h_prev.to(p_dtype)
        hc = h_cand.to(p_dtype)
        delta = hc - hp

        sh = hp.shape[:-1] + (self.n_heads, self.head_dim)
        hp_h = hp.view(sh).float()
        hc_h = hc.view(sh).float()
        dl_h = delta.view(sh).float()

        hp_norm = hp_h.norm(dim=-1)
        hc_norm = hc_h.norm(dim=-1)
        dl_norm = dl_h.norm(dim=-1)

        cos_dis = (1.0 - (hp_h * hc_h).sum(dim=-1) / (hp_norm * hc_norm + 1e-6)).clamp(0.0, 2.0).to(p_dtype)
        rel_norm = (dl_norm / (hp_norm + 1e-4)).clamp(0.0, 5.0).to(p_dtype)
        feat = torch.cat([self.rms_prev(hp), self.rms_delta(delta), cos_dis, rel_norm], dim=-1)
        gate = torch.tanh(self.w2(F.silu(self.w1(feat))))
        return (hp + gate * delta).to(orig_dtype), gate.abs().mean()


class HalpernAnchorDamper(nn.Module):
    """Contractive Halpern anchor `(1 - lambda) * u^{(p)} + lambda * h^{(0)}` (`lambda = 0` at Step 0)."""

    def __init__(self, hidden_size: int, n_heads: int, init_logit: float = -6.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads
        self.logit = nn.Parameter(torch.full((1, 1, n_heads, 1), float(init_logit), dtype=torch.float32))

    def forward(self, u_cur: torch.Tensor, h_pass0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = u_cur.dtype
        lam_eff = F.relu(torch.sigmoid(self.logit).to(orig_dtype) - 0.0025)
        sh = u_cur.shape[:-1] + (self.n_heads, self.head_dim)
        out = ((1.0 - lam_eff) * u_cur.view(sh) + lam_eff * h_pass0.view(sh)).reshape_as(u_cur)
        return out.to(orig_dtype), lam_eff.mean().float()


class L2SPFP32MasterAdamW(torch.optim.Optimizer):
    """FP32 Master-Weight AdamW with Pretrained-Prior `L2-SP` (`||W - W_0||^2`) and EMA."""

    def __init__(
        self,
        params,
        lr: float = 2e-5,
        betas: Tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        ema_decay: float = 0.996,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.ema_decay = ema_decay
        self._in_ema_mode = False

        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                st["step"] = 0
                mf = p.detach().float().clone()
                st["master_p"] = None if p.dtype == torch.float32 else mf
                st["w0_gpu"] = mf.clone()
                st["ema_p"] = mf.clone()
                st["exp_avg"] = torch.zeros_like(mf)
                st["exp_avg_sq"] = torch.zeros_like(mf)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            use_l2sp = group.get("l2sp", False)
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad_f = p.grad.detach().float()
                st = self.state[p]
                st["step"] += 1
                t = st["step"]
                target = p.data if st["master_p"] is None else st["master_p"]
                if wd > 0.0:
                    if use_l2sp:
                        target.sub_(target - st["w0_gpu"], alpha=lr * wd)
                    else:
                        target.mul_(1.0 - lr * wd)
                exp_avg, exp_avg_sq = st["exp_avg"], st["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(grad_f, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad_f, grad_f, value=1.0 - beta2)
                bc1 = 1.0 - (beta1**t)
                bc2 = 1.0 - (beta2**t)
                denom = (exp_avg_sq.sqrt() / (bc2**0.5)).add_(eps)
                target.addcdiv_(exp_avg, denom, value=-lr / bc1)
                st["ema_p"].mul_(self.ema_decay).add_(target, alpha=1.0 - self.ema_decay)
                if st["master_p"] is not None:
                    p.data.copy_(target.to(p.dtype))
        return loss

    @torch.no_grad()
    def swap_to_ema_weights(self) -> None:
        if self._in_ema_mode:
            return
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                if st["master_p"] is None:
                    st["live_fp32_backup"] = p.data.clone()
                p.data.copy_(st["ema_p"].to(p.dtype))
        self._in_ema_mode = True

    @torch.no_grad()
    def restore_live_weights(self) -> None:
        if not self._in_ema_mode:
            return
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                if st["master_p"] is not None:
                    p.data.copy_(st["master_p"].to(p.dtype))
                else:
                    p.data.copy_(st.pop("live_fp32_backup"))
        self._in_ema_mode = False

    @torch.no_grad()
    def compute_fp32_movement_stats(self) -> Dict[str, float]:
        bb_d2, bb_b2, dl_d2, dl_n = 0.0, 0.0, 0.0, 0
        for group in self.param_groups:
            gname = group.get("group_name", "backbone")
            for p in group["params"]:
                st = self.state[p]
                m = p.detach().float() if st["master_p"] is None else st["master_p"]
                diff = m - st["w0_gpu"]
                d2 = float((diff * diff).sum().item())
                if gname == "dca_loop":
                    dl_d2 += d2
                    dl_n += diff.numel()
                else:
                    bb_d2 += d2
                    bb_b2 += float((st["w0_gpu"] * st["w0_gpu"]).sum().item())
        return {
            "backbone_fp32_rel_delta_pct": 100.0 * ((bb_d2**0.5) / max(1e-8, bb_b2**0.5)),
            "dca_loop_fp32_rms_delta": (dl_d2 / max(1, dl_n)) ** 0.5,
        }


def split_long_waveform_at_energy_valleys(
    wav: np.ndarray,
    sr: int = 16000,
    max_sec: float = 29.0,
    min_search_sec: float = 22.0,
) -> List[np.ndarray]:
    """Splits `>30s` waveforms cleanly at low-energy `100ms` speech pauses in `[22s, 29s]`."""
    max_s = int(sr * 30.0)
    if len(wav) <= max_s:
        return [wav]
    chunks: List[np.ndarray] = []
    pos = 0
    win = int(0.10 * sr)
    hop = int(0.025 * sr)
    while pos < len(wav):
        rem = len(wav) - pos
        if rem <= max_s:
            chunks.append(wav[pos:])
            break
        s0 = pos + int(min_search_sec * sr)
        s1 = min(len(wav) - win, pos + int(max_sec * sr))
        best_cut = pos + int(max_sec * sr)
        if s1 > s0 + win:
            seg = wav[s0 : s1 + win]
            sq = seg * seg
            csum = np.concatenate([[0.0], np.cumsum(sq, dtype=np.float64)])
            starts = np.arange(0, len(seg) - win + 1, hop)
            energies = csum[starts + win] - csum[starts]
            best_cut = s0 + int(starts[int(np.argmin(energies))]) + (win // 2)
        chunks.append(wav[pos:best_cut])
        pos = best_cut
    return [c for c in chunks if len(c) >= int(0.15 * sr)]
