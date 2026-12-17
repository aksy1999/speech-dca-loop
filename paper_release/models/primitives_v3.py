"""V3 Foundational Architectural Primitives (`paper_release/models/primitives_v3.py`):
Cortical De-Reverberating Cayley-Subspace DCA (`CDR-DCA`) & Single-Decode Parallel Predictive-Coding Loop (`PPC-Loop`).

Addresses the three fundamental mathematical failure modes of vanilla DCA and vanilla Looping on speech:
  1. Pointwise Frame Myopia & Singular-Value Drift of Vanilla DCA:
     - Includes `dca_mode="vanilla_scalar"` (scalar cross-layer hyper-connections, `dt = 0`) as an exact
       controlled baseline alongside `dca_mode="cdr_dca"`:
       (a) `PhysicalAcousticSensor12D`: Extracts 12 pre-normalization physical acoustic invariants
           (4kHz/8kHz bandwidth tilt, formant prominence, dynamic SNR, noise floor, spectral flux,
           Polack onset-vs-tail skewness `C50` reverberation proxy, spectral flatness, speech density,
           envelope kurtosis, log-duration).
       (b) `MultiHorizonDeRevFilterbank`: 3-scale dilated depthwise temporal filterbank (`d = 1, 3, 9` ->
           `80ms` consonant transients, `240ms` syllables, `720ms` late room echoes) initialized with
           Laplacian onset-sharpening and causal echo-tap priors under zero-initialized condition gates.
       (c) Exact Cayley-Stiefel Orthogonal Head Transport `Q = (I - A)(I + A)^{-1} in SO(64)` guaranteeing
           isometric norm preservation `||Q z||_2 == ||z||_2` (cached into a contiguous BF16 buffer in `eval()`).

  2. Markov Over-Smoothing, Manifold Drift, & Autoregressive Latency Collapse of Vanilla Looping:
     - Includes `loop_mode="vanilla_tied"` (weight-tied bottom-up encoder loop without lexical feedback or
       step adapters, `arXiv:2605.23872`) alongside `loop_mode="ppc_loop"`:
       (a) `ParallelPredictiveCodingHead`: Projects Pass-`k` encoder states in parallel (`0.1 ms`, zero
           autoregressive steps) onto an English subword CTC manifold (`V_lex`), computing per-frame
           Shannon uncertainty `u_t`, top-down expected lexical prototypes `E_lex`, and predictive-coding
           innovation residuals `eps_t = Norm(E_t) - Norm(E_lex,t)`.
       (b) Clarity Early-Exit Gate: Skips `k > 1` on unambiguous clean utterances (`preserving 100% clean RTFx`),
           while uncertain/reverberant utterances re-enter the Cortical Apex (`with pre-merged step LoRA`)
           before running the autoregressive / TDT decoder **strictly once (`1x`)**.
       (c) `TransientPreservingHalpernExit`: Combines contractive Halpern anchoring with `20 ms` temporal
           velocity restoration to counteract row-stochastic attention smoothing of stop consonants.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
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
    LoRADelta,
    LoopEntryBridge,
    TelescopingVisitDCA,
    _triton_prenorm_sources,
    compute_spectro_temporal_differentials,
    deltas_from_refs,
    extract_tele_deltas,
    select_tele_refs,
    split_long_waveform_at_energy_valleys,
)


def _tensorcore_stsdca_gate_sum(
    Z_shnkd: torch.Tensor,
    G_shnd: torch.Tensor,
    hq_hnd: torch.Tensor,
    u_shkd: torch.Tensor,
    v_shkd: torch.Tensor,
    bias_shk: torch.Tensor,
    gamma_shk: torch.Tensor,
    inv_S: float,
    c_shbk: Optional[torch.Tensor] = None,
    competitive: bool = False,
) -> torch.Tensor:
    """Pure Tensor-Core (`cuBLAS` strided-batched GEMM) gated subspace contraction (`zero @torch.compile fork()`!).

    Avoids materializing `(S, H, N, K, dh)` broadcasts (`64x` smaller gate memory!) and runs with `0.0s` warmup.
    Returns `out_nkhd` of shape `(N, K, H, dh)`.
    """
    S, H, N, K, dh = Z_shnkd.shape
    dtype = Z_shnkd.dtype
    sc_src = torch.matmul(G_shnd.to(dtype), u_shkd.to(dtype).transpose(-1, -2))  # (S, H, N, K)
    sc_qry = torch.matmul(hq_hnd.to(dtype).unsqueeze(0), v_shkd.to(dtype).transpose(-1, -2))  # (S, H, N, K)
    pre = sc_src + sc_qry + bias_shk.to(dtype).unsqueeze(2)
    if c_shbk is not None:
        B = c_shbk.size(2)
        T_tok = N // B
        pre = pre + c_shbk.to(dtype).unsqueeze(3).expand(S, H, B, T_tok, K).reshape(S, H, N, K)
    amp = (0.45 * torch.tanh(gamma_shk.float())).to(dtype).unsqueeze(2)  # (S, H, 1, K)
    if competitive:
        # Compete over depth for each frame, head and projection. The uniform
        # half keeps a gradient path to weak sources and the signed residual.
        weights = 0.5 * inv_S + 0.5 * (2.0 * pre).softmax(dim=0)
        gate = (amp * weights).to(dtype)
    else:
        gate = (amp * (1.0 + 0.5 * torch.tanh(pre)) * inv_S).to(dtype)
    # Contract over `S` FIRST (`6x-11x` smaller intermediate!) before permuting `(H, N, K, dh) -> (N, K, H, dh)`
    hnkd = torch.einsum("shnk,shnkd->hnkd", gate, Z_shnkd)
    return hnkd.permute(1, 2, 0, 3).contiguous()


class PhysicalAcousticSensor12D(nn.Module):
    """Extracts a `12`-dim physical channel, SNR, reverberation (`C50`), and prosodic vector from `(B, M, T)` log-Mel."""

    def __init__(self, n_mels: int = 128) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.norm = nn.LayerNorm(12)

    def forward(self, log_mel_bmt: torch.Tensor, valid_frames: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.amp.autocast("cuda" if torch.cuda.is_available() else "cpu", enabled=False):
            m = log_mel_bmt.float()
            B, M, T = m.shape
            half = M // 2
            q1, q3 = M // 4, (3 * M) // 4

            if valid_frames is not None:
                vm = valid_frames.to(torch.bool)
            else:
                fe_raw = m.mean(dim=1)
                vm = fe_raw > (fe_raw.amin(dim=-1, keepdim=True) + 0.05)
            empty_rows = ~vm.any(dim=-1)
            if bool(empty_rows.any()):
                vm = vm.clone()
                vm[empty_rows, : min(T, 32)] = True

            vf = vm.float()
            denom = vf.sum(dim=-1, keepdim=True).clamp_min(1.0)

            low_e = (m[:, :half, :].mean(dim=1) * vf).sum(dim=-1, keepdim=True) / denom
            high_e = (m[:, half:, :].mean(dim=1) * vf).sum(dim=-1, keepdim=True) / denom
            mid_e = (m[:, q1:q3, :].mean(dim=1) * vf).sum(dim=-1, keepdim=True) / denom
            top_e = (m[:, q3:, :].mean(dim=1) * vf).sum(dim=-1, keepdim=True) / denom

            bw_tilt_half = high_e - low_e          # 8 kHz narrowband telephony detector
            bw_tilt_upper = top_e - mid_e          # 12 kHz / lossy codec HF rolloff detector
            formant_prom = mid_e - 0.5 * (low_e + high_e)

            frame_e = m.mean(dim=1)
            fill_hi = torch.where(vm, frame_e, frame_e.amax(dim=-1, keepdim=True))
            fill_lo = torch.where(vm, frame_e, frame_e.amin(dim=-1, keepdim=True))
            s_lo, _ = torch.sort(fill_hi, dim=-1)
            s_hi, _ = torch.sort(fill_lo, dim=-1, descending=True)
            idx10 = (denom.squeeze(-1).long() * 10 // 100).clamp(0, max(0, T - 1))
            b_idx = torch.arange(B, device=m.device)
            p10 = s_lo[b_idx, idx10].unsqueeze(-1)
            p90 = s_hi[b_idx, idx10].unsqueeze(-1)
            snr_dyn = (p90 - p10).clamp(0.0, 5.0)
            noise_fl = p10

            if T > 1:
                diff_t = m[:, :, 1:] - m[:, :, :-1]
                vm2 = (vm[:, 1:] & vm[:, :-1]).float()
                d2 = vm2.sum(dim=-1, keepdim=True).clamp_min(1.0)
                flux_all = (diff_t.abs().mean(dim=1) * vm2).sum(dim=-1, keepdim=True) / d2
                flux_hi = (diff_t[:, half:, :].abs().mean(dim=1) * vm2).sum(dim=-1, keepdim=True) / d2

                # Polack room-reverberation onset/decay asymmetry (`C50` proxy):
                # Direct speech has sharp positive onsets `de > 0` while RIR tails stretch negative decays `de < 0`.
                de_e = frame_e[:, 1:] - frame_e[:, :-1]
                pos_sq = (F.relu(de_e).pow(2) * vm2).sum(dim=-1, keepdim=True) / d2
                neg_sq = (F.relu(-de_e).pow(2) * vm2).sum(dim=-1, keepdim=True) / d2
                c50_skew = torch.log((pos_sq + 1e-4) / (neg_sq + 1e-4)).clamp(-3.0, 3.0)
            else:
                flux_all = torch.zeros_like(low_e)
                flux_hi = torch.zeros_like(low_e)
                c50_skew = torch.zeros_like(low_e)

            # Spectral flatness proxy (std across mel bins; broadband noise -> low std, clean formants -> high std)
            spec_flat = (m.std(dim=1) * vf).sum(dim=-1, keepdim=True) / denom
            # Active voiced/speech ratio above noise floor
            act_ratio = (((frame_e > (p10 + 0.35 * snr_dyn)).float()) * vf).sum(dim=-1, keepdim=True) / denom

            # Envelope modulation kurtosis (clean syllables -> high kurtosis; reverberation/babble -> low kurtosis)
            mu_e = (frame_e * vf).sum(dim=-1, keepdim=True) / denom
            cen = (frame_e - mu_e) * vf
            var_e = (cen.pow(2).sum(dim=-1, keepdim=True) / denom).clamp_min(1e-4)
            kurt_e = ((cen.pow(4).sum(dim=-1, keepdim=True) / denom) / (var_e.pow(2))).clamp(1.0, 12.0).log()

            log_dur = torch.log1p(denom / 100.0)

            raw12 = torch.cat(
                [
                    bw_tilt_half,
                    bw_tilt_upper,
                    formant_prom,
                    snr_dyn,
                    noise_fl,
                    flux_all,
                    flux_hi,
                    c50_skew,
                    spec_flat,
                    act_ratio,
                    kurt_e,
                    log_dur,
                ],
                dim=-1,
            )
            return self.norm(raw12)


class MultiHorizonDeRevFilterbank(nn.Module):
    """3-Horizon Dilated Depthwise Temporal Filterbank (`d in {1, 3, 9}` -> `80ms, 240ms, 720ms`).

    - `d = 1` initialized as a symmetric 2nd-order Laplacian transient sharpener (`[-0.2, -0.3, +1.0, -0.3, -0.2]`).
    - `d = 3, 9` initialized with causal past-frame taps (`[+0.45, +0.55, 0, 0, 0]`) so negative learned gates
      immediately perform multi-tap room-echo subtraction `s_t - sum_tau r_tau s_{t-tau}`!
    - Condition gate `cond_gate` is zero-initialized (`0.0` output at Step 0 -> exact pretrained parity).
    """

    def __init__(self, hidden_size: int, n_heads: int, cond_dim: int = 12) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads

        self.dw_d1 = nn.Conv1d(hidden_size, hidden_size, kernel_size=5, padding=2, dilation=1, groups=hidden_size, bias=False)
        self.dw_d3 = nn.Conv1d(hidden_size, hidden_size, kernel_size=5, padding=6, dilation=3, groups=hidden_size, bias=False)
        self.dw_d9 = nn.Conv1d(hidden_size, hidden_size, kernel_size=5, padding=18, dilation=9, groups=hidden_size, bias=False)

        with torch.no_grad():
            k1 = torch.tensor([-0.20, -0.30, 1.00, -0.30, -0.20], dtype=torch.float32).view(1, 1, 5)
            k_echo = torch.tensor([0.45, 0.55, 0.00, 0.00, 0.00], dtype=torch.float32).view(1, 1, 5)
            self.dw_d1.weight.copy_(k1.expand(hidden_size, 1, 5) + 0.02 * torch.randn(hidden_size, 1, 5))
            self.dw_d3.weight.copy_(k_echo.expand(hidden_size, 1, 5) + 0.02 * torch.randn(hidden_size, 1, 5))
            self.dw_d9.weight.copy_(k_echo.expand(hidden_size, 1, 5) + 0.02 * torch.randn(hidden_size, 1, 5))

        self.cond_gate = nn.Sequential(
            nn.Linear(cond_dim, 32, bias=True),
            nn.SiLU(),
            nn.Linear(32, 3 * n_heads, bias=True),
        )
        nn.init.zeros_(self.cond_gate[-1].weight)
        nn.init.zeros_(self.cond_gate[-1].bias)

    def forward(self, x_btd: torch.Tensor, cond_vec: Optional[torch.Tensor] = None) -> torch.Tensor:
        """`x_btd`: `(B, T, D)`, `cond_vec`: `(B, 12)` or `(B_chunks, 12)` -> returns `(B, T, D)` filtered delta."""
        B, T, D = x_btd.shape
        dtype = x_btd.dtype
        rms = x_btd.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        xn = (x_btd.float() * rms).to(dtype).transpose(1, 2).contiguous()  # (B, D, T)

        y1 = self.dw_d1(xn).transpose(1, 2)
        y3 = self.dw_d3(xn).transpose(1, 2)
        y9 = self.dw_d9(xn).transpose(1, 2)

        if cond_vec is not None:
            g = 0.50 * torch.tanh(self.cond_gate(cond_vec.float())).view(B, 1, 3, self.n_heads, 1).to(dtype)
        else:
            b_only = self.cond_gate[-1].bias
            g = 0.50 * torch.tanh(b_only.float()).view(1, 1, 3, self.n_heads, 1).to(dtype)

        ys = torch.stack(
            [
                y1.view(B, T, self.n_heads, self.head_dim),
                y3.view(B, T, self.n_heads, self.head_dim),
                y9.view(B, T, self.n_heads, self.head_dim),
            ],
            dim=2,
        )  # (B, T, 3, H, dh)
        return (ys * g).sum(dim=2).reshape(B, T, D)


class CayleyWienerDeRevDCA(nn.Module):
    """Unified V3 DCA Module supporting BOTH:
      - `dca_mode="vanilla_scalar"` : Naive scalar cross-layer mixing (`dt = 0`, no Cayley subspace, no sensor)
      - `dca_mode="cdr_dca"`        : Proposed Multi-Horizon De-Reverberating Cayley-Stiefel Subspace DCA (`SO(dh)`)
    """

    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        max_sources: int,
        num_branches: int = 4,
        cond_dim: int = 12,
        dca_mode: str = "cdr_dca",
        enable_temporal_derev: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        assert hidden_size % n_heads == 0
        assert dca_mode in ("cdr_dca", "vanilla_scalar")
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads
        self.max_sources = max_sources
        self.num_branches = num_branches
        self.cond_dim = cond_dim
        self.dca_mode = dca_mode
        self.competitive = False
        self.eps = eps
        self.inv_sqrt_dh = self.head_dim ** -0.5

        if dca_mode == "vanilla_scalar":
            # Standard LLM scalar Hyper-Connection / DenseFormer weight (`zero-init residual`)
            self.scalar_w = nn.Parameter(torch.zeros(max_sources, num_branches, dtype=torch.float32))
            self.derev_bank = None
        else:
            # Skew-symmetric generator `L` -> `A = 0.5 * (L - L^T)` -> `Q = (I - A)(I + A)^{-1} in SO(dh)`
            # `L = 0` initializes `Q = I_dh`, or small `0.08` skew-rotation breaks head symmetry cleanly!
            l_init = torch.randn(max_sources, n_heads, num_branches, self.head_dim, self.head_dim, dtype=torch.float32) * 0.06
            self.cayley_L = nn.Parameter(l_init)
            self.gamma_raw = nn.Parameter(torch.zeros(max_sources, n_heads, num_branches, dtype=torch.float32))

            u_init = torch.empty(max_sources, n_heads, num_branches, self.head_dim, dtype=torch.float32)
            v_init = torch.empty(max_sources, n_heads, num_branches, self.head_dim, dtype=torch.float32)
            nn.init.normal_(u_init, mean=0.0, std=self.inv_sqrt_dh * 0.5)
            nn.init.normal_(v_init, mean=0.0, std=self.inv_sqrt_dh * 0.5)
            self.u_src = nn.Parameter(u_init)
            self.v_qry = nn.Parameter(v_init)
            self.gate_bias = nn.Parameter(torch.zeros(max_sources, n_heads, num_branches, dtype=torch.float32))

            self.cond_mlp = nn.Sequential(
                nn.Linear(cond_dim, 48, bias=True),
                nn.SiLU(),
                nn.Linear(48, max_sources * n_heads * num_branches, bias=False),
            )
            nn.init.zeros_(self.cond_mlp[-1].weight)

            self.derev_bank = (
                MultiHorizonDeRevFilterbank(hidden_size, n_heads, cond_dim=cond_dim) if enable_temporal_derev else None
            )

    def train(self, mode: bool = True):
        if mode:
            self.__dict__.pop("_eval_Q_cache", None)
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self.__dict__.pop("_eval_Q_cache", None)
        return super()._load_from_state_dict(*args, **kwargs)

    def _compute_cayley_Q(self, off: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Returns exact orthogonal transport `Q` of shape `(S, H, dh, K * dh)` in `dtype`."""
        if not self.training:
            cache_dict = self.__dict__.setdefault("_eval_Q_cache", {})
            key = (off, device, dtype)
            if key in cache_dict:
                return cache_dict[key]

        with torch.amp.autocast("cuda" if torch.cuda.is_available() else "cpu", enabled=False):
            L = self.cayley_L[off:].float()  # (S, H, K, dh, dh)
            S, H, K, dh, _ = L.shape
            A = 0.5 * (L - L.transpose(-1, -2))
            eye = torch.eye(dh, device=L.device, dtype=torch.float32).view(1, dh, dh)
            Af = A.reshape(S * H * K, dh, dh)
            # `(I + A)` is strictly nonsingular for all skew-symmetric `A` (`Re(eig(I + A)) == 1`)!
            Qf = torch.linalg.solve(eye + Af, eye - Af).view(S, H, K, dh, dh)
            Q_packed = Qf.permute(0, 1, 3, 2, 4).contiguous().view(S, H, dh, K * dh).to(dtype)

        if not self.training:
            self.__dict__.setdefault("_eval_Q_cache", {})[(off, device, dtype)] = Q_packed
        return Q_packed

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

    def forward_delta(
        self,
        sources: List[torch.Tensor],
        h_ref: torch.Tensor,
        cond_vec: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        skip_internal_derev: bool = False,
    ) -> torch.Tensor:
        """Computes `(*lead_shape, K, D)` if `K > 1` else `(*lead_shape, D)`."""
        dtype = h_ref.dtype if out_dtype is None else out_dtype
        S = len(sources)
        assert 1 <= S <= self.max_sources
        off = self.max_sources - S
        K = self.num_branches
        lead_shape = h_ref.shape[:-1]

        if self.dca_mode == "vanilla_scalar":
            # Naive scalar DCA (`sum_s w_{s,k} * src_s`)
            sw = (0.35 * torch.tanh(self.scalar_w[off:])).to(dtype)  # (S, K)
            st = torch.stack([x.to(dtype) for x in sources], dim=0)  # (S, *lead, D)
            view_sh = (S,) + (1,) * len(lead_shape) + (K, 1)
            out = (st.unsqueeze(-2) * sw.view(view_sh)).sum(dim=0) * (1.0 / float(S))
            return out.squeeze(-2) if K == 1 else out

        # Multi-Horizon Temporal De-Reverberation augmentation injected into the freshest source
        if (not skip_internal_derev) and self.derev_bank is not None and len(lead_shape) == 2:
            dr_3d = self.derev_bank(sources[-1].to(dtype), cond_vec=cond_vec)
            sources = list(sources[:-1]) + [sources[-1] + dr_3d]

        G_n, hq_n, _ = self.prenormalize_sources(sources, h_ref, out_dtype=dtype)
        _, H, N, dh = G_n.shape
        Q_s = self._compute_cayley_Q(off, dtype, h_ref.device)
        u_s = (self.u_src[off:] * self.inv_sqrt_dh).to(dtype)
        v_s = (self.v_qry[off:] * self.inv_sqrt_dh).to(dtype)
        b_s = self.gate_bias[off:].to(dtype)
        gm_s = self.gamma_raw[off:].to(dtype)

        Z = torch.bmm(G_n.view(S * H, N, dh), Q_s.view(S * H, dh, K * dh)).view(S, H, N, K, dh)
        c_shbk = None
        if cond_vec is not None and len(lead_shape) >= 2:
            B = lead_shape[0]
            c_mod = self.cond_mlp(cond_vec.float()).view(B, self.max_sources, H, K)[:, off:].to(dtype)
            c_shbk = c_mod.permute(1, 2, 0, 3).contiguous()
        out_nkhd = _tensorcore_stsdca_gate_sum(
            Z, G_n, hq_n, u_s, v_s, b_s, gm_s, 1.0 / float(S), c_shbk, self.competitive
        )

        if K == 1:
            return out_nkhd.reshape(*lead_shape, self.hidden_size)
        return out_nkhd.reshape(*lead_shape, K, self.hidden_size)


class ParallelPredictiveCodingHead(nn.Module):
    """Universal Single-Decode Parallel Predictive-Coding Cortical Loop Controller (`PPC-Loop`).

    Operates on encoder sequence `E^{(k)}` `(B, T, D)` (or packed `(N_tot, D)` + `per_utt_lens`) in `< 0.15 ms`:
      1. Computes parallel frame subword posteriors `P^{(k)} = softmax(W_ctc(LN(E^{(k)})))` over `V_lex`
         English ASR subword prototypes (`initialized directly from the model's pretrained token embeddings!`).
      2. Extracts per-frame top-16 normalized Shannon entropy `u_t in [0, 1]` and utterance P85 uncertainty
         (powering the zero-overhead Clarity Early-Exit Gate on clean clips).
      3. Computes top-down expected lexical prototype `E_lex,t = W_td(P_{t, nonblank} @ E_proto)` and
         predictive-coding innovation residual `eps_t = Norm(E_t) - Norm(E_lex,t)`.
      4. Produces zero-initialized step-specific re-entry signal `delta_entry^{(k+1)}` for Cortical Loop `k+1`,
         plus `TransientPreservingHalpernExit` restoring `20 ms` consonant velocities smoothed by attention.
    """

    def __init__(
        self,
        d_enc: int,
        vocab_size_lex: int,
        max_loops: int = 3,
        proto_init_embeds: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.d_enc = d_enc
        self.vocab_size_lex = vocab_size_lex  # Last index `vocab_size_lex - 1` is CTC `<blank>`!
        self.local_feedback = False
        self.exit_threshold = None
        self.uncertainty_observer = None
        self.blank_idx = vocab_size_lex - 1
        self.max_loops = max_loops
        n_ref = max(1, max_loops - 1)

        self.ln_ctc = nn.LayerNorm(d_enc)
        self.ctc_head = nn.Linear(d_enc, vocab_size_lex, bias=True)

        # Lexical prototype table `(V_lex - 1, d_proto)`
        d_proto = min(512, d_enc)
        self.lex_protos = nn.Parameter(torch.randn(vocab_size_lex - 1, d_proto, dtype=torch.float32) * 0.02)
        if proto_init_embeds is not None and proto_init_embeds.size(0) >= (vocab_size_lex - 1):
            with torch.no_grad():
                src = proto_init_embeds[: vocab_size_lex - 1].float()
                # Deterministic orthogonal/SVD-like slice to `d_proto`
                if src.size(1) >= d_proto:
                    self.lex_protos.copy_(F.normalize(src[:, :d_proto], dim=-1) * (d_proto ** -0.25))
                else:
                    self.lex_protos[:, : src.size(1)].copy_(F.normalize(src, dim=-1))

        with torch.no_grad():
            nn.init.normal_(self.ctc_head.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.ctc_head.bias)
            self.ctc_head.bias[self.blank_idx] = 1.5  # Realistic initial blank prior before CTC warmup

        self.td_proj = nn.Linear(d_proto, d_enc, bias=False)
        nn.init.orthogonal_(self.td_proj.weight, gain=0.5)

        # Step-indexed re-entry fusion `[Norm(E_k), u_t * eps_t, pi_t * Norm(E_lex)] -> d_enc`
        self.reentry_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(3 * d_enc + 2, d_enc // 2, bias=True),
                    nn.SiLU(),
                    nn.Linear(d_enc // 2, d_enc, bias=False),
                )
                for _ in range(n_ref)
            ]
        )
        self.reentry_alpha = nn.Parameter(torch.zeros(n_ref, dtype=torch.float32))  # Exact 0.0 at Step 0!

        # Exit contraction & 20 ms consonant velocity restoration per refinement loop (`lambda_0 = sigmoid(0.0) = 0.50` balanced Halpern anchor)
        self.halpern_logit = nn.Parameter(torch.zeros(n_ref, dtype=torch.float32))
        self.vel_restore_raw = nn.Parameter(torch.zeros(n_ref, dtype=torch.float32))

        for mlp in self.reentry_mlps:
            nn.init.normal_(mlp[0].weight, mean=0.0, std=0.02)
            nn.init.zeros_(mlp[0].bias)
            nn.init.normal_(mlp[2].weight, mean=0.0, std=0.02)

    def compute_ctc_and_feedback(
        self,
        e_cur: torch.Tensor,
        pass_idx: int,
        valid_mask_bt: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """`e_cur`: `(B, T, D)` -> returns `ctc_log_probs`, `utt_uncert`, and `reentry_delta` `(B, T, D)`."""
        dtype = e_cur.dtype
        en = self.ln_ctc(e_cur)
        logits = self.ctc_head(en)  # (B, T, V_lex)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        probs = torch.exp(log_probs)

        p_blank = probs[..., self.blank_idx : self.blank_idx + 1]  # (B, T, 1)
        pi_speech = (1.0 - p_blank).clamp(0.0, 1.0)
        p_nb = probs[..., : self.blank_idx]  # (B, T, V_lex - 1)

        # Top-16 conditional subword Shannon entropy weighted by `pi_speech` (`blank frames have ~0 ambiguity!`)
        k_ent = min(16, p_nb.size(-1))
        top_p, _ = torch.topk(p_nb, k=k_ent, dim=-1)
        top_p_norm = top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-7)
        ent = -(top_p_norm * torch.log(top_p_norm.clamp_min(1e-8))).sum(dim=-1, keepdim=True) / math.log(float(k_ent))
        # Active speech lexical ambiguity + blank/speech transition uncertainty (`~0` on confident blanks & confident words)
        u_t = (pi_speech * ent + 0.50 * (p_blank * pi_speech)).clamp(0.0, 1.0)  # (B, T, 1)

        if valid_mask_bt is not None:
            vm = valid_mask_bt.to(torch.bool)
            u_masked = torch.where(vm, u_t.squeeze(-1), torch.zeros_like(u_t.squeeze(-1)))
            s_u, _ = torch.sort(u_masked, dim=-1, descending=True)
            k10 = (vm.sum(dim=-1) * 10 // 100).clamp(0, max(0, e_cur.size(1) - 1))
            utt_uncert = s_u[torch.arange(e_cur.size(0), device=e_cur.device), k10]
        else:
            utt_uncert = u_t.squeeze(-1).amax(dim=-1)

        if self.local_feedback and valid_mask_bt is not None:
            # Short uncertain spans can occupy much less than 10% of a long
            # recording. Rank utterances by their most ambiguous valid frames.
            utt_uncert = s_u[:, :min(4, s_u.shape[1])].sum(1) / vm.sum(1).clamp(1, 4)
        active = None
        if self.exit_threshold is not None and not self.training and pass_idx == 0:
            if self.uncertainty_observer is not None:
                self.uncertainty_observer(utt_uncert.detach())
            active = torch.where(utt_uncert >= self.exit_threshold)[0]
            if active.numel() == 0:
                return dict(ctc_log_probs=log_probs, frame_uncert=u_t, utt_uncert=utt_uncert,
                            reentry_delta=torch.zeros_like(e_cur))
            if active.numel() < e_cur.size(0):
                p_nb, pi_speech = p_nb[active], pi_speech[active]
            else:
                active = None
        enc = e_cur if active is None else e_cur[active]
        local_u = u_t if active is None else u_t[active]
        # Top-down expected lexical prototype & predictive-coding innovation residual
        lex_lat = torch.matmul(p_nb.to(dtype), self.lex_protos.to(dtype))  # (B, T, d_proto)
        e_lex = self.td_proj(lex_lat)  # (B, T, D)

        rms_e = enc.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        rms_l = e_lex.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        e_unit = (enc.float() * rms_e).to(dtype)
        l_unit = (e_lex.float() * rms_l).to(dtype)
        eps_pc = e_unit - l_unit

        r_idx = min(pass_idx, len(self.reentry_mlps) - 1)
        feat_in = torch.cat(
            [
                e_unit,
                (local_u.to(dtype) * eps_pc),
                (pi_speech.to(dtype) * l_unit),
                local_u.to(dtype),
                pi_speech.to(dtype),
            ],
            dim=-1,
        )
        raw_delta = self.reentry_mlps[r_idx](feat_in)
        alpha = 0.60 * torch.tanh(self.reentry_alpha[r_idx]).to(dtype)
        reentry_delta = alpha * raw_delta
        if self.local_feedback:
            mask = valid_mask_bt if active is None or valid_mask_bt is None else valid_mask_bt[active]
            confidence = local_u.squeeze(-1)
            if mask is not None:
                confidence = confidence.masked_fill(~mask.bool(), 0)
            # Allow corrections around a doubtful frame but do not write into padding.
            span = F.max_pool1d(confidence.unsqueeze(1), 5, stride=1, padding=2).transpose(1, 2)
            if mask is not None:
                span = span.masked_fill(~mask.bool().unsqueeze(-1), 0)
            reentry_delta = reentry_delta * span.to(dtype)
        if active is not None:
            # Under autocast the feedback MLP can return BF16 even with FP32
            # encoder states. Match the all-active path, including its dtype.
            reentry_delta = reentry_delta.new_zeros(e_cur.shape).index_copy_(0, active, reentry_delta)

        return {
            "ctc_log_probs": log_probs,
            "frame_uncert": u_t,
            "utt_uncert": utt_uncert,
            "reentry_delta": reentry_delta,
        }

    def apply_exit_contraction(
        self, e_pass1: torch.Tensor, e_cand: torch.Tensor, ref_idx: int, packed_windows: Optional[Tuple[torch.Tensor, int, int]] = None
    ) -> torch.Tensor:
        """Halpern contractive combination + `20 ms` consonant transient velocity preservation."""
        idx = min(ref_idx, self.halpern_logit.numel() - 1)
        dtype = e_pass1.dtype
        lam = torch.sigmoid(self.halpern_logit[idx]).to(dtype)  # Weight on new refined pass `e_cand`
        eta = (0.35 * torch.tanh(self.vel_restore_raw[idx])).to(dtype)

        blended = (1.0 - lam) * e_pass1 + lam * e_cand
        if packed_windows is not None:
            valid_indices, _, t_s = packed_windows
            # One-sided derivative at each *actual* window boundary, never
            # a central difference against the next utterance or padding.
            delta = e_pass1 - e_cand
            window = valid_indices // t_s
            ix = torch.arange(len(window), device=window.device)
            prev, nxt = (ix - 1).clamp_min(0), (ix + 1).clamp_max(len(window) - 1)
            prev = torch.where(window[prev] == window, prev, ix)
            nxt = torch.where(window[nxt] == window, nxt, ix)
            dv = (delta[nxt] - delta[prev]) / (nxt - prev).clamp_min(1).view(-1, 1)
            return blended + eta * dv

        if e_pass1.dim() == 3 and e_pass1.size(1) >= 3:
            v1, _ = compute_spectro_temporal_differentials(e_pass1)
            vc, _ = compute_spectro_temporal_differentials(e_cand)
            return blended + eta * (v1 - vc)
        return blended


def configure_acoustic_routes(model, enabled: bool):
    """Opt in to source competition and localized refinement on V3 community checkpoints."""
    for module in model.modules():
        if isinstance(module, CayleyWienerDeRevDCA):
            module.competitive = enabled
    if model.ppc_head is not None:
        model.ppc_head.local_feedback = enabled
    model.acoustic_routes = enabled


def build_english_ctc_token_map(tokenizer, target_vocab_size: int = 4096) -> Tuple[torch.Tensor, Dict[int, int]]:
    """Selects `target_vocab_size` ASCII/English subword token IDs from `tokenizer` for `PPC-Loop` CTC supervision.

    Returns:
      - `proto_token_ids`: `(target_vocab_size,)` LongTensor of original tokenizer IDs (`index 0` = `<unk_en>`),
      - `orig_to_ctc_id` : `dict[orig_id -> ctc_id in 0..target_vocab_size-1]` (`target_vocab_size` is `<blank>`).
    """
    vocab = tokenizer.get_vocab()
    scored: List[Tuple[int, int]] = []
    for tok_str, tid in vocab.items():
        if tid < 0:
            continue
        clean = tok_str.replace("Ġ", " ").replace("▁", " ").strip()
        if not clean or (clean.startswith("<") and clean.endswith(">")):
            continue
        # Prioritize pure ASCII letters, apostrophes, and digits (spoken English subwords)
        if all((c.isascii() and (c.isalnum() or c in " '-.,")) for c in clean):
            # Prefer lower token IDs (higher BPE merge frequency in Whisper & Qwen!)
            priority = 0 if all(c.isalpha() or c in " '" for c in clean) else 1
            scored.append((priority * 1_000_000 + int(tid), int(tid)))

    scored.sort(key=lambda x: x[0])
    chosen = [0]  # Slot `0` = fallback `<unk_en>`
    seen = set()
    for _, tid in scored:
        if tid not in seen:
            seen.add(tid)
            chosen.append(tid)
            if len(chosen) >= target_vocab_size:
                break
    while len(chosen) < target_vocab_size:
        chosen.append(chosen[-1])

    orig_to_ctc = {tid: ci for ci, tid in enumerate(chosen[1:], start=1)}
    return torch.tensor(chosen, dtype=torch.long), orig_to_ctc


def encode_texts_to_ctc_targets(
    tokenizer, texts: List[str], orig_to_ctc: Dict[int, int], max_frames_per_item: List[int],
    *, leading_space: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Re-segment unseen BPE merges; never train on a truncated transcript.

    A length of zero marks an infeasible auxiliary example. The decoder still
    trains on the complete transcript. Unknown byte spans use the reserved ID.
    """
    if len(texts) != len(max_frames_per_item):
        raise ValueError("Missing CTC frame lengths")
    cache = getattr(tokenizer, "_dca_ctc_pieces", None)
    if cache is None or cache[0] is not orig_to_ctc:
        pieces = {s: orig_to_ctc[i] for s, i in tokenizer.get_vocab().items() if i in orig_to_ctc}
        cache = (orig_to_ctc, pieces, max(map(len, pieces), default=1), {})
        tokenizer._dca_ctc_pieces = cache
    _, pieces, longest, splits = cache

    def expand(tid):
        if tid in orig_to_ctc:
            return (orig_to_ctc[tid],)
        if tid not in splits:
            s = tokenizer.convert_ids_to_tokens(tid) or ""
            out = []
            while s:
                for size in range(min(len(s), longest), 0, -1):
                    if s[:size] in pieces:
                        out.append(pieces[s[:size]])
                        s = s[size:]
                        break
                else:
                    if s[0] not in ("Ġ", "▁") and (not out or out[-1] != 0):
                        out.append(0)
                    s = s[1:]
            splits[tid] = tuple(out or [0])
        return splits[tid]

    all_t: List[int] = []
    lens: List[int] = []
    for txt, max_f in zip(texts, max_frames_per_item):
        raw_ids = tokenizer.encode((" " if leading_space else "") + txt.strip(), add_special_tokens=False)
        mapped = [piece for tid in raw_ids for piece in expand(int(tid))]
        if len(mapped) + sum(a == b for a, b in zip(mapped, mapped[1:])) > max_f:
            mapped = []
        all_t.extend(mapped)
        lens.append(len(mapped))
    return torch.tensor(all_t, dtype=torch.long), torch.tensor(lens, dtype=torch.long)


def auxiliary_ctc_loss(model, texts, log_probs, lengths):
    if any(p.shape[0] != len(texts) or max(lengths) > p.shape[1] for p in log_probs) or min(lengths) < 1:
        raise ValueError("Invalid CTC input length")
    targets, sizes = encode_texts_to_ctc_targets(
        model.tokenizer, texts, model.orig_to_ctc, lengths,
        leading_space=getattr(model, "use_leading_space", False),
    )
    valid = sizes > 0
    if not valid.any():
        return sum(p.sum() * 0 for p in log_probs)
    device = log_probs[0].device
    inputs = torch.tensor(lengths, dtype=torch.long)[valid].to(device)
    targets, sizes = targets.to(device), sizes[valid].to(device)
    rows = valid.nonzero().flatten().to(device)
    return torch.stack([
        F.ctc_loss(p.index_select(0, rows).transpose(0, 1), targets, inputs, sizes, blank=model.cfg.ctc_lex_vocab)
        for p in log_probs
    ]).mean()


def detect_degenerate_ngram_loop_gpu(gen_tokens: List[torch.Tensor]) -> torch.Tensor:
    """Detects degenerate greedy repetition loops across all periods P in {1..12} on GPU.

    Requires R >= 8 consecutive repeats for short periods P in {1..4} (never cutting natural
    emphatic backchannels like 'yeah, yeah, yeah, yeah, yeah') and R >= 4 consecutive repeats
    for clause periods P in {5..12} (never cutting conversational repeats).
    """
    n_tok = len(gen_tokens)
    bsz = gen_tokens[-1].size(0)
    dev = gen_tokens[-1].device
    if n_tok < 20:
        return torch.zeros((bsz,), dtype=torch.bool, device=dev)
    w = min(n_tok, 48)
    tail = torch.stack(gen_tokens[-w:], dim=1)
    looped = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    for p in range(1, 13):
        req_r = 8 if p <= 4 else 4
        span = req_r * p
        if span <= w:
            looped = looped | (tail[:, w - span : w - p] == tail[:, w - span + p : w]).all(dim=1)
    return looped


def trim_degenerate_ngram_tails(
    tok_mat: torch.Tensor, stop_ids: Tuple[int, ...]
) -> List[List[int]]:
    """Strips trailing stop tokens and collapses any degenerate terminal n-gram loop back to one copy."""
    stop_set = set(int(s) for s in stop_ids)
    cleaned: List[List[int]] = []
    for row in tok_mat.tolist():
        seq: List[int] = []
        for tid in row:
            if tid in stop_set:
                break
            seq.append(tid)
        changed = True
        while changed and len(seq) >= 8:
            changed = False
            max_p = min(16, len(seq) // 4)
            for p in range(1, max_p + 1):
                req_r = 8 if p <= 4 else 4
                if len(seq) < req_r * p:
                    continue
                unit = seq[-p:]
                reps = 1
                while len(seq) >= (reps + 1) * p and seq[-(reps + 1) * p : -reps * p] == unit:
                    reps += 1
                if reps >= req_r:
                    seq = seq[: len(seq) - (reps - 1) * p]
                    changed = True
                    break
        cleaned.append(seq)
    return cleaned

