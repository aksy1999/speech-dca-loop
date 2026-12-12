"""V2 FastConformer-TDT Model (`paper_release/models/parakeet_tdt_v2.py`):
SNR/Bandwidth-Conditioned `64x64 STS-DCA` + Multi-Pass Sequence-Level Bidirectional Draft Deliberation (`K = 1, 2, 3`)
+ GPU-Vectorized TDT Modified-ALSD Beam Search (`beam_size = 1` Greedy or `beam_size = 4` ALSD).

Supports `FluidVoice-Labs/fluid-speech-pro` (`0.63B` CC-BY-4.0) and `nvidia/parakeet-tdt-0.6b-v3` (`0.63B`)
across every row of the controlled reviewer ablation ladder:
  - `enable_stsdca=False, num_delib_loops=1` : Stage-0 Data-Only Reviewer Control (FastConformer LoRA, NO STS-DCA, NO Loop)
  - `enable_stsdca=True,  num_delib_loops=1` : Stage-1 Architecture (`1:1` SNR-Conditioned `64x64 STS-DCA` + 9-Band Readout)
  - `enable_stsdca=True,  num_delib_loops=2` : Stage-2 Loop 2 (`1:2` + Bidirectional Draft Cross-Attn Apex Loop + H-MCODE)
  - `enable_stsdca=True,  num_delib_loops=3` : Stage-2 Loop 3 (`1:3` + 2nd-Round Bidirectional Draft Apex Loop + H-MCODE)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from torch.utils.checkpoint import checkpoint as grad_ckpt
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, ParakeetForTDT
from transformers.models.parakeet.modeling_parakeet import ParakeetRNNTDecoderCache

from paper_release.utils.tdt_loss import apply_tdt_loss

from .primitives_v2 import (
    AcousticConditionExtractor,
    BidirectionalDraftCritiqueEncoder,
    ConditionedSubspaceTransportDCA,
    GatedDraftCrossAttention,
    HalpernAnchorDamper,
    HeadDisagreementODEGate,
    LoRADelta,
    LoopEntryBridge,
    TelescopingVisitDCA,
    compute_spectro_temporal_differentials,
    deltas_from_refs,
    lyapunov_trajectory_consensus,
    select_tele_refs,
    split_long_waveform_at_energy_valleys,
)

LOG_ZERO_GUARD_VALUE = float(2**-24)
EPSILON = 1e-5


@dataclass
class ParakeetTDTV2Config:
    base_model_id: str = "FluidVoice-Labs/fluid-speech-pro"
    d_model: int = 1024
    ffn_dim: int = 4096
    n_layers: int = 24
    n_attn_heads: int = 8
    n_subheads: int = 16  # 1024 // 16 = 64 -> exact 64x64 orthogonal subspace transport!
    dec_hidden_size: int = 640
    vocab_size: int = 8193
    blank_token_id: int = 8192
    pad_token_id: int = 2
    num_mel_bins: int = 128

    enable_stsdca: bool = True
    enable_snr_bandwidth_router: bool = True
    enc_milestones: Tuple[int, ...] = (3, 7, 11, 15, 19, 23)

    loop_start: int = 18
    loop_end: int = 24
    max_delib_loops: int = 3
    draft_critique_layers: int = 2
    lora_rank: int = 48
    lora_alpha: float = 48.0
    bridge_bottleneck: int = 512
    ode_bottleneck: int = 384

    conf_gate_pass2: float = 0.55
    conf_gate_pass3: float = 0.45
    critic_risk_weight: float = 0.35
    default_beam_size: int = 1

    @classmethod
    def from_pretrained_id(
        cls,
        base_model_id: str,
        enable_stsdca: bool = True,
        max_delib_loops: int = 3,
        lora_rank: int = 48,
        default_beam_size: int = 1,
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
    ) -> "ParakeetTDTV2Config":
        rcfg = AutoConfig.from_pretrained(base_model_id, cache_dir=cache_dir, token=hf_token)
        ec = getattr(rcfg, "encoder_config", rcfg)
        d_mod = int(ec.hidden_size)
        n_lay = int(ec.num_hidden_layers)
        n_sub = max(1, d_mod // 64) if (d_mod % 64 == 0) else int(ec.num_attention_heads)
        step = max(2, n_lay // 6)
        miles = tuple(sorted(set(list(range(step - 1, n_lay, step)) + [n_lay - 1])))
        l_start = max(4, n_lay - 6)
        return cls(
            base_model_id=base_model_id,
            d_model=d_mod,
            ffn_dim=int(ec.intermediate_size),
            n_layers=n_lay,
            n_attn_heads=int(ec.num_attention_heads),
            n_subheads=n_sub,
            dec_hidden_size=int(getattr(rcfg, "decoder_hidden_size", 640)),
            vocab_size=int(rcfg.vocab_size),
            blank_token_id=int(rcfg.blank_token_id),
            pad_token_id=int(getattr(rcfg, "pad_token_id", 2) or 2),
            num_mel_bins=int(getattr(ec, "num_mel_bins", 128)),
            enable_stsdca=enable_stsdca,
            enable_snr_bandwidth_router=enable_stsdca,
            enc_milestones=miles,
            loop_start=l_start,
            loop_end=n_lay,
            max_delib_loops=max_delib_loops,
            lora_rank=lora_rank,
            lora_alpha=float(lora_rank),
            default_beam_size=default_beam_size,
        )


class ParakeetBlockLoRAPackV2(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, rank: int = 48, alpha: float = 48.0) -> None:
        super().__init__()
        self.ff1_1 = LoRADelta(d_model, ffn_dim, rank, alpha, 0.0)
        self.ff1_2 = LoRADelta(ffn_dim, d_model, rank, alpha, 0.0)
        self.q = LoRADelta(d_model, d_model, rank, alpha, 0.0)
        self.k = LoRADelta(d_model, d_model, rank, alpha, 0.0)
        self.v = LoRADelta(d_model, d_model, rank, alpha, 0.0)
        self.o = LoRADelta(d_model, d_model, rank, alpha, 0.0)
        self.ff2_1 = LoRADelta(d_model, ffn_dim, rank, alpha, 0.0)
        self.ff2_2 = LoRADelta(ffn_dim, d_model, rank, alpha, 0.0)


class ParakeetDeliberationSTSDCAV2(nn.Module):
    """Unified V2 FastConformer-TDT Model (`Data-Only Control`, `1:1 STS-DCA`, `1:2/1:3 Deliberation`, `Beam-4 ALSD`)."""

    def __init__(
        self,
        cfg: ParakeetTDTV2Config,
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        local_dir = snapshot_download(
            cfg.base_model_id,
            cache_dir=cache_dir,
            token=hf_token,
            ignore_patterns=["*.nemo", "*.onnx*"],
        )
        self.processor = AutoProcessor.from_pretrained(local_dir, cache_dir=cache_dir, token=hf_token)
        self.tokenizer = AutoTokenizer.from_pretrained(local_dir, cache_dir=cache_dir, token=hf_token)
        self.parakeet = ParakeetForTDT.from_pretrained(local_dir, torch_dtype=torch.bfloat16)

        mel_f = torch.tensor(self.processor.feature_extractor.mel_filters, dtype=torch.float32)
        if mel_f.shape == (257, cfg.num_mel_bins):
            mel_f = mel_f.t().contiguous()
        self.register_buffer("mel_filters", mel_f.float().contiguous(), persistent=False)
        self.register_buffer("hann_400", torch.hann_window(400, periodic=False, dtype=torch.float32), persistent=False)
        self.register_buffer("durations_tbl", torch.tensor(self.parakeet.config.durations, dtype=torch.long), persistent=False)

        self.blank_id = int(cfg.blank_token_id)
        self.vocab_size = int(cfg.vocab_size)
        self.pad_id = int(cfg.pad_token_id)

        d, ffn = cfg.d_model, cfg.ffn_dim
        if not cfg.enable_stsdca:
            self.control_lora = nn.ModuleDict(
                {str(li): ParakeetBlockLoRAPackV2(d, ffn, cfg.lora_rank, cfg.lora_alpha) for li in range(cfg.loop_start, cfg.loop_end)}
            )
            self.control_proj_lora = LoRADelta(d, cfg.dec_hidden_size, cfg.lora_rank, cfg.lora_alpha, 0.0)
        else:
            self.control_lora = None
            self.control_proj_lora = None
            self.cond_extractor = AcousticConditionExtractor(cfg.num_mel_bins)
            self.enc_stsdca = nn.ModuleDict(
                {str(li): ConditionedSubspaceTransportDCA(d, cfg.n_subheads, max_sources=6, num_branches=4) for li in cfg.enc_milestones}
            )
            self.readout_stsdca = ConditionedSubspaceTransportDCA(d, cfg.n_subheads, max_sources=9, num_branches=1)

            n_ref = max(0, cfg.max_delib_loops - 1)
            if n_ref > 0:
                self.draft_emb_proj = nn.Linear(cfg.dec_hidden_size, d, bias=False)
                nn.init.orthogonal_(self.draft_emb_proj.weight, gain=0.5)
                self.draft_critique = BidirectionalDraftCritiqueEncoder(d, cfg.n_subheads, n_layers=cfg.draft_critique_layers)
                self.bridges = nn.ModuleList([LoopEntryBridge(d, cfg.bridge_bottleneck, init_alpha=0.25) for _ in range(n_ref)])
                self.ode_mid = nn.ModuleList([HeadDisagreementODEGate(d, cfg.n_subheads, d // cfg.n_subheads, cfg.ode_bottleneck) for _ in range(n_ref)])
                self.ode_end = nn.ModuleList([HeadDisagreementODEGate(d, cfg.n_subheads, d // cfg.n_subheads, cfg.ode_bottleneck) for _ in range(n_ref)])
                self.halpern_mid = nn.ModuleList([HalpernAnchorDamper(d, cfg.n_subheads, init_logit=-6.5) for _ in range(n_ref)])
                self.halpern_end = nn.ModuleList([HalpernAnchorDamper(d, cfg.n_subheads, init_logit=-6.5) for _ in range(n_ref)])

                self.ref_lora = nn.ModuleDict()
                self.draft_cross_attn = nn.ModuleDict()
                for p_idx in range(1, cfg.max_delib_loops):
                    for li in range(cfg.loop_start, cfg.loop_end):
                        key = f"p{p_idx}_l{li}"
                        self.ref_lora[key] = ParakeetBlockLoRAPackV2(d, ffn, cfg.lora_rank, cfg.lora_alpha)
                        self.draft_cross_attn[key] = GatedDraftCrossAttention(d, cfg.n_subheads)

        self.set_backbone_trainable(not freeze_backbone)
        self.freeze_batchnorm_running_stats()

    def freeze_batchnorm_running_stats(self) -> None:
        for mod in self.parakeet.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
                mod.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.freeze_batchnorm_running_stats()
        return self

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.parakeet.parameters():
            p.requires_grad_(trainable)

    def active_param_count(self, num_loops: int = 1) -> int:
        seen = set()
        tot = 0
        for name, p in self.named_parameters():
            if num_loops <= 1 and any(
                name.startswith(k)
                for k in ("draft_emb_proj.", "draft_critique.", "bridges.", "ode_", "halpern_", "ref_lora.", "draft_cross_attn.")
            ):
                continue
            if num_loops == 2 and any(f".p2_" in name or name.startswith(f"{m}.1.") for m in ("bridges", "ode_mid", "ode_end", "halpern_mid", "halpern_end")):
                continue
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                tot += p.numel()
        return tot

    def save_checkpoint(self, path: str, extra: Optional[dict] = None) -> None:
        payload = {
            "arch": "parakeet_tdt_v2",
            "model_cfg": asdict(self.cfg),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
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
    ) -> "ParakeetDeliberationSTSDCAV2":
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mcfg = dict(ck["model_cfg"])
        if "enc_milestones" in mcfg and isinstance(mcfg["enc_milestones"], list):
            mcfg["enc_milestones"] = tuple(mcfg["enc_milestones"])
        cfg = ParakeetTDTV2Config(**mcfg)
        model = cls(cfg, cache_dir=cache_dir, hf_token=hf_token)
        model.load_state_dict(ck["state_dict"], strict=True)
        if device is not None:
            model = model.to(device)
        return model.eval()

    @torch.no_grad()
    def extract_gpu_parakeet_mel(
        self, wav_list: List[np.ndarray], device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact `ParakeetFeatureExtractor` GPU Mel + pre-norm `(B, 128, T)` log-Mel for SNR/bandwidth routing."""
        B = len(wav_list)
        lens = [max(160, len(w)) for w in wav_list]
        max_L = max(lens)
        wt_cpu = np.zeros((B, max_L), dtype=np.float32)
        for i, w in enumerate(wav_list):
            if len(w) > 0:
                wt_cpu[i, : len(w)] = w
        wf = torch.from_numpy(wt_cpu).to(device, non_blocking=True)
        a_lens = torch.tensor([len(w) for w in wav_list], device=device, dtype=torch.long).clamp_min(160)

        tmask = torch.arange(max_L, device=device).unsqueeze(0) < a_lens.unsqueeze(1)
        wf = wf.masked_fill(~tmask, 0.0)
        w_pre = torch.cat([wf[:, :1], wf[:, 1:] - 0.97 * wf[:, :-1]], dim=1).masked_fill(~tmask, 0.0)

        stft = torch.stft(w_pre, n_fft=512, hop_length=160, win_length=400, window=self.hann_400, center=True, pad_mode="constant", return_complex=True)
        mag_sq = stft.real.pow(2) + stft.imag.pow(2)
        mel_power = torch.matmul(self.mel_filters, mag_sq)
        log_mel_bmt = torch.log(mel_power + LOG_ZERO_GUARD_VALUE)  # (B, 128, T_frames)
        log_mel = log_mel_bmt.permute(0, 2, 1).contiguous()

        T_frames = log_mel.size(1)
        feat_lens = torch.floor_divide(a_lens, 160).clamp(min=2, max=T_frames)
        attn_mask = torch.arange(T_frames, device=device).unsqueeze(0) < feat_lens.unsqueeze(1)
        mask_f = attn_mask.unsqueeze(-1).float()

        mel_masked = log_mel * mask_f
        mean = (mel_masked.sum(dim=1) / feat_lens.unsqueeze(-1).float()).unsqueeze(1)
        variance = (((mel_masked - mean).pow(2) * mask_f).sum(dim=1) / (feat_lens - 1).clamp_min(1).unsqueeze(-1).float()).unsqueeze(1)
        norm_mel = (((log_mel - mean) / (torch.sqrt(variance) + EPSILON)) * mask_f).to(torch.bfloat16)
        return norm_mel, attn_mask, log_mel_bmt

    def _run_conformer_block(
        self,
        phys_l: int,
        h: torch.Tensor,
        anch: Optional[torch.Tensor],
        r2: Optional[torch.Tensor],
        r1: Optional[torch.Tensor],
        attn_mask_4d: torch.Tensor,
        pos_emb: torch.Tensor,
        cond_vec: Optional[torch.Tensor],
        lora_pack: Optional[ParakeetBlockLoRAPackV2] = None,
        draft_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        draft_attn_mask: Optional[torch.Tensor] = None,
        draft_xattn_mod: Optional[GatedDraftCrossAttention] = None,
    ) -> torch.Tensor:
        layer = self.parakeet.encoder.layers[phys_l]
        sts_mod = self.enc_stsdca[str(phys_l)] if (self.cfg.enable_stsdca and str(phys_l) in self.enc_stsdca and anch is not None) else None

        dq_ff1 = dq_att = dq_conv = dq_ff2 = None
        if sts_mod is not None:
            d0, d1, d2, d3 = deltas_from_refs(anch, r2, r1, h)
            vel_s, lap_s = compute_spectro_temporal_differentials(h)
            sts_all = sts_mod.forward_delta([x for x in (d0, d1, d2, d3) if x is not None] + [vel_s, lap_s], h, cond_vec=cond_vec, out_dtype=h.dtype)
            dq_ff1, dq_att, dq_conv, dq_ff2 = sts_all.unbind(dim=-2)

        # 1. Half-step Feed-Forward 1
        n_ff1 = layer.norm_feed_forward1(h + dq_ff1 if dq_ff1 is not None else h)
        if lora_pack is None:
            ff1_out = layer.feed_forward1(n_ff1)
        else:
            act1 = layer.feed_forward1.activation(layer.feed_forward1.linear1(n_ff1) + lora_pack.ff1_1(n_ff1))
            ff1_out = layer.feed_forward1.linear2(act1) + lora_pack.ff1_2(act1)
        h = h + 0.5 * ff1_out

        # 2. Relative Positional Self-Attention
        att_in = h + dq_att if dq_att is not None else h
        n_att = layer.norm_self_att(att_in)
        attn_out, _ = layer.self_attn(hidden_states=n_att, attention_mask=attn_mask_4d, position_embeddings=pos_emb)
        if lora_pack is not None:
            attn_out = attn_out + lora_pack.o(lora_pack.q(n_att))
        h = h + attn_out

        # Optional Pass-2 / Pass-3 Bidirectional Draft Cross-Attention
        if draft_xattn_mod is not None and draft_kv is not None:
            h = h + draft_xattn_mod(h, draft_kv[0], draft_kv[1], draft_attn_mask=draft_attn_mask)

        # 3. Conformer Depthwise Convolution
        conv_in = h + dq_conv if dq_conv is not None else h
        conv_out = layer.conv(layer.norm_conv(conv_in), attention_mask=attn_mask_4d)
        h = h + conv_out

        # 4. Half-step Feed-Forward 2
        ff2_in = h + dq_ff2 if dq_ff2 is not None else h
        n_ff2 = layer.norm_feed_forward2(ff2_in)
        if lora_pack is None:
            ff2_out = layer.feed_forward2(n_ff2)
        else:
            act2 = layer.feed_forward2.activation(layer.feed_forward2.linear1(n_ff2) + lora_pack.ff2_1(n_ff2))
            ff2_out = layer.feed_forward2.linear2(act2) + lora_pack.ff2_2(act2)
        h = h + 0.5 * ff2_out
        return layer.norm_out(h)

    def encode_stem_and_pass1(
        self,
        norm_mel: torch.Tensor,
        mel_mask: torch.Tensor,
        log_mel_bmt: torch.Tensor,
    ) -> Dict[str, object]:
        enc = self.parakeet.encoder
        cond_vec = self.cond_extractor(log_mel_bmt, valid_frames=mel_mask) if (self.cfg.enable_stsdca and self.cfg.enable_snr_bandwidth_router) else None

        hs = enc.subsampling(norm_mel.to(torch.bfloat16), attention_mask=mel_mask)
        if isinstance(hs, tuple):
            hs = hs[0]
        if getattr(enc, "input_scale", None) is not None and enc.config.scale_input:
            hs = hs * enc.input_scale
        pos_emb = enc.encode_positions(hs)
        out_mask = enc._get_output_attention_mask(mel_mask, target_length=hs.size(1))
        T12 = hs.size(1)
        attn_mask_4d = (out_mask.unsqueeze(1).expand(-1, T12, -1) & out_mask.unsqueeze(2)).unsqueeze(1)
        mf12 = out_mask.unsqueeze(-1).to(hs.dtype)

        if not self.cfg.enable_stsdca:
            h = hs
            for li in range(self.cfg.n_layers):
                lp = self.control_lora[str(li)] if (self.control_lora is not None and str(li) in self.control_lora) else None
                if self.training and torch.is_grad_enabled():
                    h = grad_ckpt(self._run_conformer_block, li, h, None, None, None, attn_mask_4d, pos_emb, None, lp, None, None, None, use_reentrant=False)
                else:
                    h = self._run_conformer_block(li, h, None, None, None, attn_mask_4d, pos_emb, None, lp)
            pooler = self.parakeet.encoder_projector(h)
            if self.control_proj_lora is not None:
                pooler = pooler + self.control_proj_lora(h)
            return {
                "pooler_p0": pooler,
                "out_mask": out_mask,
                "enc_lens": out_mask.sum(-1).long(),
                "denoise_taps": [h],
                "history_p0": [h],
                "attn_mask_4d": attn_mask_4d,
                "pos_emb": pos_emb,
                "cond_vec": None,
                "mf12": mf12,
                "e_top_p0": h,
            }

        enc_grad = self.training and torch.is_grad_enabled() and (
            any(p.requires_grad for p in enc.parameters())
            or any(p.requires_grad for p in self.enc_stsdca.parameters())
        )
        with torch.enable_grad() if enc_grad else torch.no_grad():
            history: List[torch.Tensor] = [hs]
            h = hs
            for li in range(self.cfg.n_layers):
                anch, r2, r1 = select_tele_refs(history, anchor_idx=0)  # type: ignore[arg-type]
                if enc_grad:
                    h = grad_ckpt(self._run_conformer_block, li, h, anch, r2, r1, attn_mask_4d, pos_emb, cond_vec, None, None, None, None, use_reentrant=False)
                else:
                    h = self._run_conformer_block(li, h, anch, r2, r1, attn_mask_4d, pos_emb, cond_vec, None)
                history.append(h)

            pooler_p0, e_top_p0 = self._project_from_history(history, cond_vec, mf12)
            denoise_taps = [history[4], history[12], history[18], history[24]]
        return {
            "pooler_p0": pooler_p0,
            "out_mask": out_mask,
            "enc_lens": out_mask.sum(-1).long(),
            "denoise_taps": denoise_taps,
            "history_p0": history,
            "attn_mask_4d": attn_mask_4d,
            "pos_emb": pos_emb,
            "cond_vec": cond_vec,
            "mf12": mf12,
            "e_top_p0": e_top_p0,
        }

    def _project_from_history(
        self, history: List[torch.Tensor], cond_vec: Optional[torch.Tensor], mf12: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        stride = max(1, self.cfg.n_layers // 6)
        tap_ids = [min(self.cfg.n_layers, k * stride) for k in range(6)] + [self.cfg.n_layers]
        taps = [history[idx] for idx in tap_ids]
        bands7 = [taps[0]] + [taps[k] - taps[k - 1] for k in range(1, len(taps))]
        vel_m, lap_m = compute_spectro_temporal_differentials(taps[3])
        e_top = taps[-1]
        r_delta = self.readout_stsdca.forward_delta(bands7 + [vel_m, lap_m], e_top, cond_vec=cond_vec, out_dtype=e_top.dtype)
        z_out = (e_top + r_delta) * mf12
        return self.parakeet.encoder_projector(z_out), z_out

    def run_deliberation_pass_from_stem(
        self,
        stem_state: Dict[str, object],
        pass_idx: int,
        draft_ids: Optional[torch.Tensor] = None,
        draft_uncert_3: Optional[torch.Tensor] = None,
        draft_pad_mask: Optional[torch.Tensor] = None,
        prev_mid_end: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        """Runs Apex Layers `18..23` (`6` layers) conditioned on Bidirectional Pass-`(k-1)` Draft Memory."""
        history_p0: List[torch.Tensor] = stem_state["history_p0"]  # type: ignore[assignment]
        out_mask: torch.Tensor = stem_state["out_mask"]  # type: ignore[assignment]
        attn_mask_4d: torch.Tensor = stem_state["attn_mask_4d"]  # type: ignore[assignment]
        pos_emb: torch.Tensor = stem_state["pos_emb"]  # type: ignore[assignment]
        cond_vec: Optional[torch.Tensor] = stem_state["cond_vec"]  # type: ignore[assignment]
        mf12: torch.Tensor = stem_state["mf12"]  # type: ignore[assignment]
        e_top_p0: torch.Tensor = stem_state["e_top_p0"]  # type: ignore[assignment]

        l_start, l_end = self.cfg.loop_start, self.cfg.loop_end
        mid_off = (l_end - l_start) // 2
        h_entry = history_p0[l_start]
        h_mid_p0 = history_p0[l_start + mid_off]
        h_end_p0 = history_p0[l_end]
        h_mid_cur, h_end_cur = prev_mid_end if prev_mid_end is not None else (h_mid_p0, h_end_p0)

        critic_pred: Optional[torch.Tensor] = None
        if draft_ids is not None and draft_uncert_3 is not None and draft_pad_mask is not None:
            vf = out_mask.float().unsqueeze(-1)
            aud_sum = (e_top_p0.detach().float() * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
            safe_ids = draft_ids.clamp(0, self.vocab_size - 1)
            d_emb = self.draft_emb_proj(self.parakeet.decoder.embedding(safe_ids).detach().to(self.draft_emb_proj.weight.dtype))
            _, critic_pred = self.draft_critique(d_emb, draft_uncert_3, draft_pad_mask, aud_sum)

        # Pure Exposure-Bias-Free Latent FastConformer Apex H-MCODE (`layers 18..23`)
        z_in, _ = self.bridges[pass_idx - 1](h_entry, h_mid_cur - h_entry, h_end_cur - h_mid_cur)
        hist_ref: List[torch.Tensor] = list(history_p0[:l_start]) + [z_in]
        h_cand, h_mid_cand = z_in, z_in
        for loc_i, li in enumerate(range(l_start, l_end)):
            anch, r2, r1 = select_tele_refs(hist_ref, anchor_idx=0)  # type: ignore[arg-type]
            key = f"p{pass_idx}_l{li}"
            lp = self.ref_lora[key]
            if self.training and torch.is_grad_enabled():
                h_cand = grad_ckpt(
                    self._run_conformer_block, li, h_cand, anch, r2, r1, attn_mask_4d, pos_emb, cond_vec, lp, None, None, None, use_reentrant=False
                )
            else:
                h_cand = self._run_conformer_block(li, h_cand, anch, r2, r1, attn_mask_4d, pos_emb, cond_vec, lp)
            hist_ref.append(h_cand)
            if loc_i + 1 == mid_off:
                h_mid_cand = h_cand

        u_m, _ = self.ode_mid[pass_idx - 1](h_mid_cur, h_mid_cand)
        u_e, _ = self.ode_end[pass_idx - 1](h_end_cur, h_cand)
        h_mid_next, _ = self.halpern_mid[pass_idx - 1](u_m, h_mid_p0)
        h_end_next, _ = self.halpern_end[pass_idx - 1](u_e, h_end_p0)

        hist_out = list(hist_ref)
        hist_out[l_start + mid_off] = h_mid_next
        hist_out[l_end] = h_end_next
        pooler_k, _ = self._project_from_history(hist_out, cond_vec, mf12)
        return pooler_k, critic_pred, (h_mid_next, h_end_next)

    def compute_tdt_nll_per_utt(
        self,
        pooler: torch.Tensor,
        enc_lens: torch.Tensor,
        labels: torch.Tensor,
        label_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Bucketed single-launch Triton TDT negative log-likelihood per utterance (`(B,)`)."""
        B = pooler.size(0)
        T_raw = max(2, int(enc_lens.max().item()))
        U_raw = max(1, int(label_lens.max().item()))
        # Bucket `(T_pad, U_pad)` to multiples of 32 so Triton compiles < 60 shapes total!
        T_pad = ((T_raw + 31) // 32) * 32
        U_pad = ((U_raw + 31) // 32) * 32

        enc_trim = pooler[:, :T_raw]
        if enc_trim.size(1) < T_pad:
            enc_trim = F.pad(enc_trim, (0, 0, 0, T_pad - enc_trim.size(1)))

        labels_pad = torch.full((B, U_pad), self.pad_id, device=pooler.device, dtype=torch.long)
        labels_pad[:, : min(U_pad, labels.size(1))] = labels[:, : min(U_pad, labels.size(1))]

        bos = torch.full((B, 1), self.blank_id, dtype=torch.long, device=pooler.device)
        dec_toks = torch.where(labels_pad == self.pad_id, torch.full_like(labels_pad, self.blank_id), labels_pad)
        dec_h = self.parakeet.decoder(torch.cat([bos, dec_toks], dim=1), cache=None)  # (B, U_pad + 1, 640)

        vocab_sz = self.vocab_size
        blank_id = self.blank_id
        joint_net = self.parakeet.joint

        def _chunk_lp(e_chunk: torch.Tensor, d_all: torch.Tensor, tgt: torch.Tensor):
            lg = joint_net(encoder_hidden_states=e_chunk[:, :, None, :], decoder_hidden_states=d_all[:, None, :, :]).squeeze(2)
            tok_lg = lg[..., :vocab_sz].float()
            dur_lg = lg[..., vocab_sz:].float()
            lse = torch.logsumexp(tok_lg, dim=-1)
            b_lp = tok_lg[..., blank_id] - lse
            tgt_exp = tgt.unsqueeze(1).expand(-1, e_chunk.size(1), -1).clamp(min=0, max=vocab_sz - 1)
            t_g = torch.gather(tok_lg[:, :, :U_pad, :], dim=-1, index=tgt_exp.unsqueeze(-1)).squeeze(-1)
            l_lp = t_g - lse[:, :, :U_pad]
            d_lp = torch.log_softmax(dur_lg, dim=-1)
            return b_lp, l_lp, d_lp

        b_list, l_list, d_list = [], [], []
        for t0 in range(0, T_pad, 48):
            ec = enc_trim[:, t0 : t0 + 48]
            if torch.is_grad_enabled() and (ec.requires_grad or dec_h.requires_grad):
                bp, lp, dp = grad_ckpt(_chunk_lp, ec, dec_h, labels_pad, use_reentrant=False)
            else:
                bp, lp, dp = _chunk_lp(ec, dec_h, labels_pad)
            b_list.append(bp)
            l_list.append(lp)
            d_list.append(dp)

        blank_lp = torch.cat(b_list, dim=1)
        label_lp = torch.cat(l_list, dim=1)
        dur_lp = torch.cat(d_list, dim=1)
        return apply_tdt_loss(blank_lp, label_lp, dur_lp, enc_lens, label_lens.clamp_min(1))

    def forward_train_loss(
        self,
        wav_list: List[np.ndarray],
        clean_wav_list: List[np.ndarray],
        is_noisy: List[bool],
        texts: List[str],
        uw: torch.Tensor,
        device: torch.device,
        num_loops: int = 1,
        draft_ids: Optional[torch.Tensor] = None,
        draft_uncert_3: Optional[torch.Tensor] = None,
        draft_pad_mask: Optional[torch.Tensor] = None,
        true_wers: Optional[torch.Tensor] = None,
        denoise_weight: float = 0.0,
        critic_mse_weight: float = 0.50,
    ) -> torch.Tensor:
        norm_mel, mel_mask, log_mel_bmt = self.extract_gpu_parakeet_mel(wav_list, device)
        # Gentle SpecAugment on clean clips only
        if self.training:
            for bi, ny in enumerate(is_noisy):
                if not ny and norm_mel.size(1) > 40:
                    f0 = int(torch.randint(0, 100, (1,)).item())
                    norm_mel[bi, :, f0 : f0 + 20] = 0.0

        # Build tokenized TDT labels
        tok_lists = [self.tokenizer.encode(t.strip(), add_special_tokens=False)[:440] for t in texts]
        tok_lists = [x if x else [0] for x in tok_lists]
        max_u = max(len(x) for x in tok_lists)
        labels = torch.full((len(texts), max_u), self.pad_id, device=device, dtype=torch.long)
        label_lens = torch.tensor([len(x) for x in tok_lists], device=device, dtype=torch.long)
        for i, xl in enumerate(tok_lists):
            labels[i, : len(xl)] = torch.tensor(xl, device=device, dtype=torch.long)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stem = self.encode_stem_and_pass1(norm_mel, mel_mask, log_mel_bmt)
            enc_lens: torch.Tensor = stem["enc_lens"]  # type: ignore[assignment]
            # Clamp label_lens strictly below enc_lens for TDT lattice validity
            safe_ll = torch.minimum(label_lens, (enc_lens - 1).clamp_min(1))
            nll_p0 = self.compute_tdt_nll_per_utt(stem["pooler_p0"], enc_lens, labels, safe_ll)  # type: ignore[arg-type]
            loss_tot = (nll_p0 * uw).mean()

            if num_loops >= 2 and self.cfg.enable_stsdca and draft_ids is not None and draft_uncert_3 is not None and draft_pad_mask is not None:
                pool_p1, c_pred1, me_1 = self.run_deliberation_pass_from_stem(stem, 1, draft_ids, draft_uncert_3, draft_pad_mask, None)
                nll_p1 = self.compute_tdt_nll_per_utt(pool_p1, enc_lens, labels, safe_ll)
                mono_1 = F.relu(nll_p1 - nll_p0.detach())
                if num_loops == 2:
                    loss_tot = 0.30 * loss_tot + 0.70 * ((nll_p1 + 0.40 * mono_1) * uw).mean()
                else:
                    pool_p2, c_pred2, _ = self.run_deliberation_pass_from_stem(stem, 2, draft_ids, draft_uncert_3, draft_pad_mask, me_1)
                    nll_p2 = self.compute_tdt_nll_per_utt(pool_p2, enc_lens, labels, safe_ll)
                    mono_2 = F.relu(nll_p2 - nll_p1.detach())
                    loss_tot = (
                        0.20 * loss_tot
                        + 0.40 * ((nll_p1 + 0.40 * mono_1) * uw).mean()
                        + 0.40 * ((nll_p2 + 0.40 * mono_2) * uw).mean()
                    )
                if true_wers is not None:
                    loss_tot = loss_tot + critic_mse_weight * F.mse_loss(c_pred1.float(), true_wers)

        if denoise_weight > 0.0 and self.cfg.enable_stsdca and any(is_noisy):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cmel, cmask, _ = self.extract_gpu_parakeet_mel(clean_wav_list, device)
                enc = self.parakeet.encoder
                chs = enc.subsampling(cmel, attention_mask=cmask)
                if isinstance(chs, tuple):
                    chs = chs[0]
                cpos = enc.encode_positions(chs)
                cout_m = enc._get_output_attention_mask(cmask, target_length=chs.size(1))
                Tc = chs.size(1)
                c4d = (cout_m.unsqueeze(1).expand(-1, Tc, -1) & cout_m.unsqueeze(2)).unsqueeze(1)
                ch = chs
                c_taps = []
                for li, blk in enumerate(enc.layers):
                    ch = blk(ch, attention_mask=c4d, position_embeddings=cpos)
                    if (li + 1) in (4, 12, 18, 24):
                        c_taps.append(ch.detach())
            s_taps: List[torch.Tensor] = stem["denoise_taps"]  # type: ignore[assignment]
            out_m: torch.Tensor = stem["out_mask"]  # type: ignore[assignment]
            Tm = min(out_m.size(1), c_taps[0].size(1))
            ins_b = torch.tensor(is_noisy, device=device, dtype=torch.bool).unsqueeze(1) & out_m[:, :Tm]
            if bool(ins_b.any()):
                den_l = sum(
                    tw * (1.0 - (F.normalize(zs[:, :Tm][ins_b].float(), dim=-1) * F.normalize(zc[:, :Tm][ins_b].float(), dim=-1)).sum(-1)).mean()
                    for tw, zs, zc in zip((0.15, 0.25, 0.25, 0.35), s_taps, c_taps)
                )
                loss_tot = loss_tot + (0.25 * denoise_weight) * den_l

        return loss_tot

    @torch.inference_mode()
    def _decode_tdt_greedy(
        self, pooler: torch.Tensor, valid_lens: torch.Tensor, e_top_for_critic: Optional[torch.Tensor], out_mask: torch.Tensor
    ) -> Tuple[List[str], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T_enc, _ = pooler.shape
        device = pooler.device
        max_sym = int(self.parakeet.config.max_symbols_per_step)
        max_steps = min(6 * max(1, T_enc) + 12, 640)

        cache = ParakeetRNNTDecoderCache(self.parakeet.config)
        cur_tok = torch.full((B, 1), self.blank_id, device=device, dtype=torch.long)
        frame_idx = torch.zeros((B,), device=device, dtype=torch.long)
        sym_at_frame = torch.zeros((B,), device=device, dtype=torch.long)
        finished = frame_idx >= valid_lens
        b_arange = torch.arange(B, device=device)

        tok_out: List[torch.Tensor] = []
        p1_out: List[torch.Tensor] = []
        mar_out: List[torch.Tensor] = []
        sum_lp = torch.zeros((B,), device=device, dtype=torch.float32)
        cnt_tok = torch.zeros((B,), device=device, dtype=torch.float32)

        for _ in range(max_steps):
            if bool(finished.all()):
                break
            dec_h = self.parakeet.decoder(cur_tok, cache=cache)
            f_c = frame_idx.clamp(max=max(0, T_enc - 1))
            logits = self.parakeet.joint(
                encoder_hidden_states=pooler[b_arange, f_c].unsqueeze(1)[:, :, None, :],
                decoder_hidden_states=dec_h[:, None, :, :],
            ).squeeze(2).squeeze(1)

            tok_lg = logits[:, : self.vocab_size].float()
            probs = F.softmax(tok_lg, dim=-1)
            tp, ti = torch.topk(probs, k=2, dim=-1)
            pred_tok = torch.where(finished, torch.full_like(ti[:, 0], self.blank_id), ti[:, 0])
            dur = self.durations_tbl[logits[:, self.vocab_size :].argmax(dim=-1)]
            is_blank = pred_tok == self.blank_id
            emit_nb = (~finished) & (~is_blank)

            new_sym = torch.where(is_blank | (dur > 0), torch.zeros_like(sym_at_frame), sym_at_frame + 1)
            force_adv = new_sym >= max_sym
            sym_at_frame = torch.where(force_adv, torch.zeros_like(new_sym), new_sym)
            dur = torch.where((is_blank & (dur == 0)) | force_adv, torch.ones_like(dur), dur)

            if bool(emit_nb.any()):
                tok_out.append(torch.where(emit_nb, pred_tok, torch.full_like(pred_tok, self.blank_id)))
                p1_out.append(torch.where(emit_nb, tp[:, 0], torch.ones_like(tp[:, 0])))
                mar_out.append(torch.where(emit_nb, tp[:, 0] - tp[:, 1], torch.ones_like(tp[:, 0])))
                sum_lp = sum_lp + torch.where(emit_nb, torch.log(tp[:, 0].clamp_min(1e-8)), torch.zeros_like(sum_lp))
                cnt_tok = cnt_tok + emit_nb.float()

            frame_idx = frame_idx + torch.where(finished, torch.zeros_like(dur), dur)
            finished = frame_idx >= valid_lens
            cur_tok = pred_tok.unsqueeze(1)

        if not tok_out:
            tok_mat = torch.full((B, 4), self.blank_id, device=device, dtype=torch.long)
            p1_mat = torch.ones((B, 4), device=device, dtype=torch.float32)
            mar_mat = torch.ones((B, 4), device=device, dtype=torch.float32)
        else:
            # Compact non-blank tokens per utterance so `draft_critique` receives dense token sequences
            raw_t = torch.stack(tok_out, dim=1)
            raw_p = torch.stack(p1_out, dim=1)
            raw_m = torch.stack(mar_out, dim=1)
            comp_ids, comp_p, comp_m = [], [], []
            max_c = 4
            for bi in range(B):
                keep = raw_t[bi] != self.blank_id
                ti_b = raw_t[bi][keep][:640]
                pi_b = raw_p[bi][keep][:640]
                mi_b = raw_m[bi][keep][:640]
                max_c = max(max_c, int(ti_b.numel()))
                comp_ids.append(ti_b)
                comp_p.append(pi_b)
                comp_m.append(mi_b)
            tok_mat = torch.full((B, max_c), self.blank_id, device=device, dtype=torch.long)
            p1_mat = torch.ones((B, max_c), device=device, dtype=torch.float32)
            mar_mat = torch.ones((B, max_c), device=device, dtype=torch.float32)
            for bi in range(B):
                Lb = comp_ids[bi].numel()
                if Lb > 0:
                    tok_mat[bi, :Lb] = comp_ids[bi]
                    p1_mat[bi, :Lb] = comp_p[bi]
                    mar_mat[bi, :Lb] = comp_m[bi]

        pad_m = tok_mat == self.blank_id
        unc_3 = torch.stack([p1_mat, 1.0 - p1_mat, mar_mat], dim=-1)
        min_probs = p1_mat.amin(dim=-1)
        avg_nll = -(sum_lp / cnt_tok.clamp_min(1.0))

        if self.cfg.enable_stsdca and hasattr(self, "draft_critique") and e_top_for_critic is not None:
            vf = out_mask.float().unsqueeze(-1)
            aud_sum = (e_top_for_critic.float() * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
            d_emb = self.draft_emb_proj(self.parakeet.decoder.embedding(tok_mat.clamp(0, self.vocab_size - 1)).to(self.draft_emb_proj.weight.dtype))
            _, pred_wer = self.draft_critique(d_emb, unc_3, pad_m, aud_sum)
            risk = avg_nll + self.cfg.critic_risk_weight * pred_wer
        else:
            risk = avg_nll

        txts = [t.strip() for t in self.tokenizer.batch_decode(tok_mat, skip_special_tokens=True)]
        return txts, tok_mat, pad_m, unc_3, min_probs, risk

    @torch.inference_mode()
    def _decode_tdt_beam_alsd(
        self,
        pooler: torch.Tensor,
        valid_lens: torch.Tensor,
        e_top_for_critic: Optional[torch.Tensor],
        out_mask: torch.Tensor,
        beam_size: int = 4,
    ) -> Tuple[List[str], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """GPU-Vectorized Polynomial-Hash Deduplicated TDT Modified-ALSD Beam Search (`beam_size = K`)."""
        if beam_size <= 1:
            return self._decode_tdt_greedy(pooler, valid_lens, e_top_for_critic, out_mask)

        B, T_enc, D_proj = pooler.shape
        K = beam_size
        device = pooler.device
        dtype = pooler.dtype
        dec = self.parakeet.decoder
        n_lstm = int(self.parakeet.config.num_decoder_layers)
        d_dec = int(self.parakeet.config.decoder_hidden_size)
        max_sym = int(self.parakeet.config.max_symbols_per_step)
        max_steps = min(6 * max(1, T_enc) + 12, 640)
        max_tok_cap = 512

        # Initialize BOS predictor state once on `(1, 1)` and broadcast to `(B, K)`
        bos_1 = torch.full((1, 1), self.blank_id, device=device, dtype=torch.long)
        emb_0 = dec.embedding(bos_1)
        out_0, (h0, c0) = dec.lstm(emb_0, None)
        proj_0 = dec.decoder_projector(out_0[:, 0, :]).to(dtype)  # (1, d_dec)

        dec_h = proj_0.unsqueeze(1).expand(B, K, d_dec).contiguous()
        lstm_h = h0.unsqueeze(2).expand(n_lstm, B, K, d_dec).contiguous()
        lstm_c = c0.unsqueeze(2).expand(n_lstm, B, K, d_dec).contiguous()

        scores = torch.full((B, K), -1e9, device=device, dtype=torch.float32)
        scores[:, 0] = 0.0
        frame_idx = torch.zeros((B, K), device=device, dtype=torch.long)
        sym_cnt = torch.zeros((B, K), device=device, dtype=torch.long)
        tok_len = torch.zeros((B, K), device=device, dtype=torch.long)
        seq_hash = torch.ones((B, K), device=device, dtype=torch.int64)

        tok_buf = torch.full((B, K, max_tok_cap), self.blank_id, device=device, dtype=torch.long)
        p1_buf = torch.ones((B, K, max_tok_cap), device=device, dtype=torch.float32)
        mar_buf = torch.ones((B, K, max_tok_cap), device=device, dtype=torch.float32)

        v_lens_bk = valid_lens.unsqueeze(1).expand(B, K)
        b_idx_bk = torch.arange(B, device=device).unsqueeze(1).expand(B, K)
        dur_vals = self.durations_tbl  # [0, 1, 2, 3, 4]

        for _ in range(max_steps):
            fin = frame_idx >= v_lens_bk
            if bool(fin.all()):
                break

            f_clamped = frame_idx.clamp(max=max(0, T_enc - 1))
            enc_cur = pooler[b_idx_bk, f_clamped]  # (B, K, D_proj)
            lg = self.parakeet.joint(
                encoder_hidden_states=enc_cur.view(B * K, 1, 1, D_proj),
                decoder_hidden_states=dec_h.view(B * K, 1, 1, d_dec),
            ).view(B, K, -1)

            tok_lp = F.log_softmax(lg[:, :, : self.vocab_size].float(), dim=-1)  # (B, K, V)
            dur_lp = F.log_softmax(lg[:, :, self.vocab_size :].float(), dim=-1)  # (B, K, 5)

            # Top-2 probabilities for uncertainty feature tracking
            probs_nb = torch.exp(tok_lp[:, :, : self.blank_id])
            top_k_lp, top_k_id = torch.topk(tok_lp[:, :, : self.blank_id], k=K, dim=-1)  # (B, K, K)
            top2_p = torch.topk(probs_nb, k=2, dim=-1).values
            p1_best = top2_p[:, :, 0]
            mar_best = top2_p[:, :, 0] - top2_p[:, :, 1]

            # Best blank duration (`must be >= 1`) & best non-blank duration (`>= 1` if `sym_cnt + 1 >= max_sym`)
            best_b_dlp, best_b_di = dur_lp[:, :, 1:].max(dim=-1)
            b_dur = dur_vals[best_b_di + 1]  # (B, K)

            force_nb_adv = (sym_cnt + 1) >= max_sym
            nb_dlp_all, nb_di_all = dur_lp.max(dim=-1)
            nb_dur_0 = dur_vals[nb_di_all]
            nb_dlp = torch.where(force_nb_adv & (nb_dur_0 == 0), best_b_dlp, nb_dlp_all)
            nb_dur = torch.where(force_nb_adv & (nb_dur_0 == 0), b_dur, nb_dur_0)

            # Construct `K * (1 + K)` candidates per batch item:
            #   - Slot `0`   : Finished pass-through OR Blank extension (`no LSTM update`)
            #   - Slots `1..K`: Non-blank extensions (`forbidden if already `fin` or `tok_len >= max_tok_cap - 1``)
            sc_blank = torch.where(fin, scores, scores + tok_lp[:, :, self.blank_id] + best_b_dlp)
            fr_blank = torch.where(fin, frame_idx, frame_idx + b_dur)
            sy_blank = torch.zeros_like(sym_cnt)
            tl_blank = tok_len
            hs_blank = seq_hash
            em_tok_blank = torch.full((B, K, 1), self.blank_id, device=device, dtype=torch.long)

            can_nb = (~fin) & (tok_len < (max_tok_cap - 1))
            sc_nb = torch.where(
                can_nb.unsqueeze(-1),
                scores.unsqueeze(-1) + top_k_lp + nb_dlp.unsqueeze(-1),
                torch.full((B, K, K), -1e9, device=device, dtype=torch.float32),
            )
            fr_nb = (frame_idx + nb_dur).unsqueeze(-1).expand(B, K, K)
            sy_nb = torch.where((nb_dur > 0).unsqueeze(-1), torch.zeros((B, K, K), device=device, dtype=torch.long), (sym_cnt + 1).unsqueeze(-1).expand(B, K, K))
            tl_nb = (tok_len + 1).unsqueeze(-1).expand(B, K, K)
            hs_nb = seq_hash.unsqueeze(-1) * 1315423911 + (top_k_id.to(torch.int64) + 2)

            cand_sc = torch.cat([sc_blank.unsqueeze(-1), sc_nb], dim=-1).view(B, K * (1 + K))
            cand_fr = torch.cat([fr_blank.unsqueeze(-1), fr_nb], dim=-1).view(B, K * (1 + K))
            cand_sy = torch.cat([sy_blank.unsqueeze(-1), sy_nb], dim=-1).view(B, K * (1 + K))
            cand_tl = torch.cat([tl_blank.unsqueeze(-1), tl_nb], dim=-1).view(B, K * (1 + K))
            cand_hs = torch.cat([hs_blank.unsqueeze(-1), hs_nb], dim=-1).view(B, K * (1 + K))
            cand_tok = torch.cat([em_tok_blank, top_k_id], dim=-1).view(B, K * (1 + K))
            cand_parent = torch.arange(K, device=device).view(1, K, 1).expand(B, K, 1 + K).reshape(B, K * (1 + K))

            # Deduplicate identical `(seq_hash, frame_idx)` hypotheses so all `K` beams stay distinct!
            same_key = (cand_hs.unsqueeze(2) == cand_hs.unsqueeze(1)) & (cand_fr.unsqueeze(2) == cand_fr.unsqueeze(1))
            better_or_earlier = (cand_sc.unsqueeze(1) > cand_sc.unsqueeze(2)) | (
                (cand_sc.unsqueeze(1) == cand_sc.unsqueeze(2))
                & (torch.arange(K * (1 + K), device=device).view(1, 1, -1) < torch.arange(K * (1 + K), device=device).view(1, -1, 1))
            )
            is_dup = (same_key & better_or_earlier).any(dim=-1)
            cand_sc = cand_sc.masked_fill(is_dup, -1e9)

            win_sc, win_idx = torch.topk(cand_sc, k=K, dim=-1)  # (B, K)
            par_k = cand_parent.gather(1, win_idx)  # (B, K)
            new_tok = cand_tok.gather(1, win_idx)  # (B, K)
            scores = win_sc
            frame_idx = cand_fr.gather(1, win_idx)
            sym_cnt = cand_sy.gather(1, win_idx)
            new_tl = cand_tl.gather(1, win_idx)
            seq_hash = cand_hs.gather(1, win_idx)

            # Gather parent buffers & LSTM states
            par_exp_tok = par_k.unsqueeze(-1).expand(B, K, max_tok_cap)
            tok_buf = tok_buf.gather(1, par_exp_tok)
            p1_buf = p1_buf.gather(1, par_exp_tok)
            mar_buf = mar_buf.gather(1, par_exp_tok)
            old_tl = tok_len.gather(1, par_k)

            dec_h = dec_h.gather(1, par_k.unsqueeze(-1).expand(B, K, d_dec))
            par_lstm = par_k.unsqueeze(0).unsqueeze(-1).expand(n_lstm, B, K, d_dec)
            lstm_h = lstm_h.gather(2, par_lstm).contiguous()
            lstm_c = lstm_c.gather(2, par_lstm).contiguous()

            emitted = new_tok != self.blank_id
            if bool(emitted.any()):
                write_pos = old_tl.clamp(0, max_tok_cap - 1).unsqueeze(-1)
                p1_par = p1_best.gather(1, par_k)
                mar_par = mar_best.gather(1, par_k)
                cur_t_at_pos = tok_buf.gather(2, write_pos).squeeze(-1)
                cur_p_at_pos = p1_buf.gather(2, write_pos).squeeze(-1)
                cur_m_at_pos = mar_buf.gather(2, write_pos).squeeze(-1)
                tok_buf.scatter_(2, write_pos, torch.where(emitted, new_tok, cur_t_at_pos).unsqueeze(-1))
                p1_buf.scatter_(2, write_pos, torch.where(emitted, p1_par, cur_p_at_pos).unsqueeze(-1))
                mar_buf.scatter_(2, write_pos, torch.where(emitted, mar_par, cur_m_at_pos).unsqueeze(-1))

                # Advance LSTM predictor ONLY on `emitted` `(b, k)` slots!
                flat_em = emitted.view(-1).nonzero(as_tuple=False).squeeze(-1)
                em_ids = new_tok.view(-1)[flat_em].unsqueeze(1)
                h_sub = lstm_h.view(n_lstm, B * K, d_dec)[:, flat_em, :].contiguous()
                c_sub = lstm_c.view(n_lstm, B * K, d_dec)[:, flat_em, :].contiguous()
                l_out, (h_n, c_n) = dec.lstm(dec.embedding(em_ids), (h_sub, c_sub))
                pr_n = dec.decoder_projector(l_out[:, 0, :]).to(dtype)

                dec_h_flat = dec_h.view(B * K, d_dec)
                dec_h_flat[flat_em] = pr_n
                dec_h = dec_h_flat.view(B, K, d_dec)

                lh_flat = lstm_h.view(n_lstm, B * K, d_dec)
                lc_flat = lstm_c.view(n_lstm, B * K, d_dec)
                lh_flat[:, flat_em, :] = h_n
                lc_flat[:, flat_em, :] = c_n
                lstm_h = lh_flat.view(n_lstm, B, K, d_dec)
                lstm_c = lc_flat.view(n_lstm, B, K, d_dec)

            tok_len = new_tl

        # Select winning beam (`scores` are negative log-probabilities -> do NOT divide by length!)
        best_k = scores.argmax(dim=-1)  # (B,)
        b_ar = torch.arange(B, device=device)
        best_tl = int(max(4, int(tok_len[b_ar, best_k].max().item())))
        tok_mat = tok_buf[b_ar, best_k, :best_tl].contiguous()
        p1_mat = p1_buf[b_ar, best_k, :best_tl].contiguous()
        mar_mat = mar_buf[b_ar, best_k, :best_tl].contiguous()
        pad_m = tok_mat == self.blank_id
        unc_3 = torch.stack([p1_mat, 1.0 - p1_mat, mar_mat], dim=-1)
        min_probs = p1_mat.amin(dim=-1)
        avg_nll = -(scores[b_ar, best_k] / tok_len[b_ar, best_k].float().clamp_min(1.0))

        if self.cfg.enable_stsdca and hasattr(self, "draft_critique") and e_top_for_critic is not None:
            vf = out_mask.float().unsqueeze(-1)
            aud_sum = (e_top_for_critic.float() * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
            d_emb = self.draft_emb_proj(dec.embedding(tok_mat.clamp(0, self.vocab_size - 1)).to(self.draft_emb_proj.weight.dtype))
            _, pred_wer = self.draft_critique(d_emb, unc_3, pad_m, aud_sum)
            risk = avg_nll + self.cfg.critic_risk_weight * pred_wer
        else:
            risk = avg_nll

        txts = [t.strip() for t in self.tokenizer.batch_decode(tok_mat, skip_special_tokens=True)]
        return txts, tok_mat, pad_m, unc_3, min_probs, risk

    @torch.inference_mode()
    def _decode_chunk_multiloop(
        self,
        wav_list: List[np.ndarray],
        device: torch.device,
        num_loops: int = 1,
        beam_size: Optional[int] = None,
    ) -> List[str]:
        if not wav_list:
            return []
        b_sz = self.cfg.default_beam_size if beam_size is None else beam_size
        norm_mel, mel_mask, log_mel_bmt = self.extract_gpu_parakeet_mel(wav_list, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            stem = self.encode_stem_and_pass1(norm_mel, mel_mask, log_mel_bmt)
            pool_0: torch.Tensor = stem["pooler_p0"]  # type: ignore[assignment]
            v_lens: torch.Tensor = stem["enc_lens"]  # type: ignore[assignment]
            out_m: torch.Tensor = stem["out_mask"]  # type: ignore[assignment]
            etop_0: torch.Tensor = stem["e_top_p0"]  # type: ignore[assignment]

            txts_1, ids_1, pm_1, unc_1, minp_1, risk_1 = self._decode_tdt_beam_alsd(pool_0, v_lens, etop_0, out_m, beam_size=b_sz)
            if num_loops <= 1 or not self.cfg.enable_stsdca:
                return txts_1

            best_txts = list(txts_1)
            best_risk = risk_1.clone()

            idx_p2 = (minp_1 < self.cfg.conf_gate_pass2).nonzero(as_tuple=False).squeeze(-1).tolist()
            if not idx_p2:
                return best_txts

            t_idx2 = torch.tensor(idx_p2, device=device, dtype=torch.long)
            pos_full: torch.Tensor = stem["pos_emb"]  # type: ignore[assignment]
            sub_stem2 = {
                "history_p0": [h[t_idx2] for h in stem["history_p0"]],  # type: ignore[index]
                "out_mask": out_m[t_idx2],
                "attn_mask_4d": stem["attn_mask_4d"][t_idx2],  # type: ignore[index]
                "pos_emb": pos_full[t_idx2] if pos_full.size(0) > 1 else pos_full,
                "cond_vec": stem["cond_vec"][t_idx2] if stem["cond_vec"] is not None else None,  # type: ignore[index]
                "mf12": stem["mf12"][t_idx2],  # type: ignore[index]
                "e_top_p0": etop_0[t_idx2],
            }
            pool_2, _, me_2 = self.run_deliberation_pass_from_stem(
                sub_stem2, 1, None, None, None, None
            )
            txts_2, _, _, _, _, _ = self._decode_tdt_beam_alsd(
                pool_2, v_lens[t_idx2], etop_0[t_idx2], out_m[t_idx2], beam_size=b_sz
            )

            def _score_tdt_cands(pools_list: List[torch.Tensor], vl_sub: torch.Tensor, et_sub: torch.Tensor, om_sub: torch.Tensor, c_txts: List[str]) -> torch.Tensor:
                N_c = len(c_txts)
                t_lists = [self.tokenizer.encode(t.strip(), add_special_tokens=False)[:440] or [0] for t in c_txts]
                mu = max(len(x) for x in t_lists)
                lbs = torch.full((N_c, mu), self.pad_id, device=device, dtype=torch.long)
                lls = torch.tensor([len(x) for x in t_lists], device=device, dtype=torch.long)
                for ii, xl in enumerate(t_lists):
                    lbs[ii, : len(xl)] = torch.tensor(xl, device=device, dtype=torch.long)
                safe_l = torch.minimum(lls, (vl_sub - 1).clamp_min(1))
                nlls = [self.compute_tdt_nll_per_utt(pl, vl_sub, lbs, safe_l) for pl in pools_list]
                jn = (0.50 * nlls[0] + 0.50 * nlls[1]) if len(nlls) == 2 else (0.40 * nlls[0] + 0.30 * nlls[1] + 0.30 * nlls[2])
                if hasattr(self, "draft_critique"):
                    md = max(4, mu)
                    dm = torch.full((N_c, md), self.blank_id, device=device, dtype=torch.long)
                    pm = torch.ones((N_c, md), device=device, dtype=torch.bool)
                    u3 = torch.zeros((N_c, md, 3), device=device, dtype=torch.float32)
                    for ii, xl in enumerate(t_lists):
                        dm[ii, : len(xl)] = torch.tensor(xl, device=device, dtype=torch.long)
                        pm[ii, : len(xl)] = False
                        pe = float(torch.exp(-jn[ii]).clamp(0.35, 0.99).item())
                        u3[ii, : len(xl), 0] = pe
                        u3[ii, : len(xl), 1] = 1.0 - pe
                        u3[ii, : len(xl), 2] = max(0.08, 2.0 * pe - 1.0)
                    vf = om_sub.float().unsqueeze(-1)
                    asum = (et_sub.float() * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
                    demb = self.draft_emb_proj(self.parakeet.decoder.embedding(dm.clamp(0, self.vocab_size - 1)).to(self.draft_emb_proj.weight.dtype))
                    _, pw = self.draft_critique(demb, u3, pm, asum)
                    jn = jn + self.cfg.critic_risk_weight * pw
                return jn

            if num_loops <= 2:
                diff_pairs = [(lj, gi) for lj, gi in enumerate(idx_p2) if txts_2[lj].strip() and txts_2[lj] != txts_1[gi]]
                if diff_pairs:
                    dl = torch.tensor([x[0] for x in diff_pairs], device=device, dtype=torch.long)
                    dg = torch.tensor([x[1] for x in diff_pairs], device=device, dtype=torch.long)
                    p0_2x = torch.cat([pool_0[dg], pool_0[dg]], dim=0)
                    p2_2x = torch.cat([pool_2[dl], pool_2[dl]], dim=0)
                    vl_2x = torch.cat([v_lens[dg], v_lens[dg]], dim=0)
                    et_2x = torch.cat([etop_0[dg], etop_0[dg]], dim=0)
                    om_2x = torch.cat([out_m[dg], out_m[dg]], dim=0)
                    c2x = [txts_1[gi] for _, gi in diff_pairs] + [txts_2[lj] for lj, _ in diff_pairs]
                    sc_2x = _score_tdt_cands([p0_2x, p2_2x], vl_2x, et_2x, om_2x, c2x)
                    M = len(diff_pairs)
                    for mi, (lj, gi) in enumerate(diff_pairs):
                        if float(sc_2x[M + mi].item()) < float(sc_2x[mi].item()) - 0.025:
                            best_txts[gi] = txts_2[lj]
                return best_txts

            pool_3, _, _ = self.run_deliberation_pass_from_stem(
                sub_stem2, 2, None, None, None, me_2
            )
            txts_3, _, _, _, _, _ = self._decode_tdt_beam_alsd(
                pool_3, v_lens[t_idx2], etop_0[t_idx2], out_m[t_idx2], beam_size=b_sz
            )
            diff_triples = [(lj, gi) for lj, gi in enumerate(idx_p2) if not (txts_1[gi] == txts_2[lj] == txts_3[lj])]
            if diff_triples:
                dl = torch.tensor([x[0] for x in diff_triples], device=device, dtype=torch.long)
                dg = torch.tensor([x[1] for x in diff_triples], device=device, dtype=torch.long)
                p0_3x = torch.cat([pool_0[dg], pool_0[dg], pool_0[dg]], dim=0)
                p2_3x = torch.cat([pool_2[dl], pool_2[dl], pool_2[dl]], dim=0)
                p3_3x = torch.cat([pool_3[dl], pool_3[dl], pool_3[dl]], dim=0)
                vl_3x = torch.cat([v_lens[dg], v_lens[dg], v_lens[dg]], dim=0)
                et_3x = torch.cat([etop_0[dg], etop_0[dg], etop_0[dg]], dim=0)
                om_3x = torch.cat([out_m[dg], out_m[dg], out_m[dg]], dim=0)
                c3x = [txts_1[gi] for _, gi in diff_triples] + [txts_2[lj] for lj, _ in diff_triples] + [txts_3[lj] for lj, _ in diff_triples]
                sc_3x = _score_tdt_cands([p0_3x, p2_3x, p3_3x], vl_3x, et_3x, om_3x, c3x)
                M = len(diff_triples)
                for mi, (lj, gi) in enumerate(diff_triples):
                    best_txts[gi] = lyapunov_trajectory_consensus(
                        txts_1[gi],
                        float(sc_3x[mi].item()),
                        txts_2[lj],
                        float(sc_3x[M + mi].item()),
                        txts_3[lj],
                        float(sc_3x[2 * M + mi].item()),
                    )
            return best_txts

    @torch.inference_mode()
    def transcribe(
        self,
        wav_list: List[np.ndarray],
        device: torch.device,
        num_loops: int = 1,
        beam_size: Optional[int] = None,
    ) -> List[str]:
        max_samples = 16000 * 35
        if all(len(w) <= max_samples for w in wav_list):
            return self._decode_chunk_multiloop(wav_list, device, num_loops=num_loops, beam_size=beam_size)

        out = [""] * len(wav_list)
        short_idx = [i for i, w in enumerate(wav_list) if len(w) <= max_samples]
        if short_idx:
            sp = self._decode_chunk_multiloop([wav_list[i] for i in short_idx], device, num_loops=num_loops, beam_size=beam_size)
            for idx, p in zip(short_idx, sp):
                out[idx] = p
        for i, w in enumerate(wav_list):
            if len(w) > max_samples:
                chunks = split_long_waveform_at_energy_valleys(w, sr=16000)
                cp = self._decode_chunk_multiloop(chunks, device, num_loops=num_loops, beam_size=beam_size)
                out[i] = " ".join(x for x in cp if x).strip()
        return out
