"""V2 Whisper Model (`paper_release/models/whisper_v2.py`):
SNR/Bandwidth-Conditioned `64x64 STS-DCA` + Multi-Pass Sequence-Level Bidirectional Draft Deliberation (`K = 1, 2, 3`).

Supports every row of the reviewer ablation ladder inside one unified module:
  - `enable_stsdca=False, num_delib_loops=1` : Stage-0 Data-Only Reviewer Control (vanilla Whisper + LoRA/L2-SP)
  - `enable_stsdca=True,  num_delib_loops=1` : Stage-1 Architecture (`1:1` SNR-Conditioned `STS-DCA` + Verify Gate)
  - `enable_stsdca=True,  num_delib_loops=2` : Stage-2 Loop 2 (`1:2` + 1st Bidirectional Draft Deliberation + H-MCODE)
  - `enable_stsdca=True,  num_delib_loops=3` : Stage-2 Loop 3 (`1:3` + 2nd Bidirectional Draft Deliberation + H-MCODE)
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from transformers import AutoConfig, WhisperForConditionalGeneration, WhisperProcessor

from .primitives_v2 import (
    AcousticConditionExtractor,
    AcousticVerifiedSubLayerGate,
    BidirectionalDraftCritiqueEncoder,
    ConditionedSubspaceTransportDCA,
    EvidenceAwareLoopBridge,
    GatedDraftCrossAttention,
    HalpernAnchorDamper,
    HeadDisagreementODEGate,
    LayerSignedHeadDCA,
    LoRADelta,
    LoopEntryBridge,
    SignedHeadDCA,
    compute_spectro_temporal_differentials,
    compute_temporal_velocity,
    deltas_from_refs,
    extract_tele_deltas,
    lyapunov_trajectory_consensus,
    select_tele_refs,
    split_long_waveform_at_energy_valleys,
)


@dataclass
class WhisperV2Config:
    base_model_id: str = "TheStageAI/thewhisper-large-v3-turbo"
    d_model: int = 1280
    ffn_dim: int = 5120
    n_enc_layers: int = 32
    n_dec_layers: int = 4
    n_heads: int = 20
    head_dim: int = 64
    num_mel_bins: int = 128

    enable_stsdca: bool = True
    enable_snr_bandwidth_router: bool = True
    enable_acoustic_verify_gate: bool = True
    enc_milestones: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31)

    dec_loop_start: int = 1
    dec_loop_end: int = 3
    max_delib_loops: int = 3
    draft_critique_layers: int = 2
    lora_rank: int = 48
    lora_alpha: float = 48.0
    bridge_bottleneck: int = 640
    ev_bridge_bottleneck: int = 384
    ode_bottleneck: int = 512

    conf_gate_pass2: float = 0.55
    conf_gate_pass3: float = 0.45
    critic_risk_weight: float = 0.35

    @classmethod
    def from_pretrained_id(
        cls,
        base_model_id: str,
        enable_stsdca: bool = True,
        max_delib_loops: int = 3,
        lora_rank: int = 48,
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
    ) -> "WhisperV2Config":
        wcfg = AutoConfig.from_pretrained(base_model_id, cache_dir=cache_dir, token=hf_token)
        n_enc = int(wcfg.encoder_layers)
        n_dec = int(wcfg.decoder_layers)
        d_mod = int(wcfg.d_model)
        n_hd = int(wcfg.encoder_attention_heads)
        step = max(2, n_enc // 8)
        milestones = tuple(sorted(set(list(range(step - 1, n_enc, step)) + [n_enc - 1])))
        loop_s = max(1, (n_dec // 2) - 1)
        loop_e = min(n_dec - 1, loop_s + 2)
        return cls(
            base_model_id=base_model_id,
            d_model=d_mod,
            ffn_dim=int(wcfg.decoder_ffn_dim),
            n_enc_layers=n_enc,
            n_dec_layers=n_dec,
            n_heads=n_hd,
            head_dim=d_mod // n_hd,
            num_mel_bins=int(getattr(wcfg, "num_mel_bins", 128)),
            enable_stsdca=enable_stsdca,
            enable_snr_bandwidth_router=enable_stsdca,
            enable_acoustic_verify_gate=enable_stsdca,
            enc_milestones=milestones,
            dec_loop_start=loop_s,
            dec_loop_end=loop_e,
            max_delib_loops=max_delib_loops,
            lora_rank=lora_rank,
            lora_alpha=float(lora_rank),
        )


class DecoderLoRAPackV2(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, rank: int = 48, alpha: float = 48.0) -> None:
        super().__init__()
        self.sq = LoRADelta(d_model, d_model, rank, alpha, 0.0)
        self.sk = LoRADelta(d_model, d_model, rank, alpha, 0.0)
        self.sv = LoRADelta(d_model, d_model, rank, alpha, 0.0)
        self.sout = LoRADelta(d_model, d_model, rank, alpha, 0.0)
        self.cq = LoRADelta(d_model, d_model, rank, alpha, 0.0)
        self.cout = LoRADelta(d_model, d_model, rank, alpha, 0.0)
        self.fc1 = LoRADelta(d_model, ffn_dim, rank, alpha, 0.0)
        self.fc2 = LoRADelta(ffn_dim, d_model, rank, alpha, 0.0)


class WhisperDeliberationSTSDCAV2(nn.Module):
    """Unified V2 Whisper Model supporting Data-Only Control, `1:1 STS-DCA`, and `1:2 / 1:3` Sequence Deliberation."""

    def __init__(
        self,
        cfg: WhisperV2Config,
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.processor = WhisperProcessor.from_pretrained(cfg.base_model_id, cache_dir=cache_dir, token=hf_token)
        self.tokenizer = self.processor.tokenizer
        self.whisper = WhisperForConditionalGeneration.from_pretrained(
            cfg.base_model_id,
            dtype=torch.bfloat16,
            cache_dir=cache_dir,
            token=hf_token,
            attn_implementation="sdpa",
        )

        fe = self.processor.feature_extractor
        mel_f = torch.tensor(fe.mel_filters, dtype=torch.float32)
        if mel_f.shape[0] != cfg.num_mel_bins:
            mel_f = mel_f.T.contiguous()
        self.register_buffer("w_mel_filters", mel_f, persistent=False)
        self.register_buffer("w_hann_400", torch.hann_window(400, periodic=True, dtype=torch.float32), persistent=False)

        self.eos_id = int(self.whisper.config.eos_token_id)
        self.pad_id = int(self.whisper.config.pad_token_id)
        forced = self.processor.get_decoder_prompt_ids(language="en", task="transcribe", no_timestamps=True)
        self.prompt_prefix = [int(self.whisper.config.decoder_start_token_id)] + [int(tid) for _, tid in forced]
        self.timestamp_begin = int(self.tokenizer.convert_tokens_to_ids("<|notimestamps|>")) + 1
        self.begin_suppress = list(self.whisper.generation_config.begin_suppress_tokens or [220, self.eos_id])

        d, h, ffn = cfg.d_model, cfg.n_heads, cfg.ffn_dim

        # Stage-0 Data-Only Control LoRA (`used ONLY when enable_stsdca=False` for matched-param baseline!)
        if not cfg.enable_stsdca:
            self.control_dec_lora = nn.ModuleList(
                [DecoderLoRAPackV2(d, ffn, cfg.lora_rank, cfg.lora_alpha) for _ in range(cfg.n_dec_layers)]
            )
        else:
            self.control_dec_lora = None
            self.cond_extractor = AcousticConditionExtractor(cfg.num_mel_bins)
            e_layers = self.whisper.model.encoder.layers
            self.enc_k_ln = nn.ModuleList([copy.deepcopy(blk.self_attn_layer_norm) for blk in e_layers])
            self.enc_v_ln = nn.ModuleList([copy.deepcopy(blk.self_attn_layer_norm) for blk in e_layers])
            enc_dca_ids = sorted(set(list(range(2, cfg.n_enc_layers, 2)) + [cfg.n_enc_layers - 1]))
            self.enc_hdca = nn.ModuleDict(
                {str(i): LayerSignedHeadDCA(d, h, include_velocity=True, include_cross_q=False) for i in enc_dca_ids}
            )
            self.enc_stsdca = nn.ModuleDict(
                {str(i): ConditionedSubspaceTransportDCA(d, h, max_sources=6, num_branches=4) for i in cfg.enc_milestones}
            )

            d_layers = self.whisper.model.decoder.layers
            self.dec_k_ln = nn.ModuleList([copy.deepcopy(blk.self_attn_layer_norm) for blk in d_layers])
            self.dec_v_ln = nn.ModuleList([copy.deepcopy(blk.self_attn_layer_norm) for blk in d_layers])
            self.dec_hdca = nn.ModuleDict(
                {str(i): LayerSignedHeadDCA(d, h, include_velocity=False, include_cross_q=True) for i in range(1, cfg.n_dec_layers)}
            )

            num_tap_bands = 9
            self.p0_cross_kv_hdca = nn.ModuleDict(
                {f"p0_l{li}": SignedHeadDCA(d, h, max_telescoping=num_tap_bands, include_velocity_band=False, num_branches=2) for li in range(cfg.n_dec_layers)}
            )

            visit_keys = [f"p0_l{li}" for li in range(cfg.n_dec_layers)]
            for p_idx in range(1, cfg.max_delib_loops):
                for li in range(cfg.dec_loop_start, cfg.dec_loop_end + 1):
                    visit_keys.append(f"p{p_idx}_l{li}")

            self.stsdca_cross_kv = nn.ModuleDict(
                {k: ConditionedSubspaceTransportDCA(d, h, max_sources=num_tap_bands + 3, num_branches=2) for k in visit_keys}
            )
            self.verify_gates = nn.ModuleDict({k: AcousticVerifiedSubLayerGate(d, h) for k in visit_keys})

            # V2 Sequence-Level Bidirectional Draft Deliberation + H-MCODE (`K = 2, 3`)
            n_ref = max(0, cfg.max_delib_loops - 1)
            if n_ref > 0:
                self.draft_critique = BidirectionalDraftCritiqueEncoder(d, h, n_layers=cfg.draft_critique_layers)
                self.bridges = nn.ModuleList([LoopEntryBridge(d, cfg.bridge_bottleneck, init_alpha=0.25) for _ in range(n_ref)])
                self.ev_bridges = nn.ModuleList([EvidenceAwareLoopBridge(d, cfg.ev_bridge_bottleneck) for _ in range(n_ref)])
                self.ode_gates_l1 = nn.ModuleList([HeadDisagreementODEGate(d, h, cfg.head_dim, cfg.ode_bottleneck) for _ in range(n_ref)])
                self.ode_gates_l2 = nn.ModuleList([HeadDisagreementODEGate(d, h, cfg.head_dim, cfg.ode_bottleneck) for _ in range(n_ref)])
                self.halpern_l1 = nn.ModuleList([HalpernAnchorDamper(d, h, init_logit=-6.5) for _ in range(n_ref)])
                self.halpern_l2 = nn.ModuleList([HalpernAnchorDamper(d, h, init_logit=-6.5) for _ in range(n_ref)])

                self.ref_cross_kv_hdca = nn.ModuleDict()
                self.ref_lora = nn.ModuleDict()
                self.draft_cross_attn = nn.ModuleDict()
                for p_idx in range(1, cfg.max_delib_loops):
                    for li in range(cfg.dec_loop_start, cfg.dec_loop_end + 1):
                        key = f"p{p_idx}_l{li}"
                        self.ref_cross_kv_hdca[key] = SignedHeadDCA(d, h, max_telescoping=num_tap_bands, include_velocity_band=True, num_branches=2)
                        self.ref_lora[key] = DecoderLoRAPackV2(d, ffn, cfg.lora_rank, cfg.lora_alpha)
                        self.draft_cross_attn[key] = GatedDraftCrossAttention(d, h)

        self.set_backbone_trainable(not freeze_backbone)

    def set_backbone_trainable(self, trainable: bool) -> None:
        for name, p in self.whisper.named_parameters():
            if any(k in name for k in ("embed_tokens", "proj_out", "embed_positions")):
                p.requires_grad_(False)
            else:
                p.requires_grad_(trainable)

    def train(self, mode: bool = True):
        if mode:
            self.__dict__.pop("_merged_ref_cache", None)
        return super().train(mode)

    def active_param_count(self, num_loops: int = 1) -> int:
        seen = set()
        tot = 0
        for name, p in self.named_parameters():
            if num_loops <= 1 and any(
                name.startswith(k)
                for k in ("draft_critique.", "bridges.", "ev_bridges.", "ode_gates_", "halpern_", "ref_cross_kv_hdca.", "ref_lora.", "draft_cross_attn.")
            ):
                continue
            if num_loops == 2 and any(f".p2_" in name or name.startswith(f"{m}.1.") for m in ("bridges", "ev_bridges", "ode_gates_l1", "ode_gates_l2", "halpern_l1", "halpern_l2")):
                continue
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                tot += p.numel()
        return tot

    def save_checkpoint(self, path: str, extra: Optional[dict] = None) -> None:
        payload = {
            "arch": "whisper_v2",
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
    ) -> "WhisperDeliberationSTSDCAV2":
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mcfg = dict(ck["model_cfg"])
        if "enc_milestones" in mcfg and isinstance(mcfg["enc_milestones"], list):
            mcfg["enc_milestones"] = tuple(mcfg["enc_milestones"])
        cfg = WhisperV2Config(**mcfg)
        model = cls(cfg, cache_dir=cache_dir, hf_token=hf_token)
        model.load_state_dict(ck["state_dict"], strict=True)
        if device is not None:
            model = model.to(device)
        return model.eval()

    @torch.no_grad()
    def extract_gpu_whisper_mel_30s(
        self, wav_list: List[np.ndarray], device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = len(wav_list)
        target_samples = 16000 * 30
        wt_cpu = np.zeros((B, target_samples), dtype=np.float32)
        enc_speech_mask = torch.zeros((B, 1500), device=device, dtype=torch.bool)
        for i, w in enumerate(wav_list):
            L = min(len(w), target_samples)
            if L > 0:
                wt_cpu[i, :L] = w[:L]
                nf = max(1, min(1500, (L + 319) // 320))
                enc_speech_mask[i, :nf] = True
            else:
                enc_speech_mask[i, :10] = True

        wt = torch.from_numpy(wt_cpu).to(device, non_blocking=True)
        stft = torch.stft(wt, n_fft=400, hop_length=160, window=self.w_hann_400, center=True, pad_mode="reflect", return_complex=True)
        magnitudes = stft[..., :-1].abs() ** 2
        mel_spec = torch.matmul(self.w_mel_filters, magnitudes)
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        max_val = log_spec.amax(dim=(1, 2), keepdim=True)
        mel = ((torch.maximum(log_spec, max_val - 8.0) + 4.0) / 4.0).to(torch.bfloat16)
        return mel, enc_speech_mask

    def _run_enc_layer_v2(
        self,
        phys_l: int,
        h: torch.Tensor,
        anch: Optional[torch.Tensor],
        r2: Optional[torch.Tensor],
        r1: Optional[torch.Tensor],
        cond_vec: Optional[torch.Tensor],
    ) -> torch.Tensor:
        layer = self.whisper.model.encoder.layers[phys_l]
        attn = layer.self_attn
        dca_mod = self.enc_hdca[str(phys_l)] if (str(phys_l) in self.enc_hdca and anch is not None) else None
        sts_mod = self.enc_stsdca[str(phys_l)] if (str(phys_l) in self.enc_stsdca and anch is not None) else None

        if dca_mod is not None or sts_mod is not None:
            d0, d1, d2, d3 = deltas_from_refs(anch, r2, r1, h)
        else:
            d0 = d1 = d2 = d3 = None

        if dca_mod is not None:
            vel_in = compute_temporal_velocity(h)
            q_in, k_in, v_in = dca_mod.compose_qkv(d0, d1, d2, d3, h, vel=vel_in)
        else:
            vel_in = None
            q_in = k_in = v_in = h

        sts_mlp_delta: Optional[torch.Tensor] = None
        if sts_mod is not None:
            vel_s, lap_s = compute_spectro_temporal_differentials(h)
            tele_list = [x for x in (d0, d1, d2, d3) if x is not None]
            sts_all = sts_mod.forward_delta(tele_list + [vel_s, lap_s], h, cond_vec=cond_vec, out_dtype=h.dtype)
            dq, dk, dv, dmlp = sts_all.unbind(dim=-2)
            q_in, k_in, v_in, sts_mlp_delta = q_in + dq, k_in + dk, v_in + dv, dmlp

        B, T, D = h.shape
        sh = (B, T, self.cfg.n_heads, self.cfg.head_dim)
        q = (attn.q_proj(layer.self_attn_layer_norm(q_in)) * attn.scaling).view(sh).transpose(1, 2)
        k = attn.k_proj(self.enc_k_ln[phys_l](k_in)).view(sh).transpose(1, 2)
        v = attn.v_proj(self.enc_v_ln[phys_l](v_in)).view(sh).transpose(1, 2)

        yo = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False, scale=1.0)
        attn_delta = attn.out_proj(yo.transpose(1, 2).reshape(B, T, D).contiguous())
        h_mid = h + attn_delta

        if dca_mod is not None and d3 is not None:
            m_d1 = (d1 + d2) if (d1 is not None and d2 is not None) else (d1 if d1 is not None else d2)
            mlp_in = dca_mod.compose_mlp(d0, m_d1, d3, attn_delta, h_mid, vel=vel_in)
        else:
            mlp_in = h_mid
        if sts_mlp_delta is not None:
            mlp_in = mlp_in + sts_mlp_delta
        return h_mid + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(mlp_in))))

    def encode_audio(
        self, input_features: torch.Tensor, speech_mask: Optional[torch.Tensor] = None
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor, List[torch.Tensor], Optional[torch.Tensor]]:
        enc = self.whisper.model.encoder
        if not self.cfg.enable_stsdca:
            enc_grad = self.training and torch.is_grad_enabled() and any(p.requires_grad for p in enc.parameters())
            with torch.enable_grad() if enc_grad else torch.no_grad():
                out = enc(input_features.to(torch.bfloat16))
                e_top = out.last_hidden_state
            return [e_top], [e_top], e_top, [e_top], None

        enc_grad = self.training and torch.is_grad_enabled() and (
            any(p.requires_grad for p in enc.parameters())
            or any(p.requires_grad for p in self.enc_stsdca.parameters())
            or any(p.requires_grad for p in self.enc_hdca.parameters())
        )
        with torch.enable_grad() if enc_grad else torch.no_grad():
            # Speech mask on 3000-frame mel (`2x` 1500 encoder frames)
            mel_valid = None
            if speech_mask is not None:
                mel_valid = speech_mask.repeat_interleave(2, dim=1)[:, : input_features.size(-1)]
            cond_vec = self.cond_extractor(input_features, valid_frames=mel_valid) if self.cfg.enable_snr_bandwidth_router else None

            x_conv = F.gelu(enc.conv1(input_features.to(torch.bfloat16)))
            x_conv = F.gelu(enc.conv2(x_conv)).permute(0, 2, 1)
            pos_idx = torch.arange(enc.embed_positions.num_embeddings, device=x_conv.device)
            h = x_conv + enc.embed_positions(pos_idx).to(x_conv.dtype)

            stride = max(1, self.cfg.n_enc_layers // 8)
            tap_ids = [min(self.cfg.n_enc_layers, k * stride) for k in range(8)] + [self.cfg.n_enc_layers]
            tap_set = set(tap_ids)
            history: List[Optional[torch.Tensor]] = [h]
            for li in range(self.cfg.n_enc_layers):
                anch, r2, r1 = select_tele_refs(history, anchor_idx=0)
                if enc_grad:
                    h = grad_ckpt(self._run_enc_layer_v2, li, h, anch, r2, r1, cond_vec, use_reentrant=False)
                else:
                    h = self._run_enc_layer_v2(li, h, anch, r2, r1, cond_vec)
                    if li >= 20:
                        drop_j = li - 2
                        if drop_j > 16 and drop_j not in tap_set:
                            history[drop_j] = None
                history.append(h)

            ln_taps = [enc.layer_norm(history[idx]) for idx in tap_ids]  # type: ignore[arg-type]
            bands9 = [ln_taps[0]] + [ln_taps[k] - ln_taps[k - 1] for k in range(1, len(ln_taps))]
            e_top_ref = ln_taps[-1]

            e_mid = bands9[0] + bands9[1] + bands9[2] + bands9[3] + bands9[4] + bands9[5]
            e_mid_pad = F.pad(e_mid, (0, 0, 1, 1), mode="replicate")
            b9_vel = 0.5 * (e_mid_pad[:, 2:, :] - e_mid_pad[:, :-2, :])
            bands10 = list(bands9) + [b9_vel]

            e_conv_ln = enc.layer_norm(x_conv)
            vel_12, lap_12 = compute_spectro_temporal_differentials(ln_taps[3])
            bands12 = list(bands9) + [e_conv_ln, vel_12, lap_12]
            denoise_taps = [ln_taps[1], ln_taps[3], ln_taps[5], ln_taps[8]]
        return bands10, bands12, e_top_ref, denoise_taps, cond_vec

    def _precompute_p0_ckv(
        self, key: str, phys_l: int, bands9: List[torch.Tensor], bands12: List[torch.Tensor], e_top_ref: torch.Tensor, cond_vec: Optional[torch.Tensor], prenorm12=None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c_attn = self.whisper.model.decoder.layers[phys_l].encoder_attn
        kv_base = self.p0_cross_kv_hdca[key].forward_hdca(bands9, e_top_ref, out_dtype=e_top_ref.dtype)
        kv_sts = (
            self.stsdca_cross_kv[key].forward_delta_prenormed(*prenorm12, e_top_ref.dtype, cond_vec=cond_vec)
            if prenorm12 is not None
            else self.stsdca_cross_kv[key].forward_delta(bands12, e_top_ref, cond_vec=cond_vec, out_dtype=e_top_ref.dtype)
        )
        k_src, v_src = (kv_base + kv_sts).unbind(dim=-2)
        B, Te, _ = k_src.shape
        sh = (B, Te, self.cfg.n_heads, self.cfg.head_dim)
        return c_attn.k_proj(k_src).view(sh).transpose(1, 2).contiguous(), c_attn.v_proj(v_src).view(sh).transpose(1, 2).contiguous()

    def _precompute_ref_ckv(
        self, key: str, phys_l: int, bands10: List[torch.Tensor], bands12: List[torch.Tensor], e_top_ref: torch.Tensor, cond_vec: Optional[torch.Tensor], prenorm12=None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c_attn = self.whisper.model.decoder.layers[phys_l].encoder_attn
        kv_b = self.ref_cross_kv_hdca[key].forward_hdca(bands10[:-1], e_top_ref, vel_term=bands10[-1], out_dtype=e_top_ref.dtype)
        kv_s = (
            self.stsdca_cross_kv[key].forward_delta_prenormed(*prenorm12, e_top_ref.dtype, cond_vec=cond_vec)
            if prenorm12 is not None
            else self.stsdca_cross_kv[key].forward_delta(bands12, e_top_ref, cond_vec=cond_vec, out_dtype=e_top_ref.dtype)
        )
        k_in, v_in = (kv_b + kv_s).unbind(dim=-2)
        B, Te, _ = k_in.shape
        sh = (B, Te, self.cfg.n_heads, self.cfg.head_dim)
        return c_attn.k_proj(k_in).view(sh).transpose(1, 2).contiguous(), c_attn.v_proj(v_in).view(sh).transpose(1, 2).contiguous()

    @torch.no_grad()
    def _get_merged_ref_cache(self, device: torch.device, dtype: torch.dtype) -> Dict[str, dict]:
        cached = self.__dict__.get("_merged_ref_cache")
        if cached is not None and cached.get("_meta") == (device, dtype):
            return cached
        dec = self.whisper.model.decoder
        out: Dict[str, dict] = {"_meta": (device, dtype)}  # type: ignore[dict-item]
        if self.cfg.enable_stsdca and self.cfg.max_delib_loops > 1:
            for p_idx in range(1, self.cfg.max_delib_loops):
                for li in range(self.cfg.dec_loop_start, self.cfg.dec_loop_end + 1):
                    key = f"p{p_idx}_l{li}"
                    layer = dec.layers[li]
                    lp: DecoderLoRAPackV2 = self.ref_lora[key]
                    pairs = {
                        "sq": (layer.self_attn.q_proj, lp.sq),
                        "sk": (layer.self_attn.k_proj, lp.sk),
                        "sv": (layer.self_attn.v_proj, lp.sv),
                        "sout": (layer.self_attn.out_proj, lp.sout),
                        "cq": (layer.encoder_attn.q_proj, lp.cq),
                        "cout": (layer.encoder_attn.out_proj, lp.cout),
                        "fc1": (layer.fc1, lp.fc1),
                        "fc2": (layer.fc2, lp.fc2),
                    }
                    ml = {}
                    for nm, (bl, lm) in pairs.items():
                        wm = (bl.weight.float() + lm.scale * (lm.lora_B.weight.float() @ lm.lora_A.weight.float())).to(device=device, dtype=dtype).contiguous()
                        bm = bl.bias.to(device=device, dtype=dtype).contiguous() if bl.bias is not None else None
                        ml[nm] = (wm, bm)
                    out[key] = ml
        elif not self.cfg.enable_stsdca and self.control_dec_lora is not None:
            for li in range(self.cfg.n_dec_layers):
                layer = dec.layers[li]
                lp = self.control_dec_lora[li]
                pairs = {
                    "sq": (layer.self_attn.q_proj, lp.sq),
                    "sk": (layer.self_attn.k_proj, lp.sk),
                    "sv": (layer.self_attn.v_proj, lp.sv),
                    "sout": (layer.self_attn.out_proj, lp.sout),
                    "cq": (layer.encoder_attn.q_proj, lp.cq),
                    "cout": (layer.encoder_attn.out_proj, lp.cout),
                    "fc1": (layer.fc1, lp.fc1),
                    "fc2": (layer.fc2, lp.fc2),
                }
                ml = {}
                for nm, (bl, lm) in pairs.items():
                    wm = (bl.weight.float() + lm.scale * (lm.lora_B.weight.float() @ lm.lora_A.weight.float())).to(device=device, dtype=dtype).contiguous()
                    bm = bl.bias.to(device=device, dtype=dtype).contiguous() if bl.bias is not None else None
                    ml[nm] = (wm, bm)
                out[f"ctrl_l{li}"] = ml
        self.__dict__["_merged_ref_cache"] = out
        return out

    def forward_train(
        self,
        input_features: torch.Tensor,
        speech_mask: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        decoder_attention_mask: torch.Tensor,
        draft_ids: Optional[torch.Tensor] = None,
        draft_uncert_3: Optional[torch.Tensor] = None,
        draft_pad_mask: Optional[torch.Tensor] = None,
        num_loops: int = 1,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], Optional[torch.Tensor]]:
        """Unified training forward returning `([logits_1, ..., logits_K], denoise_taps, critic_pred_wer)`."""
        bands10, bands12, e_top_ref, denoise_taps, cond_vec = self.encode_audio(input_features, speech_mask)
        dec = self.whisper.model.decoder
        B, L = decoder_input_ids.shape
        pos_ids = torch.arange(L, device=decoder_input_ids.device).unsqueeze(0)
        x_emb = (dec.embed_tokens(decoder_input_ids) + dec.embed_positions.weight[pos_ids]).to(torch.bfloat16)

        idx = torch.arange(L, device=x_emb.device)
        causal_b = (idx.view(1, 1, L, 1) >= idx.view(1, 1, 1, L)) & decoder_attention_mask.to(torch.bool).view(B, 1, 1, L)
        causal_mask = torch.zeros((B, 1, L, L), device=x_emb.device, dtype=x_emb.dtype).masked_fill(~causal_b, -1e4)

        # Stage-0 Data-Only Control (`enable_stsdca == False`)
        if not self.cfg.enable_stsdca:
            h = x_emb
            H, HD, D = self.cfg.n_heads, self.cfg.head_dim, self.cfg.d_model
            sh_e = (B, e_top_ref.size(1), H, HD)
            sh_d = (B, L, H, HD)
            for li in range(self.cfg.n_dec_layers):
                layer = dec.layers[li]
                s_attn, c_attn = layer.self_attn, layer.encoder_attn
                lp = self.control_dec_lora[li]
                sn = layer.self_attn_layer_norm(h)
                sq = ((s_attn.q_proj(sn) + lp.sq(sn)) * s_attn.scaling).view(sh_d).transpose(1, 2)
                sk = (s_attn.k_proj(sn) + lp.sk(sn)).view(sh_d).transpose(1, 2)
                sv = (s_attn.v_proj(sn) + lp.sv(sn)).view(sh_d).transpose(1, 2)
                syo = F.scaled_dot_product_attention(sq, sk, sv, attn_mask=causal_mask, is_causal=False, scale=1.0).transpose(1, 2).reshape(B, L, D)
                h = h + s_attn.out_proj(syo) + lp.sout(syo)

                cn = layer.encoder_attn_layer_norm(h)
                cq = ((c_attn.q_proj(cn) + lp.cq(cn)) * c_attn.scaling).view(sh_d).transpose(1, 2)
                ck = c_attn.k_proj(e_top_ref).view(sh_e).transpose(1, 2)
                cv = c_attn.v_proj(e_top_ref).view(sh_e).transpose(1, 2)
                cyo = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=None, is_causal=False, scale=1.0).transpose(1, 2).reshape(B, L, D)
                h = h + c_attn.out_proj(cyo) + lp.cout(cyo)

                mn = layer.final_layer_norm(h)
                fh = layer.activation_fn(layer.fc1(mn) + lp.fc1(mn))
                h = h + layer.fc2(fh) + lp.fc2(fh)
            return [self.whisper.proj_out(dec.layer_norm(h))], denoise_taps, None

        # Stage-1 & Stage-2 V2 Architecture
        bands9 = bands10[:9]
        H, HD, D = self.cfg.n_heads, self.cfg.head_dim, self.cfg.d_model
        loop_s = self.cfg.dec_loop_start
        loop_l1, loop_l2, readout_l = loop_s, loop_s + 1, self.cfg.dec_loop_end

        def _p0_visit(key: str, phys_l: int, hc: torch.Tensor, d0, d1, d2, d3) -> Tuple[torch.Tensor, torch.Tensor]:
            layer = dec.layers[phys_l]
            s_attn, c_attn = layer.self_attn, layer.encoder_attn
            dca = self.dec_hdca[str(phys_l)] if (str(phys_l) in self.dec_hdca and d3 is not None) else None
            q_in, k_in, v_in = dca.compose_qkv(d0, d1, d2, d3, hc) if (dca is not None and d3 is not None) else (hc, hc, hc)
            sh = (B, L, H, HD)
            sq = (s_attn.q_proj(layer.self_attn_layer_norm(q_in)) * s_attn.scaling).view(sh).transpose(1, 2)
            sk = s_attn.k_proj(self.dec_k_ln[phys_l](k_in)).view(sh).transpose(1, 2)
            sv = s_attn.v_proj(self.dec_v_ln[phys_l](v_in)).view(sh).transpose(1, 2)
            s_delta = s_attn.out_proj(F.scaled_dot_product_attention(sq, sk, sv, attn_mask=causal_mask, is_causal=False, scale=1.0).transpose(1, 2).reshape(B, L, D))
            h_s = hc + s_delta

            if dca is not None and d3 is not None:
                md1 = (d1 + d2) if (d1 is not None and d2 is not None) else (d1 if d1 is not None else d2)
                cq_in = dca.compose_cross_q(d0, md1, d3, s_delta, h_s)
            else:
                cq_in = h_s
            cq = (c_attn.q_proj(layer.encoder_attn_layer_norm(cq_in)) * c_attn.scaling).view(sh).transpose(1, 2)
            ck, cv = self._precompute_p0_ckv(key, phys_l, bands9, bands12, e_top_ref, cond_vec)
            c_delta = c_attn.out_proj(F.scaled_dot_product_attention(cq, ck, cv, attn_mask=None, is_causal=False, scale=1.0).transpose(1, 2).reshape(B, L, D))
            v_mod, _ = self.verify_gates[key](s_delta, c_delta)
            h_c = h_s + c_delta + v_mod

            if dca is not None and d3 is not None:
                md1b = (d1 + d2 + d3) if (d1 is not None and d2 is not None) else ((d1 if d1 is not None else d2) + d3 if (d1 is not None or d2 is not None) else d3)
                mlp_in = dca.compose_mlp(d0, md1b, s_delta, c_delta, h_c)
            else:
                mlp_in = h_c
            return h_c + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(mlp_in)))), c_delta

        hist_stem = [x_emb]
        h_cur = x_emb
        for li in range(loop_s):
            d0, d1, d2, d3 = extract_tele_deltas(hist_stem, h_cur, anchor_idx=1) if li >= 1 else (None, None, None, None)
            h_cur, _ = _p0_visit(f"p0_l{li}", li, h_cur, d0, d1, d2, d3)
            hist_stem.append(h_cur)
        h_entry = h_cur

        d0_1, d1_1, d2_1, d3_1 = extract_tele_deltas(hist_stem, h_entry, anchor_idx=1)
        h1_p0, _ = _p0_visit(f"p0_l{loop_l1}", loop_l1, h_entry, d0_1, d1_1, d2_1, d3_1)
        d0_2, d1_2, d2_2, d3_2 = extract_tele_deltas(hist_stem + [h1_p0], h1_p0, anchor_idx=1)
        h2_p0, cdelta2_prev = _p0_visit(f"p0_l{loop_l2}", loop_l2, h1_p0, d0_2, d1_2, d2_2, d3_2)
        d0_3, d1_3, d2_3, d3_3 = extract_tele_deltas(hist_stem + [h1_p0, h2_p0], h2_p0, anchor_idx=1)
        h_ro_p0, _ = _p0_visit(f"p0_l{readout_l}", readout_l, h2_p0, d0_3, d1_3, d2_3, d3_3)

        pass_logits: List[torch.Tensor] = [self.whisper.proj_out(dec.layer_norm(h_ro_p0))]
        critic_pred: Optional[torch.Tensor] = None

        if num_loops <= 1:
            return pass_logits, denoise_taps, None

        # Train Bidirectional Sequence-Level Acoustic-Draft WER Critic on candidate drafts (`no generator copy shortcut!`)
        if draft_ids is not None and draft_uncert_3 is not None and draft_pad_mask is not None:
            sf_m = speech_mask.float().unsqueeze(-1)
            aud_sum = (e_top_ref.detach().float() * sf_m).sum(dim=1) / sf_m.sum(dim=1).clamp_min(1.0)
            d_emb = dec.embed_tokens(draft_ids).detach()
            _, critic_pred = self.draft_critique(d_emb, draft_uncert_3, draft_pad_mask, aud_sum)

        def _ref_visit(key: str, phys_l: int, hc: torch.Tensor, d0, d1, d2, d3) -> Tuple[torch.Tensor, torch.Tensor]:
            layer = dec.layers[phys_l]
            s_attn, c_attn = layer.self_attn, layer.encoder_attn
            dca = self.dec_hdca[str(phys_l)]
            lp: DecoderLoRAPackV2 = self.ref_lora[key]
            q_in, k_in, v_in = dca.compose_qkv(d0, d1, d2, d3, hc)
            sh = (B, L, H, HD)
            qn, kn, vn = layer.self_attn_layer_norm(q_in), self.dec_k_ln[phys_l](k_in), self.dec_v_ln[phys_l](v_in)
            sq = ((s_attn.q_proj(qn) + lp.sq(qn)) * s_attn.scaling).view(sh).transpose(1, 2)
            sk = (s_attn.k_proj(kn) + lp.sk(kn)).view(sh).transpose(1, 2)
            sv = (s_attn.v_proj(vn) + lp.sv(vn)).view(sh).transpose(1, 2)
            syo = F.scaled_dot_product_attention(sq, sk, sv, attn_mask=causal_mask, is_causal=False, scale=1.0).transpose(1, 2).reshape(B, L, D)
            s_delta = s_attn.out_proj(syo) + lp.sout(syo)
            h_s = hc + s_delta

            md1 = (d1 + d2) if (d1 is not None and d2 is not None) else (d1 if d1 is not None else d2)
            cqn = layer.encoder_attn_layer_norm(dca.compose_cross_q(d0, md1, d3, s_delta, h_s))
            cq = ((c_attn.q_proj(cqn) + lp.cq(cqn)) * c_attn.scaling).view(sh).transpose(1, 2)
            ck, cv = self._precompute_ref_ckv(key, phys_l, bands10, bands12, e_top_ref, cond_vec)
            cyo = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=None, is_causal=False, scale=1.0).transpose(1, 2).reshape(B, L, D)
            c_delta = c_attn.out_proj(cyo) + lp.cout(cyo)

            v_mod, _ = self.verify_gates[key](s_delta, c_delta)
            h_c = h_s + c_delta + v_mod

            md1b = (d1 + d2 + d3) if (d1 is not None and d2 is not None) else ((d1 if d1 is not None else d2) + d3 if (d1 is not None or d2 is not None) else d3)
            mn = layer.final_layer_norm(dca.compose_mlp(d0, md1b, s_delta, c_delta, h_c))
            fh = layer.activation_fn(layer.fc1(mn) + lp.fc1(mn))
            return h_c + layer.fc2(fh) + lp.fc2(fh), c_delta

        h1_cur, h2_cur = h1_p0, h2_p0
        for p_idx in range(1, min(num_loops, self.cfg.max_delib_loops)):
            z_base, _ = self.bridges[p_idx - 1](h_entry, h1_cur - h_entry, h2_cur - h1_cur)
            z_in = self.ev_bridges[p_idx - 1](z_base, h2_cur, cdelta2_prev)
            ref_stem = hist_stem[:-1] + [z_in]

            dr0_1, dr1_1, dr2_1, dr3_1 = extract_tele_deltas(ref_stem, z_in, anchor_idx=1)
            h1_cand, _ = _ref_visit(f"p{p_idx}_l{loop_l1}", loop_l1, z_in, dr0_1, dr1_1, dr2_1, dr3_1)
            dr0_2, dr1_2, dr2_2, dr3_2 = extract_tele_deltas(ref_stem + [h1_cand], h1_cand, anchor_idx=1)
            h2_cand, cdelta2_prev = _ref_visit(f"p{p_idx}_l{loop_l2}", loop_l2, h1_cand, dr0_2, dr1_2, dr2_2, dr3_2)

            u1, _ = self.ode_gates_l1[p_idx - 1](h1_cur, h1_cand)
            u2, _ = self.ode_gates_l2[p_idx - 1](h2_cur, h2_cand)
            h1_cur, _ = self.halpern_l1[p_idx - 1](u1, h1_p0)
            h2_cur, _ = self.halpern_l2[p_idx - 1](u2, h2_p0)

            dr0_3, dr1_3, dr2_3, dr3_3 = extract_tele_deltas(hist_stem + [h1_cur, h2_cur], h2_cur, anchor_idx=1)
            h_ro_p, _ = _ref_visit(f"p{p_idx}_l{readout_l}", readout_l, h2_cur, dr0_3, dr1_3, dr2_3, dr3_3)
            pass_logits.append(self.whisper.proj_out(dec.layer_norm(h_ro_p)))

        return pass_logits, denoise_taps, critic_pred

    @torch.inference_mode()
    def _decode_pass_static_kv(
        self,
        bands10: List[torch.Tensor],
        bands12: List[torch.Tensor],
        e_top_ref: torch.Tensor,
        cond_vec: Optional[torch.Tensor],
        speech_mask: torch.Tensor,
        pass_idx: int = 0,
        draft_ids: Optional[torch.Tensor] = None,
        draft_uncert_3: Optional[torch.Tensor] = None,
        draft_pad_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 256,
    ) -> Tuple[List[str], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Static-KV greedy decode for Pass `pass_idx` (`0` = `1:1`, `1` = `1:2`, `2` = `1:3`).

        Returns `(texts, tok_ids, pad_mask, uncert_3, min_probs, seq_risk_scores)`.
        """
        B = e_top_ref.size(0)
        device = e_top_ref.device
        dtype = e_top_ref.dtype
        dec = self.whisper.model.decoder
        Lp = len(self.prompt_prefix)
        total_cap = min(448, Lp + max_new_tokens + 2)
        max_new_tokens = total_cap - Lp - 1
        H, HD, D = self.cfg.n_heads, self.cfg.head_dim, self.cfg.d_model

        prefix_ids = torch.tensor(self.prompt_prefix, device=device, dtype=torch.long).unsqueeze(0).expand(B, Lp)
        p_pos = torch.arange(Lp, device=device)
        prefill_emb = (dec.embed_tokens(prefix_ids) + dec.embed_positions.weight[p_pos].unsqueeze(0)).to(dtype)
        prefill_mask = torch.zeros((1, 1, Lp, Lp), device=device, dtype=dtype).masked_fill(p_pos.view(1, 1, Lp, 1) < p_pos.view(1, 1, 1, Lp), -1e4)

        # Stage-0 Control fast static-KV decode
        if not self.cfg.enable_stsdca:
            merged_ctrl = self._get_merged_ref_cache(device, dtype)
            sh_e = (B, e_top_ref.size(1), H, HD)
            ckv_ctrl = [
                (
                    dec.layers[li].encoder_attn.k_proj(e_top_ref).view(sh_e).transpose(1, 2).contiguous(),
                    dec.layers[li].encoder_attn.v_proj(e_top_ref).view(sh_e).transpose(1, 2).contiguous(),
                )
                for li in range(self.cfg.n_dec_layers)
            ]
            sk_c = torch.zeros((self.cfg.n_dec_layers, B, H, total_cap, HD), device=device, dtype=dtype)
            sv_c = torch.zeros((self.cfg.n_dec_layers, B, H, total_cap, HD), device=device, dtype=dtype)

            def _step_ctrl(xe: torch.Tensor, w_sl, kv_e: int, am):
                hc = xe
                Lq = hc.size(1)
                sh = (B, Lq, H, HD)
                for li in range(self.cfg.n_dec_layers):
                    layer = dec.layers[li]
                    mw = merged_ctrl[f"ctrl_l{li}"]
                    sn = layer.self_attn_layer_norm(hc)
                    sq = (F.linear(sn, *mw["sq"]) * layer.self_attn.scaling).view(sh).transpose(1, 2)
                    sk_c[li, :, :, w_sl, :] = F.linear(sn, *mw["sk"]).view(sh).transpose(1, 2)
                    sv_c[li, :, :, w_sl, :] = F.linear(sn, *mw["sv"]).view(sh).transpose(1, 2)
                    syo = F.scaled_dot_product_attention(sq, sk_c[li, :, :, :kv_e, :], sv_c[li, :, :, :kv_e, :], attn_mask=am, is_causal=False, scale=1.0)
                    hc = hc + F.linear(syo.transpose(1, 2).reshape(B, Lq, D).contiguous(), *mw["sout"])

                    cqn = layer.encoder_attn_layer_norm(hc)
                    cq = (F.linear(cqn, *mw["cq"]) * layer.encoder_attn.scaling).view(sh).transpose(1, 2)
                    ck, cv = ckv_ctrl[li]
                    cyo = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=None, is_causal=False, scale=1.0)
                    hc = hc + F.linear(cyo.transpose(1, 2).reshape(B, Lq, D).contiguous(), *mw["cout"])

                    fh = layer.activation_fn(F.linear(layer.final_layer_norm(hc), *mw["fc1"]))
                    hc = hc + F.linear(fh, *mw["fc2"])
                lg = self.whisper.proj_out(dec.layer_norm(hc[:, -1:, :]))[:, 0, :]
                lg[:, self.timestamp_begin :] = -1e9
                return lg

            step_fn = _step_ctrl
        else:
            bands9 = bands10[:9]
            prenorm12 = self.stsdca_cross_kv["p0_l0"].prenormalize_sources(bands12, e_top_ref, dtype)
            loop_s = self.cfg.dec_loop_start
            loop_l1, loop_l2, readout_l = loop_s, loop_s + 1, self.cfg.dec_loop_end

            p0_needed = list(range(self.cfg.n_dec_layers)) if pass_idx == 0 else list(range(readout_l))
            p0_ckv = {f"p0_l{li}": self._precompute_p0_ckv(f"p0_l{li}", li, bands9, bands12, e_top_ref, cond_vec, prenorm12) for li in p0_needed}

            ref_ckv = {}
            if pass_idx == 0:
                tot_slots = self.cfg.n_dec_layers
                merged_ref = {}
            else:
                for p_i in range(1, pass_idx + 1):
                    l_list = (loop_l1, loop_l2, readout_l) if p_i == pass_idx else (loop_l1, loop_l2)
                    for li in l_list:
                        k = f"p{p_i}_l{li}"
                        ref_ckv[k] = self._precompute_ref_ckv(k, li, bands10, bands12, e_top_ref, cond_vec, prenorm12)
                tot_slots = readout_l + 2 * pass_idx + 1
                merged_ref = self._get_merged_ref_cache(device, dtype)

            sk_cache = torch.zeros((tot_slots, B, H, total_cap, HD), device=device, dtype=dtype)
            sv_cache = torch.zeros((tot_slots, B, H, total_cap, HD), device=device, dtype=dtype)

            def _s_p0(slot: int, key: str, phys_l: int, hc: torch.Tensor, hist: List[torch.Tensor], w_sl, kv_e: int, am):
                layer = dec.layers[phys_l]
                s_attn, c_attn = layer.self_attn, layer.encoder_attn
                dca = self.dec_hdca[str(phys_l)] if (str(phys_l) in self.dec_hdca and len(hist) > 1) else None
                if dca is not None:
                    d0, d1, d2, d3 = extract_tele_deltas(hist, hc, anchor_idx=1)
                    q_in, k_in, v_in = dca.compose_qkv(d0, d1, d2, d3, hc)
                else:
                    d0 = d1 = d2 = d3 = None
                    q_in = k_in = v_in = hc
                Lq = hc.size(1)
                sh = (B, Lq, H, HD)
                sq = (s_attn.q_proj(layer.self_attn_layer_norm(q_in)) * s_attn.scaling).view(sh).transpose(1, 2)
                sk_cache[slot, :, :, w_sl, :] = s_attn.k_proj(self.dec_k_ln[phys_l](k_in)).view(sh).transpose(1, 2)
                sv_cache[slot, :, :, w_sl, :] = s_attn.v_proj(self.dec_v_ln[phys_l](v_in)).view(sh).transpose(1, 2)
                s_delta = s_attn.out_proj(
                    F.scaled_dot_product_attention(sq, sk_cache[slot, :, :, :kv_e, :], sv_cache[slot, :, :, :kv_e, :], attn_mask=am, is_causal=False, scale=1.0)
                    .transpose(1, 2)
                    .reshape(B, Lq, D)
                    .contiguous()
                )
                h_s = hc + s_delta
                if dca is not None and d3 is not None:
                    md1 = (d1 + d2) if (d1 is not None and d2 is not None) else (d1 if d1 is not None else d2)
                    cq_in = dca.compose_cross_q(d0, md1, d3, s_delta, h_s)
                else:
                    cq_in = h_s
                cq = (c_attn.q_proj(layer.encoder_attn_layer_norm(cq_in)) * c_attn.scaling).view(sh).transpose(1, 2)
                ck, cv = p0_ckv[key]
                c_delta = c_attn.out_proj(F.scaled_dot_product_attention(cq, ck, cv, attn_mask=None, is_causal=False, scale=1.0).transpose(1, 2).reshape(B, Lq, D).contiguous())
                v_mod, _ = self.verify_gates[key](s_delta, c_delta)
                h_c = h_s + c_delta + v_mod
                if dca is not None and d3 is not None:
                    md1b = (d1 + d2 + d3) if (d1 is not None and d2 is not None) else ((d1 if d1 is not None else d2) + d3 if (d1 is not None or d2 is not None) else d3)
                    mlp_in = dca.compose_mlp(d0, md1b, s_delta, c_delta, h_c)
                else:
                    mlp_in = h_c
                return h_c + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(mlp_in)))), c_delta

            def _s_ref(slot: int, key: str, phys_l: int, hc: torch.Tensor, d0, d1, d2, d3, w_sl, kv_e: int, am):
                layer = dec.layers[phys_l]
                dca = self.dec_hdca[str(phys_l)]
                mw = merged_ref[key]
                q_in, k_in, v_in = dca.compose_qkv(d0, d1, d2, d3, hc)
                Lq = hc.size(1)
                sh = (B, Lq, H, HD)
                sq = (F.linear(layer.self_attn_layer_norm(q_in), *mw["sq"]) * layer.self_attn.scaling).view(sh).transpose(1, 2)
                sk_cache[slot, :, :, w_sl, :] = F.linear(self.dec_k_ln[phys_l](k_in), *mw["sk"]).view(sh).transpose(1, 2)
                sv_cache[slot, :, :, w_sl, :] = F.linear(self.dec_v_ln[phys_l](v_in), *mw["sv"]).view(sh).transpose(1, 2)
                s_delta = F.linear(
                    F.scaled_dot_product_attention(sq, sk_cache[slot, :, :, :kv_e, :], sv_cache[slot, :, :, :kv_e, :], attn_mask=am, is_causal=False, scale=1.0)
                    .transpose(1, 2)
                    .reshape(B, Lq, D)
                    .contiguous(),
                    *mw["sout"],
                )
                h_s = hc + s_delta
                md1 = (d1 + d2) if (d1 is not None and d2 is not None) else (d1 if d1 is not None else d2)
                cq = (F.linear(layer.encoder_attn_layer_norm(dca.compose_cross_q(d0, md1, d3, s_delta, h_s)), *mw["cq"]) * layer.encoder_attn.scaling).view(sh).transpose(1, 2)
                ck, cv = ref_ckv[key]
                c_delta = F.linear(
                    F.scaled_dot_product_attention(cq, ck, cv, attn_mask=None, is_causal=False, scale=1.0).transpose(1, 2).reshape(B, Lq, D).contiguous(),
                    *mw["cout"],
                )
                v_mod, _ = self.verify_gates[key](s_delta, c_delta)
                h_c = h_s + c_delta + v_mod
                md1b = (d1 + d2 + d3) if (d1 is not None and d2 is not None) else ((d1 if d1 is not None else d2) + d3 if (d1 is not None or d2 is not None) else d3)
                fh = layer.activation_fn(F.linear(layer.final_layer_norm(dca.compose_mlp(d0, md1b, s_delta, c_delta, h_c)), *mw["fc1"]))
                return h_c + F.linear(fh, *mw["fc2"]), c_delta

            def _step_v2(xe: torch.Tensor, w_sl, kv_e: int, am):
                hs = [xe]
                hc = xe
                for li in range(loop_s):
                    hc, _ = _s_p0(li, f"p0_l{li}", li, hc, hs, w_sl, kv_e, am)
                    hs.append(hc)
                h_en = hc
                h1_0, _ = _s_p0(loop_l1, f"p0_l{loop_l1}", loop_l1, h_en, hs, w_sl, kv_e, am)
                h2_0, cd_prev = _s_p0(loop_l2, f"p0_l{loop_l2}", loop_l2, h1_0, hs + [h1_0], w_sl, kv_e, am)
                if pass_idx == 0:
                    h_ro, _ = _s_p0(readout_l, f"p0_l{readout_l}", readout_l, h2_0, hs + [h1_0, h2_0], w_sl, kv_e, am)
                else:
                    h1_c, h2_c = h1_0, h2_0
                    for p_i in range(1, pass_idx + 1):
                        zb, _ = self.bridges[p_i - 1](h_en, h1_c - h_en, h2_c - h1_c)
                        zi = self.ev_bridges[p_i - 1](zb, h2_c, cd_prev)
                        rs = hs[:-1] + [zi]
                        sl1 = readout_l + (p_i - 1) * 2
                        d01, d11, d21, d31 = extract_tele_deltas(rs, zi, anchor_idx=1)
                        h1_cd, _ = _s_ref(sl1, f"p{p_i}_l{loop_l1}", loop_l1, zi, d01, d11, d21, d31, w_sl, kv_e, am)
                        d02, d12, d22, d32 = extract_tele_deltas(rs + [h1_cd], h1_cd, anchor_idx=1)
                        h2_cd, cd_prev = _s_ref(sl1 + 1, f"p{p_i}_l{loop_l2}", loop_l2, h1_cd, d02, d12, d22, d32, w_sl, kv_e, am)
                        u1, _ = self.ode_gates_l1[p_i - 1](h1_c, h1_cd)
                        u2, _ = self.ode_gates_l2[p_i - 1](h2_c, h2_cd)
                        h1_c, _ = self.halpern_l1[p_i - 1](u1, h1_0)
                        h2_c, _ = self.halpern_l2[p_i - 1](u2, h2_0)
                    d03, d13, d23, d33 = extract_tele_deltas(hs + [h1_c, h2_c], h2_c, anchor_idx=1)
                    h_ro, _ = _s_ref(tot_slots - 1, f"p{pass_idx}_l{readout_l}", readout_l, h2_c, d03, d13, d23, d33, w_sl, kv_e, am)
                lg = self.whisper.proj_out(dec.layer_norm(h_ro[:, -1:, :]))[:, 0, :]
                lg[:, self.timestamp_begin :] = -1e9
                return lg

            step_fn = _step_v2

        logits_0 = step_fn(prefill_emb, slice(0, Lp), Lp, prefill_mask)
        for bs_tok in self.begin_suppress:
            logits_0[:, bs_tok] = -1e9

        def _tok_stats(lg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            probs = F.softmax(lg.float(), dim=-1)
            top2_p, top2_i = torch.topk(probs, k=2, dim=-1)
            p1 = top2_p[:, 0]
            margin = top2_p[:, 0] - top2_p[:, 1]
            lp1 = torch.log(p1.clamp_min(1e-8))
            return top2_i[:, 0], p1, margin, lp1

        next_tok, p1_0, mar_0, lp_0 = _tok_stats(logits_0)
        finished = next_tok == self.eos_id
        gen_tokens = [next_tok]
        gen_p1 = [torch.where(finished, torch.ones_like(p1_0), p1_0)]
        gen_mar = [torch.where(finished, torch.ones_like(mar_0), mar_0)]
        sum_logp = torch.where(finished, torch.zeros_like(lp_0), lp_0)
        tok_cnt = (~finished).float()
        cur_len = Lp

        for _ in range(max_new_tokens - 1):
            if bool(finished.all()):
                break
            step_emb = (dec.embed_tokens(next_tok.unsqueeze(1)) + dec.embed_positions.weight[cur_len : cur_len + 1].unsqueeze(0)).to(dtype)
            lg_t = step_fn(step_emb, slice(cur_len, cur_len + 1), cur_len + 1, None)
            cur_len += 1
            cand, p1_t, mar_t, lp_t = _tok_stats(lg_t)
            was_fin = finished
            next_tok = torch.where(was_fin, torch.full_like(cand, self.eos_id), cand)
            gen_tokens.append(next_tok)
            gen_p1.append(torch.where(was_fin | (next_tok == self.eos_id), torch.ones_like(p1_t), p1_t))
            gen_mar.append(torch.where(was_fin | (next_tok == self.eos_id), torch.ones_like(mar_t), mar_t))
            active_tok = ~was_fin
            sum_logp = sum_logp + torch.where(active_tok, lp_t, torch.zeros_like(lp_t))
            tok_cnt = tok_cnt + active_tok.float()
            finished = finished | (next_tok == self.eos_id)
            if len(gen_tokens) >= 16:
                gt12 = torch.stack(gen_tokens[-12:], dim=1)
                finished = finished | (gt12[:, :6] == gt12[:, 6:]).all(dim=1)

        tok_mat = torch.stack(gen_tokens, dim=1)
        p1_mat = torch.stack(gen_p1, dim=1)
        mar_mat = torch.stack(gen_mar, dim=1)
        pad_mask = tok_mat == self.eos_id
        uncert_3 = torch.stack([p1_mat, 1.0 - p1_mat, mar_mat], dim=-1)
        min_probs = p1_mat.amin(dim=-1)
        avg_neg_logp = -(sum_logp / tok_cnt.clamp_min(1.0))

        # Score with `Acoustic-Draft WER Critic` when V2 deliberation is enabled
        if self.cfg.enable_stsdca and hasattr(self, "draft_critique"):
            sf_m = speech_mask.float().unsqueeze(-1)
            aud_sum = (e_top_ref.float() * sf_m).sum(dim=1) / sf_m.sum(dim=1).clamp_min(1.0)
            _, pred_wer = self.draft_critique(dec.embed_tokens(tok_mat), uncert_3, pad_mask, aud_sum)
            risk_score = avg_neg_logp + self.cfg.critic_risk_weight * pred_wer
        else:
            risk_score = avg_neg_logp

        txts = [t.strip() for t in self.tokenizer.batch_decode(tok_mat, skip_special_tokens=True)]
        return txts, tok_mat, pad_mask, uncert_3, min_probs, risk_score

    @torch.inference_mode()
    def _score_candidates_calibrated(
        self,
        bands10_sub: List[torch.Tensor],
        bands12_sub: List[torch.Tensor],
        e_top_sub: torch.Tensor,
        cond_sub: Optional[torch.Tensor],
        smask_sub: torch.Tensor,
        cand_texts: List[str],
        num_loops: int,
    ) -> torch.Tensor:
        """Evaluates `cand_texts` under identical calibrated Joint Multi-Pass Decoder NLL + Bidirectional Critic."""
        N = len(cand_texts)
        device = e_top_sub.device
        dec = self.whisper.model.decoder
        pref = list(self.prompt_prefix)
        Lp = len(pref)
        seqs, lbls, raw_toks = [], [], []
        for t in cand_texts:
            toks = self.tokenizer.encode(" " + t.strip(), add_special_tokens=False)[:260]
            raw_toks.append(toks if toks else [self.eos_id])
            full = pref + toks + [self.eos_id]
            seqs.append(full[:-1])
            lbls.append([-100] * (Lp - 1) + toks + [self.eos_id])
        max_l = min(444, max(len(s) for s in seqs))
        dec_in = torch.full((N, max_l), self.pad_id, device=device, dtype=torch.long)
        dec_am = torch.zeros((N, max_l), device=device, dtype=torch.long)
        labels = torch.full((N, max_l), -100, device=device, dtype=torch.long)
        for i, (s, lb) in enumerate(zip(seqs, lbls)):
            sl = min(max_l, len(s))
            dec_in[i, :sl] = torch.tensor(s[:sl], device=device, dtype=torch.long)
            dec_am[i, :sl] = 1
            labels[i, :sl] = torch.tensor(lb[:sl], device=device, dtype=torch.long)

        # Parallel teacher-forced decoder pass over cached acoustic bands (`0` encoder compute!)
        pos_ids = torch.arange(max_l, device=device).unsqueeze(0)
        x_emb = (dec.embed_tokens(dec_in) + dec.embed_positions.weight[pos_ids]).to(e_top_sub.dtype)
        idx = torch.arange(max_l, device=device)
        cb = (idx.view(1, 1, max_l, 1) >= idx.view(1, 1, 1, max_l)) & dec_am.bool().view(N, 1, 1, max_l)
        cmask = torch.zeros((N, 1, max_l, max_l), device=device, dtype=x_emb.dtype).masked_fill(~cb, -1e4)

        bands9 = bands10_sub[:9]
        H, HD, D = self.cfg.n_heads, self.cfg.head_dim, self.cfg.d_model
        loop_s = self.cfg.dec_loop_start
        loop_l1, loop_l2, readout_l = loop_s, loop_s + 1, self.cfg.dec_loop_end
        merged_ref = self._get_merged_ref_cache(device, x_emb.dtype)

        def _pv(key: str, phys_l: int, hc: torch.Tensor, d0, d1, d2, d3):
            layer = dec.layers[phys_l]
            s_attn, c_attn = layer.self_attn, layer.encoder_attn
            dca = self.dec_hdca[str(phys_l)] if (str(phys_l) in self.dec_hdca and d3 is not None) else None
            q_in, k_in, v_in = dca.compose_qkv(d0, d1, d2, d3, hc) if (dca is not None and d3 is not None) else (hc, hc, hc)
            sh = (N, max_l, H, HD)
            sq = (s_attn.q_proj(layer.self_attn_layer_norm(q_in)) * s_attn.scaling).view(sh).transpose(1, 2)
            sk = s_attn.k_proj(self.dec_k_ln[phys_l](k_in)).view(sh).transpose(1, 2)
            sv = s_attn.v_proj(self.dec_v_ln[phys_l](v_in)).view(sh).transpose(1, 2)
            sd = s_attn.out_proj(F.scaled_dot_product_attention(sq, sk, sv, attn_mask=cmask, is_causal=False, scale=1.0).transpose(1, 2).reshape(N, max_l, D))
            hs = hc + sd
            md1 = (d1 + d2) if (d1 is not None and d2 is not None) else (d1 if d1 is not None else d2)
            cqi = dca.compose_cross_q(d0, md1, d3, sd, hs) if (dca is not None and d3 is not None) else hs
            cq = (c_attn.q_proj(layer.encoder_attn_layer_norm(cqi)) * c_attn.scaling).view(sh).transpose(1, 2)
            ck, cv = self._precompute_p0_ckv(key, phys_l, bands9, bands12_sub, e_top_sub, cond_sub)
            cd = c_attn.out_proj(F.scaled_dot_product_attention(cq, ck, cv, attn_mask=None, is_causal=False, scale=1.0).transpose(1, 2).reshape(N, max_l, D))
            vm_g, _ = self.verify_gates[key](sd, cd)
            hc2 = hs + cd + vm_g
            if dca is not None and d3 is not None:
                md1b = (d1 + d2 + d3) if (d1 is not None and d2 is not None) else ((d1 if d1 is not None else d2) + d3 if (d1 is not None or d2 is not None) else d3)
                mi = dca.compose_mlp(d0, md1b, sd, cd, hc2)
            else:
                mi = hc2
            return hc2 + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(mi)))), cd

        def _rv(key: str, phys_l: int, hc: torch.Tensor, d0, d1, d2, d3):
            layer = dec.layers[phys_l]
            dca = self.dec_hdca[str(phys_l)]
            mw = merged_ref[key]
            q_in, k_in, v_in = dca.compose_qkv(d0, d1, d2, d3, hc)
            sh = (N, max_l, H, HD)
            sq = (F.linear(layer.self_attn_layer_norm(q_in), *mw["sq"]) * layer.self_attn.scaling).view(sh).transpose(1, 2)
            sk = F.linear(self.dec_k_ln[phys_l](k_in), *mw["sk"]).view(sh).transpose(1, 2)
            sv = F.linear(self.dec_v_ln[phys_l](v_in), *mw["sv"]).view(sh).transpose(1, 2)
            sd = F.linear(F.scaled_dot_product_attention(sq, sk, sv, attn_mask=cmask, is_causal=False, scale=1.0).transpose(1, 2).reshape(N, max_l, D), *mw["sout"])
            hs = hc + sd
            md1 = (d1 + d2) if (d1 is not None and d2 is not None) else (d1 if d1 is not None else d2)
            cq = (F.linear(layer.encoder_attn_layer_norm(dca.compose_cross_q(d0, md1, d3, sd, hs)), *mw["cq"]) * layer.encoder_attn.scaling).view(sh).transpose(1, 2)
            ck, cv = self._precompute_ref_ckv(key, phys_l, bands10_sub, bands12_sub, e_top_sub, cond_sub)
            cd = F.linear(F.scaled_dot_product_attention(cq, ck, cv, attn_mask=None, is_causal=False, scale=1.0).transpose(1, 2).reshape(N, max_l, D), *mw["cout"])
            vm_g, _ = self.verify_gates[key](sd, cd)
            hc2 = hs + cd + vm_g
            md1b = (d1 + d2 + d3) if (d1 is not None and d2 is not None) else ((d1 if d1 is not None else d2) + d3 if (d1 is not None or d2 is not None) else d3)
            fh = layer.activation_fn(F.linear(layer.final_layer_norm(dca.compose_mlp(d0, md1b, sd, cd, hc2)), *mw["fc1"]))
            return hc2 + F.linear(fh, *mw["fc2"]), cd

        hs_s = [x_emb]
        hc = x_emb
        for li in range(loop_s):
            d0, d1, d2, d3 = extract_tele_deltas(hs_s, hc, anchor_idx=1) if li >= 1 else (None, None, None, None)
            hc, _ = _pv(f"p0_l{li}", li, hc, d0, d1, d2, d3)
            hs_s.append(hc)
        h_en = hc
        d01, d11, d21, d31 = extract_tele_deltas(hs_s, h_en, anchor_idx=1)
        h1_0, _ = _pv(f"p0_l{loop_l1}", loop_l1, h_en, d01, d11, d21, d31)
        d02, d12, d22, d32 = extract_tele_deltas(hs_s + [h1_0], h1_0, anchor_idx=1)
        h2_0, cd_p = _pv(f"p0_l{loop_l2}", loop_l2, h1_0, d02, d12, d22, d32)
        d03, d13, d23, d33 = extract_tele_deltas(hs_s + [h1_0, h2_0], h2_0, anchor_idx=1)
        h_ro0, _ = _pv(f"p0_l{readout_l}", readout_l, h2_0, d03, d13, d23, d33)
        lg_list = [self.whisper.proj_out(dec.layer_norm(h_ro0))]

        h1_c, h2_c = h1_0, h2_0
        for p_i in range(1, min(num_loops, self.cfg.max_delib_loops)):
            zb, _ = self.bridges[p_i - 1](h_en, h1_c - h_en, h2_c - h1_c)
            zi = self.ev_bridges[p_i - 1](zb, h2_c, cd_p)
            rs = hs_s[:-1] + [zi]
            r01, r11, r21, r31 = extract_tele_deltas(rs, zi, anchor_idx=1)
            h1_cd, _ = _rv(f"p{p_i}_l{loop_l1}", loop_l1, zi, r01, r11, r21, r31)
            r02, r12, r22, r32 = extract_tele_deltas(rs + [h1_cd], h1_cd, anchor_idx=1)
            h2_cd, cd_p = _rv(f"p{p_i}_l{loop_l2}", loop_l2, h1_cd, r02, r12, r22, r32)
            u1, _ = self.ode_gates_l1[p_i - 1](h1_c, h1_cd)
            u2, _ = self.ode_gates_l2[p_i - 1](h2_c, h2_cd)
            h1_c, _ = self.halpern_l1[p_i - 1](u1, h1_0)
            h2_c, _ = self.halpern_l2[p_i - 1](u2, h2_0)
            r03, r13, r23, r33 = extract_tele_deltas(hs_s + [h1_c, h2_c], h2_c, anchor_idx=1)
            h_rop, _ = _rv(f"p{p_i}_l{readout_l}", readout_l, h2_c, r03, r13, r23, r33)
            lg_list.append(self.whisper.proj_out(dec.layer_norm(h_rop)))

        vm = (labels != -100).float()
        V = lg_list[0].size(-1)
        nlls = []
        for lg in lg_list:
            ce = F.cross_entropy(lg.float().view(-1, V), labels.view(-1), ignore_index=-100, reduction="none").view(N, max_l)
            # Slight length-normalization bonus `(len^0.05)` prevents empty/truncated bias
            nlls.append((ce * vm).sum(-1) / (vm.sum(-1).clamp_min(1.0).pow(1.03)))

        joint_nll = (0.50 * nlls[0] + 0.50 * nlls[1]) if len(nlls) == 2 else (0.40 * nlls[0] + 0.30 * nlls[1] + 0.30 * nlls[2])

        if hasattr(self, "draft_critique"):
            md = max(4, max(len(x) for x in raw_toks))
            t_mat = torch.full((N, md), self.eos_id, device=device, dtype=torch.long)
            pm = torch.ones((N, md), device=device, dtype=torch.bool)
            u3 = torch.zeros((N, md, 3), device=device, dtype=torch.float32)
            # Derive token probabilities from final pass logits
            probs_f = F.softmax(lg_list[-1].float(), dim=-1)
            top2_f = torch.topk(probs_f, k=2, dim=-1).values
            for i, tk in enumerate(raw_toks):
                L_i = min(md, len(tk), max_l - Lp)
                if L_i > 0:
                    t_mat[i, :L_i] = torch.tensor(tk[:L_i], device=device, dtype=torch.long)
                    pm[i, :L_i] = False
                    # Positions `Lp - 1 .. Lp - 1 + L_i` predict `tk[:L_i]`
                    sl_p = slice(Lp - 1, Lp - 1 + L_i)
                    t_ten = t_mat[i, :L_i].unsqueeze(-1)
                    pt = probs_f[i, sl_p].gather(-1, t_ten).squeeze(-1)
                    u3[i, :L_i, 0] = pt
                    u3[i, :L_i, 1] = 1.0 - pt
                    u3[i, :L_i, 2] = (top2_f[i, sl_p, 0] - top2_f[i, sl_p, 1])
            sf_m = smask_sub.float().unsqueeze(-1)
            aud_s = (e_top_sub.float() * sf_m).sum(dim=1) / sf_m.sum(dim=1).clamp_min(1.0)
            _, pw = self.draft_critique(dec.embed_tokens(t_mat), u3, pm, aud_s)
            joint_nll = joint_nll + self.cfg.critic_risk_weight * pw
        return joint_nll

    @torch.inference_mode()
    def _decode_under30s_multiloop(
        self, wav_list: List[np.ndarray], device: torch.device, num_loops: int = 1
    ) -> List[str]:
        if not wav_list:
            return []
        max_sec = max(len(w) for w in wav_list) / 16000.0
        max_new = min(256, max(32, int(max_sec * 6.0) + 24))
        mel, smask = self.extract_gpu_whisper_mel_30s(wav_list, device)
        bands10, bands12, e_top, _, cond_vec = self.encode_audio(mel, smask)

        # Pass 1 (`1:1`)
        txts_1, _, _, _, minp_1, risk_1 = self._decode_pass_static_kv(
            bands10, bands12, e_top, cond_vec, smask, pass_idx=0, max_new_tokens=max_new
        )
        if num_loops <= 1 or not self.cfg.enable_stsdca:
            return txts_1

        best_txts = list(txts_1)
        idx_p2 = (minp_1 < self.cfg.conf_gate_pass2).nonzero(as_tuple=False).squeeze(-1).tolist()
        if not idx_p2:
            return best_txts

        sub_b10 = [b[idx_p2] for b in bands10]
        sub_b12 = [b[idx_p2] for b in bands12]
        sub_etop = e_top[idx_p2]
        sub_cvec = cond_vec[idx_p2] if cond_vec is not None else None
        sub_sm = smask[idx_p2]

        txts_2, _, _, _, _, risk_2 = self._decode_pass_static_kv(
            sub_b10, sub_b12, sub_etop, sub_cvec, sub_sm, pass_idx=1, max_new_tokens=max_new
        )

        if num_loops <= 2:
            diff_pairs = [(loc_j, g_i) for loc_j, g_i in enumerate(idx_p2) if txts_2[loc_j].strip() and txts_2[loc_j] != txts_1[g_i]]
            if diff_pairs:
                d_loc = [x[0] for x in diff_pairs]
                d_glo = [x[1] for x in diff_pairs]
                # Score BOTH `txts_1` and `txts_2` on the exact same Joint Pass1+Pass2+Critic scale!
                b10_2x = [torch.cat([b[d_loc], b[d_loc]], dim=0) for b in sub_b10]
                b12_2x = [torch.cat([b[d_loc], b[d_loc]], dim=0) for b in sub_b12]
                et_2x = torch.cat([sub_etop[d_loc], sub_etop[d_loc]], dim=0)
                cv_2x = torch.cat([sub_cvec[d_loc], sub_cvec[d_loc]], dim=0) if sub_cvec is not None else None
                sm_2x = torch.cat([sub_sm[d_loc], sub_sm[d_loc]], dim=0)
                cands_2x = [txts_1[gi] for gi in d_glo] + [txts_2[lj] for lj in d_loc]
                sc_2x = self._score_candidates_calibrated(b10_2x, b12_2x, et_2x, cv_2x, sm_2x, cands_2x, num_loops=2)
                M = len(diff_pairs)
                for m_i, (_, g_i) in enumerate(diff_pairs):
                    if float(sc_2x[M + m_i].item()) < float(sc_2x[m_i].item()) - 0.025:
                        best_txts[g_i] = txts_2[d_loc[m_i]]
            return best_txts

        txts_3, _, _, _, _, risk_3 = self._decode_pass_static_kv(
            sub_b10, sub_b12, sub_etop, sub_cvec, sub_sm, pass_idx=2, max_new_tokens=max_new
        )
        diff_triples = [
            (loc_j, g_i)
            for loc_j, g_i in enumerate(idx_p2)
            if not (txts_1[g_i] == txts_2[loc_j] == txts_3[loc_j])
        ]
        if diff_triples:
            d_loc = [x[0] for x in diff_triples]
            d_glo = [x[1] for x in diff_triples]
            b10_3x = [torch.cat([b[d_loc], b[d_loc], b[d_loc]], dim=0) for b in sub_b10]
            b12_3x = [torch.cat([b[d_loc], b[d_loc], b[d_loc]], dim=0) for b in sub_b12]
            et_3x = torch.cat([sub_etop[d_loc], sub_etop[d_loc], sub_etop[d_loc]], dim=0)
            cv_3x = torch.cat([sub_cvec[d_loc], sub_cvec[d_loc], sub_cvec[d_loc]], dim=0) if sub_cvec is not None else None
            sm_3x = torch.cat([sub_sm[d_loc], sub_sm[d_loc], sub_sm[d_loc]], dim=0)
            cands_3x = [txts_1[gi] for gi in d_glo] + [txts_2[lj] for lj in d_loc] + [txts_3[lj] for lj in d_loc]
            sc_3x = self._score_candidates_calibrated(b10_3x, b12_3x, et_3x, cv_3x, sm_3x, cands_3x, num_loops=3)
            M = len(diff_triples)
            for m_i, (lj, g_i) in enumerate(diff_triples):
                best_txts[g_i] = lyapunov_trajectory_consensus(
                    txts_1[g_i],
                    float(sc_3x[m_i].item()),
                    txts_2[lj],
                    float(sc_3x[M + m_i].item()),
                    txts_3[lj],
                    float(sc_3x[2 * M + m_i].item()),
                )

        return best_txts

    @torch.inference_mode()
    def transcribe(self, wav_list: List[np.ndarray], device: torch.device, num_loops: int = 1) -> List[str]:
        max_samples = 16000 * 30
        if all(len(w) <= max_samples for w in wav_list):
            return self._decode_under30s_multiloop(wav_list, device, num_loops=num_loops)

        out = [""] * len(wav_list)
        short_idx = [i for i, w in enumerate(wav_list) if len(w) <= max_samples]
        if short_idx:
            sp = self._decode_under30s_multiloop([wav_list[i] for i in short_idx], device, num_loops=num_loops)
            for idx, p in zip(short_idx, sp):
                out[idx] = p
        for i, w in enumerate(wav_list):
            if len(w) > max_samples:
                chunks = split_long_waveform_at_energy_valleys(w, sr=16000)
                cp = self._decode_under30s_multiloop(chunks, device, num_loops=num_loops)
                out[i] = " ".join(x for x in cp if x).strip()
        return out
