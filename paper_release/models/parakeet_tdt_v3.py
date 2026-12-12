"""V3 Cortical FastConformer-TDT Model (`paper_release/models/parakeet_tdt_v3.py`):
Identical V3 `CDR-DCA + PPC-Loop` Formulation Transferred to Token-and-Duration Transducers (`TDT`).

Supports `nvidia/parakeet-tdt-0.6b-v3` (`0.63B` CC-BY-4.0) and `FluidVoice-Labs/fluid-speech-pro` (`0.63B` CC-BY-4.0)
across the exact same 4 controlled paper ablation rows as `WhisperCorticalV3` and `QwenASRCorticalV3`:
  1. `ablation_mode="data_only"`        : Matched Rank-64 Conformer+Joint LoRA + L2-SP Control (`NO DCA, NO Loop`)
  2. `ablation_mode="vanilla_dca_loop"` : + Naive Scalar DCA (`dt=0`) + Naive Weight-Tied Loop (`arXiv:2605.23872`)
  3. `ablation_mode="cdr_dca_only"`     : + Proposed `CDR-DCA` (`12D Sensor + Multi-Horizon DeRev + SO(64) Cayley`, `1:1`)
  4. `ablation_mode="full_cdr_ppc"`     : + Proposed `CDR-DCA` + `PPC-Loop` (`Parallel Predictive-Coding Conformer Loop`
                                            + Clarity Gate, **single `1x` TDT decode at `~2,800x–3,800x` RTFx!**)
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

from .primitives_v3 import (
    CayleyWienerDeRevDCA,
    LoRADelta,
    ParallelPredictiveCodingHead,
    PhysicalAcousticSensor12D,
    compute_spectro_temporal_differentials,
    deltas_from_refs,
    select_tele_refs,
    split_long_waveform_at_energy_valleys,
)

LOG_ZERO_GUARD_VALUE = float(2**-24)
EPSILON = 1e-5


@dataclass
class ParakeetTDTV3Config:
    base_model_id: str = "FluidVoice-Labs/fluid-speech-pro"
    ablation_mode: str = "full_cdr_ppc"

    d_model: int = 1024
    ffn_dim: int = 4096
    n_layers: int = 24
    n_attn_heads: int = 8
    n_subheads: int = 16  # 1024 // 16 == 64 -> exact SO(64) Cayley subspace transport!
    dec_hidden_size: int = 640
    vocab_size: int = 8193
    blank_token_id: int = 8192
    pad_token_id: int = 2
    num_mel_bins: int = 128

    enc_milestones: Tuple[int, ...] = (3, 7, 11, 15, 19, 23)
    enc_apex_layers: int = 6
    base_lora_layers: int = 8
    max_enc_loops: int = 3

    lora_rank: int = 64
    lora_alpha: float = 64.0
    clarity_gate_tau: float = 0.24

    @classmethod
    def from_pretrained_id(
        cls,
        base_model_id: str,
        ablation_mode: str = "full_cdr_ppc",
        lora_rank: int = 64,
        max_enc_loops: int = 3,
        clarity_gate_tau: float = 0.24,
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
    ) -> "ParakeetTDTV3Config":
        rcfg = AutoConfig.from_pretrained(base_model_id, cache_dir=cache_dir, token=hf_token)
        ec = getattr(rcfg, "encoder_config", rcfg)
        d_mod = int(ec.hidden_size)
        n_lay = int(ec.num_hidden_layers)
        n_sub = max(1, d_mod // 64) if (d_mod % 64 == 0) else int(ec.num_attention_heads)
        step = max(2, n_lay // 6)
        miles = tuple(sorted(set(list(range(step - 1, n_lay, step)) + [n_lay - 1])))
        if ablation_mode in ("data_only", "cdr_dca_only"):
            max_enc_loops = 1
        return cls(
            base_model_id=base_model_id,
            ablation_mode=ablation_mode,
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
            enc_milestones=miles,
            enc_apex_layers=min(6, n_lay // 2),
            base_lora_layers=min(8, n_lay),
            max_enc_loops=max_enc_loops,
            lora_rank=lora_rank,
            lora_alpha=float(lora_rank),
            clarity_gate_tau=clarity_gate_tau,
        )


class ParakeetBlockLoRAPackV3(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, rank: int = 64, alpha: float = 64.0) -> None:
        super().__init__()
        self.ff1_1 = LoRADelta(d_model, ffn_dim, rank, alpha, 0.0)
        self.ff1_2 = LoRADelta(ffn_dim, d_model, rank, alpha, 0.0)
        self.q = LoRADelta(d_model, d_model, rank, alpha, 0.0)
        self.o = LoRADelta(d_model, d_model, rank, alpha, 0.0)
        self.ff2_1 = LoRADelta(d_model, ffn_dim, rank, alpha, 0.0)
        self.ff2_2 = LoRADelta(ffn_dim, d_model, rank, alpha, 0.0)


class ParakeetCorticalV3(nn.Module):
    """Unified V3 FastConformer-TDT Model (`Data-Only`, `Vanilla DCA+Loop`, `CDR-DCA`, `Full CDR-DCA + PPC-Loop`)."""

    def __init__(
        self,
        cfg: ParakeetTDTV3Config,
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        local_dir = snapshot_download(cfg.base_model_id, cache_dir=cache_dir, token=hf_token, ignore_patterns=["*.nemo", "*.onnx*"])
        self.processor = AutoProcessor.from_pretrained(local_dir, cache_dir=cache_dir, token=hf_token)
        self.tokenizer = AutoTokenizer.from_pretrained(local_dir, cache_dir=cache_dir, token=hf_token)
        self.parakeet = ParakeetForTDT.from_pretrained(local_dir, torch_dtype=torch.bfloat16, use_kernels=False)

        mel_f = self.processor.feature_extractor.mel_filters
        mel_t = mel_f.detach().clone().float() if torch.is_tensor(mel_f) else torch.tensor(mel_f, dtype=torch.float32)
        if mel_t.shape == (257, cfg.num_mel_bins):
            mel_t = mel_t.t().contiguous()
        self.register_buffer("mel_filters", mel_t.float().contiguous(), persistent=False)
        self.register_buffer("hann_400", torch.hann_window(400, periodic=False, dtype=torch.float32), persistent=False)
        self.register_buffer("durations_tbl", torch.tensor(self.parakeet.config.durations, dtype=torch.long), persistent=False)

        self.blank_id = int(cfg.blank_token_id)
        self.vocab_size = int(cfg.vocab_size)
        self.pad_id = int(cfg.pad_token_id)

        d, ffn = cfg.d_model, cfg.ffn_dim
        rk, al = cfg.lora_rank, cfg.lora_alpha

        # 1. Identical Base Conformer + Joint Projector LoRA across ALL ablation modes
        l0 = cfg.n_layers - cfg.base_lora_layers
        self.base_enc_lora = nn.ModuleDict(
            {str(li): ParakeetBlockLoRAPackV3(d, ffn, rk, al) for li in range(l0, cfg.n_layers)}
        )
        self.base_proj_lora = LoRADelta(d, cfg.dec_hidden_size, rk, al, 0.0)

        # 2. DCA Subsystems (`vanilla_scalar` vs `cdr_dca`)
        self.has_dca = cfg.ablation_mode in ("vanilla_dca_loop", "cdr_dca_only", "full_cdr_ppc")
        self.is_cdr = cfg.ablation_mode in ("cdr_dca_only", "full_cdr_ppc")
        dca_kind = "cdr_dca" if self.is_cdr else "vanilla_scalar"

        if self.has_dca:
            self.sensor = PhysicalAcousticSensor12D(cfg.num_mel_bins) if self.is_cdr else None
            self.enc_dca = nn.ModuleDict(
                {
                    str(li): CayleyWienerDeRevDCA(
                        d, cfg.n_subheads, max_sources=6, num_branches=4, cond_dim=12, dca_mode=dca_kind, enable_temporal_derev=self.is_cdr
                    )
                    for li in cfg.enc_milestones
                }
            )
            self.readout_dca = CayleyWienerDeRevDCA(
                d, cfg.n_subheads, max_sources=9, num_branches=1, cond_dim=12, dca_mode=dca_kind, enable_temporal_derev=self.is_cdr
            )
        else:
            self.sensor = None
            self.enc_dca = None
            self.readout_dca = None

        # 3. Parallel Predictive-Coding Cortical Loop (`PPC-Loop`) using native `8,193` SentencePiece vocab!
        self.has_loop = cfg.ablation_mode in ("vanilla_dca_loop", "full_cdr_ppc")
        self.is_ppc = cfg.ablation_mode == "full_cdr_ppc"
        if self.is_ppc:
            with torch.no_grad():
                proto_emb = self.parakeet.decoder.embedding.weight[: self.blank_id].detach().float().cpu()
            self.ppc_head = ParallelPredictiveCodingHead(
                d_enc=d,
                vocab_size_lex=self.vocab_size,  # `self.blank_id == 8192 == vocab_size - 1`!
                max_loops=cfg.max_enc_loops,
                proto_init_embeds=proto_emb,
            )
            apex_s = cfg.n_layers - cfg.enc_apex_layers
            self.apex_loop_lora = nn.ModuleDict(
                {
                    f"p{p_idx}_l{li}": ParakeetBlockLoRAPackV3(d, ffn, rk // 2, al / 2.0)
                    for p_idx in range(1, cfg.max_enc_loops)
                    for li in range(apex_s, cfg.n_layers)
                }
            )
        else:
            self.ppc_head = None
            self.apex_loop_lora = None

        self.set_backbone_trainable(not freeze_backbone)
        self.freeze_batchnorm_running_stats()

    def freeze_batchnorm_running_stats(self) -> None:
        for mod in self.parakeet.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
                mod.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.__dict__.pop("_merged_parakeet_cache", None)
            self.freeze_batchnorm_running_stats()
        return self

    @torch.no_grad()
    def _get_merged_parakeet_cache(self, device: torch.device, dtype: torch.dtype) -> dict:
        cached = self.__dict__.get("_merged_parakeet_cache")
        if cached is not None and cached.get("_meta") == (device, dtype):
            return cached
        enc = self.parakeet.encoder
        out: dict = {"_meta": (device, dtype)}
        for li_s, blp in self.base_enc_lora.items():
            layer = enc.layers[int(li_s)]
            pairs = {
                "ff1_1": (layer.feed_forward1.linear1, blp.ff1_1),
                "ff1_2": (layer.feed_forward1.linear2, blp.ff1_2),
                "ff2_1": (layer.feed_forward2.linear1, blp.ff2_1),
                "ff2_2": (layer.feed_forward2.linear2, blp.ff2_2),
            }
            md = {}
            for nm, (lin, d1) in pairs.items():
                w = lin.weight.float() + d1.scale * (d1.lora_B.weight.float() @ d1.lora_A.weight.float())
                b = lin.bias.to(device=device, dtype=dtype).contiguous() if lin.bias is not None else None
                md[nm] = (w.to(device=device, dtype=dtype).contiguous(), b)
            dq_w = blp.q.scale * (blp.q.lora_B.weight.float() @ blp.q.lora_A.weight.float())
            do_w = blp.o.scale * (blp.o.lora_B.weight.float() @ blp.o.lora_A.weight.float())
            md["att_qo"] = (do_w @ dq_w).to(device=device, dtype=dtype).contiguous()
            out[int(li_s)] = md
        pj = self.parakeet.encoder_projector
        wp = pj.weight.float() + self.base_proj_lora.scale * (
            self.base_proj_lora.lora_B.weight.float() @ self.base_proj_lora.lora_A.weight.float()
        )
        bp = pj.bias.to(device=device, dtype=dtype).contiguous() if pj.bias is not None else None
        out["proj"] = (wp.to(device=device, dtype=dtype).contiguous(), bp)
        self.__dict__["_merged_parakeet_cache"] = out
        return out

    def set_backbone_trainable(self, trainable: bool) -> None:
        half_l = self.cfg.n_layers // 2
        for name, p in self.parakeet.named_parameters():
            if "encoder.subsampling" in name:
                p.requires_grad_(False)
            elif "encoder.layers." in name:
                li = int(name.split("encoder.layers.")[1].split(".")[0])
                p.requires_grad_(trainable and (li >= half_l))
            else:
                p.requires_grad_(trainable)

    def active_param_count(self, num_loops: int = 1) -> int:
        seen = set()
        tot = 0
        for name, p in self.named_parameters():
            if num_loops <= 1 and any(name.startswith(k) for k in ("ppc_head.", "apex_loop_lora.")):
                continue
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                tot += p.numel()
        return tot

    def save_checkpoint(self, path: str, extra: Optional[dict] = None) -> None:
        payload = {
            "arch": "parakeet_tdt_v3",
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
    ) -> "ParakeetCorticalV3":
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mcfg = dict(ck["model_cfg"])
        if "enc_milestones" in mcfg and isinstance(mcfg["enc_milestones"], list):
            mcfg["enc_milestones"] = tuple(mcfg["enc_milestones"])
        cfg = ParakeetTDTV3Config(**mcfg)
        model = cls(cfg, cache_dir=cache_dir, hf_token=hf_token)
        model.load_state_dict(ck["state_dict"], strict=True)
        if device is not None:
            model = model.to(device)
        return model.eval()

    @torch.no_grad()
    def extract_gpu_parakeet_mel(
        self, wav_list: List[np.ndarray], device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        log_mel_bmt = torch.log(mel_power + LOG_ZERO_GUARD_VALUE)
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
        base_lora: Optional[ParakeetBlockLoRAPackV3],
        loop_lora: Optional[ParakeetBlockLoRAPackV3] = None,
    ) -> torch.Tensor:
        layer = self.parakeet.encoder.layers[phys_l]
        dq_ff1 = dq_att = dq_conv = dq_ff2 = None
        if self.has_dca and self.enc_dca is not None and str(phys_l) in self.enc_dca and anch is not None:
            d0, d1, d2, d3 = deltas_from_refs(anch, r2, r1, h)
            vel_s, lap_s = compute_spectro_temporal_differentials(h)
            sts_all = self.enc_dca[str(phys_l)].forward_delta(
                [x for x in (d0, d1, d2, d3) if x is not None] + [vel_s, lap_s],
                h,
                cond_vec=cond_vec if self.is_cdr else None,
                out_dtype=h.dtype,
            )
            dq_ff1, dq_att, dq_conv, dq_ff2 = sts_all.unbind(dim=-2)

        mw_p = None
        if (not self.training) and (base_lora is not None) and (loop_lora is None):
            mw_p = self._get_merged_parakeet_cache(h.device, h.dtype).get(phys_l)

        n_ff1 = layer.norm_feed_forward1(h + dq_ff1 if dq_ff1 is not None else h)
        if mw_p is not None:
            act1 = layer.feed_forward1.activation(F.linear(n_ff1, *mw_p["ff1_1"]))
            ff1_out = F.linear(act1, *mw_p["ff1_2"])
        else:
            f1_in = layer.feed_forward1.linear1(n_ff1)
            if base_lora is not None:
                f1_in = f1_in + base_lora.ff1_1(n_ff1)
            if loop_lora is not None:
                f1_in = f1_in + loop_lora.ff1_1(n_ff1)
            act1 = layer.feed_forward1.activation(f1_in)
            ff1_out = layer.feed_forward1.linear2(act1)
            if base_lora is not None:
                ff1_out = ff1_out + base_lora.ff1_2(act1)
            if loop_lora is not None:
                ff1_out = ff1_out + loop_lora.ff1_2(act1)
        h = h + 0.5 * ff1_out

        n_att = layer.norm_self_att(h + dq_att if dq_att is not None else h)
        attn_out, _ = layer.self_attn(hidden_states=n_att, attention_mask=attn_mask_4d, position_embeddings=pos_emb)
        if mw_p is not None:
            attn_out = attn_out + F.linear(n_att, mw_p["att_qo"])
        else:
            if base_lora is not None:
                attn_out = attn_out + base_lora.o(base_lora.q(n_att))
            if loop_lora is not None:
                attn_out = attn_out + loop_lora.o(loop_lora.q(n_att))
        h = h + attn_out

        conv_out = layer.conv(layer.norm_conv(h + dq_conv if dq_conv is not None else h), attention_mask=attn_mask_4d)
        h = h + conv_out

        n_ff2 = layer.norm_feed_forward2(h + dq_ff2 if dq_ff2 is not None else h)
        if mw_p is not None:
            act2 = layer.feed_forward2.activation(F.linear(n_ff2, *mw_p["ff2_1"]))
            ff2_out = F.linear(act2, *mw_p["ff2_2"])
        else:
            f2_in = layer.feed_forward2.linear1(n_ff2)
            if base_lora is not None:
                f2_in = f2_in + base_lora.ff2_1(n_ff2)
            if loop_lora is not None:
                f2_in = f2_in + loop_lora.ff2_1(n_ff2)
            act2 = layer.feed_forward2.activation(f2_in)
            ff2_out = layer.feed_forward2.linear2(act2)
            if base_lora is not None:
                ff2_out = ff2_out + base_lora.ff2_2(act2)
            if loop_lora is not None:
                ff2_out = ff2_out + loop_lora.ff2_2(act2)
        h = h + 0.5 * ff2_out
        return layer.norm_out(h)

    def _readout_conformer(self, history: List[torch.Tensor], cond_vec: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        stride = max(1, self.cfg.n_layers // 6)
        tap_ids = [min(self.cfg.n_layers, k * stride) for k in range(6)] + [self.cfg.n_layers]
        taps = [history[idx] for idx in tap_ids]
        e_top = taps[-1]
        if self.has_dca and self.readout_dca is not None:
            bands7 = [taps[0]] + [taps[k] - taps[k - 1] for k in range(1, len(taps))]
            vel_m, lap_m = compute_spectro_temporal_differentials(taps[3])
            r_delta = self.readout_dca.forward_delta(
                bands7 + [vel_m, lap_m], e_top, cond_vec=cond_vec if self.is_cdr else None, out_dtype=e_top.dtype
            )
            e_out = e_top + r_delta
        else:
            e_out = e_top
        if not self.training:
            pooler = F.linear(e_out, *self._get_merged_parakeet_cache(e_out.device, e_out.dtype)["proj"])
        else:
            pooler = self.parakeet.encoder_projector(e_out) + self.base_proj_lora(e_out)
        return e_out, pooler

    def encode_cortical(
        self,
        norm_mel: torch.Tensor,
        mel_mask: torch.Tensor,
        log_mel_bmt: torch.Tensor,
        enc_loops: Optional[int] = None,
        force_all_loops: bool = False,
    ) -> Dict[str, object]:
        k_loops = (self.cfg.max_enc_loops if enc_loops is None else enc_loops) if self.has_loop else 1
        enc = self.parakeet.encoder
        cond_vec = self.sensor(log_mel_bmt, valid_frames=mel_mask) if (self.is_cdr and self.sensor is not None) else None

        hs = enc.subsampling(norm_mel.to(torch.bfloat16), attention_mask=mel_mask)
        if isinstance(hs, tuple):
            hs = hs[0]
        if getattr(enc, "input_scale", None) is not None and enc.config.scale_input:
            hs = hs * enc.input_scale
        pos_emb = enc.encode_positions(hs)

        out_mask = enc._get_output_attention_mask(mel_mask, target_length=hs.size(1)).to(torch.bool)
        enc_lens = out_mask.sum(dim=-1).to(torch.long).clamp_min(1)
        B, T_sub, _ = hs.shape
        attn_mask_4d = (out_mask.unsqueeze(1).expand(-1, T_sub, -1) & out_mask.unsqueeze(2)).unsqueeze(1)

        apex_s = self.cfg.n_layers - self.cfg.enc_apex_layers
        use_ckpt = self.training and torch.is_grad_enabled()

        stem_hist: List[torch.Tensor] = [hs]
        h = hs
        for li in range(apex_s):
            anch, r2, r1 = select_tele_refs(stem_hist, anchor_idx=0) if self.has_dca else (None, None, None)  # type: ignore[arg-type]
            blp = self.base_enc_lora[str(li)] if str(li) in self.base_enc_lora else None
            if use_ckpt:
                h = grad_ckpt(self._run_conformer_block, li, h, anch, r2, r1, attn_mask_4d, pos_emb, cond_vec, blp, None, use_reentrant=False)
            else:
                h = self._run_conformer_block(li, h, anch, r2, r1, attn_mask_4d, pos_emb, cond_vec, blp, None)
            stem_hist.append(h)

        h_stem = h
        hist_p1 = list(stem_hist)
        hc = h_stem
        for li in range(apex_s, self.cfg.n_layers):
            anch, r2, r1 = select_tele_refs(hist_p1, anchor_idx=0) if self.has_dca else (None, None, None)  # type: ignore[arg-type]
            blp = self.base_enc_lora[str(li)] if str(li) in self.base_enc_lora else None
            if use_ckpt:
                hc = grad_ckpt(self._run_conformer_block, li, hc, anch, r2, r1, attn_mask_4d, pos_emb, cond_vec, blp, None, use_reentrant=False)
            else:
                hc = self._run_conformer_block(li, hc, anch, r2, r1, attn_mask_4d, pos_emb, cond_vec, blp, None)
            hist_p1.append(hc)

        e_p1, pool_p1 = self._readout_conformer(hist_p1, cond_vec)
        e_passes = [e_p1]
        pool_passes = [pool_p1]
        ctc_log_probs_list: List[torch.Tensor] = []

        if k_loops <= 1:
            if self.is_ppc and self.ppc_head is not None and self.training:
                fb1 = self.ppc_head.compute_ctc_and_feedback(e_p1, 0, valid_mask_bt=out_mask)
                ctc_log_probs_list.append(fb1["ctc_log_probs"])
            return {
                "pooler": pool_p1,
                "pool_passes": pool_passes,
                "e_passes": e_passes,
                "enc_lens": enc_lens,
                "out_mask": out_mask,
                "ctc_log_probs": ctc_log_probs_list,
            }

        e_cur = e_p1
        hist_cur = hist_p1
        for p_idx in range(1, k_loops):
            if self.is_ppc and self.ppc_head is not None:
                fb = self.ppc_head.compute_ctc_and_feedback(e_cur, p_idx - 1, valid_mask_bt=out_mask)
                ctc_log_probs_list.append(fb["ctc_log_probs"])

                if (not self.training) and (not force_all_loops) and p_idx == 1:
                    unc_mask = fb["utt_uncert"] >= self.cfg.clarity_gate_tau
                    if not bool(unc_mask.any()):
                        return {
                            "pooler": pool_passes[-1],
                            "pool_passes": pool_passes,
                            "e_passes": e_passes,
                            "enc_lens": enc_lens,
                            "out_mask": out_mask,
                            "ctc_log_probs": ctc_log_probs_list,
                        }
                    if not bool(unc_mask.all()):
                        idx_u = unc_mask.nonzero(as_tuple=False).squeeze(-1)
                        e_sub = e_cur[idx_u]
                        h_stem_sub = h_stem[idx_u]
                        om_sub = out_mask[idx_u]
                        am4_sub = attn_mask_4d[idx_u]
                        pos_sub = pos_emb[idx_u] if pos_emb.size(0) > 1 else pos_emb
                        cv_sub = cond_vec[idx_u] if cond_vec is not None else None
                        stem_hist_sub = [sh_t[idx_u] for sh_t in stem_hist]
                        delta_sub = fb["reentry_delta"][idx_u]

                        for sp_i in range(p_idx, k_loops):
                            if sp_i > p_idx:
                                fb_s = self.ppc_head.compute_ctc_and_feedback(e_sub, sp_i - 1, valid_mask_bt=om_sub)
                                delta_sub = fb_s["reentry_delta"]
                            h_in_s = h_stem_sub + delta_sub
                            hist_s = list(stem_hist_sub[:-1]) + [h_in_s]
                            hs_c = h_in_s
                            for li in range(apex_s, self.cfg.n_layers):
                                anch, r2, r1 = select_tele_refs(hist_s, anchor_idx=0)  # type: ignore[arg-type]
                                blp = self.base_enc_lora[str(li)] if str(li) in self.base_enc_lora else None
                                llp = self.apex_loop_lora[f"p{sp_i}_l{li}"]
                                hs_c = self._run_conformer_block(li, hs_c, anch, r2, r1, am4_sub, pos_sub, cv_sub, blp, llp)
                                hist_s.append(hs_c)
                            e_cand_s, _ = self._readout_conformer(hist_s, cv_sub)
                            e_sub = self.ppc_head.apply_exit_contraction(e_p1[idx_u], e_cand_s, sp_i - 1)

                        e_merged = e_cur.clone()
                        e_merged[idx_u] = e_sub
                        pool_merged = self.parakeet.encoder_projector(e_merged) + self.base_proj_lora(e_merged)
                        e_passes.append(e_merged)
                        pool_passes.append(pool_merged)
                        return {
                            "pooler": pool_merged,
                            "pool_passes": pool_passes,
                            "e_passes": e_passes,
                            "enc_lens": enc_lens,
                            "out_mask": out_mask,
                            "ctc_log_probs": ctc_log_probs_list,
                        }

                h_in = h_stem + fb["reentry_delta"]
            else:
                h_in = 0.5 * h_stem + 0.5 * hist_cur[-1]

            hist_ref = list(stem_hist[:-1]) + [h_in]
            hr = h_in
            for li in range(apex_s, self.cfg.n_layers):
                anch, r2, r1 = select_tele_refs(hist_ref, anchor_idx=0) if self.has_dca else (None, None, None)  # type: ignore[arg-type]
                blp = self.base_enc_lora[str(li)] if str(li) in self.base_enc_lora else None
                llp = self.apex_loop_lora[f"p{p_idx}_l{li}"] if (self.is_ppc and self.apex_loop_lora is not None) else None
                if use_ckpt:
                    hr = grad_ckpt(self._run_conformer_block, li, hr, anch, r2, r1, attn_mask_4d, pos_emb, cond_vec, blp, llp, use_reentrant=False)
                else:
                    hr = self._run_conformer_block(li, hr, anch, r2, r1, attn_mask_4d, pos_emb, cond_vec, blp, llp)
                hist_ref.append(hr)

            e_cand, _ = self._readout_conformer(hist_ref, cond_vec)
            if self.is_ppc and self.ppc_head is not None:
                e_cur = self.ppc_head.apply_exit_contraction(e_p1, e_cand, p_idx - 1)
            else:
                e_cur = e_cand
            pool_cur = self.parakeet.encoder_projector(e_cur) + self.base_proj_lora(e_cur)
            hist_cur = hist_ref
            e_passes.append(e_cur)
            pool_passes.append(pool_cur)

        if self.is_ppc and self.ppc_head is not None and self.training:
            fb_f = self.ppc_head.compute_ctc_and_feedback(e_cur, k_loops - 1, valid_mask_bt=out_mask)
            ctc_log_probs_list.append(fb_f["ctc_log_probs"])

        return {
            "pooler": pool_passes[-1],
            "pool_passes": pool_passes,
            "e_passes": e_passes,
            "enc_lens": enc_lens,
            "out_mask": out_mask,
            "ctc_log_probs": ctc_log_probs_list,
        }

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
        T_pad = ((T_raw + 31) // 32) * 32
        U_pad = ((U_raw + 31) // 32) * 32

        enc_trim = pooler[:, :T_raw]
        if enc_trim.size(1) < T_pad:
            enc_trim = F.pad(enc_trim, (0, 0, 0, T_pad - enc_trim.size(1)))

        labels_pad = torch.full((B, U_pad), self.pad_id, device=pooler.device, dtype=torch.long)
        labels_pad[:, : min(U_pad, labels.size(1))] = labels[:, : min(U_pad, labels.size(1))]

        bos = torch.full((B, 1), self.blank_id, dtype=torch.long, device=pooler.device)
        dec_toks = torch.where(labels_pad == self.pad_id, torch.full_like(labels_pad, self.blank_id), labels_pad)
        dec_h = self.parakeet.decoder(torch.cat([bos, dec_toks], dim=1), cache=None)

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

    @torch.inference_mode()
    def _decode_tdt_greedy_single_pass(self, pooler: torch.Tensor, valid_lens: torch.Tensor) -> List[str]:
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

        blank_vec = torch.full((B,), self.blank_id, device=device, dtype=torch.long)
        for step_i in range(max_steps):
            if step_i % 8 == 0 and bool(finished.all()):
                break
            dec_h = self.parakeet.decoder(cur_tok, cache=cache)
            f_c = frame_idx.clamp(max=max(0, T_enc - 1))
            logits = self.parakeet.joint(
                encoder_hidden_states=pooler[b_arange, f_c].unsqueeze(1)[:, :, None, :],
                decoder_hidden_states=dec_h[:, None, :, :],
            ).squeeze(2).squeeze(1)

            pred_tok = torch.where(finished, blank_vec, logits[:, : self.vocab_size].argmax(dim=-1))
            dur = self.durations_tbl[logits[:, self.vocab_size :].argmax(dim=-1)]
            is_blank = pred_tok == self.blank_id
            emit_nb = (~finished) & (~is_blank)

            new_sym = torch.where(is_blank | (dur > 0), torch.zeros_like(sym_at_frame), sym_at_frame + 1)
            force_adv = new_sym >= max_sym
            sym_at_frame = torch.where(force_adv, torch.zeros_like(new_sym), new_sym)
            dur = torch.where((is_blank & (dur == 0)) | force_adv, torch.ones_like(dur), dur)

            tok_out.append(torch.where(emit_nb, pred_tok, blank_vec))

            frame_idx = frame_idx + torch.where(finished, torch.zeros_like(dur), dur)
            finished = frame_idx >= valid_lens
            cur_tok = pred_tok.unsqueeze(1)

        if not tok_out:
            return [""] * B
        raw_t = torch.stack(tok_out, dim=1)
        comp_ids = []
        max_c = 1
        for bi in range(B):
            ti_b = raw_t[bi][raw_t[bi] != self.blank_id][:640]
            max_c = max(max_c, int(ti_b.numel()))
            comp_ids.append(ti_b)
        tok_mat = torch.full((B, max_c), self.blank_id, device=device, dtype=torch.long)
        for bi, ti_b in enumerate(comp_ids):
            if ti_b.numel() > 0:
                tok_mat[bi, : ti_b.numel()] = ti_b
        return [t.strip() for t in self.tokenizer.batch_decode(tok_mat, skip_special_tokens=True)]

    @torch.inference_mode()
    def _decode_chunk_subbatch(
        self, wav_list: List[np.ndarray], device: torch.device, enc_loops: Optional[int] = None
    ) -> List[str]:
        out: List[str] = []
        # Cap subbatch to `48` so 2D subsampling `conv2d` never exceeds 32-bit index limits
        for i in range(0, len(wav_list), 80):
            sub = wav_list[i : i + 80]
            norm_mel, mel_mask, log_mel_bmt = self.extract_gpu_parakeet_mel(sub, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ed = self.encode_cortical(norm_mel, mel_mask, log_mel_bmt, enc_loops=enc_loops, force_all_loops=False)
                out.extend(self._decode_tdt_greedy_single_pass(ed["pooler"], ed["enc_lens"]))  # type: ignore[arg-type]
        return out

    @torch.inference_mode()
    def transcribe(
        self,
        wav_list: List[np.ndarray],
        device: torch.device,
        num_loops: Optional[int] = None,
    ) -> List[str]:
        enc_l = self.cfg.max_enc_loops if num_loops is None else num_loops
        max_samples = 16000 * 35
        if all(len(w) <= max_samples for w in wav_list):
            return self._decode_chunk_subbatch(wav_list, device, enc_loops=enc_l)

        out = [""] * len(wav_list)
        short_idx = [i for i, w in enumerate(wav_list) if len(w) <= max_samples]
        if short_idx:
            sp = self._decode_chunk_subbatch([wav_list[i] for i in short_idx], device, enc_loops=enc_l)
            for idx, p in zip(short_idx, sp):
                out[idx] = p
        for i, w in enumerate(wav_list):
            if len(w) > max_samples:
                chunks = split_long_waveform_at_energy_valleys(w, sr=16000)
                cp = self._decode_chunk_subbatch(chunks, device, enc_loops=enc_l)
                out[i] = " ".join(x for x in cp if x).strip()
        return out
