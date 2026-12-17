"""V3 Cortical Qwen3-ASR / Musci / Oruk Model (`paper_release/models/qwen_asr_v3.py`):
Identical V3 `CDR-DCA + PPC-Loop` Formulation Transferred to Audio-LLM Speech Architectures.

Supports `Qwen/Qwen3-ASR-0.6B-hf` (`0.78B`), `Qwen/Qwen3-ASR-1.7B-hf` (`2.04B`),
`Musci-research/Musci-ASR-qwen-1019-hf` (`2.04B` Apache-2.0), and `oruk/oruk-fourier-2b` (`2.04B`)
across the exact same 4 controlled paper ablation rows as `WhisperCorticalV3` and `ParakeetCorticalV3`:
  1. `ablation_mode="data_only"`        : Matched Rank-64 Audio+LLM LoRA + L2-SP Control (`NO DCA, NO Loop`)
  2. `ablation_mode="vanilla_dca_loop"` : + Naive Scalar DCA (`dt=0`) + Naive Weight-Tied Loop (`arXiv:2605.23872`)
  3. `ablation_mode="cdr_dca_only"`     : + Proposed `CDR-DCA` (`12D Sensor + Multi-Horizon DeRev + SO(64) Cayley`, `1:1`)
  4. `ablation_mode="full_cdr_ppc"`     : + Proposed `CDR-DCA` + `PPC-Loop` (`Parallel Predictive-Coding Audio Loop`
                                            + Clarity Gate + In-Place Recurrent LLM Unrolling, **single `1x` decode!**)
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
from transformers import AutoConfig, AutoProcessor, Qwen3ASRForConditionalGeneration

from .primitives_v3 import (
    CayleyWienerDeRevDCA,
    HalpernAnchorDamper,
    HeadDisagreementODEGate,
    LoRADelta,
    LoopEntryBridge,
    ParallelPredictiveCodingHead,
    PhysicalAcousticSensor12D,
    build_english_ctc_token_map,
    compute_spectro_temporal_differentials,
    deltas_from_refs,
    detect_degenerate_ngram_loop_gpu,
    extract_tele_deltas,
    select_tele_refs,
    split_long_waveform_at_energy_valleys,
    trim_degenerate_ngram_tails,
)


from .primitives_v2 import lyapunov_trajectory_consensus
from .v4_pareto_primitives import DifferentiableLogMelWPEEnhancer, attenuate_boundary_crosstalk_view


@dataclass
class QwenASRV3Config:
    base_model_id: str = "Qwen/Qwen3-ASR-0.6B-hf"
    ablation_mode: str = "full_cdr_ppc"

    d_audio: int = 1024
    audio_ffn_dim: int = 4096
    n_audio_heads: int = 16
    n_audio_layers: int = 24
    audio_n_window_infer: int = 800
    audio_milestones: Tuple[int, ...] = (3, 7, 11, 15, 19, 23)
    audio_apex_layers: int = 6
    base_audio_lora_layers: int = 8

    d_llm: int = 2048
    n_llm_subheads: int = 32
    n_llm_layers: int = 28
    n_kv_heads: int = 8
    head_dim: int = 128
    llm_milestones: Tuple[int, ...] = (7, 11, 15, 19, 23, 27)
    base_llm_lora_start: int = 8
    base_llm_lora_end: int = 20
    llm_loop_start: int = 12
    llm_loop_end: int = 16

    max_enc_loops: int = 3
    max_dec_loops: int = 2
    ctc_lex_vocab: int = 4096
    lora_rank: int = 64
    lora_alpha: float = 64.0
    clarity_gate_tau: float = 0.24
    enable_v4_wpe: bool = False

    @classmethod
    def from_pretrained_id(
        cls,
        base_model_id: str,
        ablation_mode: str = "full_cdr_ppc",
        lora_rank: int = 64,
        max_enc_loops: int = 3,
        max_dec_loops: int = 2,
        clarity_gate_tau: float = 0.24,
        enable_v4_wpe: bool = False,
        all_layer_dca: bool = False,
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
    ) -> "QwenASRV3Config":
        rcfg = AutoConfig.from_pretrained(base_model_id, cache_dir=cache_dir, token=hf_token)
        tcfg = getattr(rcfg, "thinker_config", rcfg)
        acfg = tcfg.audio_config
        lcfg = tcfg.text_config

        n_aud = int(acfg.encoder_layers)
        d_aud = int(acfg.d_model)
        ffn_aud = int(getattr(acfg, "encoder_ffn_dim", d_aud * 4))
        h_aud = int(acfg.encoder_attention_heads)
        if all_layer_dca:
            a_miles = tuple(range(1, n_aud))
        else:
            a_step = max(2, n_aud // 6)
            a_miles = tuple(sorted(set(list(range(a_step - 1, n_aud, a_step)) + [n_aud - 1])))

        n_llm = int(lcfg.num_hidden_layers)
        d_llm = int(lcfg.hidden_size)
        n_kv = int(lcfg.num_key_value_heads)
        hd = int(getattr(lcfg, "head_dim", d_llm // int(lcfg.num_attention_heads)))
        n_sub = max(1, d_llm // 64) if (d_llm % 64 == 0) else int(lcfg.num_attention_heads)
        l_miles = tuple(sorted(set(list(range(7, n_llm, 4)) + [n_llm - 1])))

        loop_s = max(4, (n_llm // 2) - 2)
        loop_e = min(n_llm - 4, loop_s + 4)
        bl_s = max(4, loop_s - 1)
        bl_e = min(n_llm - 4, loop_e + 1)

        if ablation_mode in ("data_only", "cdr_dca_only"):
            max_enc_loops = 1
            max_dec_loops = 1

        return cls(
            base_model_id=base_model_id,
            ablation_mode=ablation_mode,
            d_audio=d_aud,
            audio_ffn_dim=ffn_aud,
            n_audio_heads=h_aud,
            n_audio_layers=n_aud,
            audio_n_window_infer=int(getattr(acfg, "n_window_infer", 800)),
            audio_milestones=a_miles,
            audio_apex_layers=min(6, n_aud // 2),
            base_audio_lora_layers=n_aud if all_layer_dca else min(8, n_aud),
            d_llm=d_llm,
            n_llm_subheads=n_sub,
            n_llm_layers=n_llm,
            n_kv_heads=n_kv,
            head_dim=hd,
            llm_milestones=l_miles,
            base_llm_lora_start=bl_s,
            base_llm_lora_end=bl_e,
            llm_loop_start=loop_s,
            llm_loop_end=loop_e,
            max_enc_loops=max_enc_loops,
            max_dec_loops=max_dec_loops,
            lora_rank=lora_rank,
            lora_alpha=float(lora_rank),
            clarity_gate_tau=clarity_gate_tau,
            enable_v4_wpe=enable_v4_wpe and (ablation_mode in ("cdr_dca_only", "full_cdr_ppc")),
        )


class QwenAudioLoRAPackV3(nn.Module):
    def __init__(self, d_aud: int, ffn_aud: int, rank: int = 64, alpha: float = 64.0) -> None:
        super().__init__()
        self.q = LoRADelta(d_aud, d_aud, rank, alpha, 0.0)
        self.k = LoRADelta(d_aud, d_aud, rank, alpha, 0.0)
        self.v = LoRADelta(d_aud, d_aud, rank, alpha, 0.0)
        self.out = LoRADelta(d_aud, d_aud, rank, alpha, 0.0)
        self.fc1 = LoRADelta(d_aud, ffn_aud, rank, alpha, 0.0)
        self.fc2 = LoRADelta(ffn_aud, d_aud, rank, alpha, 0.0)


class QwenLLMLoRAPackV3(nn.Module):
    def __init__(self, d_llm: int, q_dim: int, kv_dim: int, mlp_dim: int, rank: int = 64, alpha: float = 64.0) -> None:
        super().__init__()
        self.q = LoRADelta(d_llm, q_dim, rank, alpha, 0.0)
        self.k = LoRADelta(d_llm, kv_dim, rank, alpha, 0.0)
        self.v = LoRADelta(d_llm, kv_dim, rank, alpha, 0.0)
        self.o = LoRADelta(q_dim, d_llm, rank, alpha, 0.0)
        self.gate = LoRADelta(d_llm, mlp_dim, rank, alpha, 0.0)
        self.up = LoRADelta(d_llm, mlp_dim, rank, alpha, 0.0)
        self.down = LoRADelta(mlp_dim, d_llm, rank, alpha, 0.0)


class QwenASRCorticalV3(nn.Module):
    """Unified V3 Qwen3-ASR / Musci / Oruk Model (`Data-Only`, `Vanilla DCA+Loop`, `CDR-DCA`, `Full CDR-DCA + PPC-Loop`)."""

    def __init__(
        self,
        cfg: QwenASRV3Config,
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.processor = AutoProcessor.from_pretrained(cfg.base_model_id, cache_dir=cache_dir, token=hf_token)
        self.tokenizer = self.processor.tokenizer
        self.qwen_asr = Qwen3ASRForConditionalGeneration.from_pretrained(
            cfg.base_model_id,
            dtype=torch.bfloat16,
            cache_dir=cache_dir,
            token=hf_token,
            attn_implementation="sdpa",
            use_kernels=False,
        )
        self.qwen_asr.model.audio_tower.n_window_infer = cfg.audio_n_window_infer

        fe = self.processor.feature_extractor
        self.register_buffer("mel_filters", torch.tensor(fe.mel_filters, dtype=torch.float32), persistent=False)
        self.register_buffer("hann_win", torch.hann_window(400, periodic=True, dtype=torch.float32), persistent=False)

        tcfg = getattr(self.qwen_asr.config, "thinker_config", self.qwen_asr.config)
        self.audio_token_id = int(getattr(self.qwen_asr.config, "audio_token_id", getattr(tcfg, "audio_token_id", 151676)))
        self.eos_id = int(self.tokenizer.eos_token_id)
        self.im_end_id = int(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))

        prompt_p1 = (
            "<|im_start|>system\n<|im_end|>\n"
            "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
            "<|im_start|>assistant\nlanguage English<asr_text>"
        )
        p_ids = self.tokenizer.encode(prompt_p1, add_special_tokens=False)
        pad_pos = p_ids.index(self.audio_token_id)
        self.register_buffer("prefix_ids", torch.tensor(p_ids[:pad_pos], dtype=torch.long), persistent=False)
        self.register_buffer("suffix_ids", torch.tensor(p_ids[pad_pos + 1 :], dtype=torch.long), persistent=False)

        lm_layers = self.qwen_asr.model.language_model.layers
        sample_l = lm_layers[cfg.llm_loop_start]
        q_dim = int(sample_l.self_attn.q_proj.out_features)
        kv_dim = int(sample_l.self_attn.k_proj.out_features)
        mlp_dim = int(sample_l.mlp.gate_proj.out_features)
        rk, al = cfg.lora_rank, cfg.lora_alpha

        # 1. Identical Mergeable Base Audio+LLM LoRA across ALL ablation modes (`0.00 ms` eval overhead!)
        aud_l0 = cfg.n_audio_layers - cfg.base_audio_lora_layers
        self.base_audio_lora = nn.ModuleDict(
            {str(li): QwenAudioLoRAPackV3(cfg.d_audio, cfg.audio_ffn_dim, rk, al) for li in range(aud_l0, cfg.n_audio_layers)}
        )
        self.base_llm_lora = nn.ModuleDict(
            {str(li): QwenLLMLoRAPackV3(cfg.d_llm, q_dim, kv_dim, mlp_dim, rk, al) for li in range(cfg.base_llm_lora_start, cfg.base_llm_lora_end)}
        )

        # 2. DCA Subsystems (`vanilla_scalar` vs `cdr_dca`)
        self.has_dca = cfg.ablation_mode in ("vanilla_dca_loop", "cdr_dca_only", "full_cdr_ppc")
        self.is_cdr = cfg.ablation_mode in ("cdr_dca_only", "full_cdr_ppc")
        dca_kind = "cdr_dca" if self.is_cdr else "vanilla_scalar"

        if self.has_dca:
            self.sensor = PhysicalAcousticSensor12D(128) if self.is_cdr else None
            self.wpe_enhancer = DifferentiableLogMelWPEEnhancer(128, cond_dim=12) if (self.is_cdr and cfg.enable_v4_wpe) else None
            a_layers = self.qwen_asr.model.audio_tower.layers
            self.audio_k_ln = nn.ModuleList([copy.deepcopy(blk.self_attn_layer_norm) for blk in a_layers])
            self.audio_v_ln = nn.ModuleList([copy.deepcopy(blk.self_attn_layer_norm) for blk in a_layers])
            self.audio_dca = nn.ModuleDict(
                {
                    str(li): CayleyWienerDeRevDCA(
                        cfg.d_audio,
                        cfg.n_audio_heads,
                        max_sources=6,
                        num_branches=4,
                        cond_dim=12,
                        dca_mode=dca_kind,
                        enable_temporal_derev=(self.is_cdr and ((li + 1) % max(2, cfg.n_audio_layers // 6) == 0 or li == cfg.n_audio_layers - 1)),
                    )
                    for li in cfg.audio_milestones
                }
            )
            self.audio_readout_dca = CayleyWienerDeRevDCA(
                cfg.d_audio, cfg.n_audio_heads, max_sources=9, num_branches=1, cond_dim=12, dca_mode=dca_kind, enable_temporal_derev=False
            )
            # Keep `CDR-DCA` strictly in the parallel Audio Tower + Readout (`0` per-token DCA launches -> ~480x+ LLM RTFx!)
            self.llm_dca = None
        else:
            self.sensor = None
            self.wpe_enhancer = None
            self.audio_dca = None
            self.audio_readout_dca = None
            self.llm_dca = None

        # 3. Parallel Predictive-Coding Cortical Audio Loop (`PPC-Loop`) + In-Place Recurrent LLM Unrolling
        self.has_loop = cfg.ablation_mode in ("vanilla_dca_loop", "full_cdr_ppc")
        self.is_ppc = cfg.ablation_mode == "full_cdr_ppc"
        proto_ids, self.orig_to_ctc = build_english_ctc_token_map(self.tokenizer, target_vocab_size=cfg.ctc_lex_vocab)
        self.register_buffer("ctc_proto_ids", proto_ids, persistent=False)

        if self.is_ppc:
            with torch.no_grad():
                proto_emb = self.qwen_asr.model.language_model.embed_tokens.weight[proto_ids].detach().float().cpu()
            self.ppc_head = ParallelPredictiveCodingHead(
                d_enc=cfg.d_audio,
                vocab_size_lex=cfg.ctc_lex_vocab + 1,
                max_loops=cfg.max_enc_loops,
                proto_init_embeds=proto_emb,
            )
            apex_s = cfg.n_audio_layers - cfg.audio_apex_layers
            self.apex_audio_lora = nn.ModuleDict(
                {
                    f"p{p_idx}_l{li}": QwenAudioLoRAPackV3(cfg.d_audio, cfg.audio_ffn_dim, rk // 2, al / 2.0)
                    for p_idx in range(1, cfg.max_enc_loops)
                    for li in range(apex_s, cfg.n_audio_layers)
                }
            )
            n_lref = max(0, cfg.max_dec_loops - 1)
            if n_lref > 0:
                self.llm_bridges = nn.ModuleList([LoopEntryBridge(cfg.d_llm, 512, init_alpha=0.25) for _ in range(n_lref)])
                self.llm_ode_mid = nn.ModuleList([HeadDisagreementODEGate(cfg.d_llm, cfg.n_llm_subheads, cfg.d_llm // cfg.n_llm_subheads, 384) for _ in range(n_lref)])
                self.llm_ode_end = nn.ModuleList([HeadDisagreementODEGate(cfg.d_llm, cfg.n_llm_subheads, cfg.d_llm // cfg.n_llm_subheads, 384) for _ in range(n_lref)])
                self.llm_halpern_mid = nn.ModuleList([HalpernAnchorDamper(cfg.d_llm, cfg.n_llm_subheads, init_logit=-4.5) for _ in range(n_lref)])
                self.llm_halpern_end = nn.ModuleList([HalpernAnchorDamper(cfg.d_llm, cfg.n_llm_subheads, init_logit=-4.5) for _ in range(n_lref)])
                self.llm_loop_lora = nn.ModuleDict(
                    {
                        f"p{p_idx}_l{li}": QwenLLMLoRAPackV3(cfg.d_llm, q_dim, kv_dim, mlp_dim, rk // 2, al / 2.0)
                        for p_idx in range(1, cfg.max_dec_loops)
                        for li in range(cfg.llm_loop_start, cfg.llm_loop_end)
                    }
                )
        else:
            self.ppc_head = None
            self.apex_audio_lora = None

        self.set_backbone_trainable(not freeze_backbone)

    @property
    def _community_2b(self) -> bool:
        # Keep the published small Qwen's loop policy, including on legacy checkpoints.
        model_id = str(self.cfg.base_model_id).lower()
        return "musci-asr-qwen" in model_id or "oruk-fourier-2b" in model_id

    def _decoder_passes(self, requested: Optional[int]) -> int:
        if not self.is_ppc:
            return 1
        count = self.cfg.max_dec_loops if requested is None else requested
        # A protected decoder has no recurrent weights, regardless of encoder depth.
        return max(1, min(count, self.cfg.max_dec_loops)) if self._community_2b else count

    def set_backbone_trainable(self, trainable: bool) -> None:
        # Modality-Protection Theorem for Early-Fusion Audio-LLMs:
        # Keep `language_model` base weights frozen so self-attention never learns to ignore noisy audio tokens;
        # adapt top-half `audio_tower` + `multi_modal_projector` under L2-SP!
        half_aud = self.cfg.n_audio_layers // 2
        for name, p in self.qwen_asr.named_parameters():
            if "audio_tower.positional_embedding" in name or "audio_tower.conv" in name or "language_model" in name or "lm_head" in name:
                p.requires_grad_(False)
            elif "audio_tower.layers." in name:
                li = int(name.split("audio_tower.layers.")[1].split(".")[0])
                p.requires_grad_(trainable and (li >= half_aud))
            else:
                p.requires_grad_(trainable)

    def train(self, mode: bool = True):
        if mode:
            self.__dict__.pop("_merged_llm_cache", None)
            self.__dict__.pop("_merged_aud_cache", None)
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        # Also runs when a parent module loads weights without toggling train().
        self.__dict__.pop("_merged_llm_cache", None)
        self.__dict__.pop("_merged_aud_cache", None)
        return super()._load_from_state_dict(*args, **kwargs)

    @torch.no_grad()
    def _get_merged_audio_cache(self, device: torch.device, dtype: torch.dtype) -> dict:
        cached = self.__dict__.get("_merged_aud_cache")
        if cached is not None and cached.get("_meta") == (device, dtype):
            return cached
        at = self.qwen_asr.model.audio_tower
        out: dict = {"_meta": (device, dtype)}
        for li_s, blp in self.base_audio_lora.items():
            layer = at.layers[int(li_s)]
            pairs = {
                "q": (layer.self_attn.q_proj, blp.q),
                "k": (layer.self_attn.k_proj, blp.k),
                "v": (layer.self_attn.v_proj, blp.v),
                "out": (layer.self_attn.out_proj, blp.out),
                "fc1": (layer.fc1, blp.fc1),
                "fc2": (layer.fc2, blp.fc2),
            }
            md = {}
            for nm, (lin, d1) in pairs.items():
                with torch.amp.autocast("cuda", enabled=False):
                    w = lin.weight.detach().float() + d1.scale * torch.mm(d1.lora_B.weight.detach().float(), d1.lora_A.weight.detach().float())
                b = lin.bias.to(device=device, dtype=dtype).contiguous() if lin.bias is not None else None
                md[nm] = (w.to(device=device, dtype=dtype).contiguous(), b)
            out[int(li_s)] = md
        self.__dict__["_merged_aud_cache"] = out
        return out

    def active_param_count(self, num_loops: int = 1) -> int:
        seen = set()
        tot = 0
        for name, p in self.named_parameters():
            if num_loops <= 1 and any(name.startswith(k) for k in ("ppc_head.", "apex_audio_lora.", "llm_bridges.", "llm_ode_", "llm_halpern_", "llm_loop_lora.")):
                continue
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                tot += p.numel()
        return tot

    def save_checkpoint(self, path: str, extra: Optional[dict] = None) -> None:
        payload = {
            "arch": "qwen_asr_v3",
            "acoustic_routes": getattr(self, "acoustic_routes", False),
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
    ) -> "QwenASRCorticalV3":
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mcfg = dict(ck["model_cfg"])
        for tk in ("audio_milestones", "llm_milestones"):
            if tk in mcfg and isinstance(mcfg[tk], list):
                mcfg[tk] = tuple(mcfg[tk])
        cfg = QwenASRV3Config(**mcfg)
        model = cls(cfg, cache_dir=cache_dir, hf_token=hf_token)
        model.load_state_dict(ck["state_dict"], strict=True)
        if ck.get("acoustic_routes"):
            from paper_release.models.primitives_v3 import configure_acoustic_routes

            configure_acoustic_routes(model, True)
        if device is not None:
            model = model.to(device)
        return model.eval()

    @torch.no_grad()
    def extract_gpu_qwen_mel(
        self, wav_list: List[np.ndarray], device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        B = len(wav_list)
        # Four complete hops are needed even after dropping the final STFT frame.
        raw_lens = [max(4 * 160, len(w)) for w in wav_list]
        max_samples = max(raw_lens)
        # Reflect around each clip's own endpoint, not the longest row's endpoint.
        pad = 400 // 2
        wt_cpu = np.zeros((B, max_samples + 2 * pad), dtype=np.float32)
        for row, w, length in zip(wt_cpu, wav_list, raw_lens):
            samples = row[pad : pad + length]
            samples[: len(w)] = w
            row[:pad] = samples[1 : pad + 1][::-1]
            row[pad + length : 2 * pad + length] = samples[-pad - 1 : -1][::-1]
        wt = torch.from_numpy(wt_cpu).to(device, non_blocking=True)

        stft = torch.stft(wt, n_fft=400, hop_length=160, window=self.hann_win, center=False, return_complex=True)
        mag = stft[..., :-1].abs() ** 2
        mel = torch.matmul(mag.transpose(1, 2), self.mel_filters).transpose(1, 2)
        log_spec = torch.clamp(mel, min=1e-10).log10()

        feat_lens = [L // 160 for L in raw_lens]
        max_fl = max(feat_lens)
        chunk_len = self.qwen_asr.model.audio_tower.n_window * 2
        padded_len = ((max_fl + chunk_len - 1) // chunk_len) * chunk_len

        feats = torch.zeros((B, 128, padded_len), device=device, dtype=torch.bfloat16)
        fmask = torch.zeros((B, padded_len), device=device, dtype=torch.int32)
        for i, fl in enumerate(feat_lens):
            s = log_spec[i, :, :fl]
            s = (torch.maximum(s, s.max() - 8.0) + 4.0) / 4.0
            feats[i, :, :fl] = s.to(torch.bfloat16)
            fmask[i, :fl] = 1

        at = self.qwen_asr.model.audio_tower
        c_lens = fmask.view(B, padded_len // chunk_len, chunk_len).sum(-1)
        a_tok_lens = at._post_cnn_length(c_lens).sum(-1).tolist()
        return feats, fmask, a_tok_lens

    def build_prompt_ids(self, a_tok_lens: List[int], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        B = len(a_tok_lens)
        p_len = self.prefix_ids.numel()
        s_len = self.suffix_ids.numel()
        seq_lens = [p_len + al + s_len for al in a_tok_lens]
        max_seq = max(seq_lens)
        in_ids = torch.full((B, max_seq), self.eos_id, device=device, dtype=torch.long)
        amask = torch.zeros((B, max_seq), device=device, dtype=torch.long)
        a_pad = torch.full((max(a_tok_lens),), self.audio_token_id, device=device, dtype=torch.long)
        for i, (al, sl) in enumerate(zip(a_tok_lens, seq_lens)):
            st = max_seq - sl
            amask[i, st:] = 1
            in_ids[i, st : st + p_len] = self.prefix_ids
            in_ids[i, st + p_len : st + p_len + al] = a_pad[:al]
            in_ids[i, st + p_len + al :] = self.suffix_ids
        return in_ids, amask

    def _packed_differentials(
        self, h_flat: torch.Tensor, valid_indices: torch.Tensor, n_chunks: int, t_s: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if h_flat.size(0) < 3 or t_s < 3:
            return torch.zeros_like(h_flat), torch.zeros_like(h_flat)
        if h_flat.size(0) == n_chunks * t_s:
            vel, lap = compute_spectro_temporal_differentials(h_flat.view(n_chunks, t_s, -1))
            return vel.reshape_as(h_flat), lap.reshape_as(h_flat)

        # Match the dense primitive on each *unpadded* window: one-sided
        # velocity, nearest interior curvature, and both zero for T < 3.
        window = valid_indices // t_s
        boundary = window[1:] != window[:-1]
        first = F.pad(boundary, (1, 0), value=True)
        last = F.pad(boundary, (0, 1), value=True)
        idx = torch.arange(h_flat.size(0), device=h_flat.device)
        prev = h_flat.index_select(0, idx - (~first).long())
        nxt = h_flat.index_select(0, idx + (~last).long())
        center = idx + first.long() - last.long()
        edge = first | last
        short = edge.index_select(0, center).unsqueeze(-1)
        vel = (nxt - prev) * torch.where(edge, 1.0, 0.5).to(h_flat.dtype).unsqueeze(-1)
        lap = (nxt - 2.0 * h_flat + prev).index_select(0, center)
        return vel.masked_fill(short, 0), lap.masked_fill(short, 0)

    def _run_audio_layer(
        self,
        phys_l: int,
        h_flat: torch.Tensor,
        anch: Optional[torch.Tensor],
        r2: Optional[torch.Tensor],
        r1: Optional[torch.Tensor],
        valid_indices: torch.Tensor,
        n_chunks: int,
        t_s: int,
        chunk_attn_mask: torch.Tensor,
        cond_per_tok: Optional[torch.Tensor],
        base_lora: Optional[QwenAudioLoRAPackV3],
        loop_lora: Optional[QwenAudioLoRAPackV3] = None,
    ) -> torch.Tensor:
        layer = self.qwen_asr.model.audio_tower.layers[phys_l]
        attn = layer.self_attn
        D = h_flat.size(-1)

        q_in = k_in = v_in = h_flat
        mlp_d = None
        if self.has_dca and self.audio_dca is not None and str(phys_l) in self.audio_dca and anch is not None:
            d0, d1, d2, d3 = deltas_from_refs(anch, r2, r1, h_flat)
            vel_f, lap_f = self._packed_differentials(h_flat, valid_indices, n_chunks, t_s)
            srcs = [x for x in (d0, d1, d2, d3) if x is not None] + [vel_f, lap_f]

            sts_mod = self.audio_dca[str(phys_l)]
            if sts_mod.derev_bank is not None:
                # The depthwise bank uses zero extension. Scatter only valid
                # Laplacians, never curvature computed on the padding itself.
                dense = h_flat.size(0) == n_chunks * t_s
                src = lap_f if dense else lap_f.new_zeros((n_chunks * t_s, D)).index_copy_(0, valid_indices, lap_f)
                cond_win = None
                if cond_per_tok is not None:
                    starts = torch.arange(n_chunks, device=valid_indices.device) * t_s
                    cond_win = cond_per_tok.index_select(0, starts if dense else torch.searchsorted(valid_indices, starts))
                dr = sts_mod.derev_bank(src.view(n_chunks, t_s, D), cond_vec=cond_win).reshape(-1, D)
                srcs[-1] = lap_f + (dr if dense else dr.index_select(0, valid_indices))

            if cond_per_tok is not None and self.is_cdr:
                dca_all = sts_mod.forward_delta(
                    [s.unsqueeze(1) for s in srcs],
                    h_flat.unsqueeze(1),
                    cond_vec=cond_per_tok,
                    out_dtype=h_flat.dtype,
                    skip_internal_derev=True,
                )
                dq, dk, dv, dmlp = dca_all.squeeze(1).unbind(dim=-2)
            else:
                dca_all = sts_mod.forward_delta(srcs, h_flat, out_dtype=h_flat.dtype, skip_internal_derev=True)
                dq, dk, dv, dmlp = dca_all.unbind(dim=-2)
            q_in, k_in, v_in, mlp_d = h_flat + dq, h_flat + dk, h_flat + dv, dmlp

        qn = layer.self_attn_layer_norm(q_in)
        kn = self.audio_k_ln[phys_l](k_in) if self.has_dca else layer.self_attn_layer_norm(k_in)
        vn = self.audio_v_ln[phys_l](v_in) if self.has_dca else layer.self_attn_layer_norm(v_in)

        mw_a = None
        if (not self.training) and (base_lora is not None) and (loop_lora is None):
            mw_a = self._get_merged_audio_cache(h_flat.device, h_flat.dtype).get(phys_l)

        if mw_a is not None:
            q_p = F.linear(qn, *mw_a["q"])
            k_p = F.linear(kn, *mw_a["k"])
            v_p = F.linear(vn, *mw_a["v"])
        else:
            q_p = attn.q_proj(qn)
            k_p = attn.k_proj(kn)
            v_p = attn.v_proj(vn)
            if base_lora is not None:
                q_p = q_p + base_lora.q(qn)
                k_p = k_p + base_lora.k(kn)
                v_p = v_p + base_lora.v(vn)
            if loop_lora is not None:
                q_p = q_p + loop_lora.q(qn)
                k_p = k_p + loop_lora.k(kn)
                v_p = v_p + loop_lora.v(vn)

        H, hd = attn.num_heads, attn.head_dim
        q_pad = q_p.new_zeros((n_chunks * t_s, D)).index_copy_(0, valid_indices, q_p)
        k_pad = k_p.new_zeros((n_chunks * t_s, D)).index_copy_(0, valid_indices, k_p)
        v_pad = v_p.new_zeros((n_chunks * t_s, D)).index_copy_(0, valid_indices, v_p)

        attn_out = F.scaled_dot_product_attention(
            q_pad.view(n_chunks, t_s, H, hd).transpose(1, 2),
            k_pad.view(n_chunks, t_s, H, hd).transpose(1, 2),
            v_pad.view(n_chunks, t_s, H, hd).transpose(1, 2),
            attn_mask=chunk_attn_mask,
            is_causal=False,
            scale=attn.scaling,
        )
        yo = torch.index_select(attn_out.transpose(1, 2).reshape(n_chunks * t_s, D), 0, valid_indices)
        if mw_a is not None:
            ao = F.linear(yo, *mw_a["out"])
        else:
            ao = attn.out_proj(yo)
            if base_lora is not None:
                ao = ao + base_lora.out(yo)
            if loop_lora is not None:
                ao = ao + loop_lora.out(yo)
        h_mid = h_flat + ao

        mn = layer.final_layer_norm(h_mid + mlp_d if mlp_d is not None else h_mid)
        if mw_a is not None:
            f1 = F.linear(mn, *mw_a["fc1"])
            act = layer.activation_fn(f1)
            f2 = F.linear(act, *mw_a["fc2"])
        else:
            f1 = layer.fc1(mn)
            if base_lora is not None:
                f1 = f1 + base_lora.fc1(mn)
            if loop_lora is not None:
                f1 = f1 + loop_lora.fc1(mn)
            act = layer.activation_fn(f1)
            f2 = layer.fc2(act)
            if base_lora is not None:
                f2 = f2 + base_lora.fc2(act)
            if loop_lora is not None:
                f2 = f2 + loop_lora.fc2(act)
        return h_mid + f2

    def _readout_audio_tower(
        self,
        history: List[torch.Tensor],
        valid_indices: torch.Tensor,
        n_act: int,
        max_wlen: int,
        cond_per_tok: Optional[torch.Tensor],
    ) -> torch.Tensor:
        audio_tower = self.qwen_asr.model.audio_tower
        stride = max(1, self.cfg.n_audio_layers // 6)
        tap_ids = [min(self.cfg.n_audio_layers, k * stride) for k in range(6)] + [self.cfg.n_audio_layers]
        ln_taps = [audio_tower.ln_post(history[idx]) for idx in tap_ids]
        a_top = ln_taps[-1]

        if self.has_dca and self.audio_readout_dca is not None:
            bands7 = [ln_taps[0]] + [ln_taps[k] - ln_taps[k - 1] for k in range(1, len(ln_taps))]
            vel_m, lap_m = self._packed_differentials(ln_taps[3], valid_indices, n_act, max_wlen)
            r_srcs = bands7 + [vel_m, lap_m]
            if cond_per_tok is not None and self.is_cdr:
                r_delta = self.audio_readout_dca.forward_delta(
                    [s.unsqueeze(1) for s in r_srcs], a_top.unsqueeze(1), cond_vec=cond_per_tok, out_dtype=a_top.dtype
                ).squeeze(1)
            else:
                r_delta = self.audio_readout_dca.forward_delta(r_srcs, a_top, out_dtype=a_top.dtype)
            return a_top + r_delta
        return a_top

    def _packed_to_padded_3d(
        self, a_flat: torch.Tensor, utt_lens: List[int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = len(utt_lens)
        max_t = max(utt_lens)
        D = a_flat.size(-1)
        pad_3d = a_flat.new_zeros((B, max_t, D))
        vm = torch.zeros((B, max_t), device=a_flat.device, dtype=torch.bool)
        chunks = torch.split(a_flat, utt_lens, dim=0)
        for i, ch in enumerate(chunks):
            pad_3d[i, : ch.size(0)] = ch
            vm[i, : ch.size(0)] = True
        return pad_3d, vm

    def _padded_3d_to_packed(self, pad_3d: torch.Tensor, utt_lens: List[int]) -> torch.Tensor:
        return torch.cat([pad_3d[i, :L] for i, L in enumerate(utt_lens)], dim=0)

    @staticmethod
    def _audio_window_layout(win_lens: List[int], ref: torch.Tensor) -> Tuple[torch.Tensor, int, int, torch.Tensor]:
        n, width = len(win_lens), max(win_lens)
        # Lengths are already on the host; avoid another CUDA synchronization
        # for nonzero() when constructing the smaller, second-pass layout.
        valid_np = np.arange(width) < np.asarray(win_lens)[:, None]
        indices = torch.from_numpy(np.flatnonzero(valid_np)).to(ref.device, non_blocking=True)
        valid = torch.from_numpy(valid_np).to(ref.device, non_blocking=True)
        mask = ref.new_zeros((n, 1, 1, width)).masked_fill_(~valid[:, None, None, :], -1e4)
        return indices, n, width, mask

    @staticmethod
    def _select_audio_rows(
        utt_lens: List[int], win_lens: List[int], keep: List[bool], device: torch.device
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, List[int], List[int]]]:
        """Select complete utterances, preserving the tower's exact window boundaries."""
        utt_ends = np.cumsum(utt_lens)
        win_ends = np.cumsum(win_lens)
        if utt_ends[-1] != win_ends[-1] or not np.isin(utt_ends, win_ends).all():
            # A nonstandard tower may pack across utterances. Never split its attention windows.
            return None
        owners = np.searchsorted(utt_ends, win_ends)
        windows = [length for length, owner in zip(win_lens, owners) if keep[owner]]
        if not windows:
            return None
        rows = torch.from_numpy(np.flatnonzero(keep)).to(device, non_blocking=True)
        tokens = torch.from_numpy(np.flatnonzero(np.repeat(keep, utt_lens))).to(device, non_blocking=True)
        return rows, tokens, [length for length, take in zip(utt_lens, keep) if take], windows

    def encode_audio_cortical(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor,
        enc_loops: Optional[int] = None,
        force_all_loops: bool = False,
        bypass_adapters: bool = False,
    ) -> Dict[str, object]:
        from transformers.models.qwen3_asr.modeling_qwen3_asr import get_audio_cu_seqlens

        k_loops = 1 if bypass_adapters else ((self.cfg.max_enc_loops if enc_loops is None else enc_loops) if self.has_loop else 1)
        if self._community_2b:
            k_loops = max(1, min(k_loops, self.cfg.max_enc_loops))
        audio_tower = self.qwen_asr.model.audio_tower
        projector = self.qwen_asr.model.multi_modal_projector

        B, num_mel_bins, padded_len = input_features.shape
        valid_frames = input_features_mask.bool()
        # A convolution at the last valid frame still reads its padded neighbors.
        feats_proc = input_features.masked_fill(~valid_frames[:, None], 0) if self._community_2b else input_features
        cond_vec = None
        if not bypass_adapters and self.is_cdr and self.sensor is not None:
            cond_vec = self.sensor(feats_proc, valid_frames=valid_frames)
        if self.wpe_enhancer is not None and cond_vec is not None:
            if self._community_2b:
                # The two Wiener convolutions see 2 + 4 frames of right context.
                # Give even a chunk-aligned singleton the same trailing zeros.
                padded = F.pad(feats_proc, (0, 6))
                feats_proc = self.wpe_enhancer(padded, cond_vec)[..., :padded_len].masked_fill(~valid_frames[:, None], 0)
            else:
                feats_proc = self.wpe_enhancer(input_features, cond_vec)

        chunk_len = audio_tower.n_window * 2
        num_chunks = padded_len // chunk_len
        feature_lens = input_features_mask.sum(-1).to(torch.long)
        chunk_lengths = input_features_mask.view(B, num_chunks, chunk_len).sum(dim=-1).reshape(-1).to(torch.long)
        kw_cu: dict = {}
        cu_seqlens = get_audio_cu_seqlens(chunk_lengths, feature_lens, audio_tower.n_window_infer, audio_tower.n_window, kwargs=kw_cu)
        win_lens = [length for length in cu_seqlens.diff().tolist() if length > 0]

        chunked = feats_proc.to(audio_tower.conv2d1.weight.dtype).view(B, num_mel_bins, num_chunks, chunk_len)
        chunked = chunked.permute(0, 2, 1, 3).reshape(B * num_chunks, 1, num_mel_bins, chunk_len)
        conv_out = F.gelu(audio_tower.conv2d3(F.gelu(audio_tower.conv2d2(F.gelu(audio_tower.conv2d1(chunked))))))
        tot_c, c_ch, f_b, t_s = conv_out.size()
        conv_out = audio_tower.conv_out(conv_out.permute(0, 3, 1, 2).contiguous().view(tot_c, t_s, c_ch * f_b))
        conv_out = conv_out + audio_tower.positional_embedding.positional_embedding[:t_s].to(conv_out.dtype)

        chunk_post_lens = audio_tower._post_cnn_length(chunk_lengths)
        per_utt_lens = chunk_post_lens.view(B, num_chunks).sum(dim=-1)
        utt_lens_list = [int(x) for x in per_utt_lens.tolist()]
        cond_per_tok = torch.repeat_interleave(cond_vec, per_utt_lens, dim=0, output_size=sum(utt_lens_list)) if cond_vec is not None else None

        cnn_valid = torch.arange(t_s, device=input_features.device).unsqueeze(0) < chunk_post_lens.unsqueeze(1)
        h = torch.index_select(conv_out.reshape(-1, conv_out.size(-1)), 0, cnn_valid.flatten().nonzero().squeeze(-1))

        valid_indices, n_act, max_wlen, chunk_attn_mask = self._audio_window_layout(win_lens, h)

        apex_s = self.cfg.n_audio_layers - self.cfg.audio_apex_layers
        use_ckpt = self.training and torch.is_grad_enabled()

        stem_hist: List[torch.Tensor] = [h]
        for li in range(apex_s):
            anch, r2, r1 = select_tele_refs(stem_hist, anchor_idx=0) if (self.has_dca and not bypass_adapters) else (None, None, None)  # type: ignore[arg-type]
            blp = None if bypass_adapters else (self.base_audio_lora[str(li)] if str(li) in self.base_audio_lora else None)
            if use_ckpt:
                h = grad_ckpt(self._run_audio_layer, li, h, anch, r2, r1, valid_indices, n_act, max_wlen, chunk_attn_mask, cond_per_tok, blp, None, use_reentrant=False)
            else:
                h = self._run_audio_layer(li, h, anch, r2, r1, valid_indices, n_act, max_wlen, chunk_attn_mask, cond_per_tok, blp, None)
            stem_hist.append(h)

        h_stem = h
        hist_p1 = list(stem_hist)
        hc = h_stem
        for li in range(apex_s, self.cfg.n_audio_layers):
            anch, r2, r1 = select_tele_refs(hist_p1, anchor_idx=0) if (self.has_dca and not bypass_adapters) else (None, None, None)  # type: ignore[arg-type]
            blp = None if bypass_adapters else (self.base_audio_lora[str(li)] if str(li) in self.base_audio_lora else None)
            if use_ckpt:
                hc = grad_ckpt(self._run_audio_layer, li, hc, anch, r2, r1, valid_indices, n_act, max_wlen, chunk_attn_mask, cond_per_tok, blp, None, use_reentrant=False)
            else:
                hc = self._run_audio_layer(li, hc, anch, r2, r1, valid_indices, n_act, max_wlen, chunk_attn_mask, cond_per_tok, blp, None)
            hist_p1.append(hc)

        a_p1 = audio_tower.ln_post(hist_p1[-1]) if bypass_adapters else self._readout_audio_tower(hist_p1, valid_indices, n_act, max_wlen, cond_per_tok)
        a_passes = [a_p1]
        ctc_log_probs_list: List[torch.Tensor] = []

        if bypass_adapters:
            return {
                "audio_embeds": projector(a_p1),
                "a_passes": a_passes,
                "utt_lens": utt_lens_list,
                "cond_vec": None,
                "ctc_log_probs": ctc_log_probs_list,
            }

        if k_loops <= 1:
            if self.is_ppc and self.ppc_head is not None and self.training:
                p3d, vm3d = self._packed_to_padded_3d(a_p1, utt_lens_list)
                fb1 = self.ppc_head.compute_ctc_and_feedback(p3d, 0, valid_mask_bt=vm3d)
                ctc_log_probs_list.append(fb1["ctc_log_probs"])
            return {
                "audio_embeds": projector(a_p1),
                "a_passes": a_passes,
                "utt_lens": utt_lens_list,
                "cond_vec": cond_vec,
                "ctc_log_probs": ctc_log_probs_list,
            }

        a_cur = a_p1
        h_top = hist_p1[-1]
        del hist_p1
        gated = not self.training and not force_all_loops
        compact = gated and self._community_2b
        active_lens = utt_lens_list
        active_rows = active_tokens = None
        if self.is_ppc and self._community_2b and self.ppc_head is not None:
            # Skip prototype projection and re-entry MLPs on clear rows, too.
            self.ppc_head.exit_threshold = self.cfg.clarity_gate_tau if compact else None
        for p_idx in range(1, k_loops):
            if self.is_ppc and self.ppc_head is not None:
                p3d, vm3d = self._packed_to_padded_3d(a_cur, active_lens)
                fb = self.ppc_head.compute_ctc_and_feedback(p3d, p_idx - 1, valid_mask_bt=vm3d)
                lp = fb["ctc_log_probs"]
                if active_rows is not None:
                    # Keep the public full-batch diagnostic shape on later passes.
                    full_lp = ctc_log_probs_list[-1].clone()
                    full_lp[:, :lp.size(1)].index_copy_(0, active_rows, lp)
                    lp = full_lp
                ctc_log_probs_list.append(lp)
                delta_3d = fb["reentry_delta"]
                tok_keep = None
                if gated:
                    unc_mask = fb["utt_uncert"] >= self.cfg.clarity_gate_tau
                    keep = unc_mask.tolist()
                    if not any(keep) and (compact or p_idx == 1):
                        break
                    if not all(keep):
                        subset = self._select_audio_rows(active_lens, win_lens, keep, a_cur.device) if compact else None
                        if subset is None:
                            # Legacy or non-separable packing: refine in place and mask the update.
                            delta_3d = delta_3d * unc_mask[:, None, None]
                            counts = torch.tensor(active_lens, device=a_cur.device)
                            tok_keep = torch.repeat_interleave(unc_mask, counts, output_size=a_cur.size(0))[:, None]
                        else:
                            rows, tokens, active_lens, win_lens = subset
                            active_rows = rows if active_rows is None else active_rows.index_select(0, rows)
                            active_tokens = tokens if active_tokens is None else active_tokens.index_select(0, tokens)
                            delta_3d = delta_3d[:, :max(active_lens)].index_select(0, rows)
                            stem_hist = [state.index_select(0, tokens) for state in stem_hist]
                            h_stem = stem_hist[-1]
                            a_p1 = a_p1.index_select(0, tokens)
                            if cond_per_tok is not None:
                                cond_per_tok = cond_per_tok.index_select(0, tokens)
                            valid_indices, n_act, max_wlen, chunk_attn_mask = self._audio_window_layout(win_lens, h_stem)
                h_in = h_stem + self._padded_3d_to_packed(delta_3d, active_lens)
            else:
                h_in = 0.5 * h_stem + 0.5 * h_top

            hist_ref = list(stem_hist[:-1]) + [h_in]
            hr = h_in
            for li in range(apex_s, self.cfg.n_audio_layers):
                anch, r2, r1 = select_tele_refs(hist_ref, anchor_idx=0) if self.has_dca else (None, None, None)  # type: ignore[arg-type]
                blp = self.base_audio_lora[str(li)] if str(li) in self.base_audio_lora else None
                llp = self.apex_audio_lora[f"p{p_idx}_l{li}"] if (self.is_ppc and self.apex_audio_lora is not None) else None
                if use_ckpt:
                    hr = grad_ckpt(self._run_audio_layer, li, hr, anch, r2, r1, valid_indices, n_act, max_wlen, chunk_attn_mask, cond_per_tok, blp, llp, use_reentrant=False)
                else:
                    hr = self._run_audio_layer(li, hr, anch, r2, r1, valid_indices, n_act, max_wlen, chunk_attn_mask, cond_per_tok, blp, llp)
                hist_ref.append(hr)

            a_cand = self._readout_audio_tower(hist_ref, valid_indices, n_act, max_wlen, cond_per_tok)
            if self.is_ppc and self.ppc_head is not None:
                a_next = self.ppc_head.apply_exit_contraction(
                    a_p1, a_cand, p_idx - 1, packed_windows=(valid_indices, n_act, max_wlen)
                )
                a_cur = torch.where(tok_keep, a_next, a_cur) if tok_keep is not None else a_next
            else:
                a_cur = a_cand
                h_top = hr
            a_passes.append(a_cur if active_tokens is None else a_passes[-1].index_copy(0, active_tokens, a_cur))

        if self.is_ppc and self.ppc_head is not None and self.training:
            p3d_f, vm3d_f = self._packed_to_padded_3d(a_cur, utt_lens_list)
            fb_f = self.ppc_head.compute_ctc_and_feedback(p3d_f, k_loops - 1, valid_mask_bt=vm3d_f)
            ctc_log_probs_list.append(fb_f["ctc_log_probs"])

        return {
            "audio_embeds": projector(a_passes[-1]),
            "a_passes": a_passes,
            "utt_lens": utt_lens_list,
            "cond_vec": cond_vec,
            "ctc_log_probs": ctc_log_probs_list,
            "mel_enh": feats_proc,
        }

    def _run_llm_layer(
        self,
        phys_l: int,
        h: torch.Tensor,
        anch: Optional[torch.Tensor],
        r2: Optional[torch.Tensor],
        r1: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: torch.Tensor,
        cond_vec: Optional[torch.Tensor],
        base_lora: Optional[QwenLLMLoRAPackV3],
        loop_lora: Optional[QwenLLMLoRAPackV3] = None,
    ) -> torch.Tensor:
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

        layer = self.qwen_asr.model.language_model.layers[phys_l]
        attn = layer.self_attn
        q_in = k_in = v_in = h
        mlp_d = None
        if self.has_dca and self.llm_dca is not None and str(phys_l) in self.llm_dca and anch is not None:
            d0, d1, d2, d3 = deltas_from_refs(anch, r2, r1, h)
            sts_all = self.llm_dca[str(phys_l)].forward_delta(
                [x for x in (d0, d1, d2, d3) if x is not None], h, cond_vec=cond_vec if self.is_cdr else None, out_dtype=h.dtype
            )
            dq, dk, dv, dmlp = sts_all.unbind(dim=-2)
            q_in, k_in, v_in, mlp_d = h + dq, h + dk, h + dv, dmlp

        B, Lq, _ = h.shape
        sh = (B, Lq, -1, attn.head_dim)
        qn = layer.input_layernorm(q_in)
        kn = qn if k_in is q_in else layer.input_layernorm(k_in)
        vn = qn if v_in is q_in else layer.input_layernorm(v_in)

        mw_l = None
        if (not self.training) and (base_lora is not None) and (loop_lora is None):
            mw_l = self._get_merged_llm_cache(h.device, h.dtype).get(f"p0_l{phys_l}")

        if mw_l is not None:
            ql = F.linear(qn, *mw_l["q"])
            kl = F.linear(kn, *mw_l["k"])
            vl = F.linear(vn, *mw_l["v"])
        else:
            ql = attn.q_proj(qn)
            kl = attn.k_proj(kn)
            vl = attn.v_proj(vn)
            if base_lora is not None:
                ql = ql + base_lora.q(qn)
                kl = kl + base_lora.k(kn)
                vl = vl + base_lora.v(vn)
            if loop_lora is not None:
                ql = ql + loop_lora.q(qn)
                kl = kl + loop_lora.k(kn)
                vl = vl + loop_lora.v(vn)

        q = attn.q_norm(ql.view(sh)).transpose(1, 2)
        k = attn.k_norm(kl.view(sh)).transpose(1, 2)
        v = vl.view(sh).transpose(1, 2)
        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
        kv_grp = int(getattr(attn, "num_key_value_groups", q_rot.size(1) // k_rot.size(1)))
        yo = F.scaled_dot_product_attention(
            q_rot, repeat_kv(k_rot, kv_grp), repeat_kv(v, kv_grp), attn_mask=causal_mask, is_causal=False, scale=attn.scaling
        ).transpose(1, 2).reshape(B, Lq, -1).contiguous()

        if mw_l is not None:
            ao = F.linear(yo, *mw_l["o"])
        else:
            ao = attn.o_proj(yo)
            if base_lora is not None:
                ao = ao + base_lora.o(yo)
            if loop_lora is not None:
                ao = ao + loop_lora.o(yo)
        h_mid = h + ao

        mn = layer.post_attention_layernorm(h_mid + mlp_d if mlp_d is not None else h_mid)
        if mw_l is not None:
            g_lin = F.linear(mn, *mw_l["gate"])
            u_lin = F.linear(mn, *mw_l["up"])
            inter = layer.mlp.act_fn(g_lin) * u_lin
            d_lin = F.linear(inter, *mw_l["down"])
        else:
            g_lin = layer.mlp.gate_proj(mn)
            u_lin = layer.mlp.up_proj(mn)
            if base_lora is not None:
                g_lin = g_lin + base_lora.gate(mn)
                u_lin = u_lin + base_lora.up(mn)
            if loop_lora is not None:
                g_lin = g_lin + loop_lora.gate(mn)
                u_lin = u_lin + loop_lora.up(mn)
            inter = layer.mlp.act_fn(g_lin) * u_lin
            d_lin = layer.mlp.down_proj(inter)
            if base_lora is not None:
                d_lin = d_lin + base_lora.down(inter)
            if loop_lora is not None:
                d_lin = d_lin + loop_lora.down(inter)
        return h_mid + d_lin

    def forward_llm_train(
        self,
        audio_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cond_vec: Optional[torch.Tensor],
        dec_loops: Optional[int] = None,
    ) -> List[torch.Tensor]:
        k_dec = self._decoder_passes(dec_loops)
        lm = self.qwen_asr.model.language_model
        inputs_embeds = lm.embed_tokens(input_ids)
        a_tok_mask = (input_ids == self.audio_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(a_tok_mask, audio_embeds.to(inputs_embeds.dtype))

        pos_ids = attention_mask.long().cumsum(-1) - 1
        pos_ids.masked_fill_(attention_mask == 0, 0)
        B, L, _ = inputs_embeds.shape
        idx = torch.arange(L, device=inputs_embeds.device)
        allow = (idx.view(1, 1, L, 1) >= idx.view(1, 1, 1, L)) & attention_mask.bool().view(B, 1, 1, L)
        causal_mask = torch.zeros((B, 1, L, L), device=inputs_embeds.device, dtype=inputs_embeds.dtype).masked_fill(~allow, -1e4)
        cos, sin = lm.rotary_emb(inputs_embeds, pos_ids)

        l_start, l_end = self.cfg.llm_loop_start, self.cfg.llm_loop_end
        mid_off = (l_end - l_start) // 2
        use_ckpt = self.training and torch.is_grad_enabled()

        def _call(li: int, hc: torch.Tensor, hist: List[torch.Tensor], llp: Optional[QwenLLMLoRAPackV3]) -> torch.Tensor:
            anch, r2, r1 = select_tele_refs(hist, anchor_idx=0) if self.has_dca else (None, None, None)  # type: ignore[arg-type]
            blp = self.base_llm_lora[str(li)] if str(li) in self.base_llm_lora else None
            if use_ckpt:
                return grad_ckpt(self._run_llm_layer, li, hc, anch, r2, r1, cos, sin, causal_mask, cond_vec, blp, llp, use_reentrant=False)
            return self._run_llm_layer(li, hc, anch, r2, r1, cos, sin, causal_mask, cond_vec, blp, llp)

        h = inputs_embeds
        stem_hist = [h]
        for li in range(l_start):
            h = _call(li, h, stem_hist, None)
            stem_hist.append(h)

        h_stem = h
        hist_p0 = list(stem_hist)
        hw, h_mid_0 = h_stem, h_stem
        for loc_i, li in enumerate(range(l_start, l_end)):
            hw = _call(li, hw, hist_p0, None)
            hist_p0.append(hw)
            if loc_i + 1 == mid_off:
                h_mid_0 = hw
        h_end_0 = hw

        hr0, hs_r0 = h_end_0, list(hist_p0)
        for li in range(l_end, self.cfg.n_llm_layers):
            hr0 = _call(li, hr0, hs_r0, None)
            hs_r0.append(hr0)
        out_logits = [self.qwen_asr.lm_head(lm.norm(hr0))]

        if k_dec <= 1:
            return out_logits

        h_mid_c, h_end_c = h_mid_0, h_end_0
        for p_idx in range(1, k_dec):
            z_in, _ = self.llm_bridges[p_idx - 1](h_stem, h_mid_c - h_stem, h_end_c - h_mid_c)
            hist_ref = list(stem_hist[:-1]) + [z_in]
            h_cd, h_mid_cd = z_in, z_in
            for loc_i, li in enumerate(range(l_start, l_end)):
                h_cd = _call(li, h_cd, hist_ref, self.llm_loop_lora[f"p{p_idx}_l{li}"])
                hist_ref.append(h_cd)
                if loc_i + 1 == mid_off:
                    h_mid_cd = h_cd
            u_m, _ = self.llm_ode_mid[p_idx - 1](h_mid_c, h_mid_cd)
            u_e, _ = self.llm_ode_end[p_idx - 1](h_end_c, h_cd)
            h_mid_c, _ = self.llm_halpern_mid[p_idx - 1](u_m, h_mid_0)
            h_end_c, _ = self.llm_halpern_end[p_idx - 1](u_e, h_end_0)

            hs_rp = list(hist_ref)
            hs_rp[l_start + mid_off] = h_mid_c
            hs_rp[-1] = h_end_c
            hrp = h_end_c
            for li in range(l_end, self.cfg.n_llm_layers):
                hrp = _call(li, hrp, hs_rp, None)
                hs_rp.append(hrp)
            out_logits.append(self.qwen_asr.lm_head(lm.norm(hrp)))
        return out_logits

    @torch.no_grad()
    def _get_merged_llm_cache(self, device: torch.device, dtype: torch.dtype) -> dict:
        cached = self.__dict__.get("_merged_llm_cache")
        if cached is not None and cached.get("_meta") == (device, dtype):
            return cached
        lm = self.qwen_asr.model.language_model
        out: dict = {"_meta": (device, dtype)}

        def _merge(li: int, llp: Optional[QwenLLMLoRAPackV3]) -> Optional[dict]:
            blp = self.base_llm_lora[str(li)] if str(li) in self.base_llm_lora else None
            if blp is None and llp is None:
                return None
            layer = lm.layers[li]
            pairs = {
                "q": (layer.self_attn.q_proj, blp.q if blp else None, llp.q if llp else None),
                "k": (layer.self_attn.k_proj, blp.k if blp else None, llp.k if llp else None),
                "v": (layer.self_attn.v_proj, blp.v if blp else None, llp.v if llp else None),
                "o": (layer.self_attn.o_proj, blp.o if blp else None, llp.o if llp else None),
                "gate": (layer.mlp.gate_proj, blp.gate if blp else None, llp.gate if llp else None),
                "up": (layer.mlp.up_proj, blp.up if blp else None, llp.up if llp else None),
                "down": (layer.mlp.down_proj, blp.down if blp else None, llp.down if llp else None),
            }
            md = {}
            for nm, (lin, d1, d2) in pairs.items():
                with torch.amp.autocast("cuda", enabled=False):
                    w = lin.weight.detach().float()
                    if d1 is not None:
                        w = w + d1.scale * torch.mm(d1.lora_B.weight.detach().float(), d1.lora_A.weight.detach().float())
                    if d2 is not None:
                        w = w + d2.scale * torch.mm(d2.lora_B.weight.detach().float(), d2.lora_A.weight.detach().float())
                b = lin.bias.to(device=device, dtype=dtype).contiguous() if lin.bias is not None else None
                md[nm] = (w.to(device=device, dtype=dtype).contiguous(), b)
            return md

        for li in range(self.cfg.n_llm_layers):
            m = _merge(li, None)
            if m is not None:
                out[f"p0_l{li}"] = m

        if self.is_ppc and self.cfg.max_dec_loops > 1:
            for p_idx in range(1, self.cfg.max_dec_loops):
                for li in range(self.cfg.llm_loop_start, self.cfg.llm_loop_end):
                    key = f"p{p_idx}_l{li}"
                    m = _merge(li, self.llm_loop_lora[key])
                    if m is not None:
                        out[key] = m

        self.__dict__["_merged_llm_cache"] = out
        return out

    @torch.inference_mode()
    def _decode_single_pass_static_kv(
        self,
        wav_list: List[np.ndarray],
        device: torch.device,
        enc_loops: Optional[int] = None,
        dec_loops: Optional[int] = None,
        return_diagnostics: bool = False,
        branch_conflict_runnerup: bool = False,
    ):
        """High-throughput SINGLE-PASS static-KV greedy decode (`0` extra generation passes!)."""
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

        if not wav_list:
            return []
        B = len(wav_list)
        limits = [min(512, max(28, int(len(w) / 16000.0 * 6.0) + 24)) for w in wav_list]
        max_new = max(limits)
        row_limits = torch.tensor(limits, device=device) if min(limits) < max_new else None

        feats, fmask, a_tok_lens = self.extract_gpu_qwen_mel(wav_list, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=feats.is_cuda):
            enc_d = self.encode_audio_cortical(feats, fmask, enc_loops=enc_loops, force_all_loops=False)
            audio_cat: torch.Tensor = enc_d["audio_embeds"]  # type: ignore[assignment]
            cond_vec: Optional[torch.Tensor] = enc_d["cond_vec"]  # type: ignore[assignment]

            lm = self.qwen_asr.model.language_model
            in_ids, amask = self.build_prompt_ids(a_tok_lens, device)
            inputs_embeds = lm.embed_tokens(in_ids)
            dtype = inputs_embeds.dtype
            inputs_embeds = inputs_embeds.masked_scatter(
                (in_ids == self.audio_token_id).unsqueeze(-1).expand_as(inputs_embeds), audio_cat.to(dtype)
            )
            # Drop per-pass CTC logits and encoder states before allocating the static KV cache.
            del enc_d, audio_cat, feats, fmask

            _, Lp, _ = inputs_embeds.shape
            k_dec = self._decoder_passes(dec_loops)
            l_start, l_end = self.cfg.llm_loop_start, self.cfg.llm_loop_end
            n_loop = l_end - l_start
            mid_off = n_loop // 2
            total_slots = self.cfg.n_llm_layers + max(0, k_dec - 1) * n_loop
            total_cap = Lp + max_new + 4

            k_cache = torch.zeros((total_slots, B, self.cfg.n_kv_heads, total_cap, self.cfg.head_dim), device=device, dtype=dtype)
            v_cache = torch.zeros((total_slots, B, self.cfg.n_kv_heads, total_cap, self.cfg.head_dim), device=device, dtype=dtype)
            merged_llm = self._get_merged_llm_cache(device, dtype)

            pos_ids = amask.long().cumsum(-1) - 1
            pos_ids.masked_fill_(amask == 0, 0)
            cur_max_pos = pos_ids[:, -1].clone()
            idx = torch.arange(Lp, device=device)
            allow = (idx.view(1, 1, Lp, 1) >= idx.view(1, 1, 1, Lp)) & amask.bool().view(B, 1, 1, Lp)
            prefill_mask = torch.zeros((B, 1, Lp, Lp), device=device, dtype=dtype).masked_fill(~allow, -1e4)

            def _s_layer(slot_i: int, phys_l: int, hc: torch.Tensor, hist: List[torch.Tensor], cos, sin, w_sl, kv_e: int, am, mw_key: str):
                layer = lm.layers[phys_l]
                attn = layer.self_attn
                q_in = k_in = v_in = hc
                mlp_d = None
                if self.has_dca and self.llm_dca is not None and str(phys_l) in self.llm_dca and len(hist) > 1:
                    d0, d1, d2, d3 = extract_tele_deltas(hist, hc, anchor_idx=0)
                    sts_all = self.llm_dca[str(phys_l)].forward_delta(
                        [x for x in (d0, d1, d2, d3) if x is not None], hc, cond_vec=cond_vec if self.is_cdr else None, out_dtype=dtype
                    )
                    dq, dk, dv, dmlp = sts_all.unbind(dim=-2)
                    q_in, k_in, v_in, mlp_d = hc + dq, hc + dk, hc + dv, dmlp

                Lq = hc.size(1)
                sh = (B, Lq, -1, attn.head_dim)
                qn = layer.input_layernorm(q_in)
                kn = qn if k_in is q_in else layer.input_layernorm(k_in)
                vn = qn if v_in is q_in else layer.input_layernorm(v_in)

                mw = merged_llm.get(mw_key)
                if mw is None:
                    q = attn.q_norm(attn.q_proj(qn).view(sh)).transpose(1, 2)
                    k = attn.k_norm(attn.k_proj(kn).view(sh)).transpose(1, 2)
                    v = attn.v_proj(vn).view(sh).transpose(1, 2)
                else:
                    q = attn.q_norm(F.linear(qn, *mw["q"]).view(sh)).transpose(1, 2)
                    k = attn.k_norm(F.linear(kn, *mw["k"]).view(sh)).transpose(1, 2)
                    v = F.linear(vn, *mw["v"]).view(sh).transpose(1, 2)

                q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
                k_cache[slot_i, :, :, w_sl, :] = k_rot
                v_cache[slot_i, :, :, w_sl, :] = v
                kv_grp = int(getattr(attn, "num_key_value_groups", q_rot.size(1) // k_rot.size(1)))
                yo = F.scaled_dot_product_attention(
                    q_rot, repeat_kv(k_cache[slot_i, :, :, :kv_e, :], kv_grp), repeat_kv(v_cache[slot_i, :, :, :kv_e, :], kv_grp),
                    attn_mask=am, is_causal=False, scale=attn.scaling,
                ).transpose(1, 2).reshape(B, Lq, -1).contiguous()

                h_mid = hc + (attn.o_proj(yo) if mw is None else F.linear(yo, *mw["o"]))
                mlp_in = h_mid + mlp_d if mlp_d is not None else h_mid
                if mw is None:
                    return h_mid + layer.mlp(layer.post_attention_layernorm(mlp_in))
                mn = layer.post_attention_layernorm(mlp_in)
                inter = layer.mlp.act_fn(F.linear(mn, *mw["gate"])) * F.linear(mn, *mw["up"])
                return h_mid + F.linear(inter, *mw["down"])

            def _f_step(xe: torch.Tensor, p_ids: torch.Tensor, w_sl, kv_e: int, am) -> torch.Tensor:
                cos, sin = lm.rotary_emb(xe, p_ids)
                hc = xe
                stem_h = [hc]
                for li in range(l_start):
                    hc = _s_layer(li, li, hc, stem_h, cos, sin, w_sl, kv_e, am, f"p0_l{li}")
                    stem_h.append(hc)
                h_stem = hc
                hist_p0 = list(stem_h)
                hw, h_mid_0 = h_stem, h_stem
                for loc_i, li in enumerate(range(l_start, l_end)):
                    hw = _s_layer(li, li, hw, hist_p0, cos, sin, w_sl, kv_e, am, f"p0_l{li}")
                    hist_p0.append(hw)
                    if loc_i + 1 == mid_off:
                        h_mid_0 = hw
                h_end_0 = hw

                h_mid_c, h_end_c = h_mid_0, h_end_0
                hs_r = list(hist_p0)
                for p_i in range(1, k_dec):
                    zi, _ = self.llm_bridges[p_i - 1](h_stem, h_mid_c - h_stem, h_end_c - h_mid_c)
                    h_ref = list(stem_h[:-1]) + [zi]
                    h_cd, h_mid_cd = zi, zi
                    for loc_i, li in enumerate(range(l_start, l_end)):
                        sl = self.cfg.n_llm_layers + (p_i - 1) * n_loop + loc_i
                        h_cd = _s_layer(sl, li, h_cd, h_ref, cos, sin, w_sl, kv_e, am, f"p{p_i}_l{li}")
                        h_ref.append(h_cd)
                        if loc_i + 1 == mid_off:
                            h_mid_cd = h_cd
                    u_m, _ = self.llm_ode_mid[p_i - 1](h_mid_c, h_mid_cd)
                    u_e, _ = self.llm_ode_end[p_i - 1](h_end_c, h_cd)
                    h_mid_c, _ = self.llm_halpern_mid[p_i - 1](u_m, h_mid_0)
                    h_end_c, _ = self.llm_halpern_end[p_i - 1](u_e, h_end_0)
                    hs_r = list(h_ref)
                    hs_r[l_start + mid_off] = h_mid_c
                    hs_r[-1] = h_end_c

                hr = h_end_c
                for li in range(l_end, self.cfg.n_llm_layers):
                    hr = _s_layer(li, li, hr, hs_r, cos, sin, w_sl, kv_e, am, f"p0_l{li}")
                    hs_r.append(hr)
                return self.qwen_asr.lm_head(lm.norm(hr[:, -1:, :]))[:, 0, :]

            lg0 = _f_step(inputs_embeds, pos_ids, slice(0, Lp), Lp, prefill_mask)
            pr0 = F.softmax(lg0.float(), dim=-1)
            top2_p0, top2_i0 = torch.topk(pr0, k=2, dim=-1)
            next_tok = top2_i0[:, 0]
            min_margin = top2_p0[:, 0] - top2_p0[:, 1]
            sum_logp = torch.log(top2_p0[:, 0].clamp_min(1e-9))
            finished = (next_tok == self.im_end_id) | (next_tok == self.eos_id)
            tok_cnt = (~finished).float()
            branched = torch.zeros((B,), device=device, dtype=torch.bool)
            gen_tokens = [next_tok]

            step_mask_buf = None
            if not bool(amask.all()):
                step_mask_buf = torch.zeros((B, 1, 1, total_cap), device=device, dtype=dtype)
                step_mask_buf[:, 0, 0, :Lp].masked_fill_(~amask.bool(), -1e4)

            cur_len = Lp
            for step_i in range(max_new - 1):
                if step_i % 4 == 0 and bool(finished.all()):
                    break
                cur_max_pos = cur_max_pos + 1
                m_step = step_mask_buf[:, :, :, : cur_len + 1] if step_mask_buf is not None else None
                lg_t = _f_step(lm.embed_tokens(next_tok.unsqueeze(1)), cur_max_pos.unsqueeze(1), slice(cur_len, cur_len + 1), cur_len + 1, m_step)
                cur_len += 1
                if return_diagnostics or branch_conflict_runnerup:
                    prt = F.softmax(lg_t.float(), dim=-1)
                    top2_pt, top2_it = torch.topk(prt, k=2, dim=-1)
                    cand = top2_it[:, 0]
                    chosen_p = top2_pt[:, 0]
                    margin_t = top2_pt[:, 0] - top2_pt[:, 1]

                    if branch_conflict_runnerup:
                        do_flip = (~finished) & (~branched) & (margin_t < 0.28) & (top2_pt[:, 1] > 0.22) & (top2_it[:, 1] != self.im_end_id) & (top2_it[:, 1] != self.eos_id)
                        if bool(do_flip.any()):
                            cand = torch.where(do_flip, top2_it[:, 1], cand)
                            chosen_p = torch.where(do_flip, top2_pt[:, 1], chosen_p)
                            branched = branched | do_flip

                    active_m = ~finished
                    is_end = (cand == self.im_end_id) | (cand == self.eos_id)
                    min_margin = torch.where(active_m & (~is_end), torch.minimum(min_margin, margin_t), min_margin)
                    sum_logp = torch.where(active_m, sum_logp + torch.log(chosen_p.clamp_min(1e-9)), sum_logp)
                    tok_cnt = torch.where(active_m & (~is_end), tok_cnt + 1.0, tok_cnt)
                else:
                    cand = lg_t.argmax(dim=-1)

                next_tok = torch.where(finished, torch.full_like(cand, self.im_end_id), cand)
                gen_tokens.append(next_tok)
                finished = finished | (next_tok == self.im_end_id) | (next_tok == self.eos_id)
                if row_limits is not None:
                    finished = finished | (row_limits <= len(gen_tokens))
                if len(gen_tokens) >= 16 and (len(gen_tokens) % 2 == 0):
                    finished = finished | detect_degenerate_ngram_loop_gpu(gen_tokens)

            tok_mat = torch.stack(gen_tokens, dim=1)
            clean_rows = trim_degenerate_ngram_tails(tok_mat, (self.im_end_id, self.eos_id))
            raw_txts = self.tokenizer.batch_decode(clean_rows, skip_special_tokens=True)
            hyps = [(t.split("<asr_text>", 1)[-1] if "<asr_text>" in t else t).strip() for t in raw_txts]
            if return_diagnostics:
                avg_nll = (-sum_logp / (tok_cnt + 1.0).pow(0.85)).detach().cpu().tolist()
                mm_list = min_margin.detach().cpu().tolist()
                return hyps, avg_nll, mm_list
            return hyps

    @torch.inference_mode()
    def _decode_under30s_v4_contrastive_loop(
        self,
        wav_list: List[np.ndarray],
        device: torch.device,
        num_loops: int,
    ) -> List[str]:
        if not wav_list:
            return []
        if self._community_2b:
            num_loops = min(num_loops, self.cfg.max_enc_loops)
        if num_loops <= 1 or not self.has_loop:
            return self._decode_single_pass_static_kv(wav_list, device, enc_loops=1, dec_loops=1)

        if not self.cfg.enable_v4_wpe:
            # Single-decode Clarity-Gated Audio-Tower Apex Loop (`NO duplicate Pass-1 decode!`)
            dec_l = self._decoder_passes(None) if self._community_2b else 1
            return self._decode_single_pass_static_kv(wav_list, device, enc_loops=num_loops, dec_loops=dec_l)

        h1, nll1, mm1 = self._decode_single_pass_static_kv(
            wav_list, device, enc_loops=1, dec_loops=1, return_diagnostics=True
        )

        unc_idx = [i for i, nl_v in enumerate(nll1) if nl_v > 0.22 or mm1[i] < 0.08]
        if not unc_idx:
            return h1

        sub_wavs_raw = [wav_list[i] for i in unc_idx]
        dec_l = self.cfg.max_dec_loops

        h2, nll2, _ = self._decode_single_pass_static_kv(
            sub_wavs_raw, device, enc_loops=min(2, self.cfg.max_enc_loops), dec_loops=dec_l, return_diagnostics=True
        )
        if num_loops == 2:
            out = list(h1)
            for loc_i, gi in enumerate(unc_idx):
                out[gi] = h2[loc_i] if (nll2[loc_i] + 0.010 < nll1[gi]) else h1[gi]
            return out

        h3, nll3, _ = self._decode_single_pass_static_kv(
            [attenuate_boundary_crosstalk_view(wav_list[i]) for i in unc_idx],
            device,
            enc_loops=self.cfg.max_enc_loops,
            dec_loops=dec_l,
            return_diagnostics=True,
        )
        out = list(h1)
        for loc_i, gi in enumerate(unc_idx):
            out[gi] = lyapunov_trajectory_consensus(
                h1[gi], float(nll1[gi]),
                h2[loc_i], float(nll2[loc_i]) + 0.015,
                h3[loc_i], float(nll3[loc_i]) + 0.025,
            )
        return out

    @torch.inference_mode()
    def transcribe(
        self,
        wav_list: List[np.ndarray],
        device: torch.device,
        num_loops: Optional[int] = None,
    ) -> List[str]:
        nl = self.cfg.max_enc_loops if num_loops is None else num_loops
        max_samples = 16000 * 90
        if all(len(w) <= max_samples for w in wav_list):
            return self._decode_under30s_v4_contrastive_loop(wav_list, device, num_loops=nl)

        out = [""] * len(wav_list)
        short_idx = [i for i, w in enumerate(wav_list) if len(w) <= max_samples]
        if short_idx:
            sp = self._decode_under30s_v4_contrastive_loop([wav_list[i] for i in short_idx], device, num_loops=nl)
            for idx, p in zip(short_idx, sp):
                out[idx] = p
        for i, w in enumerate(wav_list):
            if len(w) > max_samples:
                chunks = split_long_waveform_at_energy_valleys(w, sr=16000)
                cp = self._decode_under30s_v4_contrastive_loop(chunks, device, num_loops=nl)
                out[i] = " ".join(x for x in cp if x).strip()
        return out
