"""V2 Qwen3-ASR / Oruk-Fourier / Musci Model (`paper_release/models/qwen_asr_v2.py`):
SNR/Bandwidth-Conditioned `64x64 STS-DCA` + confidence-gated decoding (`K = 1, 2, 3`).
The released checkpoints refine hidden states, not text prompts. Distinct hypotheses
are rescored under the same audio-only prompt and the same number of passes.

Works out-of-the-box on `oruk/oruk-fourier-2b` (`2.04B`), `Musci-research/Musci-ASR-qwen-1019-hf` (`2.04B`),
`Qwen/Qwen3-ASR-1.7B-hf` (`2.04B`), and `Qwen/Qwen3-ASR-0.6B-hf` (`0.78B`), supporting every row of the
reviewer ablation ladder:
  - `enable_stsdca=False, num_delib_loops=1` : Stage-0 Data-Only Reviewer Control (vanilla Qwen3-ASR + LoRA)
  - `enable_stsdca=True,  num_delib_loops=1` : Stage-1 Architecture (`1:1` SNR-Conditioned `STS-DCA`)
  - `enable_stsdca=True,  num_delib_loops=2` : Stage-2 Loop 2 (`1:2` + Cached-Audio Draft Deliberation + H-MCODE)
  - `enable_stsdca=True,  num_delib_loops=3` : Stage-2 Loop 3 (`1:3` + 2nd-Round Draft Deliberation + H-MCODE)
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from transformers import AutoConfig, AutoProcessor, Qwen3ASRForConditionalGeneration

from .primitives_v2 import (
    AcousticConditionExtractor,
    BidirectionalDraftCritiqueEncoder,
    ConditionedSubspaceTransportDCA,
    HalpernAnchorDamper,
    HeadDisagreementODEGate,
    LoRADelta,
    LoopEntryBridge,
    compute_spectro_temporal_differentials,
    deltas_from_refs,
    extract_tele_deltas,
    lyapunov_trajectory_consensus,
    select_tele_refs,
)
from .primitives_v3 import detect_degenerate_ngram_loop_gpu, trim_degenerate_ngram_tails


@dataclass
class QwenASRV2Config:
    base_model_id: str = "oruk/oruk-fourier-2b"
    d_audio: int = 1024
    n_audio_heads: int = 16
    n_audio_layers: int = 24
    audio_n_window_infer: int = 800
    audio_milestones: Tuple[int, ...] = (3, 7, 11, 15, 19, 23)

    d_llm: int = 2048
    n_llm_subheads: int = 32
    n_llm_layers: int = 28
    n_kv_heads: int = 8
    head_dim: int = 128
    llm_milestones: Tuple[int, ...] = (7, 11, 15, 19, 23, 27)

    enable_stsdca: bool = True
    enable_snr_bandwidth_router: bool = True
    llm_loop_start: int = 12
    llm_loop_end: int = 16
    max_delib_loops: int = 3
    lora_rank: int = 48
    lora_alpha: float = 48.0
    bridge_bottleneck: int = 512
    ode_bottleneck: int = 384

    conf_gate_pass2: float = 0.55
    conf_gate_pass3: float = 0.45
    critic_risk_weight: float = 0.35
    # Legacy checkpoints contain a reference-trained critic, not a calibrated
    # hypothesis scorer. A nonzero saved weight alone must not enable it.
    use_legacy_critic: bool = False

    @classmethod
    def from_pretrained_id(
        cls,
        base_model_id: str,
        enable_stsdca: bool = True,
        max_delib_loops: int = 3,
        lora_rank: int = 48,
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
    ) -> "QwenASRV2Config":
        rcfg = AutoConfig.from_pretrained(base_model_id, cache_dir=cache_dir, token=hf_token)
        tcfg = getattr(rcfg, "thinker_config", rcfg)
        acfg = tcfg.audio_config
        lcfg = tcfg.text_config

        n_aud = int(acfg.encoder_layers)
        d_aud = int(acfg.d_model)
        h_aud = int(acfg.encoder_attention_heads)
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

        return cls(
            base_model_id=base_model_id,
            d_audio=d_aud,
            n_audio_heads=h_aud,
            n_audio_layers=n_aud,
            audio_n_window_infer=int(getattr(acfg, "n_window_infer", 800)),
            audio_milestones=a_miles,
            d_llm=d_llm,
            n_llm_subheads=n_sub,
            n_llm_layers=n_llm,
            n_kv_heads=n_kv,
            head_dim=hd,
            enable_stsdca=enable_stsdca,
            enable_snr_bandwidth_router=enable_stsdca,
            llm_milestones=l_miles,
            llm_loop_start=loop_s,
            llm_loop_end=loop_e,
            max_delib_loops=max_delib_loops,
            lora_rank=lora_rank,
            lora_alpha=float(lora_rank),
        )


class QwenLLMLoRAPackV2(nn.Module):
    def __init__(self, d_llm: int, q_dim: int, kv_dim: int, mlp_dim: int, rank: int = 48, alpha: float = 48.0) -> None:
        super().__init__()
        self.q = LoRADelta(d_llm, q_dim, rank, alpha, 0.0)
        self.k = LoRADelta(d_llm, kv_dim, rank, alpha, 0.0)
        self.v = LoRADelta(d_llm, kv_dim, rank, alpha, 0.0)
        self.o = LoRADelta(q_dim, d_llm, rank, alpha, 0.0)
        self.gate = LoRADelta(d_llm, mlp_dim, rank, alpha, 0.0)
        self.up = LoRADelta(d_llm, mlp_dim, rank, alpha, 0.0)
        self.down = LoRADelta(mlp_dim, d_llm, rank, alpha, 0.0)


class QwenASRDeliberationSTSDCAV2(nn.Module):
    """Unified V2 Qwen3-ASR / Oruk-Fourier / Musci Model (`Data-Only Control`, `1:1 STS-DCA`, `1:2/1:3 Deliberation`)."""

    def __init__(
        self,
        cfg: QwenASRV2Config,
        cache_dir: Optional[str] = None,
        hf_token: Optional[str] = None,
        freeze_audio_backbone: bool = False,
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
        )
        self.qwen_asr.model.audio_tower.n_window_infer = cfg.audio_n_window_infer

        for name, p in self.qwen_asr.named_parameters():
            if "audio_tower.positional_embedding" in name or "language_model" in name or "lm_head" in name:
                p.requires_grad_(False)
            else:
                p.requires_grad_(not freeze_audio_backbone)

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
        self.register_buffer("suffix_ids_p1", torch.tensor(p_ids[pad_pos + 1 :], dtype=torch.long), persistent=False)

        lm_layers = self.qwen_asr.model.language_model.layers
        sample_l = lm_layers[cfg.llm_loop_start]
        q_dim = int(sample_l.self_attn.q_proj.out_features)
        kv_dim = int(sample_l.self_attn.k_proj.out_features)
        mlp_dim = int(sample_l.mlp.gate_proj.out_features)

        if not cfg.enable_stsdca:
            # Stage-0 Data-Only Reviewer Control (`LoRA on middle 4 LLM layers + audio tower L2-SP, NO STS-DCA, NO Loop`)
            self.control_llm_lora = nn.ModuleDict(
                {str(li): QwenLLMLoRAPackV2(cfg.d_llm, q_dim, kv_dim, mlp_dim, cfg.lora_rank, cfg.lora_alpha) for li in range(cfg.llm_loop_start, cfg.llm_loop_end)}
            )
        else:
            self.control_llm_lora = None
            self.cond_extractor = AcousticConditionExtractor(
                128, duration_chunk_frames=2 * self.qwen_asr.model.audio_tower.n_window
            )
            a_layers = self.qwen_asr.model.audio_tower.layers
            self.audio_k_ln = nn.ModuleList([copy.deepcopy(blk.self_attn_layer_norm) for blk in a_layers])
            self.audio_v_ln = nn.ModuleList([copy.deepcopy(blk.self_attn_layer_norm) for blk in a_layers])
            self.audio_stsdca = nn.ModuleDict(
                {str(li): ConditionedSubspaceTransportDCA(cfg.d_audio, cfg.n_audio_heads, max_sources=6, num_branches=4) for li in cfg.audio_milestones}
            )
            self.audio_readout_stsdca = ConditionedSubspaceTransportDCA(cfg.d_audio, cfg.n_audio_heads, max_sources=9, num_branches=1)

            self.llm_k_ln = nn.ModuleList([copy.deepcopy(blk.input_layernorm) for blk in lm_layers])
            self.llm_v_ln = nn.ModuleList([copy.deepcopy(blk.input_layernorm) for blk in lm_layers])
            for mod in (self.llm_k_ln, self.llm_v_ln):
                mod.requires_grad_(False)
            self.llm_stsdca = nn.ModuleDict(
                {str(li): ConditionedSubspaceTransportDCA(cfg.d_llm, cfg.n_llm_subheads, max_sources=4, num_branches=4) for li in cfg.llm_milestones}
            )

            n_ref = max(0, cfg.max_delib_loops - 1)
            if n_ref > 0:
                self.draft_critic = BidirectionalDraftCritiqueEncoder(cfg.d_llm, 16, n_layers=2)
                self.llm_bridges = nn.ModuleList([LoopEntryBridge(cfg.d_llm, cfg.bridge_bottleneck, init_alpha=0.25) for _ in range(n_ref)])
                self.llm_ode_mid = nn.ModuleList(
                    [HeadDisagreementODEGate(cfg.d_llm, cfg.n_llm_subheads, cfg.d_llm // cfg.n_llm_subheads, cfg.ode_bottleneck) for _ in range(n_ref)]
                )
                self.llm_ode_end = nn.ModuleList(
                    [HeadDisagreementODEGate(cfg.d_llm, cfg.n_llm_subheads, cfg.d_llm // cfg.n_llm_subheads, cfg.ode_bottleneck) for _ in range(n_ref)]
                )
                # A zero ODE step would also make both damper inputs identical,
                # killing d(output)/d(lambda). Take a small initial step and
                # start just above the 0.0025 cutoff, even in bf16. Strict
                # checkpoint loading restores both original biases and logits.
                for gate in (*self.llm_ode_mid, *self.llm_ode_end):
                    nn.init.constant_(gate.w2.bias, 0.01)
                self.llm_halpern_mid = nn.ModuleList([HalpernAnchorDamper(cfg.d_llm, cfg.n_llm_subheads, init_logit=-5.95) for _ in range(n_ref)])
                self.llm_halpern_end = nn.ModuleList([HalpernAnchorDamper(cfg.d_llm, cfg.n_llm_subheads, init_logit=-5.95) for _ in range(n_ref)])

                self.llm_ref_lora = nn.ModuleDict()
                for p in range(1, cfg.max_delib_loops):
                    for li in range(cfg.llm_loop_start, cfg.llm_loop_end):
                        self.llm_ref_lora[f"p{p}_l{li}"] = QwenLLMLoRAPackV2(cfg.d_llm, q_dim, kv_dim, mlp_dim, cfg.lora_rank, cfg.lora_alpha)

    def train(self, mode: bool = True):
        # Re-entering eval also covers EMA swaps made through parameter.data.
        self.__dict__.pop("_merged_llm_cache", None)
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self.__dict__.pop("_merged_llm_cache", None)
        return super()._load_from_state_dict(*args, **kwargs)

    def _apply(self, *args, **kwargs):
        self.__dict__.pop("_merged_llm_cache", None)
        return super()._apply(*args, **kwargs)

    def active_param_count(self, num_loops: int = 1) -> int:
        seen = set()
        tot = 0
        num_loops = max(1, min(num_loops, self.cfg.max_delib_loops, 3))
        for name, p in self.named_parameters():
            if name.startswith("draft_critic.") and not (num_loops > 1 and self.cfg.use_legacy_critic and self.cfg.critic_risk_weight):
                continue
            if name.startswith(("llm_bridges.", "llm_ode_", "llm_halpern_")):
                if int(name.split(".", 2)[1]) >= num_loops - 1:
                    continue
            if name.startswith("llm_ref_lora."):
                if int(name.split(".", 2)[1].split("_")[0][1:]) >= num_loops:
                    continue
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                tot += p.numel()
        return tot

    def save_checkpoint(self, path: str, extra: Optional[dict] = None) -> None:
        payload = {
            "arch": "qwen_asr_v2",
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
    ) -> "QwenASRDeliberationSTSDCAV2":
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mcfg = dict(ck["model_cfg"])
        for tk in ("audio_milestones", "llm_milestones"):
            if tk in mcfg and isinstance(mcfg[tk], list):
                mcfg[tk] = tuple(mcfg[tk])
        cfg = QwenASRV2Config(**mcfg)
        model = cls(cfg, cache_dir=cache_dir, hf_token=hf_token)
        model.load_state_dict(ck["state_dict"], strict=True)
        if device is not None:
            model = model.to(device)
        return model.eval()

    @torch.no_grad()
    def _get_merged_llm_cache(self, device: torch.device, dtype: torch.dtype, pass_idx: int | None = None) -> dict:
        """Merge only the adapters the current pass actually visits."""
        if pass_idx is None:
            pass_idx = self.cfg.max_delib_loops - 1
        if self.cfg.enable_stsdca and pass_idx == 0:
            return {}
        out = self.__dict__.get("_merged_llm_cache")
        if out is None or out["_meta"] != (device, dtype):
            out = {"_meta": (device, dtype), "_versions": {}}
            self.__dict__["_merged_llm_cache"] = out
        lm = self.qwen_asr.model.language_model
        passes = range(1, pass_idx + 1) if self.cfg.enable_stsdca else (0,)
        for p_idx in passes:
            for li in range(self.cfg.llm_loop_start, self.cfg.llm_loop_end):
                key = f"p{p_idx}_l{li}" if p_idx else f"ctrl_l{li}"
                layer = lm.layers[li]
                lp = self.llm_ref_lora[key] if p_idx else self.control_llm_lora[str(li)]
                pairs = {
                    "q": (layer.self_attn.q_proj, lp.q),
                    "k": (layer.self_attn.k_proj, lp.k),
                    "v": (layer.self_attn.v_proj, lp.v),
                    "o": (layer.self_attn.o_proj, lp.o),
                    "gate": (layer.mlp.gate_proj, lp.gate),
                    "up": (layer.mlp.up_proj, lp.up),
                    "down": (layer.mlp.down_proj, lp.down),
                }
                # Also catch in-place updates in eval without a model reload.
                params = [p for base, delta in pairs.values()
                          for p in (base.weight, base.bias, delta.lora_A.weight, delta.lora_B.weight)
                          if p is not None]
                version = None
                if not any(p.is_inference() for p in params):
                    version = tuple((id(p), p._version) for p in params), tuple(d.scale for _, d in pairs.values())
                    if out["_versions"].get(key) == version:
                        continue
                ml = {}
                for nm, (bl, lm_d) in pairs.items():
                    wm = (bl.weight.float() + lm_d.scale * (lm_d.lora_B.weight.float() @ lm_d.lora_A.weight.float())).to(device=device, dtype=dtype).contiguous()
                    bm = bl.bias.to(device=device, dtype=dtype).contiguous() if bl.bias is not None else None
                    ml[nm] = (wm, bm)
                out[key] = ml
                out["_versions"][key] = version
        return out

    @torch.no_grad()
    def extract_gpu_qwen_mel(
        self, wav_list: List[np.ndarray], device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        B = len(wav_list)
        # Reflect around each real endpoint, not around the batch maximum.
        # The legacy four-frame minimum needs at least 640 samples *before*
        # reflection (also handles clips shorter than half the FFT window).
        sample_lens = [max(4 * 160, len(w)) for w in wav_list]
        wt_cpu = np.zeros((B, max(sample_lens) + 400), dtype=np.float32)
        for row, w, n in zip(wt_cpu, wav_list, sample_lens):
            signal = row[200 : 200 + n]
            signal[: len(w)] = w
            row[:200] = signal[200:0:-1]
            row[200 + n : 400 + n] = signal[-2:-202:-1]
        wt = torch.from_numpy(wt_cpu).to(device, non_blocking=True)

        stft = torch.stft(wt, n_fft=400, hop_length=160, window=self.hann_win, center=False, return_complex=True)
        mag = stft[..., :-1].abs() ** 2
        mel = torch.matmul(mag.transpose(1, 2), self.mel_filters).transpose(1, 2)
        log_spec = torch.clamp(mel, min=1e-10).log10()

        at = self.qwen_asr.model.audio_tower
        feat_lens = torch.tensor([n // 160 for n in sample_lens], device=device)
        max_fl = log_spec.size(-1)
        chunk_len = at.n_window * 2
        padded_len = ((max_fl + chunk_len - 1) // chunk_len) * chunk_len
        valid = torch.arange(padded_len, device=device)[None, :] < feat_lens[:, None]
        log_spec.masked_fill_(~valid[:, None, :max_fl], -torch.inf)
        peak = log_spec.amax(dim=(1, 2), keepdim=True)
        scaled = (torch.maximum(log_spec, peak - 8.0) + 4.0) / 4.0
        feats = F.pad(scaled.to(torch.bfloat16), (0, padded_len - max_fl))
        feats.masked_fill_(~valid[:, None, :], 0.0)
        fmask = valid.to(torch.int32)
        c_lens = fmask.view(B, padded_len // chunk_len, chunk_len).sum(-1)
        a_tok_lens = at._post_cnn_length(c_lens).sum(-1).tolist()
        return feats, fmask, a_tok_lens

    def build_prompt_ids(
        self,
        a_tok_lens: List[int],
        device: torch.device,
        draft_texts: Optional[List[str]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Builds left-padded `(input_ids, attention_mask)` for Pass 1 (`draft_texts=None`) or Pass 2/3 Deliberation."""
        B = len(a_tok_lens)
        p_len = self.prefix_ids.numel()
        suf_list: List[torch.Tensor] = []
        if draft_texts is None:
            for _ in range(B):
                suf_list.append(self.suffix_ids_p1)
        else:
            for dt in draft_texts:
                # Sequence-level bidirectional draft context injected directly before `<asr_text>`!
                d_str = f"<|audio_end|>\nDraft transcript: {dt.strip()}\nRefine any acoustic errors strictly from the audio.<|im_end|>\n<|im_start|>assistant\nlanguage English<asr_text>"
                suf_list.append(torch.tensor(self.tokenizer.encode(d_str, add_special_tokens=False)[:220], device=device, dtype=torch.long))

        seq_lens = [p_len + al + int(sf.numel()) for al, sf in zip(a_tok_lens, suf_list)]
        max_seq = max(seq_lens)
        in_ids = torch.full((B, max_seq), self.eos_id, device=device, dtype=torch.long)
        amask = torch.zeros((B, max_seq), device=device, dtype=torch.long)
        a_pad = torch.full((max(a_tok_lens),), self.audio_token_id, device=device, dtype=torch.long)
        for i, (al, sf, sl) in enumerate(zip(a_tok_lens, suf_list, seq_lens)):
            st = max_seq - sl
            amask[i, st:] = 1
            in_ids[i, st : st + p_len] = self.prefix_ids
            in_ids[i, st + p_len : st + p_len + al] = a_pad[:al]
            in_ids[i, st + p_len + al :] = sf
        return in_ids, amask

    def _packed_differentials(
        self, h_flat: torch.Tensor, valid_indices: torch.Tensor, N_c: int, t_s: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply the legacy finite differences to each unpadded attention window."""
        if h_flat.size(0) == N_c * t_s:
            vel, lap = compute_spectro_temporal_differentials(h_flat.view(N_c, t_s, -1))
            return vel.reshape_as(h_flat), lap.reshape_as(h_flat)
        if t_s < 3 or h_flat.size(0) < 3:
            return torch.zeros_like(h_flat), torch.zeros_like(h_flat)
        # Each row of the window mask is a nonempty, left-aligned valid prefix.
        first = (valid_indices % t_s == 0).unsqueeze(-1)
        last = first.roll(-1, 0)
        interior = ~(first | last)
        prev, nxt = h_flat.roll(1, 0), h_flat.roll(-1, 0)
        vel = torch.where(interior, (nxt - prev) * 0.5, 0.0)
        lap = torch.where(interior, nxt - 2.0 * h_flat + prev, 0.0)
        # Copy curvature from the nearest interior frame. One- and two-frame
        # windows have no interior and both derivatives stay zero.
        vel = torch.where(first & interior.roll(-1, 0), nxt - h_flat, vel)
        vel = torch.where(last & interior.roll(1, 0), h_flat - prev, vel)
        lap = torch.where(first, lap.roll(-1, 0), torch.where(last, lap.roll(1, 0), lap))
        return vel, lap

    def _run_audio_layer_v2(
        self,
        phys_l: int,
        h_flat: torch.Tensor,
        anch: Optional[torch.Tensor],
        r2: Optional[torch.Tensor],
        r1: Optional[torch.Tensor],
        valid_indices: torch.Tensor,
        N_c: int,
        t_s: int,
        chunk_attn_mask: torch.Tensor,
        cond_per_tok: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        layer = self.qwen_asr.model.audio_tower.layers[phys_l]
        attn = layer.self_attn
        sts_mod = self.audio_stsdca[str(phys_l)] if (str(phys_l) in self.audio_stsdca and anch is not None) else None

        q_in = k_in = v_in = h_flat
        sts_mlp_d = None
        if sts_mod is not None:
            d0, d1, d2, d3 = deltas_from_refs(anch, r2, r1, h_flat)
            vel_f, lap_f = self._packed_differentials(h_flat, valid_indices, N_c, t_s)
            srcs = [x for x in (d0, d1, d2, d3) if x is not None] + [vel_f, lap_f]
            if cond_per_tok is not None:
                sts_all = sts_mod.forward_delta([s.unsqueeze(1) for s in srcs], h_flat.unsqueeze(1), cond_vec=cond_per_tok, out_dtype=h_flat.dtype).squeeze(1)
            else:
                sts_all = sts_mod.forward_delta(srcs, h_flat, out_dtype=h_flat.dtype)
            dq, dk, dv, dmlp = sts_all.unbind(dim=-2)
            q_in, k_in, v_in, sts_mlp_d = h_flat + dq, h_flat + dk, h_flat + dv, dmlp

        q_proj = attn.q_proj(layer.self_attn_layer_norm(q_in))
        k_proj = attn.k_proj(self.audio_k_ln[phys_l](k_in))
        v_proj = attn.v_proj(self.audio_v_ln[phys_l](v_in))

        D = h_flat.size(-1)
        H, hd = attn.num_heads, attn.head_dim
        q_pad = q_proj.new_zeros((N_c * t_s, D)).index_copy_(0, valid_indices, q_proj)
        k_pad = k_proj.new_zeros((N_c * t_s, D)).index_copy_(0, valid_indices, k_proj)
        v_pad = v_proj.new_zeros((N_c * t_s, D)).index_copy_(0, valid_indices, v_proj)

        attn_out = F.scaled_dot_product_attention(
            q_pad.view(N_c, t_s, H, hd).transpose(1, 2),
            k_pad.view(N_c, t_s, H, hd).transpose(1, 2),
            v_pad.view(N_c, t_s, H, hd).transpose(1, 2),
            attn_mask=chunk_attn_mask,
            is_causal=False,
            scale=attn.scaling,
        )
        attn_delta = attn.out_proj(torch.index_select(attn_out.transpose(1, 2).reshape(N_c * t_s, D), 0, valid_indices))
        h_mid = h_flat + attn_delta
        mlp_in = h_mid + sts_mlp_d if sts_mlp_d is not None else h_mid
        return h_mid + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(mlp_in))))

    def encode_audio(
        self, input_features: torch.Tensor, input_features_mask: torch.Tensor, return_cond: bool = False
    ):
        from transformers.models.qwen3_asr.modeling_qwen3_asr import get_audio_cu_seqlens

        audio_tower = self.qwen_asr.model.audio_tower
        projector = self.qwen_asr.model.multi_modal_projector
        input_features = input_features.to(audio_tower.conv2d1.weight.dtype)
        input_features = input_features.masked_fill(~input_features_mask[:, None, :].bool(), 0.0)
        if not self.cfg.enable_stsdca:
            a_out = self.qwen_asr.model.get_audio_features(input_features=input_features, input_features_mask=input_features_mask)
            a_emb = a_out.pooler_output if hasattr(a_out, "pooler_output") and a_out.pooler_output is not None else (a_out[0] if isinstance(a_out, (tuple, list)) else a_out)
            if isinstance(a_emb, (tuple, list)):
                per_lens = torch.tensor([x.size(0) for x in a_emb], device=input_features.device, dtype=torch.long)
                a_emb = torch.cat(list(a_emb), dim=0)
            else:
                B = input_features.size(0)
                chunk_len = audio_tower.n_window * 2
                c_lens = input_features_mask.view(B, input_features.size(-1) // chunk_len, chunk_len).sum(-1)
                per_lens = audio_tower._post_cnn_length(c_lens).sum(-1)
            return (a_emb, [a_emb], per_lens, None) if return_cond else (a_emb, [a_emb], per_lens)

        B, num_mel_bins, padded_len = input_features.shape
        aud_grad = self.training and torch.is_grad_enabled() and (
            any(p.requires_grad for p in audio_tower.parameters())
            or any(p.requires_grad for p in self.audio_stsdca.parameters())
        )
        with torch.enable_grad() if aud_grad else torch.no_grad():
            cond_vec = self.cond_extractor(input_features, valid_frames=input_features_mask.bool()) if self.cfg.enable_snr_bandwidth_router else None

            chunk_len = audio_tower.n_window * 2
            num_chunks = padded_len // chunk_len
            feature_lens = input_features_mask.sum(-1).to(torch.long)
            chunk_lengths = input_features_mask.view(B, num_chunks, chunk_len).sum(dim=-1).reshape(-1).to(torch.long)
            kw_cu: dict = {}
            cu_seqlens = get_audio_cu_seqlens(chunk_lengths, feature_lens, audio_tower.n_window_infer, audio_tower.n_window, kwargs=kw_cu)
            win_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.long)
            win_lens = win_lens[win_lens > 0]

            chunked = input_features.view(B, num_mel_bins, num_chunks, chunk_len).permute(0, 2, 1, 3).reshape(B * num_chunks, 1, num_mel_bins, chunk_len)
            conv_out = F.gelu(audio_tower.conv2d3(F.gelu(audio_tower.conv2d2(F.gelu(audio_tower.conv2d1(chunked))))))
            tot_c, c_ch, f_b, t_s = conv_out.size()
            conv_out = audio_tower.conv_out(conv_out.permute(0, 3, 1, 2).contiguous().view(tot_c, t_s, c_ch * f_b))
            conv_out = conv_out + audio_tower.positional_embedding.positional_embedding[:t_s].to(conv_out.dtype)

            chunk_post_lens = audio_tower._post_cnn_length(chunk_lengths)
            per_utt_lens = chunk_post_lens.view(B, num_chunks).sum(dim=-1)
            cond_per_tok = torch.repeat_interleave(cond_vec, per_utt_lens, dim=0) if cond_vec is not None else None

            cnn_valid = torch.arange(t_s, device=input_features.device).unsqueeze(0) < chunk_post_lens.unsqueeze(1)
            h = torch.index_select(conv_out.reshape(-1, conv_out.size(-1)), 0, cnn_valid.flatten().nonzero().squeeze(-1))

            N_act = int(win_lens.numel())
            max_wlen = int(win_lens.max().item())
            win_valid_mask = torch.arange(max_wlen, device=h.device).unsqueeze(0) < win_lens.unsqueeze(1)
            valid_indices = win_valid_mask.flatten().nonzero().squeeze(-1)
            chunk_attn_mask = torch.zeros((N_act, 1, 1, max_wlen), device=h.device, dtype=h.dtype).masked_fill(~win_valid_mask.view(N_act, 1, 1, max_wlen), -1e4)

            history: List[torch.Tensor] = [h]
            for li in range(self.cfg.n_audio_layers):
                anch, r2, r1 = select_tele_refs(history, anchor_idx=0)  # type: ignore[arg-type]
                if aud_grad:
                    h = grad_ckpt(self._run_audio_layer_v2, li, h, anch, r2, r1, valid_indices, N_act, max_wlen, chunk_attn_mask, cond_per_tok, use_reentrant=False)
                else:
                    h = self._run_audio_layer_v2(li, h, anch, r2, r1, valid_indices, N_act, max_wlen, chunk_attn_mask, cond_per_tok)
                history.append(h)

            stride = max(1, self.cfg.n_audio_layers // 6)
            tap_ids = [min(self.cfg.n_audio_layers, k * stride) for k in range(6)] + [self.cfg.n_audio_layers]
            ln_taps = [audio_tower.ln_post(history[idx]) for idx in tap_ids]
            bands7 = [ln_taps[0]] + [ln_taps[k] - ln_taps[k - 1] for k in range(1, len(ln_taps))]
            vel_mid, lap_mid = self._packed_differentials(ln_taps[3], valid_indices, N_act, max_wlen)
            a_top_ref = ln_taps[-1]

            r_srcs = bands7 + [vel_mid, lap_mid]
            if cond_per_tok is not None:
                readout_delta = self.audio_readout_stsdca.forward_delta([s.unsqueeze(1) for s in r_srcs], a_top_ref.unsqueeze(1), cond_vec=cond_per_tok, out_dtype=a_top_ref.dtype).squeeze(1)
            else:
                readout_delta = self.audio_readout_stsdca.forward_delta(r_srcs, a_top_ref, out_dtype=a_top_ref.dtype)
            audio_embeds = projector(a_top_ref + readout_delta)
            taps_out = [ln_taps[1], ln_taps[3], ln_taps[5], a_top_ref]
        return (audio_embeds, taps_out, per_utt_lens, cond_vec) if return_cond else (audio_embeds, taps_out, per_utt_lens)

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
        lora_pack: Optional[QwenLLMLoRAPackV2] = None,
        cond_vec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

        layer = self.qwen_asr.model.language_model.layers[phys_l]
        attn = layer.self_attn
        sts_mod = self.llm_stsdca[str(phys_l)] if (self.cfg.enable_stsdca and str(phys_l) in self.llm_stsdca and anch is not None) else None

        q_in = k_in = v_in = h
        sts_mlp_d = None
        if sts_mod is not None:
            d0, d1, d2, d3 = deltas_from_refs(anch, r2, r1, h)
            sts_all = sts_mod.forward_delta([x for x in (d0, d1, d2, d3) if x is not None], h, cond_vec=cond_vec, out_dtype=h.dtype)
            dq, dk, dv, dmlp = sts_all.unbind(dim=-2)
            q_in, k_in, v_in, sts_mlp_d = h + dq, h + dk, h + dv, dmlp

        B, Lq, _ = h.shape
        sh = (B, Lq, -1, attn.head_dim)
        qn = layer.input_layernorm(q_in)
        kn = self.llm_k_ln[phys_l](k_in) if self.cfg.enable_stsdca else layer.input_layernorm(k_in)
        vn = self.llm_v_ln[phys_l](v_in) if self.cfg.enable_stsdca else layer.input_layernorm(v_in)

        if lora_pack is None:
            q = attn.q_norm(attn.q_proj(qn).view(sh)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(kn).view(sh)).transpose(1, 2)
            v = attn.v_proj(vn).view(sh).transpose(1, 2)
        else:
            q = attn.q_norm((attn.q_proj(qn) + lora_pack.q(qn)).view(sh)).transpose(1, 2)
            k = attn.k_norm((attn.k_proj(kn) + lora_pack.k(kn)).view(sh)).transpose(1, 2)
            v = (attn.v_proj(vn) + lora_pack.v(vn)).view(sh).transpose(1, 2)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
        kv_grp = int(getattr(attn, "num_key_value_groups", q_rot.size(1) // k_rot.size(1)))
        yo_f = F.scaled_dot_product_attention(q_rot, repeat_kv(k_rot, kv_grp), repeat_kv(v, kv_grp), attn_mask=causal_mask, is_causal=False, scale=attn.scaling).transpose(1, 2).reshape(B, Lq, -1).contiguous()
        h_mid = h + (attn.o_proj(yo_f) if lora_pack is None else (attn.o_proj(yo_f) + lora_pack.o(yo_f)))

        mlp_in = h_mid + sts_mlp_d if sts_mlp_d is not None else h_mid
        if lora_pack is None:
            return h_mid + layer.mlp(layer.post_attention_layernorm(mlp_in))
        mn = layer.post_attention_layernorm(mlp_in)
        inter = layer.mlp.act_fn(layer.mlp.gate_proj(mn) + lora_pack.gate(mn)) * (layer.mlp.up_proj(mn) + lora_pack.up(mn))
        return h_mid + layer.mlp.down_proj(inter) + lora_pack.down(inter)

    def forward_llm_from_audio_embeds(
        self,
        audio_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_loops: int = 1,
        cond_vec: Optional[torch.Tensor] = None,
        *,
        return_hidden: bool = False,
    ) -> List[torch.Tensor]:
        lm = self.qwen_asr.model.language_model

        def readout(h):
            # Reranking only needs logits at actual target positions.
            return h if return_hidden else self.qwen_asr.lm_head(lm.norm(h))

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

        if not self.cfg.enable_stsdca:
            h = inputs_embeds
            for li in range(self.cfg.n_llm_layers):
                lp = self.control_llm_lora[str(li)] if (self.control_llm_lora is not None and str(li) in self.control_llm_lora) else None
                h = (
                    grad_ckpt(self._run_llm_layer, li, h, None, None, None, cos, sin, causal_mask, lp, None, use_reentrant=False)
                    if (self.training and torch.is_grad_enabled())
                    else self._run_llm_layer(li, h, None, None, None, cos, sin, causal_mask, lp, None)
                )
            return [readout(h)]

        h = inputs_embeds
        stem_hist: List[torch.Tensor] = [h]
        for li in range(0, l_start):
            anch, r2, r1 = select_tele_refs(stem_hist, anchor_idx=0)  # type: ignore[arg-type]
            h = (
                grad_ckpt(self._run_llm_layer, li, h, anch, r2, r1, cos, sin, causal_mask, None, cond_vec, use_reentrant=False)
                if (self.training and torch.is_grad_enabled())
                else self._run_llm_layer(li, h, anch, r2, r1, cos, sin, causal_mask, None, cond_vec)
            )
            stem_hist.append(h)

        h_stem = h
        hist_p0 = list(stem_hist)
        h_w, h_mid_p0 = h_stem, h_stem
        for local_i, li in enumerate(range(l_start, l_end)):
            anch, r2, r1 = select_tele_refs(hist_p0, anchor_idx=0)  # type: ignore[arg-type]
            h_w = (
                grad_ckpt(self._run_llm_layer, li, h_w, anch, r2, r1, cos, sin, causal_mask, None, cond_vec, use_reentrant=False)
                if (self.training and torch.is_grad_enabled())
                else self._run_llm_layer(li, h_w, anch, r2, r1, cos, sin, causal_mask, None, cond_vec)
            )
            hist_p0.append(h_w)
            if local_i + 1 == mid_off:
                h_mid_p0 = h_w
        h_end_p0 = h_w

        hr0, hs_r0 = h_end_p0, list(hist_p0)
        for li in range(l_end, self.cfg.n_llm_layers):
            anch, r2, r1 = select_tele_refs(hs_r0, anchor_idx=0)  # type: ignore[arg-type]
            hr0 = (
                grad_ckpt(self._run_llm_layer, li, hr0, anch, r2, r1, cos, sin, causal_mask, None, cond_vec, use_reentrant=False)
                if (self.training and torch.is_grad_enabled())
                else self._run_llm_layer(li, hr0, anch, r2, r1, cos, sin, causal_mask, None, cond_vec)
            )
            hs_r0.append(hr0)
        outputs = [readout(hr0)]

        h_mid_cur, h_end_cur = h_mid_p0, h_end_p0
        for p_idx in range(1, min(num_loops, self.cfg.max_delib_loops)):
            z_in, _ = self.llm_bridges[p_idx - 1](h_stem, h_mid_cur - h_stem, h_end_cur - h_mid_cur)
            hist_ref = list(stem_hist[:-1]) + [z_in]
            h_cand, h_mid_cand = z_in, z_in
            for local_i, li in enumerate(range(l_start, l_end)):
                anch, r2, r1 = select_tele_refs(hist_ref, anchor_idx=0)  # type: ignore[arg-type]
                lp = self.llm_ref_lora[f"p{p_idx}_l{li}"]
                h_cand = (
                    grad_ckpt(self._run_llm_layer, li, h_cand, anch, r2, r1, cos, sin, causal_mask, lp, cond_vec, use_reentrant=False)
                    if (self.training and torch.is_grad_enabled())
                    else self._run_llm_layer(li, h_cand, anch, r2, r1, cos, sin, causal_mask, lp, cond_vec)
                )
                hist_ref.append(h_cand)
                if local_i + 1 == mid_off:
                    h_mid_cand = h_cand
            h_end_cand = h_cand

            u_mid, _ = self.llm_ode_mid[p_idx - 1](h_mid_cur, h_mid_cand)
            u_end, _ = self.llm_ode_end[p_idx - 1](h_end_cur, h_end_cand)
            h_mid_cur, _ = self.llm_halpern_mid[p_idx - 1](u_mid, h_mid_p0)
            h_end_cur, _ = self.llm_halpern_end[p_idx - 1](u_end, h_end_p0)

            hs_rp = list(hist_ref)
            hs_rp[l_start + mid_off] = h_mid_cur
            hs_rp[-1] = h_end_cur
            hrp = h_end_cur
            for li in range(l_end, self.cfg.n_llm_layers):
                anch, r2, r1 = select_tele_refs(hs_rp, anchor_idx=0)  # type: ignore[arg-type]
                hrp = (
                    grad_ckpt(self._run_llm_layer, li, hrp, anch, r2, r1, cos, sin, causal_mask, None, cond_vec, use_reentrant=False)
                    if (self.training and torch.is_grad_enabled())
                    else self._run_llm_layer(li, hrp, anch, r2, r1, cos, sin, causal_mask, None, cond_vec)
                )
                hs_rp.append(hrp)
            outputs.append(readout(hrp))
        return outputs

    @torch.inference_mode()
    def _decode_llm_pass_static_kv(
        self,
        audio_embeds_list: List[torch.Tensor],
        a_tok_lens: List[int],
        device: torch.device,
        pass_idx: int = 0,
        draft_texts: Optional[List[str]] = None,
        max_new_tokens: int | list[int] = 256,
        cond_vec: Optional[torch.Tensor] = None,
        return_confidence: bool = True,
    ) -> tuple[list[str], torch.Tensor | None, torch.Tensor | None]:
        """Return texts and, when needed for routing, token P10 and mean NLL."""
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

        B = len(audio_embeds_list)
        limits = [max_new_tokens] * B if isinstance(max_new_tokens, int) else max_new_tokens
        if len(limits) != B or min(limits) < 1:
            raise ValueError("Expected one positive generation limit per utterance")
        row_limits = torch.tensor(limits, device=device)
        max_steps = max(limits)
        lm = self.qwen_asr.model.language_model
        in_ids, amask = self.build_prompt_ids(a_tok_lens, device, draft_texts=draft_texts)
        audio_cat = torch.cat(audio_embeds_list, dim=0)
        inputs_embeds = lm.embed_tokens(in_ids)
        dtype = inputs_embeds.dtype
        inputs_embeds = inputs_embeds.masked_scatter((in_ids == self.audio_token_id).unsqueeze(-1).expand_as(inputs_embeds), audio_cat.to(dtype))

        _, Lp, _ = inputs_embeds.shape
        l_start, l_end = self.cfg.llm_loop_start, self.cfg.llm_loop_end
        n_loop = l_end - l_start
        mid_off = n_loop // 2
        total_slots = self.cfg.n_llm_layers + (pass_idx * n_loop if self.cfg.enable_stsdca else 0)
        total_cap = Lp + max_steps

        # Each slot is written before attention reads its live prefix.
        k_cache = torch.empty((total_slots, B, self.cfg.n_kv_heads, total_cap, self.cfg.head_dim), device=device, dtype=dtype)
        v_cache = torch.empty_like(k_cache)
        merged_llm = self._get_merged_llm_cache(device, dtype, pass_idx)

        pos_ids = amask.long().cumsum(-1) - 1
        pos_ids.masked_fill_(amask == 0, 0)
        cur_max_pos = pos_ids[:, -1].clone()
        idx = torch.arange(Lp, device=device)
        allow = (idx.view(1, 1, Lp, 1) >= idx.view(1, 1, 1, Lp)) & amask.bool().view(B, 1, 1, Lp)
        prefill_mask = torch.zeros((B, 1, Lp, Lp), device=device, dtype=dtype).masked_fill(~allow, -1e4)

        def _s_layer(slot_idx: int, phys_l: int, hc: torch.Tensor, hist: List[torch.Tensor], cos, sin, w_sl, kv_e: int, am, mw_key: Optional[str]):
            layer = lm.layers[phys_l]
            attn = layer.self_attn
            sts_mod = self.llm_stsdca[str(phys_l)] if (self.cfg.enable_stsdca and str(phys_l) in self.llm_stsdca and len(hist) > 1) else None
            q_in = k_in = v_in = hc
            sts_mlp_d = None
            if sts_mod is not None:
                d0, d1, d2, d3 = extract_tele_deltas(hist, hc, anchor_idx=0)
                sts_all = sts_mod.forward_delta([x for x in (d0, d1, d2, d3) if x is not None], hc, cond_vec=cond_vec, out_dtype=dtype)
                dq, dk, dv, dmlp = sts_all.unbind(dim=-2)
                q_in, k_in, v_in, sts_mlp_d = hc + dq, hc + dk, hc + dv, dmlp

            Lq = hc.size(1)
            sh = (B, Lq, -1, attn.head_dim)
            qn = layer.input_layernorm(q_in)
            kn = self.llm_k_ln[phys_l](k_in) if self.cfg.enable_stsdca else qn
            vn = self.llm_v_ln[phys_l](v_in) if self.cfg.enable_stsdca else qn

            if mw_key is None:
                q = attn.q_norm(attn.q_proj(qn).view(sh)).transpose(1, 2)
                k = attn.k_norm(attn.k_proj(kn).view(sh)).transpose(1, 2)
                v = attn.v_proj(vn).view(sh).transpose(1, 2)
            else:
                mw = merged_llm[mw_key]
                q = attn.q_norm(F.linear(qn, *mw["q"]).view(sh)).transpose(1, 2)
                k = attn.k_norm(F.linear(kn, *mw["k"]).view(sh)).transpose(1, 2)
                v = F.linear(vn, *mw["v"]).view(sh).transpose(1, 2)

            q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
            k_cache[slot_idx, :, :, w_sl, :] = k_rot
            v_cache[slot_idx, :, :, w_sl, :] = v
            kv_grp = int(getattr(attn, "num_key_value_groups", q_rot.size(1) // k_rot.size(1)))
            yo = F.scaled_dot_product_attention(
                q_rot, repeat_kv(k_cache[slot_idx, :, :, :kv_e, :], kv_grp), repeat_kv(v_cache[slot_idx, :, :, :kv_e, :], kv_grp),
                attn_mask=am, is_causal=False, scale=attn.scaling,
            ).transpose(1, 2).reshape(B, Lq, -1).contiguous()
            h_mid = hc + (attn.o_proj(yo) if mw_key is None else F.linear(yo, *merged_llm[mw_key]["o"]))
            mlp_in = h_mid + sts_mlp_d if sts_mlp_d is not None else h_mid
            if mw_key is None:
                return h_mid + layer.mlp(layer.post_attention_layernorm(mlp_in))
            mw = merged_llm[mw_key]
            mn = layer.post_attention_layernorm(mlp_in)
            inter = layer.mlp.act_fn(F.linear(mn, *mw["gate"])) * F.linear(mn, *mw["up"])
            return h_mid + F.linear(inter, *mw["down"])

        def _f_step(xe: torch.Tensor, p_ids: torch.Tensor, w_sl, kv_e: int, am) -> torch.Tensor:
            cos, sin = lm.rotary_emb(xe, p_ids)
            if not self.cfg.enable_stsdca:
                hc = xe
                for li in range(self.cfg.n_llm_layers):
                    mk = f"ctrl_l{li}" if f"ctrl_l{li}" in merged_llm else None
                    hc = _s_layer(li, li, hc, [], cos, sin, w_sl, kv_e, am, mk)
                return self.qwen_asr.lm_head(lm.norm(hc[:, -1:, :]))[:, 0, :]

            hc = xe
            stem_h = [hc]
            for li in range(0, l_start):
                hc = _s_layer(li, li, hc, stem_h, cos, sin, w_sl, kv_e, am, None)
                stem_h.append(hc)
            h_stem = hc
            hist_p0 = list(stem_h)
            h_w, h_mid_0 = h_stem, h_stem
            for loc_i, li in enumerate(range(l_start, l_end)):
                h_w = _s_layer(li, li, h_w, hist_p0, cos, sin, w_sl, kv_e, am, None)
                hist_p0.append(h_w)
                if loc_i + 1 == mid_off:
                    h_mid_0 = h_w
            h_end_0 = h_w

            if pass_idx == 0:
                hr, hs_r = h_end_0, list(hist_p0)
            else:
                h_mid_c, h_end_c = h_mid_0, h_end_0
                hs_r = list(hist_p0)
                for p_i in range(1, pass_idx + 1):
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
                hr = _s_layer(li, li, hr, hs_r, cos, sin, w_sl, kv_e, am, None)
                hs_r.append(hr)
            return self.qwen_asr.lm_head(lm.norm(hr[:, -1:, :]))[:, 0, :]

        step_mask_buf = None
        if not bool(amask.all()):
            step_mask_buf = torch.zeros((B, 1, 1, total_cap), device=device, dtype=dtype)
            step_mask_buf[:, 0, 0, :Lp].masked_fill_(~amask.bool(), -1e4)

        gen_tokens, token_probs = [], []
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        logits = _f_step(inputs_embeds, pos_ids, slice(0, Lp), Lp, prefill_mask)
        for step in range(1, max_steps + 1):
            if return_confidence:
                prob, next_tok = logits.float().softmax(-1).max(-1)
                token_probs.append(prob)
            else:
                next_tok = logits.argmax(-1)
            next_tok = next_tok.masked_fill(finished, self.im_end_id)
            gen_tokens.append(next_tok)
            finished |= (next_tok == self.im_end_id) | (next_tok == self.eos_id) | (row_limits <= step)
            # Two occurrences of a phrase are quite normal in speech.
            if step >= 20 and step % 2 == 0:
                finished |= detect_degenerate_ngram_loop_gpu(gen_tokens)
            if step == max_steps or bool(finished.all()):
                break
            end = Lp + step
            m_step = step_mask_buf[..., :end] if step_mask_buf is not None else None
            logits = _f_step(lm.embed_tokens(next_tok[:, None]), (cur_max_pos + step)[:, None],
                             slice(end - 1, end), end, m_step)

        tok_mat = torch.stack(gen_tokens, dim=1)
        clean = trim_degenerate_ngram_tails(tok_mat, (self.im_end_id, self.eos_id))
        raw_txts = self.tokenizer.batch_decode(clean, skip_special_tokens=True)
        txts = [t.split("<asr_text>", 1)[-1].strip() for t in raw_txts]
        if not return_confidence:
            return txts, None, None

        # A single low-probability token shouldn't force long utterances into
        # every pass. Ignore EOS, trailing cache steps and any trimmed suffix.
        counts = torch.tensor([len(row) for row in clean], device=device)
        keep = torch.arange(tok_mat.size(1), device=device)[None, :] < counts[:, None]
        probs = torch.stack(token_probs, dim=1).masked_fill(~keep, 1.0)
        confidence = probs.sort(dim=1).values.gather(1, (counts // 10)[:, None]).squeeze(1)
        avg_nll = -probs.clamp_min(1e-8).log().sum(-1) / counts.clamp_min(1)
        generated = ((tok_mat != self.im_end_id) & (tok_mat != self.eos_id)).sum(-1)
        empty = torch.tensor([not t for t in txts], device=device)
        unreliable = empty | (counts != generated) | (counts >= row_limits) | ~torch.isfinite(avg_nll)
        return txts, confidence.masked_fill(unreliable, 0.0), avg_nll.masked_fill(empty, torch.inf)

    @torch.inference_mode()
    def _score_qwen_candidates_calibrated(
        self,
        aud_sub_list: List[torch.Tensor],
        a_lens_sub: List[int],
        cond_sub: Optional[torch.Tensor],
        cand_texts: List[str],
        num_loops: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Score every candidate against the same audio-only prompt, including one EOS."""
        N = len(cand_texts)
        if not N:
            return torch.empty(0, device=device)
        in_ids_p, _ = self.build_prompt_ids(a_lens_sub, device)
        p_lens = [self.prefix_ids.numel() + n + self.suffix_ids_p1.numel() for n in a_lens_sub]
        raw_toks = [self.tokenizer.encode(t.strip(), add_special_tokens=False) for t in cand_texts]
        tot_lens = [pl + len(tk) for pl, tk in zip(p_lens, raw_toks)]
        max_tot = max(tot_lens)

        full_ids = torch.full((N, max_tot), self.eos_id, device=device, dtype=torch.long)
        full_am = torch.zeros((N, max_tot), device=device, dtype=torch.long)
        labels = torch.full((N, max_tot), -100, device=device, dtype=torch.long)
        for i, (pl, tk, tl) in enumerate(zip(p_lens, raw_toks, tot_lens)):
            st = max_tot - tl
            full_am[i, st:] = 1
            full_ids[i, st : st + pl] = in_ids_p[i, -pl:]
            targets = torch.tensor(tk + [self.im_end_id], device=device)
            full_ids[i, st + pl :] = targets[:-1]
            labels[i, st + pl - 1 :] = targets

        aud_cat = torch.cat(aud_sub_list, dim=0)
        lm = self.qwen_asr.model.language_model
        use_critic = self.cfg.use_legacy_critic and self.cfg.critic_risk_weight and hasattr(self, "draft_critic")
        rows, cols = (labels != -100).nonzero(as_tuple=True)
        target = labels[rows, cols]
        lengths = torch.tensor([len(tk) + 1 for tk in raw_toks], device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=aud_cat.is_cuda):
            states = self.forward_llm_from_audio_embeds(
                aud_cat, full_ids, full_am, num_loops=num_loops, cond_vec=cond_sub, return_hidden=True
            )
            weights = {1: (1.0,), 2: (0.5, 0.5), 3: (0.4, 0.3, 0.3)}[len(states)]
            joint_nll = torch.zeros_like(labels, dtype=torch.float32)
            margins = []
            for pass_i, (h, weight) in enumerate(zip(states, weights)):
                # Never materialize [passes, candidates, prompt+text, vocab].
                losses = []
                for chunk, tokens in zip(h[rows, cols].split(256), target.split(256)):
                    logits = self.qwen_asr.lm_head(lm.norm(chunk)).float()
                    losses.append(F.cross_entropy(logits, tokens, reduction="none"))
                    if use_critic and pass_i == len(states) - 1:
                        top = logits.softmax(-1).topk(2).values
                        margins.append(top[:, 0] - top[:, 1])
                token_nll = torch.cat(losses)
                joint_nll[rows, cols] += weight * token_nll
            joint_nll = joint_nll.sum(-1) / lengths.float().pow(1.03)

        if use_critic:
            # Use actual last-pass teacher-forced token probabilities and
            # margins, not the same fabricated sentence score at every token.
            md = max(len(tk) for tk in raw_toks) + 1
            d_mat = torch.full((N, md), self.im_end_id, device=device, dtype=torch.long)
            u3 = torch.zeros((N, md, 3), device=device)
            offsets = cols - max_tot + lengths[rows]
            d_mat[rows, offsets] = target
            p = (-token_nll).exp()
            u3[rows, offsets] = torch.stack((p, 1.0 - p, torch.cat(margins)), dim=-1)
            pm = torch.arange(md, device=device)[None, :] >= lengths[:, None] - 1
            aud_s = torch.stack([ae.float().mean(dim=0) for ae in aud_sub_list], dim=0)
            _, pw = self.draft_critic(lm.embed_tokens(d_mat), u3, pm, aud_s)
            joint_nll = joint_nll + self.cfg.critic_risk_weight * pw
        return joint_nll.masked_fill(lengths == 1, torch.inf)

    @torch.inference_mode()
    def transcribe(self, wav_list: List[np.ndarray], device: torch.device, num_loops: int = 1) -> List[str]:
        result = [""] * len(wav_list)
        nonempty = [i for i, wav in enumerate(wav_list) if len(wav)]
        if not nonempty:
            return result
        wav_list = [wav_list[i] for i in nonempty]
        # Same duration policy as Qwen V3, including for gated subsets.
        limits = [min(512, max(28, int(len(w) / 16000.0 * 6.0) + 24)) for w in wav_list]
        feats, fmask, a_tok_lens = self.extract_gpu_qwen_mel(wav_list, device)
        audio_embeds_flat, _, _, cond_vec = self.encode_audio(feats, fmask, return_cond=True)
        aud_list = list(torch.split(audio_embeds_flat, a_tok_lens, dim=0))

        loops = max(1, min(num_loops, self.cfg.max_delib_loops, 3)) if self.cfg.enable_stsdca else 1
        gates = (self.cfg.conf_gate_pass2, self.cfg.conf_gate_pass3)
        hypotheses = [[] for _ in wav_list]
        active = list(range(len(wav_list)))
        for pass_idx in range(loops):
            route = pass_idx + 1 < loops and gates[pass_idx] > 0
            texts, confidence, _ = self._decode_llm_pass_static_kv(
                [aud_list[i] for i in active],
                [a_tok_lens[i] for i in active],
                device,
                pass_idx=pass_idx,
                max_new_tokens=[limits[i] for i in active],
                cond_vec=cond_vec[active] if pass_idx and cond_vec is not None else cond_vec,
                return_confidence=route,
            )
            for i, text in zip(active, texts):
                hypotheses[i].append(text.strip())
            if not route:
                break
            low = (confidence < gates[pass_idx]).tolist()
            active = [i for i, uncertain in zip(active, low) if uncertain]
            if not active:
                break

        # Group by the number of passes actually used, so rows exiting at
        # pass 2 never run a third pass even during teacher-forced scoring.
        pending = {2: [], 3: []}
        for i, texts in enumerate(hypotheses):
            unique = list(dict.fromkeys(t for t in texts if t))
            if unique:
                result[nonempty[i]] = unique[0]
            if len(unique) > 1:
                pending[len(texts)].extend((i, t) for t in unique)

        for depth, candidates in pending.items():
            if not candidates:
                continue
            indices = [i for i, _ in candidates]
            scores = self._score_qwen_candidates_calibrated(
                [aud_list[i] for i in indices],
                [a_tok_lens[i] for i in indices],
                cond_vec[indices] if cond_vec is not None else None,
                [t for _, t in candidates],
                num_loops=depth,
                device=device,
            ).tolist()
            by_row = {}
            for (i, text), score in zip(candidates, scores):
                by_row.setdefault(i, {})[text] = score
            for i, risks in by_row.items():
                texts = hypotheses[i]
                if depth == 3 and all(texts):
                    a, b, c = texts
                    result[nonempty[i]] = lyapunov_trajectory_consensus(a, risks[a], b, risks[b], c, risks[c])
                else:
                    # Keep the earlier valid transcript unless the alternative
                    # clears the original two-pass improvement margin.
                    a, b = risks
                    if risks[b] < risks[a] - 0.025:
                        result[nonempty[i]] = b
        return result
