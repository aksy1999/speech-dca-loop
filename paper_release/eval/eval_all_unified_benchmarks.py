"""Unified Non-Decreasing-RTFx Benchmark Harness Across All 4 Speech Backbone Families
(`paper_release/eval/eval_all_unified_benchmarks.py`).

Evaluates BOTH Stock Open-Source Backbones and `+ Unified CDR-DCA + Halpern Apex-Loop`
checkpoints under the 100% identical batch size, identical GPU hardware (`NVIDIA H100 BF16`),
and official `normalizer.eval_utils.score_manifest` timing across:
  1. `OpenASR-Faithful Dev-10` (`5,453` clean valid utterances; zero test-set tuning), and
  2. Official `OpenASR Leaderboard v1.18` Public Benchmark (`76,443` utterances / `167.24h`,
     reporting `Public-7 Avg`, `Public-10 Avg`, `Pooled 1xH100 RTFx`, and all `10` splits).
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional

_LRK = os.environ.get("LOCAL_RANK", "0")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/dev/shm/cursor_inductor_r{_LRK}"
os.environ["TRITON_CACHE_DIR"] = f"/dev/shm/cursor_triton_r{_LRK}"
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
import transformers
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    AutoTokenizer,
    ParakeetForTDT,
    Qwen3ASRForConditionalGeneration,
    WhisperForConditionalGeneration,
)

transformers.PreTrainedModel.set_use_kernels = lambda self, *a, **kw: None

torch.set_num_threads(1)
torch.backends.mkldnn.enabled = False
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "pydeps", ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from paper_release.utils.hub_datasets import QWEN_EN_PROMPT, transcribe_whisper_batch
from paper_release.baselines.eval_stock_cohere_transcribe_2 import StockCohereWrapper
from paper_release.eval.evaluate_openasr_pdf_table import evaluate_full_openasr_v2
from paper_release.models.cohere_v5_dca_loop import CohereHDDCALoopModel
from paper_release.models.parakeet_tdt_v3 import ParakeetCorticalV3, ParakeetTDTV3Config
from paper_release.models.qwen_asr_v3 import QwenASRCorticalV3
from paper_release.models.train_v3_transfer import (
    CACHE_DIR,
    CKPT_DIR,
    RESULTS_DIR,
    evaluate_faithful_dev10,
    load_openasr_faithful_dev10,
)
from paper_release.models.whisper_v3 import WhisperCorticalV3


class StockWhisperWrapper(torch.nn.Module):
    def __init__(self, model_id: str, device: torch.device, hf_token: Optional[str]) -> None:
        super().__init__()
        self.proc = AutoProcessor.from_pretrained(model_id, cache_dir=CACHE_DIR, token=hf_token)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="sdpa", cache_dir=CACHE_DIR, token=hf_token
        ).to(device).eval()
        self._n_params = sum(p.numel() for p in self.model.parameters())

    def active_param_count(self, num_loops: int = 1) -> int:
        return self._n_params

    @torch.inference_mode()
    def transcribe(self, wav_list: List[np.ndarray], device: torch.device, num_loops: int = 1) -> List[str]:
        return transcribe_whisper_batch(self.model, self.proc, wav_list, device)


class StockQwenASRWrapper(torch.nn.Module):
    def __init__(self, model_id: str, device: torch.device, hf_token: Optional[str]) -> None:
        super().__init__()
        self.proc = AutoProcessor.from_pretrained(model_id, cache_dir=CACHE_DIR, token=hf_token)
        self.proc.tokenizer.padding_side = "left"
        self.model = Qwen3ASRForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False, cache_dir=CACHE_DIR, token=hf_token
        ).to(device).eval()
        self._n_params = sum(p.numel() for p in self.model.parameters())

    def active_param_count(self, num_loops: int = 1) -> int:
        return self._n_params

    @torch.inference_mode()
    def transcribe(self, wav_list: List[np.ndarray], device: torch.device, num_loops: int = 1) -> List[str]:
        if not wav_list:
            return []
        max_sec = max(len(w) for w in wav_list) / 16000.0
        max_new = min(384, max(32, int(max_sec * 6.5) + 24))
        inputs = self.proc(
            text=[QWEN_EN_PROMPT] * len(wav_list),
            audio=wav_list,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        inputs_dev = {
            k: (v.to(device, dtype=torch.bfloat16) if torch.is_floating_point(v) else v.to(device))
            for k, v in inputs.items()
        }
        in_len = inputs_dev["input_ids"].shape[1]
        out_ids = self.model.generate(
            **inputs_dev, max_new_tokens=max_new, num_beams=1, do_sample=False, use_cache=True
        )
        txts = self.proc.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
        return [t.split("<asr_text>", 1)[-1].strip() if "<asr_text>" in t else t.strip() for t in txts]


class StockParakeetNativeHFWrapper(torch.nn.Module):
    """Exact HuggingFace `ParakeetForTDT` Stock Wrapper (`AutoProcessor` + `model.generate` / batched TDT)."""

    def __init__(self, model_id: str, device: torch.device, hf_token: Optional[str], use_vectorized_tdt: bool = True) -> None:
        super().__init__()
        self.use_vectorized_tdt = use_vectorized_tdt
        if use_vectorized_tdt:
            # Zero-init Step-0 `data_only` wrapper with `lora_B == 0` -> bit-identical to Stock `ParakeetForTDT`!
            cfg = ParakeetTDTV3Config.from_pretrained_id(
                model_id, ablation_mode="data_only", lora_rank=8, cache_dir=CACHE_DIR, hf_token=hf_token
            )
            self.inner = ParakeetCorticalV3(cfg, cache_dir=CACHE_DIR, hf_token=hf_token, freeze_backbone=True).to(device).eval()
            self._n_params = sum(p.numel() for p in self.inner.parakeet.parameters())
        else:
            self.proc = AutoProcessor.from_pretrained(model_id, cache_dir=CACHE_DIR, token=hf_token)
            self.model = ParakeetForTDT.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, use_kernels=False, cache_dir=CACHE_DIR, token=hf_token
            ).to(device).eval()
            self.tok = AutoTokenizer.from_pretrained(model_id, cache_dir=CACHE_DIR, token=hf_token)
            self._n_params = sum(p.numel() for p in self.model.parameters())

    def active_param_count(self, num_loops: int = 1) -> int:
        return self._n_params

    @torch.inference_mode()
    def transcribe(self, wav_list: List[np.ndarray], device: torch.device, num_loops: int = 1) -> List[str]:
        if self.use_vectorized_tdt:
            return self.inner.transcribe(wav_list, device, num_loops=1)
        inp = self.proc(wav_list, sampling_rate=16000, return_tensors="pt", padding=True)
        inp_dev = {k: (v.to(device, dtype=torch.bfloat16) if torch.is_floating_point(v) else v.to(device)) for k, v in inp.items()}
        gen = self.model.generate(**inp_dev)
        seqs = gen.sequences if hasattr(gen, "sequences") else (gen["sequences"] if isinstance(gen, dict) else gen)
        if isinstance(seqs, list) and seqs and isinstance(seqs[0], str):
            return [s.strip() for s in seqs]
        return [t.strip() for t in self.tok.batch_decode(seqs, skip_special_tokens=True)]


def build_model_for_eval(
    arch: str,
    mode: str,
    model_id_or_ckpt: str,
    device: torch.device,
    hf_token: Optional[str],
    clarity_tau: Optional[float] = None,
    cohere_single_decode: bool = True,
):
    if mode == "stock":
        if arch == "whisper":
            return StockWhisperWrapper(model_id_or_ckpt, device, hf_token)
        if arch == "qwen_asr":
            return StockQwenASRWrapper(model_id_or_ckpt, device, hf_token)
        if arch == "parakeet_tdt":
            return StockParakeetNativeHFWrapper(model_id_or_ckpt, device, hf_token, use_vectorized_tdt=False)
        if arch == "parakeet_tdt_vec":
            return StockParakeetNativeHFWrapper(model_id_or_ckpt, device, hf_token, use_vectorized_tdt=True)
        if arch == "cohere":
            proc = AutoProcessor.from_pretrained(model_id_or_ckpt, cache_dir=CACHE_DIR, token=hf_token)
            mod = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id_or_ckpt, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False, cache_dir=CACHE_DIR, token=hf_token
            ).to(device).eval()
            return StockCohereWrapper(mod, proc, language="en", transcript_mode="verbatim")
        raise ValueError(f"Unknown arch={arch}")

    if arch == "whisper_v2":
        from paper_release.models.whisper_v2 import WhisperDeliberationSTSDCAV2
        mv2 = WhisperDeliberationSTSDCAV2.from_checkpoint(model_id_or_ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
        if clarity_tau is not None:
            mv2.cfg.conf_gate_pass2 = float(clarity_tau)
            mv2.cfg.conf_gate_pass3 = float(clarity_tau) * 0.80
        return mv2.eval()
    if arch == "qwen_v2":
        from paper_release.models.qwen_asr_v2 import QwenASRDeliberationSTSDCAV2
        qv2 = QwenASRDeliberationSTSDCAV2.from_checkpoint(model_id_or_ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
        if clarity_tau is not None:
            qv2.cfg.conf_gate_pass2 = float(clarity_tau)
            qv2.cfg.conf_gate_pass3 = float(clarity_tau) * 0.80
        return qv2.eval()
    if arch == "whisper":
        m = WhisperCorticalV3.from_checkpoint(model_id_or_ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
        m.cfg.enable_v4_wpe = False
        if clarity_tau is not None:
            m.cfg.clarity_gate_tau = float(clarity_tau)
        return m.eval()
    if arch == "qwen_asr":
        m = QwenASRCorticalV3.from_checkpoint(model_id_or_ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
        m.cfg.enable_v4_wpe = False
        if clarity_tau is not None:
            m.cfg.clarity_gate_tau = float(clarity_tau)
        return m.eval()
    if arch in ("parakeet_tdt", "parakeet_tdt_vec"):
        m = ParakeetCorticalV3.from_checkpoint(model_id_or_ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
        if clarity_tau is not None:
            m.cfg.clarity_gate_tau = float(clarity_tau)
        return m.eval()
    if arch == "cohere":
        m = CohereHDDCALoopModel.from_checkpoint(model_id_or_ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
        m.cfg.clarity_single_decode = bool(cohere_single_decode)
        if clarity_tau is not None:
            m.cfg.clarity_tau = float(clarity_tau)
        return m.eval()
    if arch == "cohere_v9":
        from paper_release.models.cohere_v9_hollow_biloop import CohereV9FullModel
        m9 = CohereV9FullModel.from_v9_checkpoint(model_id_or_ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
        if clarity_tau is not None:
            m9.h_cfg.word_margin_tau = float(clarity_tau)
            m9.h_cfg.word_nll_tau = 0.28
        return m9.eval()
    raise ValueError(f"Unknown arch={arch}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["whisper", "whisper_v2", "qwen_asr", "qwen_v2", "parakeet_tdt", "parakeet_tdt_vec", "cohere", "cohere_v9"])
    ap.add_argument("--mode", required=True, choices=["stock", "ours"])
    ap.add_argument("--target", required=True, help="HF model ID (for stock) or checkpoint path (for ours)")
    ap.add_argument("--loops", type=str, default="1,2,3")
    ap.add_argument("--batch_size", type=int, default=40)
    ap.add_argument("--clarity_tau", type=float, default=None)
    ap.add_argument("--tau_sweep_dev", type=str, default="", help="Optional comma-separated clarity_tau values on Dev-10")
    ap.add_argument("--dev_only", action="store_true")
    ap.add_argument("--skip_dev", action="store_true")
    ap.add_argument("--out_json", type=str, required=True)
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

    dev_pt = CKPT_DIR / "openasr_faithful_dev10_clean.pt"
    if not dev_pt.exists():
        dev_pt = CKPT_DIR / "openasr_faithful_dev10_v3.pt"

    model = None
    dev_splits = None
    for _rk in range(world_size):
        if rank == _rk:
            model = build_model_for_eval(args.arch, args.mode, args.target, device, hf_token, clarity_tau=args.clarity_tau)
            if not args.skip_dev:
                dev_splits = load_openasr_faithful_dev10(dev_pt)
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert model is not None

    loop_list = [1] if args.mode == "stock" else [int(x) for x in args.loops.split(",") if x.strip()]
    report: Dict[str, object] = {
        "arch": args.arch,
        "mode": args.mode,
        "target": args.target,
        "batch_size": args.batch_size,
        "clarity_tau": args.clarity_tau,
    }

    if not args.skip_dev and dev_splits is not None:
        dev_out = {}
        for lp in loop_list:
            dev_out[f"1_{lp}"] = evaluate_faithful_dev10(model, dev_splits, device, rank, world_size, num_loops=lp, batch_size=args.batch_size)
            if rank == 0:
                d = dev_out[f"1_{lp}"]
                print(
                    f"[CLEAN-DEV10 | {args.arch}:{args.mode} | 1:{lp}] "
                    f"Dev-7={d['dev_public_7_avg']:.3f}% | Dev-10={d['dev_public_10_avg']:.3f}% | RTFx={d['rtfx_1xh100']:.1f}x",
                    flush=True,
                )
        report["clean_dev10"] = dev_out

        if args.tau_sweep_dev and args.mode == "ours":
            tau_vals = [float(x) for x in args.tau_sweep_dev.split(",") if x.strip()]
            tau_res = {}
            k_max = max(loop_list)
            for tv in tau_vals:
                if hasattr(model.cfg, "clarity_gate_tau"):
                    model.cfg.clarity_gate_tau = tv
                elif hasattr(model.cfg, "clarity_tau"):
                    model.cfg.clarity_tau = tv
                tau_res[f"tau_{tv:.3f}"] = evaluate_faithful_dev10(
                    model, dev_splits, device, rank, world_size, num_loops=k_max, batch_size=args.batch_size
                )
                if rank == 0:
                    tr = tau_res[f"tau_{tv:.3f}"]
                    print(
                        f"  [TAU-PARETO | tau={tv:.3f} | 1:{k_max}] Dev-7={tr['dev_public_7_avg']:.3f}% | "
                        f"Dev-10={tr['dev_public_10_avg']:.3f}% | RTFx={tr['rtfx_1xh100']:.1f}x",
                        flush=True,
                    )
            report["tau_pareto_dev10"] = tau_res
            if args.clarity_tau is not None:
                if hasattr(model.cfg, "clarity_gate_tau"):
                    model.cfg.clarity_gate_tau = float(args.clarity_tau)
                elif hasattr(model.cfg, "clarity_tau"):
                    model.cfg.clarity_tau = float(args.clarity_tau)

    if not args.dev_only:
        eval_out = evaluate_full_openasr_v2(
            model, device, rank, world_size, loop_list=loop_list, batch_size=args.batch_size, preloaded_splits=None
        )
        report["openasr_public_76443"] = eval_out

    if rank == 0:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2))
        print(f"Saved unified benchmark report -> {out_p}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    if world_size > 1:
        dist.barrier(device_ids=[device.index])
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
