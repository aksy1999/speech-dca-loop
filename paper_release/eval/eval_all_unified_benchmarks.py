"""Evaluate stock and adapted backbones on locked Dev-10 and OpenASR v1.18.

``--public7_only`` writes ``openasr_public_7`` instead of ``openasr_public_76443``.
``--tau_sweep_dev`` runs only on dev, at the highest requested pass count.
Public evaluation always uses the original checkpoint gates or ``--clarity_tau``,
never a threshold selected by inspecting test results.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import gc
import json
import math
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

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "pydeps", ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from paper_release.eval.evaluate_openasr_pdf_table import (
    CACHE_DIR,
    evaluate_dev400_v2,
    evaluate_full_openasr_v2,
    load_evaluation_checkpoint,
    parse_loops,
    resolve_eval_loops,
    set_clarity_tau,
)
from paper_release.utils.hub_datasets import (
    QWEN_EN_PROMPT,
    get_hf_token,
    load_all_10_dev_splits as load_openasr_faithful_dev10,
    transcribe_whisper_batch,
    validate_predictions,
)

CKPT_DIR = Path(os.environ.get("SPEECH_DCA_CKPT_DIR", ROOT / "checkpoints"))
RESULTS_DIR = ROOT / "results"


class StockWhisperWrapper(torch.nn.Module):
    has_loop = False

    def __init__(self, model_id: str, device: torch.device, hf_token: Optional[str]) -> None:
        from transformers import AutoProcessor, WhisperForConditionalGeneration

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
    has_loop = False

    def __init__(self, model_id: str, device: torch.device, hf_token: Optional[str]) -> None:
        from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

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
        validate_predictions(txts, len(wav_list))
        return [t.split("<asr_text>", 1)[-1].strip() if "<asr_text>" in t else t.strip() for t in txts]


class StockParakeetNativeHFWrapper(torch.nn.Module):
    """Exact HuggingFace `ParakeetForTDT` Stock Wrapper (`AutoProcessor` + `model.generate` / batched TDT)."""

    has_loop = False

    def __init__(self, model_id: str, device: torch.device, hf_token: Optional[str], use_vectorized_tdt: bool = True) -> None:
        super().__init__()
        self.use_vectorized_tdt = use_vectorized_tdt
        if use_vectorized_tdt:
            from paper_release.models.parakeet_tdt_v3 import ParakeetCorticalV3, ParakeetTDTV3Config

            # Zero-init Step-0 `data_only` wrapper with `lora_B == 0` -> bit-identical to Stock `ParakeetForTDT`!
            cfg = ParakeetTDTV3Config.from_pretrained_id(
                model_id, ablation_mode="data_only", lora_rank=8, cache_dir=CACHE_DIR, hf_token=hf_token
            )
            self.inner = ParakeetCorticalV3(cfg, cache_dir=CACHE_DIR, hf_token=hf_token, freeze_backbone=True).to(device).eval()
            self._n_params = sum(p.numel() for p in self.inner.parakeet.parameters())
        else:
            from transformers import AutoProcessor, AutoTokenizer, ParakeetForTDT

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
    import transformers

    transformers.PreTrainedModel.set_use_kernels = lambda self, *a, **kw: None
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
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
            from paper_release.baselines.eval_stock_cohere_transcribe_2 import StockCohereWrapper

            proc = AutoProcessor.from_pretrained(model_id_or_ckpt, cache_dir=CACHE_DIR, token=hf_token)
            mod = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id_or_ckpt, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False, cache_dir=CACHE_DIR, token=hf_token
            ).to(device).eval()
            return StockCohereWrapper(mod, proc, language="en", transcript_mode="verbatim")
        raise ValueError(f"Unknown arch={arch}")

    if mode != "ours":
        raise ValueError(f"Unknown mode={mode}")
    if arch == "cohere":
        from paper_release.models.cohere_v5_dca_loop import CohereHDDCALoopModel

        m = CohereHDDCALoopModel.from_checkpoint(model_id_or_ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
        m.cfg.clarity_single_decode = bool(cohere_single_decode)
    elif arch == "cohere_v9":
        from paper_release.models.cohere_v9_hollow_biloop import CohereV9FullModel

        m = CohereV9FullModel.from_v9_checkpoint(model_id_or_ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
    else:
        versioned = {
            "whisper": "whisper_v3",
            "qwen_asr": "qwen_asr_v3",
            "qwen_v2": "qwen_asr_v2",
            "parakeet_tdt": "parakeet_tdt_v3",
            "parakeet_tdt_vec": "parakeet_tdt_v3",
        }.get(arch, arch)
        m = load_evaluation_checkpoint(versioned, model_id_or_ckpt, device, hf_token)
        if versioned in ("whisper_v3", "qwen_asr_v3"):
            m.cfg.enable_v4_wpe = False
    if clarity_tau is not None:
        set_clarity_tau(m, float(clarity_tau))
    return m.eval()


def evaluate_faithful_dev10(
    model, dev_splits, device, rank, world_size, num_loops=None, batch_size=48,
) -> dict:
    """Use strict distributed scoring for all dev rows, retaining the unified Dev-10 schema."""
    if num_loops is None:
        num_loops = max(resolve_eval_loops(model))
    result = evaluate_dev400_v2(model, dev_splits, device, rank, world_size, num_loops, batch_size)
    if world_size > 1:
        summaries = [result]
        dist.broadcast_object_list(summaries, src=0)
        result = summaries[0]
    return {
        "dev_public_7_avg": result["dev_public_7_avg"],
        "dev_public_10_avg": result["mean_10"],
        "dev_public_7_totals": result["dev_public_7_totals"],
        "rtfx_1xh100": result["dev_public_7_pooled_rtfx"],
        "per_dataset": result["wers"],
        "per_dataset_counts": result["per_dataset_counts"],
    }


def _gate_values(model):
    cfg = getattr(model, "h_cfg", None) or getattr(model, "cfg", None)
    fields = ("conf_gate_pass2", "conf_gate_pass3", "clarity_gate_tau", "clarity_tau", "word_margin_tau", "word_nll_tau")
    return {k: getattr(cfg, k) for k in fields if hasattr(cfg, k)}


def sweep_dev_thresholds(model, dev_splits, device, rank, world_size, num_loops, batch_size, tau_values):
    """Evaluate a dev-only sweep, restoring the original checkpoint or CLI gates even on failure."""
    resolve_eval_loops(model, [num_loops])
    if num_loops == 1 or getattr(model, "is_ppc", True) is False:
        raise ValueError("A threshold sweep requires a gated multi-pass model")
    if not tau_values or len(set(tau_values)) != len(tau_values) or not all(map(math.isfinite, tau_values)):
        raise ValueError("Expected distinct, finite thresholds")
    cfg = getattr(model, "h_cfg", None) or getattr(model, "cfg", None)
    saved = _gate_values(model)
    head = getattr(model, "ppc_head", None)
    exit_threshold = getattr(head, "exit_threshold", None)
    results = {}
    try:
        for tau in tau_values:
            set_clarity_tau(model, tau)
            # Preserve existing report keys without aliasing nearby thresholds.
            key = f"tau_{tau:.3f}" if tau == round(tau, 3) else f"tau_{tau}"
            results[key] = evaluate_faithful_dev10(
                model, dev_splits, device, rank, world_size, num_loops=num_loops, batch_size=batch_size
            )
            if rank == 0:
                tr = results[key]
                print(
                    f"  [TAU-PARETO | tau={tau} | 1:{num_loops}] Dev-7={tr['dev_public_7_avg']:.3f}% | "
                    f"Dev-10={tr['dev_public_10_avg']:.3f}% | RTFx={tr['rtfx_1xh100']:.1f}x",
                    flush=True,
                )
    finally:
        for field, value in saved.items():
            setattr(cfg, field, value)
        if hasattr(head, "exit_threshold"):
            head.exit_threshold = exit_threshold
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["whisper", "whisper_v2", "qwen_asr", "qwen_v2", "qwen_asr_v2", "parakeet_tdt", "parakeet_tdt_vec", "cohere", "cohere_v9"])
    ap.add_argument("--mode", required=True, choices=["stock", "ours"])
    ap.add_argument("--target", required=True, help="HF model ID (for stock) or checkpoint path (for ours)")
    ap.add_argument("--loops", type=parse_loops, help="Comma-separated passes (default: supported passes up to 3)")
    ap.add_argument("--batch_size", type=int, default=40)
    ap.add_argument("--clarity_tau", type=float, default=None)
    ap.add_argument("--tau_sweep_dev", type=lambda csv: [float(v) for v in csv.split(",")],
                    help="Dev-10 thresholds at the highest requested loop count (V2 gates: tau, 0.8*tau)")
    dev = ap.add_mutually_exclusive_group()
    dev.add_argument("--dev_only", action="store_true")
    dev.add_argument("--skip_dev", action="store_true")
    ap.add_argument("--public7_only", "--public7-only", action="store_true", help="Skip URGENT-Clean and both LibriSpeech tests")
    ap.add_argument("--out_json", type=str, required=True)
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch_size must be positive")
    if args.mode == "stock":
        if args.loops not in (None, [1]) or args.clarity_tau is not None or args.arch.endswith(("_v2", "_v9")):
            ap.error("Stock evaluation requires an unversioned architecture, no threshold, and one pass")
        args.loops = [1]
    if args.tau_sweep_dev and (args.skip_dev or args.mode == "stock"):
        ap.error("--tau_sweep_dev requires --mode ours with dev evaluation enabled")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=90))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    hf_token = get_hf_token()
    dev_pt = Path(os.environ.get("SPEECH_DCA_DEV10_PT", CKPT_DIR / "openasr_faithful_dev10_clean.pt"))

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

    loop_list = resolve_eval_loops(model, args.loops)
    if args.tau_sweep_dev and max(loop_list) == 1:
        ap.error("--tau_sweep_dev requires at least two passes")
    report: Dict[str, object] = {
        "arch": args.arch,
        "mode": args.mode,
        "target": args.target,
        "batch_size": args.batch_size,
        "clarity_tau": args.clarity_tau,
        "effective_gates": _gate_values(model),
        "loops": loop_list,
        "public7_only": args.public7_only,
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

        if args.tau_sweep_dev:
            report["tau_pareto_dev10"] = sweep_dev_thresholds(
                model, dev_splits, device, rank, world_size, max(loop_list), args.batch_size, args.tau_sweep_dev
            )

    if not args.dev_only:
        eval_out = evaluate_full_openasr_v2(
            model, device, rank, world_size, loop_list=loop_list, batch_size=args.batch_size, public7_only=args.public7_only
        )
        report["openasr_public_7" if args.public7_only else "openasr_public_76443"] = eval_out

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
