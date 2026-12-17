"""OpenASR v1.18 evaluation for V2/V3 checkpoints.

``evaluate_full_openasr_v2(..., public7_only=True)`` (CLI: ``--public7_only``)
loads only the seven leaderboard splits. The default also runs URGENT-Clean
and both LibriSpeech tests. See ``score_openasr_manifest`` for the JSON counts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import timedelta
from functools import wraps
from importlib import import_module
from pathlib import Path
from typing import Dict, List

_LRK = os.environ.get("LOCAL_RANK", "0")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/dev/shm/cursor_inductor_r{_LRK}"
os.environ["TRITON_CACHE_DIR"] = f"/dev/shm/cursor_triton_r{_LRK}"
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist

torch.set_num_threads(1)

torch.backends.mkldnn.enabled = False
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "pydeps", ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from normalizer.eval_utils import align_manifests, merge_chunked_manifest
from paper_release.utils.hub_datasets import (
    ALL_10_TEST_SPECS,
    SHORTFORM_8_KEYS,
    get_hf_token,
    load_all_10_dev_splits,
    load_full_test_split,
    run_dist_wav_list_eval,
    validate_chunked_rows,
    validate_predictions,
)

CACHE_DIR = os.environ.get("HF_HOME", str(ROOT / "hf_cache"))
LIVE_PUBLIC_7_KEYS = [
    "ami_cleaned",
    "earnings22_cleaned_aa_chunked",
    "gigaspeech_cleaned",
    "spgispeech",
    "urgent2024",
    "monsoon_en_in",
    "voxpopuli_cleaned_aa",
]


def load_evaluation_checkpoint(arch, ckpt, device, hf_token):
    """Load a V2/V3 checkpoint by its saved architecture name, without importing training code."""
    classes = {
        "whisper_v2": "WhisperDeliberationSTSDCAV2",
        "qwen_asr_v2": "QwenASRDeliberationSTSDCAV2",
        "parakeet_tdt_v2": "ParakeetDeliberationSTSDCAV2",
        "whisper_v3": "WhisperCorticalV3",
        "qwen_asr_v3": "QwenASRCorticalV3",
        "parakeet_tdt_v3": "ParakeetCorticalV3",
    }
    if arch not in classes:
        raise ValueError(f"Unsupported checkpoint architecture: {arch}")
    cls = getattr(import_module(f"paper_release.models.{arch}"), classes[arch])
    return cls.from_checkpoint(ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)


def resolve_eval_loops(model, loops: List[int] | None = None) -> List[int]:
    """Default to supported passes through 3; never clamp an explicit request."""
    cfg = getattr(model, "h_cfg", None) or getattr(model, "cfg", None)
    if not getattr(model, "has_loop", True) or not getattr(cfg, "enable_stsdca", True):
        limit = 1
    elif hasattr(cfg, "max_delib_loops"):
        # V2 has only three decode paths even if a larger value is serialized.
        limit = min(3, cfg.max_delib_loops)
    else:
        limit = getattr(cfg, "max_enc_loops", getattr(cfg, "max_bi_loops", 3))
    if loops is None:
        loops = list(range(1, min(limit, 3) + 1))
    if not loops or any(type(k) is not int or not 1 <= k <= limit for k in loops):
        raise ValueError(f"Invalid loops {loops}: model supports 1 through {limit}")
    if len(set(loops)) != len(loops):
        raise ValueError(f"Duplicate loop counts: {loops}")
    return loops


def set_clarity_tau(model, tau: float) -> None:
    """Apply one threshold using the same mapping for model loading and dev sweeps."""
    if not math.isfinite(tau):
        raise ValueError("Threshold must be finite")
    cfg = getattr(model, "h_cfg", None) or getattr(model, "cfg", None)
    if hasattr(cfg, "conf_gate_pass2"):
        cfg.conf_gate_pass2 = tau
        if hasattr(cfg, "conf_gate_pass3"):
            cfg.conf_gate_pass3 = 0.8 * tau
    elif hasattr(cfg, "clarity_gate_tau"):
        cfg.clarity_gate_tau = tau
    elif hasattr(cfg, "clarity_tau"):
        cfg.clarity_tau = tau
    elif hasattr(cfg, "word_margin_tau"):
        cfg.word_margin_tau = tau
        if hasattr(cfg, "word_nll_tau"):
            cfg.word_nll_tau = 0.28
    else:
        raise ValueError("Model has no supported clarity threshold")


def score_openasr_manifest(manifest: List[dict], num_workers: int = 8) -> dict:
    """Exact English OpenASR WER (%) and integer counts, after session reassembly.

    ``num_utts`` counts model inputs (chunks); ``num_recordings`` counts alignments.
    The official ``score_manifest`` rounds to two decimals, so use its underlying
    normalization, compound-aware aligner and denominator directly.
    """
    if any("parent_id" in row or "chunk_index" in row for row in manifest):
        validate_chunked_rows(manifest)
    recordings = merge_chunked_manifest(manifest)
    counts = align_manifests([recordings], language="en", num_workers=num_workers)[0]
    words, errors = int(counts["ref_len"]), int(counts["total"])
    if not words:
        raise ValueError("Cannot score a split with zero reference words")
    return {
        "wer": 100.0 * errors / words,
        "num_utts": len(manifest),
        "num_recordings": len(recordings),
        "total_ref_words": words,
        "total_errors": errors,
        **{key: int(counts[key]) for key in ("ins", "del", "sub")},
    }


def _public7_totals(scores):
    return {
        field: sum(scores[k][field] for k in LIVE_PUBLIC_7_KEYS)
        for field in ("num_utts", "num_recordings", "total_ref_words", "total_errors", "ins", "del", "sub")
    }


def _in_eval_mode(fn):
    @wraps(fn)
    def evaluate(model, *args, **kwargs):
        was_training = getattr(model, "training", False)
        model.eval()
        try:
            return fn(model, *args, **kwargs)
        finally:
            if was_training:
                model.train()
    return evaluate


@_in_eval_mode
def evaluate_dev400_v2(
    model,
    dev_splits: Dict[str, list],
    device: torch.device,
    rank: int,
    world_size: int,
    num_loops: int = 1,
    batch_size: int = 80,
) -> dict:
    """Evaluate the supplied Dev-10 rows. Only the PDF CLI caps each split at 400."""
    resolve_eval_loops(model, [num_loops])
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    scores = {}
    td_tot = tt_tot = td7 = tt7 = 0.0

    def fn(ws):
        return model.transcribe(ws, device, num_loops=num_loops)

    # Keep the faithful Dev-10 untimed warmup out of the pooled RTFx.
    warm = dev_splits["librispeech_test_clean"][:min(16, batch_size)]
    if warm:
        validate_predictions(fn([r["wav"] if isinstance(r, dict) else r.wav for r in warm]), len(warm))
    for sname, _, _ in ALL_10_TEST_SPECS:
        rows = []
        for i, item in enumerate(dev_splits[sname]):
            row = dict(item) if isinstance(item, dict) else {"wav": item.wav, "text": item.text}
            row.setdefault("audio_filepath", f"{sname}_{i}")
            rows.append(row)
        mf, td, tt = run_dist_wav_list_eval(fn, rows, device, rank, world_size, batch_size=batch_size)
        if rank == 0:
            scores[sname] = score_openasr_manifest(mf, num_workers=1)
            td_tot += td
            tt_tot += tt
            if sname in LIVE_PUBLIC_7_KEYS:
                td7 += td
                tt7 += tt
    if rank != 0:
        return {}
    wers = {k: sc["wer"] for k, sc in scores.items()}
    return {
        "loops": num_loops,
        "mean_10": sum(wers.values()) / len(wers),
        "mean_8_openasr": sum(wers[k] for k in SHORTFORM_8_KEYS) / len(SHORTFORM_8_KEYS),
        "dev_public_7_avg": sum(wers[k] for k in LIVE_PUBLIC_7_KEYS) / len(LIVE_PUBLIC_7_KEYS),
        "dev_public_7_totals": _public7_totals(scores),
        "dev_public_7_pooled_rtfx": round(td7 / max(1e-6, tt7), 1),
        "rtfx_1xh100": round(td_tot / max(1e-6, tt_tot), 1),
        "wers": wers,
        "per_dataset_counts": scores,
    }


@_in_eval_mode
def evaluate_full_openasr_v2(
    model,
    device: torch.device,
    rank: int,
    world_size: int,
    loop_list: List[int],
    batch_size: int = 80,
    preloaded_splits: dict | None = None,
    public7_only: bool = False,
) -> Dict[str, dict]:
    """Return per-loop metrics on rank zero; ``public7_only`` skips all three extras.

    ``public_7_avg`` is a macro mean of unrounded WER percentages. ``public_7_totals``
    sums integer counts, not ratios. Only full runs include 8- and 10-split metrics.
    """
    loop_list = resolve_eval_loops(model, loop_list)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    # Untimed warmup
    sil = [np.zeros((16000 * 3,), dtype=np.float32) for _ in range(min(batch_size, 4))]
    for kl in loop_list:
        validate_predictions(model.transcribe(sil, device, num_loops=kl), len(sil))
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    modes_out = {f"1_{kl}": {"loops": kl, "per_dataset": {}} for kl in loop_list}
    shm_eval_dir = Path("/dev/shm/oasr_v118_eval_cache")
    for d_name, d_kind, d_pat in ALL_10_TEST_SPECS:
        if public7_only and d_name not in LIVE_PUBLIC_7_KEYS:
            continue
        if world_size > 1:
            dist.barrier()
        # Do not reuse older unchecked shards or another experiment's data root.
        source = hashlib.sha256(os.path.abspath(d_pat).encode()).hexdigest()[:12]
        shm_fp = shm_eval_dir / f"{source}_ws{world_size}_r{rank}_{d_name}.pt"
        if preloaded_splits is not None:
            rows = preloaded_splits[d_name]
        elif device.type == "cuda" and shm_fp.exists():
            rows = torch.load(shm_fp, map_location="cpu", weights_only=False)
        else:
            rows = load_full_test_split(d_name, d_kind, d_pat, rank=rank, world_size=world_size)
            if device.type == "cuda":
                try:
                    shm_eval_dir.mkdir(parents=True, exist_ok=True)
                    tmp_fp = shm_eval_dir / f".tmp_{os.getpid()}_{shm_fp.name}"
                    torch.save(rows, tmp_fp)
                    os.replace(tmp_fp, shm_fp)
                except (OSError, RuntimeError):
                    pass
        if d_kind == "chunked" and any("parent_id" not in row or "chunk_index" not in row for row in rows):
            raise ValueError(f"{d_name}: missing parent_id or chunk_index")
        for kl in loop_list:
            mkey = f"1_{kl}"
            fn = lambda ws, _k=kl: model.transcribe(ws, device, num_loops=_k)
            mf, td, tt = run_dist_wav_list_eval(fn, rows, device, rank, world_size, batch_size=batch_size)
            if rank == 0:
                sc = score_openasr_manifest(mf)
                rtfx_s = round(td / max(1e-6, tt), 1)
                modes_out[mkey]["per_dataset"][d_name] = {
                    **sc,
                    "audio_length": td,
                    "inference_time": tt,
                    "single_h100_rtfx": rtfx_s,
                }
                print(f"  [OPENASR-EVAL | 1:{kl}] {d_name:30s} -> WER={sc['wer']:6.2f}% | RTFx={rtfx_s:6.1f}x", flush=True)

    if rank == 0:
        for mkey, md in modes_out.items():
            pd = md["per_dataset"]
            kl = int(md["loops"])
            md["active_params"] = model.active_param_count(kl)
            md["public_7_avg"] = sum(pd[k]["wer"] for k in LIVE_PUBLIC_7_KEYS) / len(LIVE_PUBLIC_7_KEYS)
            md["public_7_totals"] = _public7_totals(pd)
            tot_a7 = sum(pd[k]["audio_length"] for k in LIVE_PUBLIC_7_KEYS)
            tot_t7 = sum(pd[k]["inference_time"] for k in LIVE_PUBLIC_7_KEYS)
            md["public_7_pooled_rtfx"] = round(tot_a7 / max(1e-6, tot_t7), 1)
            summary = f"[OPENASR v1.18 SUMMARY | {mkey}] Public-7={md['public_7_avg']:.3f}% ({md['public_7_pooled_rtfx']:.1f}x)"
            if not public7_only:
                md["shortform_8_avg"] = sum(pd[k]["wer"] for k in SHORTFORM_8_KEYS) / len(SHORTFORM_8_KEYS)
                md["public_10_avg"] = sum(v["wer"] for v in pd.values()) / len(pd)
                tot_a10 = sum(v["audio_length"] for v in pd.values())
                tot_t10 = sum(v["inference_time"] for v in pd.values())
                md["public_10_pooled_rtfx"] = round(tot_a10 / max(1e-6, tot_t10), 1)
                summary += f" | 10-Public={md['public_10_avg']:.3f}% ({md['public_10_pooled_rtfx']:.1f}x)"
            print(summary, flush=True)
    return modes_out


def parse_loops(value: str) -> List[int]:
    """Parse a nonempty CSV of distinct positive loop counts for either CLI."""
    loops = [int(part) for part in value.split(",")]
    if min(loops) < 1 or len(set(loops)) != len(loops):
        raise argparse.ArgumentTypeError("Expected distinct positive loop counts")
    return loops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["whisper", "qwen_asr", "parakeet_tdt"], required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--loops", type=parse_loops, help="Comma-separated passes (default: supported passes up to 3)")
    ap.add_argument("--batch_size", type=int, default=40)
    ap.add_argument("--conf_gate_pass2", type=float, default=None)
    ap.add_argument("--conf_gate_pass3", type=float, default=None)
    ap.add_argument("--clarity_tau", type=float, default=None)
    dev = ap.add_mutually_exclusive_group()
    dev.add_argument("--dev_only", action="store_true")
    dev.add_argument("--skip_dev400", "--skip_dev", action="store_true")
    ap.add_argument("--public7_only", "--public7-only", action="store_true", help="Skip URGENT-Clean and both LibriSpeech tests")
    ap.add_argument("--out_json", type=str, required=True)
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch_size must be positive")
    if args.clarity_tau is not None and (args.conf_gate_pass2 is not None or args.conf_gate_pass3 is not None):
        ap.error("Specify --clarity_tau or explicit pass gates, not both")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=45))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    hf_token = get_hf_token()
    ck_meta = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    arch = ck_meta.get("arch", f"{args.arch}_v2")
    del ck_meta
    if arch not in (f"{args.arch}_v2", f"{args.arch}_v3"):
        ap.error(f"Checkpoint {arch!r} is incompatible with --arch {args.arch}")

    model = None
    for _rk in range(world_size):
        if rank == _rk:
            model = load_evaluation_checkpoint(arch, args.ckpt, device, hf_token)
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert model is not None

    for gate in ("conf_gate_pass2", "conf_gate_pass3"):
        value = getattr(args, gate)
        if value is not None:
            if not hasattr(model.cfg, gate) or not math.isfinite(value):
                ap.error(f"Invalid --{gate} for {arch}")
            setattr(model.cfg, gate, value)
    if args.clarity_tau is not None:
        set_clarity_tau(model, args.clarity_tau)

    loop_list = resolve_eval_loops(model, args.loops)
    dev_out = {}
    if not args.skip_dev400:
        dev_splits = {k: rows[:400] for k, rows in load_all_10_dev_splits().items()}
        for kl in loop_list:
            d_res = evaluate_dev400_v2(model, dev_splits, device, rank, world_size, num_loops=kl, batch_size=args.batch_size)
            if rank == 0:
                dev_out[f"1_{kl}"] = d_res
                print(f"[DEV-400 | 1:{kl}] Mean10={d_res['mean_10']:.3f}% | Dev-7={d_res['dev_public_7_avg']:.3f}% | RTFx={d_res['rtfx_1xh100']:.1f}x", flush=True)

    payload = {"arch": args.arch, "ckpt": args.ckpt, "dev_400": dev_out}
    if not args.dev_only:
        payload["openasr_public"] = evaluate_full_openasr_v2(
            model, device, rank, world_size, loop_list, batch_size=args.batch_size, public7_only=args.public7_only
        )

    if rank == 0:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2))

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
