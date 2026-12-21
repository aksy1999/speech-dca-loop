"""Timed replay of a fixed WSP policy on cached Public-7 audio, then separate scoring."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np
import torch

from normalizer.eval_utils import align_manifests, merge_chunked_manifest
from paper_release.eval.wsp_fusion import Ensemble, check_budget
from paper_release.eval.wsp_stream import (
    LIVE_PUBLIC_7_KEYS, WEIGHTS, load_openasr_faithful_dev10, make_stream,
)

COUNTS = dict(zip(LIVE_PUBLIC_7_KEYS, (7715, 341, 18757, 39341, 1000, 2102, 628), strict=True))


def build(policy, root, routes):
    total = check_budget(policy["streams"])
    if policy["parameters"] != total:
        raise ValueError("Incorrect parameter total")
    dev = None
    streams = []
    for source in policy["streams"]:
        name = source["stream"]
        if source["checkpoint"] != WEIGHTS[name][1]:
            raise ValueError("Checkpoint mismatch")
        if name.startswith("stage") and name.endswith("_pack"):
            dev = load_openasr_faithful_dev10(root / "openasr_faithful_dev10_clean.pt")
        stream = make_stream(name, routes if "routes_" in source["checkpoint"] else root, source["scale"],
                             keep=source.get("keep"), dev=dev)
        if stream.parameters != source["parameters"]:
            raise ValueError(f"{name}: size mismatch: {stream.parameters}")
        streams.append(stream)
    settings = policy["calibration"]
    return Ensemble(streams, settings["margin"], settings["threshold"])


def partition(rows, batch, workers, rank):
    """Stripe whole duration-sorted batches. Changing workers never changes batch mates."""
    if workers < 1 or not 0 <= rank < workers or batch < 1:
        raise ValueError("Invalid worker or batch size")
    if any(r["idx"] != i or r["wav"] is None or not len(r["wav"]) for i, r in enumerate(rows)):
        raise ValueError("Expected complete single-rank waveform cache in original order")
    indices = sorted(range(len(rows)), key=lambda i: len(rows[i]["wav"]))
    for start in range(rank * batch, len(indices), workers * batch):
        yield indices[start:start + batch]


def infer(ensemble, rows, args):
    predictions = []
    elapsed = audio = 0.
    routed = 0
    for batch in partition(rows, args.batch, args.workers, args.rank):
        waves = [rows[i]["wav"] for i in batch]
        torch.cuda.synchronize()
        start = perf_counter()
        outputs, controls, called = ensemble.predict(waves)
        torch.cuda.synchronize()
        elapsed += perf_counter() - start
        routed += called
        for idx, text, primary in zip(batch, outputs, controls, strict=True):
            r = rows[idx]
            duration = len(r["wav"]) / 16000
            audio += duration
            entry = {k: r[k] for k in ("idx", "text", "parent_id", "chunk_index") if k in r}
            predictions.append(dict(entry, pred_text=text, primary=primary, duration=duration, time=None))
    return {"rows": predictions, "seconds": elapsed, "audio": audio, "routed": routed}


def merge(parts, expected):
    rows = sorted((r for part in parts for r in part["rows"]), key=lambda r: r["idx"])
    if [r["idx"] for r in rows] != list(range(expected)):
        raise ValueError("Missing or duplicated Public-7 examples")
    if expected == COUNTS["earnings22_cleaned_aa_chunked"]:
        calls = {}
        for r in rows:
            calls.setdefault(r["parent_id"], []).append(r["chunk_index"])
        if len(calls) != 6 or any(sorted(ids) != list(range(len(ids))) for ids in calls.values()):
            raise ValueError("Incomplete Earnings-22 call")
    return rows


def score(parts, expected):
    rows = merge(parts, expected)
    primary = [dict(r, pred_text=r["primary"]) for r in rows]
    outputs = [merge_chunked_manifest(m) for m in (rows, primary)]
    actual, control = align_manifests(outputs, num_workers=8)
    audio = sum(p["audio"] for p in parts)
    seconds = sum(p["seconds"] for p in parts)
    return {"clips": len(rows), "recordings": len(outputs[0]), "words": actual["ref_len"],
            "errors": actual["total"], "primary_errors": control["total"],
            "wer": 100 * actual["err_rate"], "primary_wer": 100 * control["err_rate"],
            "audio_seconds": audio, "inference_seconds": seconds, "rtfx": audio / seconds,
            "routed": sum(p["routed"] for p in parts)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("policy", type=Path)
    parser.add_argument("work", type=Path, help="Private directory for raw prediction shards")
    parser.add_argument("--weights", type=Path, default=Path("checkpoints"))
    parser.add_argument("--routes", type=Path, default=Path("checkpoints"))
    parser.add_argument("--cache", type=Path, default=Path("/dev/shm/oasr_v118_eval_cache"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    raw = args.policy.read_bytes()
    policy = json.loads(raw)
    lock = {"policy_sha256": hashlib.sha256(raw).hexdigest(), "workers": args.workers,
            "batch": args.batch, "parameters": check_budget(policy["streams"])}
    os.umask(0o077)
    args.work.mkdir(parents=True, exist_ok=True)
    if not args.score:
        torch.manual_seed(3830)
        model = build(policy, args.weights, args.routes)
        print("Locked", lock, torch.cuda.get_device_name(), flush=True)
        # No test-dependent warmup or model choice.
        rng = np.random.default_rng(3830)
        dummy = [rng.standard_normal(32000, dtype=np.float32) * .01 for _ in range(4)]
        for stream in model.streams:
            stream.decode(dummy)
        model.transcribe(dummy)

    sets = {}
    for key, expected in COUNTS.items():
        paths = [args.work / f"{key}.{i}.json" for i in range(args.workers)]
        if args.score:
            parts = [json.loads(p.read_bytes()) for p in paths]
            if any(p["lock"] != lock or p["split"] != key for p in parts):
                raise ValueError("Mismatched evaluation shards")
            sets[key] = score(parts, expected)
            print(key, sets[key], flush=True)
            continue
        path = paths[args.rank]
        if path.exists():
            part = json.loads(path.read_bytes())
            if part["lock"] != lock or part["split"] != key:
                raise ValueError("Refusing to resume a different run")
            continue
        # This is the trusted local cache from evaluate_openasr_pdf_table.
        rows = torch.load(args.cache / f"ws1_r0_{key}.pt", map_location="cpu", weights_only=False)
        if len(rows) != expected:
            raise ValueError(f"Incomplete cache: {key}")
        result = infer(model, rows, args)
        del rows
        print(key, len(result["rows"]), "clips", round(result["seconds"], 1), "seconds", flush=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(result, lock=lock, split=key), allow_nan=False))
        tmp.replace(path)

    if args.score:
        summary = dict(lock, sets=sets, wer=fmean(s["wer"] for s in sets.values()),
                       primary_wer=fmean(s["primary_wer"] for s in sets.values()),
                       pooled_rtfx=sum(s["audio_seconds"] for s in sets.values())
                       / sum(s["inference_seconds"] for s in sets.values()),
                       mean_rtfx=fmean(s["rtfx"] for s in sets.values()))
        (args.work / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print({k: v for k, v in summary.items() if k != "sets"})


if __name__ == "__main__":
    main()
