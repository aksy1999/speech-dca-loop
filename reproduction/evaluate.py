"""Evaluate one or more public OpenASR splits without training data or a Dev-10 file.

The default is the public stock implementation. Use --adapted for the
original and both adapted paths with the paper's front end and decoder.
Use matched_rtfx for the paper's warmup, timing and additional controls.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import mean

from .matched_rtfx import BATCH, COUNTS, MODELS, models
from .prepare_eval import validate
from .restore import stock_snapshot


def scores(rows, predictions):
    from normalizer.eval_utils import align_manifests, merge_chunked_manifest

    reference = ("text", "parent_id", "chunk_index")
    manifests = []
    for texts in predictions.values():
        items = [dict({k: r[k] for k in reference if k in r}, pred_text=pred, time=None, duration=None)
                 for r, pred in zip(rows, texts, strict=True)]
        merged = merge_chunked_manifest(items)
        if "parent_id" in rows[0] and len(merged) != 6:
            raise ValueError("Expected six Earnings-22 calls")
        manifests.append(merged)
    return {mode: 100 * m["err_rate"] for mode, m in
            zip(predictions, align_manifests(manifests, language="en", num_workers=4), strict=True)}


def predict(rows, group, device, batch):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["wav"]))
    predictions = {key: [None] * len(order) for key in group}
    for start in range(0, len(rows), batch):
        ids = order[start:start+batch]
        waveforms = [rows[i]["wav"] for i in ids]
        for mode, (model, passes) in group.items():
            texts = model.transcribe(waveforms, device, num_loops=passes)
            for idx, text in zip(ids, texts, strict=True):
                if not isinstance(text, str):
                    raise TypeError(f"{mode}: missing prediction at index {idx}")
                predictions[mode][idx] = text
    return predictions


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=MODELS)
    ap.add_argument("--cache", type=Path, required=True, help="trusted cache prepared by prepare_eval")
    ap.add_argument("--split", choices=COUNTS, action="append", help="repeatable; default: all ten")
    ap.add_argument("--adapted", action="store_true", help="compare a restored checkpoint with its original")
    ap.add_argument("--weights", type=Path, default=Path("checkpoints"))
    ap.add_argument("--batch", type=int, default=BATCH)
    args = ap.parse_args(argv)
    keys = list(dict.fromkeys(args.split or COUNTS))
    if args.batch < 1:
        ap.error("batch must be positive")
    for key in keys:
        if not (args.cache / f"ws1_r0_{key}.pt").is_file():
            ap.error(f"Missing {key}; run python -m reproduction.prepare_eval first")

    import torch
    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        ap.error("Fresh inference needs a BF16 CUDA GPU; use reproduction.matched_tables for CPU replay")
    torch.manual_seed(3830)
    if args.adapted:
        group = models(args.name, args.weights, device, controls=False)
    else:
        from paper_release.eval.eval_all_unified_benchmarks import CACHE_DIR, build_model_for_eval

        arch, model_id, *_ = MODELS[args.name]
        arch = {"qwen_v2": "qwen_asr", "cohere_v9": "cohere"}.get(arch, arch)
        options = argparse.Namespace(cache=Path(CACHE_DIR), local=os.getenv("HF_HUB_OFFLINE") == "1")
        snapshot = stock_snapshot(model_id, options)
        stock = build_model_for_eval(arch, "stock", str(snapshot), device, None)
        group = {"stock": (stock.eval(), 1)}

    results = {}
    with torch.inference_mode():
        for key in keys:
            rows = torch.load(args.cache / f"ws1_r0_{key}.pt", map_location="cpu", weights_only=False)
            validate(key, rows)
            texts = predict(rows, group, device, args.batch)
            results[key] = scores(rows, texts)
            del rows, texts
            print(key, json.dumps(results[key]), flush=True)
    for n in (7, 10):
        subset = list(COUNTS)[:n]
        if set(subset) <= results.keys():
            print(f"Public-{n} WER (%)", {m: round(mean(results[k][m] for k in subset), 2) for m in group})


if __name__ == "__main__":
    main()
