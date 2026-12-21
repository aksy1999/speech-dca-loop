"""Lock one global policy using only paired Dev-7 traces. No gradient updates."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import fmean

from normalizer.eval_utils import _align_pair
from paper_release.eval.wsp_fusion import check_budget, combine, needs_help
from paper_release.eval.wsp_stream import DEV_COUNTS, LIVE_PUBLIC_7_KEYS


@lru_cache(maxsize=100_000)
def counts(ref, hyp):
    row = _align_pair((ref, hyp, "en", False))
    return row["total"], row["ref_len"]


def evaluate(sources, margin, threshold, parity):
    wer = {}
    routed = n = 0
    for split, expected in zip(LIVE_PUBLIC_7_KEYS, DEV_COUNTS, strict=True):
        groups = [s["dev"][split] for s in sources]
        refs = groups[0]["refs"]
        if len(refs) != expected or any(g["refs"] != refs or len(g["hyps"]) != expected for g in groups):
            raise ValueError(f"Mismatched development data for {split}")
        errors = words = 0
        for i in range(parity, expected, 2):
            primary = groups[0]["hyps"][i]
            text = primary[0]
            n += 1
            if len(groups) > 1 and needs_help(primary, threshold):
                routed += 1
                witness = groups[2]["hyps"][i] if len(groups) == 3 else None
                text = combine(primary, groups[1]["hyps"][i], margin, witness)
            e, w = counts(refs[i], text)
            errors += e
            words += w
        wer[split] = errors * 100 / words
    return {"wer": fmean(wer.values()), "sets": wer, "routed": routed / n,
            "margin": margin, "threshold": threshold}


def select(sources):
    total = check_budget(sources)
    grid = product((0., .12, .3, .55), (0., .2, .45, .7)) if len(sources) > 1 else [(0., 0.)]
    trials = [evaluate(sources, margin, threshold, 0) for margin, threshold in grid]
    # Prefer fewer secondary decodes within 0.02 absolute WER points.
    floor = min(t["wer"] for t in trials)
    chosen = min((t for t in trials if t["wer"] <= floor + .02),
                 key=lambda t: (t["routed"], t["wer"]))
    validation = evaluate(sources, chosen["margin"], chosen["threshold"], 1)
    return {"streams": [{k: s[k] for k in ("stream", "scale", "parameters", "checkpoint")}
                        for s in sources], "parameters": total, "calibration": chosen, "validation": validation}


def summary(policies):
    """Only aggregate development diagnostics; never publish references or token traces."""
    table = []
    for path in policies:
        policy = json.loads(path.read_bytes())
        sources = policy["streams"]
        size = check_budget(sources)
        trial = policy["calibration"]
        result = policy["validation"]
        table.append({
            "candidates_in_order": path.stem.split("+"),
            "parameters": size,
            "threshold": trial["threshold"],
            "margin": trial["margin"],
            "calibration_wer": round(trial["wer"], 5),
            "validation_wer": round(result["wer"], 5),
            "validation_routed_fraction": round(result["routed"], 5),
        })
    return sorted(table, key=lambda r: (r["validation_wer"], r["parameters"]))


def routing_diagnostic(sources, threshold):
    """Development only: a reference-assisted ceiling on whole-transcript selection."""
    check_budget(sources)
    if len(sources) != 2:
        raise ValueError("Supply the two development traces from the selected pair")
    sets = {}
    for key, expected in zip(LIVE_PUBLIC_7_KEYS, DEV_COUNTS, strict=True):
        a, b = [source["dev"][key] for source in sources]
        refs = a["refs"]
        if refs != b["refs"] or len(refs) != expected:
            raise ValueError("Unpaired development examples")
        words = base = best = gated = 0
        for i in range(1, expected, 2):
            primary = a["hyps"][i]
            e1, n = counts(refs[i], primary[0])
            e2, _ = counts(refs[i], b["hyps"][i][0])
            words += n
            base += e1
            best += min(e1, e2)
            gated += min(e1, e2) if needs_help(primary, threshold) else e1
        sets[key] = {"primary": base * 100 / words, "oracle": best * 100 / words,
                     "gated_oracle": gated * 100 / words}
    return {"threshold": threshold, "sets": sets,
            "dev_mean": {key: fmean(v[key] for v in sets.values())
                         for key in ("primary", "oracle", "gated_oracle")}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summarize", action="store_true", help="Supply completed policies instead of traces")
    mode.add_argument("--diagnose", type=float, metavar="THRESHOLD", help="Dev-only routing diagnostic")
    args = parser.parse_args()
    if args.summarize:
        args.out.write_text(json.dumps(summary(args.traces), indent=2, allow_nan=False) + "\n")
        return
    sources = [json.loads(p.read_bytes()) for p in args.traces]
    if args.diagnose is not None:
        report = routing_diagnostic(sources, args.diagnose)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return
    result = select(sources)
    for row, source in zip(result["streams"], sources, strict=True):
        if source.get("keep"):
            row["keep"] = source["keep"]
    print([p.stem for p in args.traces], result["parameters"], result["validation"], flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
