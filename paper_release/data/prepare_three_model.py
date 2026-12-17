"""Build a read-only-input, overlap-checked training index for the three-model run."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from paper_release.utils.hub_datasets import ALL_10_TEST_SPECS, load_full_test_split


def fingerprints(pcm):
    # Compare complete audio and a coarse prefix (conservative across PCM rounding).
    a = np.asarray(pcm, dtype="<i2")
    prefix = np.round(a[:48000].astype(np.float32) * (1000 / 32768)).astype("<i2")
    return hashlib.sha256(a).digest(), hashlib.sha256(prefix).digest()


def checked_records(records, index):
    if len(records) != index["source_count"] or not index["indices"]:
        raise ValueError("Wrong or empty training index")
    selected = [records[i] for i in index["indices"]]
    digest = hashlib.sha256()
    for r in selected:
        digest.update(hashlib.sha256(np.asarray(r["pcm16"], dtype="<i2")).digest())
        digest.update(hashlib.sha256(r["text"].encode()).digest())
    if digest.hexdigest() != index["training_sha256"]:
        raise ValueError("Training data changed since overlap audit")
    return selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, help="Existing single-device decoded OpenASR cache")
    args = ap.parse_args()
    blocked = set()
    counts = {}
    for name, kind, pattern in ALL_10_TEST_SPECS:
        if args.cache:
            rows = torch.load(args.cache / f"ws1_r0_{name}.pt", map_location="cpu", weights_only=False)
        else:
            rows = load_full_test_split(name, kind, pattern)
        if not rows or [r["idx"] for r in rows] != list(range(len(rows))):
            raise ValueError(f"Invalid split {name}")
        for row in rows:
            pcm = np.clip(np.rint(row["wav"] * 32768), -32768, 32767).astype("<i2")
            blocked.update(fingerprints(pcm))
        counts[name] = len(rows)
        print(name, len(rows), flush=True)
        del rows
    if sum(counts.values()) != 76443:
        raise ValueError(f"Incomplete OpenASR data: {counts}")
    dev = torch.load(args.dev, map_location="cpu", weights_only=False)["splits"]
    dev_ids = [fingerprints(r["pcm16"]) for rows in dev.values() for r in rows]
    if len(dev_ids) != 5453 or any(full in blocked for full, _ in dev_ids):
        raise ValueError("Unexpected development split or development/test overlap")
    for ids in dev_ids:
        blocked.update(ids)
    records = torch.load(args.source, map_location="cpu", weights_only=False)
    selected, seen = [], set()
    excluded, domains = Counter(), Counter()
    digest = hashlib.sha256()
    for idx, r in enumerate(records):
        if not 640 <= len(r["pcm16"]) <= 480000 or not r["text"].strip():
            excluded["length_or_empty"] += 1
            continue
        full, prefix = fingerprints(r["pcm16"])
        if full in blocked or prefix in blocked:
            excluded["reserved_audio"] += 1
            continue
        if full in seen:
            excluded["duplicate"] += 1
            continue
        selected.append(idx)
        domains[r["domain"]] += 1
        seen.add(full)
        digest.update(full)
        digest.update(hashlib.sha256(r["text"].encode()).digest())
    if not selected:
        raise ValueError("No training audio available")
    report = dict(source_count=len(records), count=len(selected), excluded=excluded, domains=domains,
                  test_counts=counts, dev_count=len(dev_ids), training_sha256=digest.hexdigest())
    print(json.dumps(report), flush=True)
    with args.out.open("x") as fp:
        json.dump(dict(report, indices=selected), fp)


if __name__ == "__main__":
    main()
