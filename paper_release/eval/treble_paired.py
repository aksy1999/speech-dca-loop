"""Reproduce the noisy Treble10 conditions and score both Distil-Whisper systems."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from paper_release.eval.eval_clean_gt_and_treble_robustness import (
    CACHE_DIR, CKPT_DIR, build_model_for_eval, run_dist_wav_list_eval, score_manifest, treble_suites,
)
from paper_release.eval.compute_statistical_significance import compute_utterance_edits, get_model_pair_specs
from paper_release.eval.eval_table3_ablation_and_qwen_robustness import _paired_boot


CONDITIONS = ("treble10_snr10db", "treble10_snr5db", "treble10_farfield")
N = 3085


def prepare(work):
    work.mkdir(exist_ok=True, parents=True)
    clips = torch.load(CKPT_DIR / "musan_1000_cache.pt", map_location="cpu", weights_only=False)
    suites = treble_suites(clips)
    torch.save(suites, work / "partial.pt", pickle_protocol=5)
    (work / "partial.pt").replace(work / "suites.pt")


def load(work):
    suites = torch.load(work / "suites.pt", map_location="cpu", weights_only=False)
    original = suites["treble10_farfield"]
    if len(original) != N:
        raise ValueError("Unexpected Treble10 size")
    for key in CONDITIONS:
        for i, (r, ref) in enumerate(zip(suites[key], original, strict=True)):
            if r["idx"] != i or r["text"] != ref["text"] or len(r["wav"]) != len(ref["wav"]):
                raise ValueError(f"{key}: mismatched recording {i}")
            if not len(r["wav"]) or not np.isfinite(r["wav"]).all():
                raise ValueError(f"{key}: invalid audio {i}")
            if key != "treble10_farfield" and np.array_equal(r["wav"], ref["wav"]):
                raise ValueError(f"{key}: no added noise at {i}")
    return suites


def digest(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(row["text"].encode())
        h.update(row["wav"].tobytes())
    return h.hexdigest()


def run(work, variant):
    device = torch.device("cuda:0")
    torch.manual_seed(3830)
    arch, mode, target, loops, tau, _ = get_model_pair_specs()["distil_whisper"][variant]
    print(f"Loading {variant}: {target}", flush=True)
    suites = load(work)
    model = build_model_for_eval(arch, mode, target, device, None, clarity_tau=tau).eval()
    model.transcribe([np.zeros(48000, np.float32)] * 4, device, num_loops=loops)
    torch.cuda.synchronize()
    for condition in CONDITIONS:
        rows = suites[condition]
        count = 0

        def transcribe(wavs):
            nonlocal count
            text = model.transcribe(wavs, device, num_loops=loops)
            if len(text) != len(wavs):
                raise ValueError("Batch lost a prediction")
            count += len(text)
            if count % 480 == 0 or count == N:
                print(condition, count, flush=True)
            return text

        manifest, duration, elapsed = run_dist_wav_list_eval(transcribe, rows, device, 0, 1, batch_size=48)
        if len(manifest) != N or any(r["text"] != m["text"] for r, m in zip(rows, manifest)):
            raise ValueError("Incomplete evaluation")
        score = score_manifest(manifest, language="en", num_workers=4)
        edits, words = compute_utterance_edits(manifest)
        wer = 100 * int(edits.sum()) / int(words.sum())
        if len(words) != N or abs(wer - float(score["wer"])) > .0051:
            raise ValueError(f"Check normalization: {len(words)} {wer} {score['wer']}")
        np.savez(work / f"{variant}-{condition}.npz", edits=edits, words=words,
                 rtfx=duration / elapsed, digest=digest(rows))
        print(f"{variant} {condition}: {wer:.4f}% WER", flush=True)


def summarize(work, output):
    specs = get_model_pair_specs()["distil_whisper"]
    base, adapted = specs["base"], specs["ours"]
    with Path(adapted[2]).open("rb") as f:
        checkpoint_sha = hashlib.file_digest(f, "sha256").hexdigest()
    ref = Path(CACHE_DIR) / ("models--" + base[2].replace("/", "--")) / "refs/main"
    report = dict(original=base[2], revision=ref.read_text().strip(), checkpoint=Path(adapted[2]).name,
                  checkpoint_sha256=checkpoint_sha, passes=adapted[3], threshold=adapted[4], batch=48,
                  torch=str(torch.__version__), conditions={})
    for condition in CONDITIONS:
        a, b = [np.load(work / f"{v}-{condition}.npz") for v in ("base", "ours")]
        if a["digest"] != b["digest"] or not np.array_equal(a["words"], b["words"]) or len(a["words"]) != N:
            raise ValueError("Incompatible paired evaluations")
        entry = dict(audio_text_sha256=str(a["digest"]), num_utts=N, words=int(a["words"].sum()))
        for name, d in (("base", a), ("ours", b)):
            edits = int(d["edits"].sum())
            entry[name] = dict(edits=edits, wer=100 * edits / entry["words"], rtfx=float(d["rtfx"]))
        entry["delta_wer"] = entry["ours"]["wer"] - entry["base"]["wer"]
        entry["bootstrap"] = _paired_boot(a["edits"], b["edits"], a["words"])
        report["conditions"][condition] = entry
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "base", "ours", "summarize"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--output", type=Path, default=Path("distil.json"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.work)
    elif args.action == "summarize":
        summarize(args.work, args.output)
    else:
        run(args.work, args.action)
