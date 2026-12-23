"""Run the remaining robustness conditions with the frozen Public-10 selections.

The unmodified LibriSpeech and 5 dB Treble10 columns come directly from the
matched timing run, so we do not decode or time those a second time.
"""
import argparse
import json
import os
from pathlib import Path

from .matched_rtfx import BATCH, MODELS, SELECTED, batches, check_exclusive, models, write_atomic
from .prepare_eval import MUSAN_SHA256, sha256


HASHES = {
    "ls_other_codec_8khz": "6601ccc135427b06a914d2a01f3c55661c5658f1575b1ac8fa8214b15fa4e791",
    "ls_other_snr5db": "b89116651739c1f5eff00e5df8d4a80a7d337633bb77ba764851f3636ae88a74",
    "treble10_farfield": "35092a77cf834bdf46bc4473879cbb15e714565b7c36c5a34382a69cab5e1d6d",
    "treble10_snr10db": "633c48d0ce3f7855378133189aa31cbe30bb04e42f99fa6b11cbe0a53a0975f9",
}
NARROW = "ls_other_codec_5khz"
FIVE_KHZ_MODELS = {"whisper", "parakeet", "qwen", "cohere", "oruk"}


def prepare(args):
    import torch
    from paper_release.eval.eval_clean_gt_and_treble_robustness import (
        _add_deterministic_snr_noise, _degrade_codec, treble_suites,
    )
    from paper_release.eval.treble_paired import digest

    musan = args.weights / "musan_1000_cache.pt"
    if sha256(musan) != MUSAN_SHA256:
        raise ValueError("Expected the original MUSAN noise bank")
    bank = torch.load(musan, map_location="cpu", weights_only=False)
    original = torch.load(args.libri, map_location="cpu", weights_only=False)
    if not bank or len(original) != 2939:
        raise ValueError("Expected the original noise bank and LibriSpeech test-other")
    rooms = treble_suites(bank)
    args.audio.mkdir(parents=True, exist_ok=True)
    for key in [*HASHES, NARROW]:
        if key in rooms:
            rows = rooms[key]
        elif key == "ls_other_snr5db":
            rows = [dict(r, wav=_add_deterministic_snr_noise(r["wav"], bank, 5., i))
                    for i, r in enumerate(original)]
        else:
            sr, cutoff = (5000, 2350.) if key == NARROW else (8000, 3600.)
            rows = [dict(r, wav=_degrade_codec(r["wav"], sr, cutoff)) for r in original]
        fingerprint = digest(rows)
        if key in HASHES and fingerprint != HASHES[key]:
            raise ValueError(f"Original recording order or audio changed: {key}")
        print(key, len(rows), fingerprint, flush=True)
        torch.save(rows, args.audio / (key + ".pt"))


def evaluate(args):
    import torch
    from normalizer.eval_utils import align_manifests
    from paper_release.eval.treble_paired import digest

    check_exclusive()
    torch.manual_seed(3830)
    device = torch.device("cuda:0")
    name = args.name
    work = args.out / name
    settings = json.loads((work / "summary.json").read_bytes())["settings"]
    if (settings["model"], settings["batch"], settings["selected"]) != (name, BATCH, SELECTED[name]):
        raise ValueError("Not the expected checkpoint and batch settings")
    group = models(name, args.weights, device)
    keys = list(HASHES)
    if name in FIVE_KHZ_MODELS:
        keys.append(NARROW)
    records = {}
    for key in keys:
        check_exclusive()
        rows = torch.load(args.audio / (key + ".pt"), map_location="cpu", weights_only=False)
        fingerprint = digest(rows)
        if key in HASHES and fingerprint != HASHES[key]:
            raise ValueError(f"Unmatched audio: {key}")
        libri = key.startswith("ls_")
        indices = batches(rows, 2939 if libri else 3085)
        modes = ("original", SELECTED[name])
        outputs = {m: [None] * len(rows) for m in modes}
        with torch.inference_mode():
            for i, ids in enumerate(indices):
                if i % 8 == 0:
                    check_exclusive()
                wavs = [rows[j]["wav"] for j in ids]
                for mode in modes:
                    model, passes = group[mode]
                    texts = model.transcribe(wavs, device, num_loops=passes)
                    for j, text in zip(ids, texts, strict=True):
                        outputs[mode][j] = text
        manifests = [[dict(text=r["text"], pred_text=t) for r, t in zip(rows, outputs[m], strict=True)]
                     for m in modes]
        scores = align_manifests(manifests, language="en", num_workers=4)
        result = {"audio_text_sha256": fingerprint, "clips": len(rows)}
        for mode, score in zip(modes, scores, strict=True):
            if score["ref_len"] != (52841 if libri else 58889):
                raise ValueError(f"Unexpected reference count: {key}")
            result[mode] = dict(words=score["ref_len"], edits=score["total"], wer=100 * score["err_rate"])
        print(name, key, [round(result[m]["wer"], 2) for m in modes], flush=True)
        records[key] = result
        del rows
    check_exclusive()
    write_atomic(work / "conditions.json", dict(settings=settings, sets=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("checkpoints"))
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--libri", type=Path, help="Prepare the suites using the original test-other cache")
    mode.add_argument("--name", choices=MODELS)
    args = parser.parse_args()
    os.umask(0o077)
    (prepare if args.libri else evaluate)(args)
