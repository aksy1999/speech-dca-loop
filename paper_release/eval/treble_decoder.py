"""Isolate the effect of allowing the V9 decoder's second pass at 5 dB."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from paper_release.eval.treble_paired import (
    CACHE_DIR, CKPT_DIR, N, _paired_boot, compute_utterance_edits, digest, load,
    run_dist_wav_list_eval, score_manifest,
)
from paper_release.eval.treble_states import FILES, STAGE1
from paper_release.models.cohere_v9_hollow_biloop import CohereV9FullModel


def evaluate(work):
    torch.manual_seed(3830)
    device = torch.device("cuda:0")
    rows = load(work)["treble10_snr5db"]
    model = CohereV9FullModel.from_v9_checkpoint(
        str(CKPT_DIR / FILES["paper"]), cache_dir=str(CACHE_DIR), device=device,
        stage1_override=str(CKPT_DIR / STAGE1))
    model.h_cfg.word_margin_tau = 0.05
    model.h_cfg.word_nll_tau = 0.28
    report = dict(checkpoint=FILES["paper"], encoder=STAGE1, batch=64, num_utts=N, snr_db=5,
                  audio_text_sha256=digest(rows))
    edits = []
    for passes in (1, 2):
        def decode(wavs):
            pred = model.transcribe(wavs, device, num_loops=passes)
            if len(pred) != len(wavs):
                raise ValueError("Missing prediction")
            return pred

        decode([np.zeros(48000, np.float32)] * 4)
        manifest, _, _ = run_dist_wav_list_eval(decode, rows, device, 0, 1, batch_size=64)
        score = score_manifest(manifest, language="en", num_workers=4)
        e, words = compute_utterance_edits(manifest)
        wer = 100 * int(e.sum()) / int(words.sum())
        if (len(words) != N or abs(wer - float(score["wer"])) > .0051
                or any(r["text"] != m["text"] for r, m in zip(rows, manifest, strict=True))):
            raise ValueError("Inconsistent scoring")
        report[f"passes_{passes}"] = dict(wer=wer, edits=int(e.sum()), words=int(words.sum()))
        print(passes, report[f"passes_{passes}"], flush=True)
        edits.append(e)
    report["bootstrap"] = _paired_boot(*edits, words)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.work), indent=2, allow_nan=False) + "\n")
