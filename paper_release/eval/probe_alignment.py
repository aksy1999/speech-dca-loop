"""Independent character timings for the original layer study's development utterances."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from num2words import num2words
import torch
import torchaudio


DOMAINS = ("ami_cleaned", "urgent2024", "gigaspeech_cleaned",
           "librispeech_test_other", "monsoon_en_in", "voxpopuli_cleaned_aa")
DEV = Path("checkpoints/openasr_faithful_dev10_clean.pt")
ALIGNER = "WAV2VEC2_ASR_BASE_960H"


def transcript(text):
    text = unicodedata.normalize("NFKD", text.replace("’", "'")).encode("ascii", "ignore").decode()
    text = re.sub(r"(?<=\d),(?=\d)", "", text).replace("%", " percent ")
    text = re.sub(r"\d+(?:\.\d+)?", lambda m: " " + num2words(m[0]) + " ", text)
    return "|".join(re.findall(r"[A-Z]+(?:'[A-Z]+)*", text.upper()))


def sample(path=DEV):
    """Same ordered sample as the original experiment, split by recording, not frame."""
    splits = torch.load(path, map_location="cpu", weights_only=False)["splits"]
    rows = []
    for domain in DOMAINS:
        group = []
        for item in splits[domain][:65]:
            pcm = item["pcm16"]
            if not (24000 <= len(pcm) <= 288000 and len(item["text"].strip()) >= 8):
                continue
            group.append(dict(domain=domain, key=hashlib.sha256(pcm.tobytes()).hexdigest(),
                              wav=pcm.astype("float32") / 32768, text=transcript(item["text"])))
            if len(rows) + len(group) == 360:
                break
        # Sorting the waveform hashes gives a stable, label-independent split.
        test = {row["key"] for row in sorted(group, key=lambda r: r["key"])[:round(len(group) / 4)]}
        for row in group:
            row["test"] = row["key"] in test
        rows.extend(group)
        if len(rows) == 360:
            break
    if len(rows) != 360 or len({row["key"] for row in rows}) != len(rows):
        raise ValueError("Expected 360 distinct waveforms in the original dev sample")
    return rows


def align(log_probs, text, labels):
    """Return one center (in 16 kHz samples) per letter; no labels for CTC blanks."""
    ids = [labels.index(c) for c in text]
    if not ids or len(ids) + sum(a == b for a, b in zip(ids, ids[1:])) > len(log_probs):
        raise ValueError("Transcript cannot be aligned to the audio")
    path, scores = torchaudio.functional.forced_align(
        log_probs[None], torch.tensor([ids], dtype=torch.int32), blank=0
    )
    spans = torchaudio.functional.merge_tokens(path[0], scores[0], blank=0)
    if [s.token for s in spans] != ids:
        raise ValueError("Alignment did not preserve the reference sequence")
    # Wav2Vec2's feature extractor has a 400-sample receptive field and 320-sample stride.
    return [200 + 160 * (s.start + s.end - 1) for s, char in zip(spans, text) if char.isalpha()]


def identity(row):
    return hashlib.sha256((row["key"] + row["text"]).encode()).hexdigest()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path, help="Local timing cache (not part of the published results)")
    args = ap.parse_args()
    rows = sample()
    bundle = getattr(torchaudio.pipelines, ALIGNER)
    model = bundle.get_model().eval()
    labels = bundle.get_labels()
    timings = {}
    for i, row in enumerate(rows, 1):
        # The group-normalized aligner is sensitive to zero padding. Use one clip at a time.
        emission, _ = model(torch.from_numpy(row["wav"])[None])
        times = align(emission[0].log_softmax(-1), row["text"], labels)
        if not times or times[-1] >= len(row["wav"]):
            raise ValueError("Invalid character timing")
        timings[identity(row)] = times
        if i % 40 == 0:
            print(f"Aligned {i}/{len(rows)}", flush=True)
    args.output.write_text(json.dumps(dict(aligner=ALIGNER, timings=timings), sort_keys=True))


if __name__ == "__main__":
    main()
