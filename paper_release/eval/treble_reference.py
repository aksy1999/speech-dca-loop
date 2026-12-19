"""Build acoustic targets and estimate character times only on the unmodified room recordings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
import torch
import torchaudio

from paper_release.eval.probe_alignment import ALIGNER, align, transcript
from paper_release.eval.treble_paired import CACHE_DIR, CONDITIONS, N, digest, load
from paper_release.eval.treble_states import chunks


def metadata(rows):
    table = []
    for i in range(2):
        path = hf_hub_download("treble-technologies/Treble10-Speech", f"data/speech_mono-{i:05d}-of-00002.parquet",
                               repo_type="dataset", cache_dir=CACHE_DIR)
        table.extend(pq.read_table(path, columns=["filename", "librispeech_file", "librispeech_split"]).to_pylist())
    if len(set(r["librispeech_file"] for r in table)) != N:
        raise ValueError("Expected distinct underlying recordings")
    for row, r in zip(rows, table, strict=True):
        if r["filename"] != row["audio_filepath"]:
            raise ValueError("Speaker metadata is in the wrong order")
    return [(r["librispeech_split"], Path(r["librispeech_file"]).stem.split("-")[0]) for r in table]


def reference(work, workers):
    torch.set_num_threads(1)
    suites = load(work)
    rows = suites["treble10_farfield"]
    parts = chunks(rows)
    speakers = metadata(rows)
    spec = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160,
                                               n_mels=80, mel_scale="slaney", norm="slaney")
    bundle = getattr(torchaudio.pipelines, ALIGNER)
    model = bundle.get_model().eval()
    timings = []
    labels = bundle.get_labels()

    @torch.inference_mode()
    def align_one(row):
        x = torch.from_numpy(row["wav"])
        text = transcript(row["text"])
        logits, _ = model(x[None])
        times = align(logits[0].log_softmax(-1), text, labels)
        return text, times, len(x)

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for i, timing in enumerate(pool.map(align_one, rows), start=1):
            timings.append(timing)
            if i % 250 == 0 or i == len(rows):
                print("Aligned", i, flush=True)
    spectra = [spec(torch.from_numpy(rows[i]["wav"][a:b])).clamp_min(1e-10).log() for i, a, b in parts]
    torch.save(dict(timings=timings, spectra=spectra, parts=parts, speakers=speakers,
                    digests={key: digest(suites[key]) for key in CONDITIONS}), work / "reference.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    reference(args.work, args.workers)
