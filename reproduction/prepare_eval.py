"""Prepare trusted local CPU waveform caches for matched_rtfx.py, one split at a time.

python -m reproduction.prepare_eval --cache /scratch/eval --treble /scratch/treble5.pt
python -m reproduction.prepare_eval --cache /scratch/eval --offline --data-root /data --split ami_cleaned

Inputs use the release layout: <data-root>/<org>__<dataset>/<Hub filename>.
Only missing inputs are downloaded, anonymously. Keep the cache private: like
matched_rtfx, resume loads Python objects from the given .pt files.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

EARNINGS = "earnings22_cleaned_aa_chunked"
TREBLE = "treble10_snr5db"
TREBLE_REPO = "treble-technologies/Treble10-Speech"
PARENT_REPO = "ArtificialAnalysis/Earnings22-Cleaned-AA"
CHUNK_REPO = PARENT_REPO + "-chunked"
REVISIONS = {
    # Release evaluation-inputs.json
    "hf-audio/open-asr-leaderboard": "de79e57adf9983993bcc72586d7313460825f5eb",
    TREBLE_REPO: "ecbe24d87ac4225e4da0cffa598c3cdd9a7a9de9",
    # Public Hub revisions for the three repositories outside that manifest
    "VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN": "bc1da7b42ef6e2853123c97bf6d22067e4802d11",
    PARENT_REPO: "5999936ee3d8d3cde160e3c65a8cc6ff5b7c5276",
    CHUNK_REPO: "27f7d0056d593231974a752ce03c1e965da69b3f",
}
JSONL_BLOBS = {
    PARENT_REPO: "5d5dc4ae28a09da6d3f8140b157402127f8ad6a7",
    CHUNK_REPO: "2d8c7985a3ffe52c306392a5e7359827f9b1b7f4",
}
MUSAN_SHA256 = "b37abb69960b9a2597c7f7cae909b60b6187c17b792f142e25173d9532b7638d"
TREBLE_SHA256 = "cde23440bbec85638596debcf78347aa6f4dc80cf97a86a1ff47635186e64069"


class Split(NamedTuple):
    # First three fields: analysis/matched_results.json, batch size 64.
    clips: int
    samples: int
    order_sha256: str
    # SHA-256 of concatenated lowercase file SHA-256 hex strings in path order
    # (Parquet shards, or Earnings WAVs), from the pinned Hub LFS metadata.
    files: int
    inputs_sha256: str


SPLITS = {
    "ami_cleaned": Split(7715, 459641445, "bc9dab474db0eff96b9d35204a78e959cf67dd5ca71e58d9c4616f1ad22a53e5",
                         3, "f3ac9186ec9b0f66af453be4045c926f54af9e10764db2d25c5da05ab1380904"),
    EARNINGS: Split(341, 110415002, "3befb87d20befd2dd697456ac1fcf635410fa0466b954aa8cb1b370b10370868",
                    341, "81b88555e518d6b61860cea0ec4aba01fae07b00d5ed849f86107cfc9e0e0ebd"),
    "gigaspeech_cleaned": Split(18757, 2024243136, "c298b1e15d164cef9bcbe21d59ebf240b25f5cbe2876b64fde2f1bdf488132b8",
                               8, "5eebe3c12e8bddcd13ec42d6597622d9c585fb0d467f448f0fee0b878962a853"),
    "spgispeech": Split(39341, 5760119992, "f7893d4a4d79917371af3f8b0c21c944e0e3f080b60dcaf5e6d3ebb0987979d7",
                        38, "e9eabf23aed3a2f17f3cde82bbb1fac73013e4579ac8f26cb6227e805cae7fbb"),
    "urgent2024": Split(1000, 110858277, "5a8d842f708cd5e38f73d34937fd2659744edd9ceb1ff16e862b6dddbcb69856",
                        1, "f191b94675f82283f7c4172ca1eb84530130ec48535a3c0cc6aa6fc15976b350"),
    "monsoon_en_in": Split(2102, 323961719, "c196a113f5fa7bd653dda7d6f747092cb333cd60c3f2924dd45f9b33711cdb72",
                           4, "f338e976801fe1ee9a70d658c14db3affbe3e8e387c7839ef53eed86324bc29d"),
    "voxpopuli_cleaned_aa": Split(628, 113958054, "cac22093655553ad3c1fda57588298d9444baded059f2362a4e4c30af7da6b37",
                                 1, "8d8a55aeec5c7b40714ce92cf1ebc5e8bd2c42623b02e3e6f6e0fe0d86a195e0"),
    "urgent2024_clean": Split(1000, 110858277, "5a8d842f708cd5e38f73d34937fd2659744edd9ceb1ff16e862b6dddbcb69856",
                              1, "a2e46b46e3e467405ccea882c3322f82bbc663aa0e4b6cc166d066436639e174"),
    "librispeech_test_clean": Split(2620, 311239690, "b69f6119f7e4f62dba6537e386ee4ee50e542b47b64d9924ceb86481e741317b",
                                   1, "b80fd94dd47782d360369b72e32cc73d5bfbff4199d13e200706dfc5ebb688bd"),
    "librispeech_test_other": Split(2939, 307673122, "2ed51547fb9754f8fe92aaecb1cae9b65f5c5cc9df71c725ff9a5e5bf7f85595",
                                   1, "63700c1c7a88a4c29ef6fde535157172039134ed78e7651962ad998a4ebf19f2"),
    TREBLE: Split(3085, 388949048, "8309d354cde04e3eedceccabe46251f7b48da59f8725f0431f77af33e5b9938b",
                  2, "7467f2bef956bafffadb94d276b3e8f774323e5a7bdc908f873b8e7eca475c92"),
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(repo, folder, names, offline):
    missing = [name for name in names if not (folder / name).is_file()]
    if missing and not offline:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=repo, repo_type="dataset", revision=REVISIONS[repo],
                          local_dir=str(folder), allow_patterns=missing, token=False)
    for name in missing:
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Missing {repo} input: {folder / name}")
    return [folder / name for name in names]


def check_files(key, paths):
    expected = SPLITS[key]
    hashes = "".join(sha256(p) for p in sorted(paths))
    if len(paths) != expected.files or hashlib.sha256(hashes.encode()).hexdigest() != expected.inputs_sha256:
        raise ValueError(f"{key}: inputs differ from the pinned revision; check the local files")


def earnings_inputs(root, offline):
    def manifest(repo, filename):
        folder = root / repo.replace("/", "__")
        path, = fetch(repo, folder, [filename], offline)
        # JSONL files are ordinary Git blobs, not LFS. Check before using any filenames.
        data = path.read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest() != JSONL_BLOBS[repo]:
            raise ValueError(f"{repo}: unexpected JSONL revision")
        return data

    manifest(PARENT_REPO, "earnings22_cleaned_aa_v1.jsonl")
    chunks = manifest(CHUNK_REPO, "earnings22_cleaned_aa_chunked_v1.jsonl")
    names = ["audio/" + json.loads(line)["file_name"] for line in chunks.splitlines() if line.strip()]
    check_files(EARNINGS, fetch(CHUNK_REPO, root / CHUNK_REPO.replace("/", "__"), names, offline))


def parquet_inputs(key, root, offline):
    if key == TREBLE:
        repo, folder, pattern = TREBLE_REPO, root / TREBLE_REPO.replace("/", "__"), "data/speech_mono-*.parquet"
    else:
        from paper_release.utils.hub_datasets import _HF_HUB_ALLOW_PATTERNS

        repo, subdir, (pattern,) = _HF_HUB_ALLOW_PATTERNS[key]
        folder = root / subdir
        # Monsoon's Hub ID changed; also accept a mirror under its new name.
        if not folder.exists() and (root / repo.replace("/", "__")).exists():
            folder = root / repo.replace("/", "__")
    n = SPLITS[key].files
    names = [pattern.replace("*", f"{i:05d}-of-{n:05d}") for i in range(n)]
    paths = fetch(repo, folder, names, offline)
    if sorted(folder.glob(pattern)) != paths:
        raise ValueError(f"{key}: unexpected shards in {folder}")
    check_files(key, paths)
    return folder, pattern


def build(key, root, offline, musan):
    if key == TREBLE:
        if sha256(musan) != MUSAN_SHA256:
            raise ValueError("Restore the paper's exact musan_1000_cache.pt")

        import torch
        from paper_release.eval import treble_paired

        folder, _ = parquet_inputs(key, root, offline)
        noise = torch.load(musan, map_location="cpu", weights_only=False)

        return treble_paired.treble_suites(noise, folder=folder)[TREBLE]

    from paper_release.utils.hub_datasets import load_full_test_split

    if key == EARNINGS:
        earnings_inputs(root, offline)
        kind, pattern = "chunked", str(root)
    else:
        folder, pattern = parquet_inputs(key, root, offline)
        kind, pattern = "parquet", str(Path(glob.escape(str(folder))) / pattern)
    return load_full_test_split(key, kind, pattern, rank=0, world_size=1, local_files_only=True)


def validate(key, rows):
    import numpy as np

    spec = SPLITS[key]
    if not isinstance(rows, list) or len(rows) != spec.clips:
        raise ValueError(f"{key}: expected a list of {spec.clips} clips")
    parents, lengths = {}, []
    for i, row in enumerate(rows):
        wav = row.get("wav")
        if (row.get("idx") != i or not isinstance(row.get("text"), str) or not row["text"].strip()
                or not isinstance(row.get("audio_filepath"), str) or not row["audio_filepath"]):
            raise ValueError(f"{key}: invalid metadata or index at row {i}")
        if (not isinstance(wav, np.ndarray) or wav.dtype != np.float32 or wav.ndim != 1
                or not len(wav) or not np.isfinite(wav).all()):
            raise ValueError(f"{key}: invalid audio at row {i}")
        lengths.append(len(wav))
        if key == EARNINGS:
            parent, chunk = row.get("parent_id"), row.get("chunk_index")
            if parent is None or type(chunk) is not int:
                raise ValueError(f"{key}: missing chunk metadata at row {i}")
            text, indices = parents.setdefault(parent, (row["text"], []))
            if row["text"] != text:
                raise ValueError(f"{key}: inconsistent parent transcript at row {i}")
            indices.append(chunk)
        elif "parent_id" in row or "chunk_index" in row:
            raise ValueError(f"{key}: unexpected chunk metadata at row {i}")
    if key == EARNINGS and (len(parents) != 6 or any(
            sorted(ids) != list(range(len(ids))) for _, ids in parents.values())):
        raise ValueError("Earnings22 requires six parents with contiguous zero-based chunk indices")
    if sum(lengths) != spec.samples:
        raise ValueError(f"{key}: expected {spec.samples} audio samples, got {sum(lengths)}")
    order = sorted(range(len(rows)), key=lengths.__getitem__)
    batches = [order[i:i + 64] for i in range(0, len(rows), 64)]
    if hashlib.sha256(json.dumps(batches).encode()).hexdigest() != spec.order_sha256:
        raise ValueError(f"{key}: batch order differs from the paper")
    if key == TREBLE:
        from paper_release.eval.treble_paired import digest

        if digest(rows) != TREBLE_SHA256:
            raise ValueError("Treble10 audio/text differs from the paper; check the release environment")


def prepare(key, target, args):
    import torch

    if target.exists() and not args.force:
        rows = torch.load(target, map_location="cpu", weights_only=False)
        validate(key, rows)
        print(f"Verified {target}", flush=True)
        return
    print(f"Preparing {key}", flush=True)
    rows = build(key, args.data_root, args.offline, args.musan)
    validate(key, rows)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        # Stream NumPy buffers: SPGISpeech alone has ~23 GB of float32 audio.
        torch.save(rows, tmp, pickle_protocol=5, _use_new_zipfile_serialization=False)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Wrote {target} ({len(rows)} clips)", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True, help="trusted output directory for --cache in matched_rtfx")
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("SPEECH_DCA_DATA_DIR") or ROOT / "data_cache"))
    parser.add_argument("--split", action="append", choices=SPLITS, help="repeatable; default: all ten OpenASR splits")
    parser.add_argument("--treble", type=Path, help="also write the 5 dB list here; --split treble10_snr5db for it alone")
    parser.add_argument("--musan", type=Path, default=ROOT / "checkpoints/musan_1000_cache.pt")
    parser.add_argument("--offline", action="store_true", help="require all raw inputs under --data-root")
    parser.add_argument("--force", action="store_true", help="rebuild selected outputs instead of validating and reusing")
    args = parser.parse_args(argv)
    keys = args.split or [k for k in SPLITS if k != TREBLE]
    if args.treble:
        keys.append(TREBLE)
    for key in dict.fromkeys(keys):
        target = (args.treble or Path("treble5.pt")) if key == TREBLE else args.cache / f"ws1_r0_{key}.pt"
        prepare(key, target, args)


if __name__ == "__main__":
    os.umask(0o077)
    main()
