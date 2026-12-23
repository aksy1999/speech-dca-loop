"""Restore the matched paper inputs from pinned private archives. No uploads.

From the project root:
  python3 reproduction/restore.py --models whisper --dry-run
  python3 reproduction/restore.py --models all --controls --musan --trust-archives
  python3 reproduction/restore.py --dev --local ARCHIVE_ROOT --trust-archives
  python3 reproduction/restore.py --train --supplement DIR --trust-archives

Use only with authorized, trusted archives, code and a dedicated HF_HOME.
These PyTorch pickles can execute code. SHA-256 verifies the compressed bytes
against restore.json; it does not make an untrusted publisher safe. Hub mode
uses normal Hugging Face authentication. Keep caches and restored files private.
Use HF_HUB_OFFLINE=1 for subsequent evaluation with the pinned stock models.
"""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

if __package__:
    from .matched_rtfx import CONTROLS, MODELS, STAGE1
else:
    from matched_rtfx import CONTROLS, MODELS, STAGE1


PINS = json.loads(Path(__file__).with_suffix(".json").read_text())
BASES = PINS["bases"]
SUPPLEMENT = PINS["supplement"]
HUB = {name: repo for repo in PINS["archives"] for name in repo["sha256"]}
POOL_SIZE = 382105


def checkpoints(alias, controls):
    names = [f"best_{MODELS[alias][2]}.pt"]
    if alias == "cohere":
        names.append(STAGE1)
    if controls and alias in CONTROLS:
        names.extend(f"best_{CONTROLS[alias]}_{mode}.pt"
                     for mode in ("data_only", "vanilla_dca_loop"))
    return [f"checkpoints_delta/{name}.delta.zst" for name in names]


def inputs(args):
    for alias in args.models:
        yield from checkpoints(alias, args.controls)
    for name in HUB:
        if not name.startswith("noise_and_eval/"):
            continue
        if name.endswith(".flac.zst"):
            if args.dev:
                yield name
        elif args.noise or (args.musan and name.endswith("/musan_1000_cache.pt.zst")):
            yield name
    if args.train:
        yield from sorted(name for name in (*HUB, *SUPPLEMENT)
                          if name.startswith(("audio_pool_flac/", "manifests/", "layouts/")))


def local_inputs(names, args):
    """Check all required local inputs before any download, including mixed-mode runs."""
    paths = {}
    missing = []
    for name in names:
        root = args.local
        if name in SUPPLEMENT:
            root = args.supplement or root
            if not root:
                missing.append(name)
                continue
        if root:
            path = root / name
            if name.startswith("layouts/") and not path.is_file():
                path = root / "manifests" / path.name  # Also accept a merged archive tree.
            if not path.is_file():
                missing.append(name)
            paths[name] = path
    if missing:
        hint = (" Training needs local-only audio parts 017–019 and four rank layouts "
                "under --supplement DIR (or --local DIR); they are not on the Hub."
                if SUPPLEMENT.keys() & set(missing) else "")
        raise FileNotFoundError("Missing local inputs." + hint + "\n  " + "\n  ".join(missing))
    return paths


@contextmanager
def new_file(dest):
    """Publish only completed files; never replace existing checkpoints or cache refs."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        yield tmp
        tmp.flush()
        os.link(tmp.name, dest)


def skip_existing(dest, resume):
    if not dest.exists():
        return False
    if not resume or not dest.is_file() or dest.is_symlink():
        raise FileExistsError(f"{dest} already exists; choose a fresh --out or --resume trusted outputs")
    print("Reusing trusted output", dest, flush=True)
    return True


def decompress(name, args, output):
    if name in args.paths:
        path = args.paths[name]
    else:
        from huggingface_hub import hf_hub_download

        repo = HUB[name]
        path = Path(hf_hub_download(repo_id=repo["repo_id"], repo_type=repo["repo_type"],
                                    revision=repo["revision"], filename=name, cache_dir=args.cache))
    expected = SUPPLEMENT[name] if name in SUPPLEMENT else HUB[name]["sha256"][name]
    # Feed zstd exactly the bytes we hashed, even if a local file or cache link changes.
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {name}; refusing to decompress or load")
    subprocess.run(["zstd", "-qdc"], input=data, stdout=output, check=True)


def load(name, args):
    import torch

    with tempfile.TemporaryFile(dir=args.out) as tmp:
        decompress(name, args, tmp)
        tmp.seek(0)
        return torch.load(tmp, map_location="cpu", weights_only=False)


def save(obj, dest):
    import torch

    with new_file(dest) as tmp:
        torch.save(obj, tmp)
    print("Restored", dest, flush=True)


def stock_snapshot(model_id, args):
    from huggingface_hub import snapshot_download

    revision = BASES[model_id]
    # The release evaluator uses unversioned HF calls and records refs/main.
    # A download by commit alone does not populate this ref in a fresh cache.
    ref = args.cache / ("models--" + model_id.replace("/", "--")) / "refs/main"
    if ref.exists() and ref.read_text().strip() != revision:
        raise ValueError(f"Different cached revision of {model_id}; use a fresh HF_HOME")
    snapshot = Path(snapshot_download(
        model_id, revision=revision, cache_dir=args.cache, local_files_only=bool(args.local),
        allow_patterns=["*.json", "*.txt", "*.model", "*.tiktoken", "*.jinja", "*.safetensors"],
    ))
    if not (snapshot / "config.json").is_file() or not any(snapshot.glob("*.safetensors")):
        raise ValueError(f"Incomplete stock model cache for {model_id} at {revision}")
    if not ref.exists():
        with new_file(ref) as tmp:
            tmp.write(revision.encode())
    return snapshot


def base_weights(alias, cache):
    import torch
    from transformers import (ParakeetForTDT, Qwen3ASRForConditionalGeneration,
                              WhisperForConditionalGeneration)

    arch, model_id, *_ = MODELS[alias]
    cls = {
        "whisper": WhisperForConditionalGeneration,
        "parakeet_tdt": ParakeetForTDT,
        "qwen_asr": Qwen3ASRForConditionalGeneration,
        "qwen_v2": Qwen3ASRForConditionalGeneration,
    }[arch]
    options = {} if arch == "whisper" else {"use_kernels": False}
    model = cls.from_pretrained(model_id, cache_dir=cache, revision=BASES[model_id],
                                local_files_only=True, use_safetensors=True, dtype=torch.bfloat16, **options)
    return {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}


def decode_checkpoint(pack, weights):
    if pack["format"] == "raw_ckpt":
        return pack["payload"]
    if pack["format"] != "lossless_xor_delta_v1":
        raise ValueError("Unexpected checkpoint format")
    import torch

    def reference(key, tag):
        tensor = weights[key.removeprefix(pack["prefix"])]
        return tensor if tag == "bf16" else tensor.float()

    state = dict(pack["kept"])
    for key, tag in pack["unchanged"]:
        state[key] = reference(key, tag)
    for key, (diff, tag) in pack["xor_deltas"].items():
        base = reference(key, tag)
        raw = torch.bitwise_xor(diff, base.reshape(-1).view(torch.uint8))
        state[key] = raw.view(base.dtype).reshape(base.shape)
    return {**pack["meta"], "state_dict": state} if pack["has_wrapper"] else state


def restore_model(alias, args):
    model_id = MODELS[alias][1]
    stock_snapshot(model_id, args)
    weights = None
    for name in checkpoints(alias, args.controls):
        dest = args.out / Path(name).name.removesuffix(".delta.zst")
        if skip_existing(dest, args.resume):
            continue
        pack = load(name, args)
        if pack["format"] == "lossless_xor_delta_v1":
            if pack["base_model_id"] != model_id:
                raise ValueError(f"Wrong base model in {name}")
            if weights is None and (pack["unchanged"] or pack["xor_deltas"]):
                weights = base_weights(alias, args.cache)
        save(decode_checkpoint(pack, weights), dest)
        del pack


def pcm16(raw):
    import soundfile as sf

    samples, rate = sf.read(io.BytesIO(raw), dtype="int16")
    if rate != 16000:
        raise ValueError(f"Expected 16 kHz audio, got {rate} Hz")
    return samples


def restore_bank(name, args):
    dest = args.out / Path(name).name.removesuffix(".zst").removesuffix(".flac")
    if skip_existing(dest, args.resume):
        return
    if name.endswith(".flac.zst"):
        dev = load(name, args)
        dev["splits"] = dev.pop("splits_flac")
        for split in dev["splits"].values():
            for item in split:
                item["pcm16"] = pcm16(item.pop("pcm16_flac"))
        save(dev, dest)
    else:
        with new_file(dest) as tmp:
            decompress(name, args, tmp)
        print("Restored", dest, flush=True)


def restore_training(names, args):
    # Keep the shared FLAC pool on disk instead of holding all 21 parts in RAM.
    index = {}
    with tempfile.TemporaryFile(dir=args.out) as pool:
        for name in names:
            if name.startswith("audio_pool_flac/"):
                print("Indexing", name, flush=True)
                for key, (_, raw) in load(name, args).items():
                    index[key] = (pool.tell(), len(raw))
                    pool.write(raw)
        if len(index) != POOL_SIZE:
            raise ValueError(f"Expected {POOL_SIZE} unique training clips, got {len(index)}")
        for name in names:
            if not name.startswith(("manifests/", "layouts/")):
                continue
            manifest = load(name, args)
            corpus = Path(name).name.removesuffix("_manifest.pt.zst")
            if manifest["corpus"] != corpus or (args.out / corpus).is_symlink():
                raise ValueError(f"Invalid corpus for {name}")
            for shard, rows in manifest["shards"].items():
                if Path(shard).name != shard or not shard.endswith(".pt"):
                    raise ValueError(f"Invalid shard in {name}")
                dest = args.out / corpus / shard
                if skip_existing(dest, args.resume):
                    continue
                for row in rows:
                    offset, length = index[row.pop("_audio_sha1")]
                    pool.seek(offset)
                    raw = pool.read(length)
                    fmt = row.pop("_audio_fmt")
                    if fmt not in ("pcm16", "flac_bytes"):
                        raise ValueError(f"Invalid audio format in {name}")
                    row[fmt] = pcm16(raw) if fmt == "pcm16" else raw
                save(rows, dest)
                rows.clear()  # Release the reconstructed waveforms before the next rank.


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--models", nargs="+", choices=[*MODELS, "all"], default=[], metavar="ALIAS",
                        help="adapted model(s): " + ", ".join(MODELS) + " or all; includes Cohere stage 1")
    parser.add_argument("--controls", action="store_true", help="include matched LoRA and scalar controls")
    parser.add_argument("--noise", action="store_true", help="restore all three noise/reverb banks")
    parser.add_argument("--musan", action="store_true", help="restore just the noise bank needed for Treble10")
    parser.add_argument("--dev", action="store_true", help="restore both Dev-10 variants")
    parser.add_argument("--train", action="store_true", help="restore six corpora and four rank layouts")
    parser.add_argument("--supplement", type=Path, help="training root with audio_pool_flac/017–019 and layouts/")
    parser.add_argument("--local", type=Path, help="offline archive root with the paths shown by --dry-run; "
                                                   "pinned stock models must already be cached")
    parser.add_argument("--out", type=Path, default=Path("checkpoints"), help="output and scratch (checkpoints/)")
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("HF_HOME", "hf_cache")),
                        help="dedicated Hub cache (HF_HOME or hf_cache/)")
    parser.add_argument("--resume", action="store_true", help="skip existing outputs ONLY if trusted; not rechecked")
    parser.add_argument("--dry-run", action="store_true", help="list inputs without network, loads or writes")
    parser.add_argument("--trust-archives", action="store_true",
                        help="required to restore: accept private downloads and potentially executable pickles")
    args = parser.parse_args(argv)
    if not (args.models or args.noise or args.musan or args.dev or args.train):
        parser.error("choose --models, --noise, --musan, --dev and/or --train")
    if args.controls and not args.models:
        parser.error("--controls requires --models")
    args.models = list(MODELS) if "all" in args.models else list(dict.fromkeys(args.models))
    names = list(inputs(args))
    if args.dry_run:
        for alias in args.models:
            model_id = MODELS[alias][1]
            print("Stock:", model_id, BASES[model_id])
        for name in names:
            print("Local only:" if name in SUPPLEMENT else "Archive:", name)
        return
    if not args.trust_archives:
        parser.error("use --trust-archives only if you trust these executable PyTorch pickles")
    args.paths = local_inputs(names, args)
    if not shutil.which("zstd"):
        parser.error("install the zstd command-line utility before restoring")
    if args.local:
        os.environ["HF_HUB_OFFLINE"] = "1"
    args.out.mkdir(parents=True, exist_ok=True)
    for alias in args.models:
        restore_model(alias, args)
    for name in names:
        if name.startswith("noise_and_eval/"):
            restore_bank(name, args)
    if args.train:
        restore_training(names, args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Restore failed: {exc}") from exc
