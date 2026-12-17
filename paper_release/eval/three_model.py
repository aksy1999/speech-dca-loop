"""Fixed-weight placement experiments. Model selection uses Dev-7 only."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from torch import nn

from normalizer.eval_utils import align_manifests
from paper_release.utils.text_manifold import DEV_PUBLIC_7_KEYS


@contextmanager
def placement(model, variant):
    """Mask trained routes without changing the learned low-rank adapters."""
    whisper = hasattr(model, "enc_dca")
    prefix = "enc" if whisper else "audio"
    blocks = getattr(model, prefix + "_dca")
    depth = getattr(model.cfg, "n_" + prefix + "_layers")
    stride = max(2, depth // (8 if whisper else 6))
    keep = {
        "full": lambda i: True,
        "milestones": lambda i: (i + 1) % stride == 0 or i == depth - 1,
        "early": lambda i: i * 3 < depth,
        "middle": lambda i: depth <= i * 3 < 2 * depth,
        "late": lambda i: 2 * depth <= i * 3,
        "readout": lambda i: False,
        "off": lambda i: False,
    }
    base, _, flag = variant.partition(":")
    if flag not in ("", "encoder", "no_readout") or (flag == "encoder" and not whisper):
        raise ValueError(variant)
    attrs = {prefix + "_dca": nn.ModuleDict({k: v for k, v in blocks.items() if keep[base](int(k))})}
    if whisper and (base == "off" or flag == "encoder"):
        attrs["cross_kv_dca"] = None
    if base == "off" or flag == "no_readout":
        # Whisper must retain all eleven bands for any live cross-attention routes.
        if whisper:
            attrs["cross_kv_dca"] = None
        attrs[prefix + "_readout_dca"] = None
    original = {k: getattr(model, k) for k in attrs}
    try:
        for k, v in attrs.items():
            setattr(model, k, v)
        yield
    finally:
        for k, v in original.items():
            setattr(model, k, v)


def development(path, limit):
    splits = torch.load(path, map_location="cpu", weights_only=False)["splits"]
    out = {}
    for k in DEV_PUBLIC_7_KEYS:
        items = splits[k]
        if limit:
            items = random.Random(3830).sample(items, min(limit, len(items)))
        out[k] = sorted([(r["pcm16"].astype("float32") / 32768, r["text"]) for r in items],
                        key=lambda item: len(item[0]))
    return out


@torch.inference_mode()
def measure(model, dev, device, batch_size, loops):
    warm = next(iter(dev.values()))
    model.transcribe([x[0] for x in warm[:batch_size]], device, num_loops=loops)
    audio = wall = 0
    scores = {}
    for key, items in dev.items():
        manifest = []
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            wavs = [x[0] for x in batch]
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            hyps = model.transcribe(wavs, device, num_loops=loops)
            torch.cuda.synchronize(device)
            wall += time.perf_counter() - t0
            audio += sum(map(len, wavs)) / 16000
            for (_, ref), hyp in zip(batch, hyps, strict=True):
                manifest.append({"text": ref, "pred_text": hyp})
        s = align_manifests([manifest], "en", num_workers=1)[0]
        scores[key] = dict(wer=100 * s["err_rate"], n=len(items),
                           **{k: int(s[k]) for k in ("ins", "del", "sub", "ref_len")})
    return dict(dev7=sum(s["wer"] for s in scores.values()) / len(scores), rtfx=audio / wall,
                splits=scores, seconds=wall, audio=audio)


def load_v3(path, device):
    from paper_release.models.train_v3_transfer import CACHE_DIR, QwenASRCorticalV3, WhisperCorticalV3

    meta = torch.load(path, map_location="meta", weights_only=False, mmap=True)
    cls = {"whisper_v3": WhisperCorticalV3, "qwen_asr_v3": QwenASRCorticalV3}[meta["arch"]]
    model = cls.from_checkpoint(str(path), cache_dir=CACHE_DIR, device=device)
    return model.eval()


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def control(path, dev, device, batch, output):
    """Measure older decoder deliberation and the data-only warm starts on Dev-7."""
    from paper_release.models.train_v3_transfer import CACHE_DIR
    from paper_release.models.qwen_asr_v2 import QwenASRDeliberationSTSDCAV2
    from paper_release.models.whisper_v2 import WhisperDeliberationSTSDCAV2

    cls = WhisperDeliberationSTSDCAV2 if "thewhisper" in path.name else QwenASRDeliberationSTSDCAV2
    model = cls.from_checkpoint(str(path), cache_dir=CACHE_DIR, device=device).eval()
    report = dict(checkpoint=path.name, sha256=file_digest(path), batch=batch, runs=[])
    visits = [1, 2, 3] if "stage2" in path.name else [1]
    for k in visits:
        result = measure(model, dev, device, batch, k)
        report["runs"].append(dict(loops=k, **result))
        print(f"{path.name} x{k}: Dev-7 {result['dev7']:.4f}, RTFx {result['rtfx']:.1f}", flush=True)
        output.write_text(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--dev", type=Path, default=Path("checkpoints/openasr_faithful_dev10_clean.pt"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--v2-control", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda:0")
    dev = development(args.dev, args.limit)
    if args.v2_control:
        control(args.checkpoint, dev, device, args.batch, args.out)
        return
    model = load_v3(args.checkpoint, device)
    specs = ["full", "off", "milestones", "early", "middle", "late", "readout"]
    if hasattr(model, "enc_dca"):
        specs.extend(["full:encoder", "milestones:encoder", "full:no_readout"])
    report = dict(checkpoint=args.checkpoint.name, sha256=file_digest(args.checkpoint),
                  limit=args.limit, batch=args.batch, tau=model.cfg.clarity_gate_tau, runs=[])
    for spec, loops in [(s, 1) for s in specs] + [("full", 2)]:
        with placement(model, spec):
            result = measure(model, dev, device, args.batch, loops)
        report["runs"].append(dict(placement=spec, loops=loops, **result))
        args.out.write_text(json.dumps(report, indent=2))
        print(f"{spec} x{loops}: Dev-7 {result['dev7']:.4f}, RTFx {result['rtfx']:.1f}", flush=True)


if __name__ == "__main__":
    main()
