"""Fixed-weight placement experiments. Model selection uses Dev-7 only."""

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn

from normalizer.eval_utils import align_manifests
from paper_release.utils.text_manifold import DEV_PUBLIC_7_KEYS
from paper_release.utils.hub_datasets import validate_predictions


# Existing two-pass checkpoints, not a re-fit on the new training index.
REFERENCES = {
    "TheStageAI/thewhisper-large-v3-turbo": ("best_v3_stageai_all_dca_s101_full_cdr_ppc.pt", 0.24, 64),
    "Musci-research/Musci-ASR-qwen-1019-hf": ("best_v3_musci2b_all_dca_s101_full_cdr_ppc.pt", 0.62, 48),
    "oruk/oruk-fourier-2b": ("best_oruk_fourier_2b_stage2.pt", 0.25, 48),
}


@contextmanager
def placement(model, variant, *, loop_mix=None, tied=False):
    """Mask trained routes temporarily. Tied refinement reuses first-pass projections."""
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
    if tied:
        if model.training:
            raise ValueError("Tied refinement is an inference-only ablation")
        # Keep feedback, the common adapters, DCA and exit blend unchanged.
        attrs["apex_loop_lora" if whisper else "apex_audio_lora"] = None
    original = {k: getattr(model, k) for k in attrs}
    if loop_mix is not None:
        if not 0 < loop_mix < 1:
            raise ValueError("Loop mix must be strictly between zero and one")
        logit = model.ppc_head.halpern_logit
        saved = logit.detach().clone()
    try:
        for k, v in attrs.items():
            setattr(model, k, v)
        if loop_mix is not None:
            with torch.no_grad():
                logit.fill_(math.log(loop_mix / (1 - loop_mix)))
        yield
    finally:
        if loop_mix is not None:
            with torch.no_grad():
                logit.copy_(saved)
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
def measure(model, dev, device, batch_size, loops, observations=None):
    warm = next(iter(dev.values()))
    model.transcribe([x[0] for x in warm[:batch_size]], device, num_loops=loops)
    if observations is not None:
        observations.clear()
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
            validate_predictions(hyps, len(batch))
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


def pick(runs, speed_floor):
    """Minimize WER among qualifying routes, else show the fastest available."""
    if not runs or not all(math.isfinite(r["dev7"]) and r["rtfx"] > 0 for r in runs):
        raise ValueError("Invalid development results")
    qualifying = [r for r in runs if r["rtfx"] >= speed_floor]
    if not qualifying:
        return min(runs, key=lambda r: (-r["rtfx"], r["dev7"]))
    return min(qualifying, key=lambda r: (r["dev7"], -r["rtfx"]))


def trial(model, dev, device, batch, layout, loops, tau, loop_mix=None, *, tied=False):
    old_tau = model.cfg.clarity_gate_tau
    observed = []
    try:
        model.cfg.clarity_gate_tau = tau
        if loops == 2:
            model.ppc_head.uncertainty_observer = observed.append
        with placement(model, layout, loop_mix=loop_mix, tied=tied):
            result = measure(model, dev, device, batch, loops, observed)
    finally:
        model.cfg.clarity_gate_tau = old_tau
        model.ppc_head.uncertainty_observer = None
    if loops == 2:
        if not observed:
            raise ValueError("No loop decisions were recorded")
        u = torch.cat(observed).float().cpu()
        result.update(decisions=len(u), refined=int((u >= tau).sum()),
                      thresholds=torch.quantile(u, torch.tensor([0.5, 0.85])).tolist())
    print(f"{layout} x{loops}, tau={tau:.5f}, mix={loop_mix}, tied={tied}: "
          f"Dev-7 {result['dev7']:.4f}, RTFx {result['rtfx']:.1f}", flush=True)
    return dict(placement=layout, loops=loops, tau=tau, loop_mix=loop_mix, tied=tied, **result)


def save(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def select(model, reference, report, args, device):
    # First screen every placement with and without a second encoder pass.
    dev = development(args.dev, args.limit)
    layouts = ["full", "milestones", "early", "middle", "late", "readout", "full:no_readout"]
    if hasattr(model, "enc_dca"):
        layouts.extend(f"{s}:encoder" for s in layouts[:6])
    report["runs"] = [trial(model, dev, device, args.batch, "off", 1, 0.0)]
    for layout in layouts:
        for k in (1, 2):
            report["runs"].append(trial(model, dev, device, args.batch, layout, k, 0.0))
            save(args.out, report)

    # Retest the best one- and two-pass layouts on *all* development rows.
    # Calibrate two additional gates from their own Dev-7 uncertainty quantiles.
    one = [r for r in report["runs"] if r["loops"] == 1 and r["placement"] != "off"]
    two = [r for r in report["runs"] if r["loops"] == 2]
    finalists = [pick(one, 0)["placement"], pick(two, 0)["placement"]]
    if finalists[0] == finalists[1]:
        remaining = [r for r in two if r["placement"] != finalists[0]]
        finalists[1] = pick(remaining, 0.9 * max(r["rtfx"] for r in remaining))["placement"]

    dev = development(args.dev, 0)
    batch = report["matched_batch"]
    baseline = measure(reference, dev, device, batch, 2)
    floor = 0.90 * baseline["rtfx"]
    report.update(reference_dev=baseline, speed_floor=floor, finalists=[])
    for layout in finalists:
        gates = next(r["thresholds"] for r in two if r["placement"] == layout)
        for k, tau in [(1, 0.0)] + [(2, t) for t in sorted({0.0, *gates})]:
            report["finalists"].append(trial(model, dev, device, batch, layout, k, tau))
            save(args.out, report)
        # Is the learned interpolation too conservative or too aggressive?
        # Change only the contribution of the second pass, at fixed routing cost.
        gated = [r for r in report["finalists"] if r["placement"] == layout and r["loops"] == 2 and r["refined"]]
        best_tau = pick(gated, floor)["tau"]
        for mix in (0.2, 0.85):
            report["finalists"].append(trial(model, dev, device, batch, layout, 2, best_tau, mix))
            save(args.out, report)
        # Isolate the extra pass-specific projections for the same audio.
        # Compare both always-on and gated refinement even if their WERs worsen.
        for tau in sorted({0.0, best_tau, max(gates)}):
            report["finalists"].append(trial(model, dev, device, batch, layout, 2, tau, tied=True))
            save(args.out, report)
    # Keep the two-pass experiment primary even if one pass or the reference wins.
    winner = pick([r for r in report["finalists"] if r["loops"] == 2 and r["refined"]], floor)
    report["locked"] = {k: winner[k] for k in ("placement", "tau", "loops", "loop_mix", "tied", "dev7", "rtfx")}
    report["locked"]["meets_speed_floor"] = winner["rtfx"] >= floor
    save(args.out, report)
    print("Locked on development data:", report["locked"], flush=True)


def public_scores(model, device, batch, loops):
    from paper_release.eval.evaluate_openasr_pdf_table import evaluate_full_openasr_v2

    results = evaluate_full_openasr_v2(model, device, 0, 1, loop_list=loops, batch_size=batch, public7_only=True)
    for res in results.values():
        totals = res["public_7_totals"]
        if (totals["num_utts"], totals["num_recordings"]) != (69884, 69549):
            raise ValueError(f"Unexpected Public-7 coverage: {totals}")
    return results


def experiment(args, device):
    from paper_release.eval.evaluate_openasr_pdf_table import load_evaluation_checkpoint, set_clarity_tau

    model = load_v3(args.checkpoint, device)
    if not getattr(model, "acoustic_routes", False):
        raise ValueError("Expected a trained acoustic-routes checkpoint")
    name, tau, batch = REFERENCES[model.cfg.base_model_id]
    path = args.checkpoint.with_name(name)
    arch = "qwen_asr_v2" if "stage2" in name else ("whisper_v3" if hasattr(model, "enc_dca") else "qwen_asr_v3")
    reference = load_evaluation_checkpoint(arch, str(path), device, None).eval()
    set_clarity_tau(reference, tau)
    identity = dict(checkpoint=args.checkpoint.name, sha256=file_digest(args.checkpoint),
                    reference=name, reference_sha256=file_digest(path), reference_tau=tau,
                    dev_sha256=file_digest(args.dev), matched_batch=batch, limit=args.limit, batch=args.batch)
    if args.out.exists():
        report = json.loads(args.out.read_text())
        if any(report.get(k) != v for k, v in identity.items()):
            raise ValueError("The saved experiment and current inputs differ")
    else:
        report = identity
    if "locked" not in report:
        if not args.select:
            raise ValueError("Lock a development configuration with --select first")
        select(model, reference, report, args, device)
    if not args.public7:
        return
    # No test transcript or WER is read by select(). Never unlock on resume.
    lock = report["locked"]
    output = args.out.with_name(args.out.stem + "_public7.json")
    key = file_digest(args.out)
    scores = json.loads(output.read_text()) if output.exists() else dict(lock_sha256=key)
    if scores["lock_sha256"] != key:
        raise ValueError("The development lock changed")
    if "reference" not in scores:
        scores["reference"] = public_scores(reference, device, batch, [2])
        save(output, scores)
    del reference
    gc.collect()
    torch.cuda.empty_cache()
    model.cfg.clarity_gate_tau = lock["tau"]
    if "candidate" not in scores:
        with placement(model, lock["placement"], loop_mix=lock["loop_mix"], tied=lock["tied"]):
            scores["candidate"] = public_scores(model, device, batch, [1, 2])
        save(output, scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--dev", type=Path, default=Path("checkpoints/openasr_faithful_dev10_clean.pt"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--v2-control", action="store_true")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--public7", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda:0")
    if args.select or args.public7:
        if args.v2_control or args.limit < 1 or args.batch < 1:
            ap.error("Selection requires a V3 candidate and positive batch and sample sizes")
        experiment(args, device)
        return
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
