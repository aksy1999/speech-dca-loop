"""Matched acoustic and character probes on disjoint development recordings."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio

from paper_release.eval.probe_alignment import ALIGNER, DOMAINS, identity, sample


PENALTIES = (0.01, 0.1, 1.0, 10.0)
TARGETS = ("high_minus_low", "frame_change", "mid_minus_outer", "relative_energy")


def acoustic_targets(mel, frames):
    """Use the four original spectral summaries, pooling only real frames of each clip."""
    lo, mid1, mid2, hi = mel.chunk(4)
    energy = mel.mean(0)
    quantities = torch.stack((
        (mid2 + hi - lo - mid1).mean(0) / 2,
        F.pad(mel.diff().abs().mean(0), (1, 0)),
        (mid1 + mid2 - lo - hi).mean(0) / 2,
        (energy - energy.quantile(0.10)).clamp(0, 6),
    ))
    return F.adaptive_avg_pool1d(quantities, frames).T


def letter_targets(text, times, samples, frames, stride):
    positions = [i for i, c in enumerate(text) if c.isalpha()]
    if len(times) != len(positions) or not times or not (0 <= times[0] <= times[-1] < samples):
        raise ValueError("Alignment must cover each reference letter")
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Character positions must be strictly increasing")
    labels = torch.tensor([ord(text[i]) - ord("A") for i in positions])
    # Keep every letter even when an 80 ms encoder frame contains several.
    aligned = ((torch.tensor(times) + stride // 2) // stride).clamp_max(frames - 1)
    uniform = ((torch.tensor(positions) + 0.5) * frames / len(text)).long()
    return F.one_hot(labels, 26).float(), aligned, uniform


def build_tasks(rows, lengths, timings, stride):
    # Identical 25 ms windows and 10 ms hops for all three families. No batch padding.
    spec = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160,
                                               n_mels=80, mel_scale="slaney", norm="slaney")
    spectra, letters, aligned, uniform = [], [], [], []
    start = 0
    for row, n in zip(rows, lengths, strict=True):
        wav = torch.from_numpy(row["wav"])
        mel = spec(wav).clamp_min(1e-10).log()
        spectra.append(acoustic_targets(mel, n))
        y, a, u = letter_targets(row["text"], timings[identity(row)], len(wav), n, stride)
        letters.append(y)
        aligned.append(a + start)
        uniform.append(u + start)
        start += n
    ids = torch.arange(len(rows))
    clips = ids.repeat_interleave(torch.tensor([len(y) for y in letters]))
    y = torch.cat(letters)
    return {
        "acoustic": (torch.cat(spectra), ids.repeat_interleave(torch.tensor(lengths)), None),
        "character": (y, clips, torch.cat(aligned)),
        "uniform": (y, clips, torch.cat(uniform)),
    }


def split(rows):
    """Within each domain, hold back a fifth of the fitting clips for ridge selection."""
    groups = torch.tensor([2 if r["test"] else 0 for r in rows])
    for domain in DOMAINS:
        ids = [i for i, r in enumerate(rows) if r["domain"] == domain and not r["test"]]
        ids.sort(key=lambda i: rows[i]["key"])
        groups[ids[:round(len(ids) / 5)]] = 1
    return groups


def bootstrap(rows, groups, repeats=2000):
    """Paired resampling of whole held-out clips within each of the six domains."""
    generator = torch.Generator().manual_seed(3830)
    counts = torch.zeros(repeats, len(rows), dtype=torch.float64)
    for domain in DOMAINS:
        ids = torch.tensor([i for i, r in enumerate(rows) if r["domain"] == domain and groups[i] == 2])
        draws = ids[torch.randint(len(ids), (repeats, len(ids)), generator=generator)]
        counts.scatter_add_(1, draws, torch.ones_like(draws, dtype=counts.dtype))
    return counts


def ridge_errors(x, y, train, test, penalties):
    """Fit intercept and standardization on the training rows only."""
    a, b = x[train].float(), y[train]
    mean, sd = a.mean(0), a.std(0).clamp_min(1e-5)
    a = (a - mean) / sd
    held = (x[test].float() - mean) / sd
    prior = b.mean(0)
    gram = (a.T @ a / len(a)).double()
    rhs = (a.T @ (b - prior) / len(a)).double()
    constant = (y[test] - prior).square()
    for penalty in penalties:
        w = torch.linalg.solve(gram + penalty * torch.eye(len(gram)), rhs)
        prediction = held @ w.float() + prior
        yield (y[test] - prediction).square(), constant, prediction


def score(error, constant, letters):
    """Percent reduction in square loss; zero = constant prediction, negative = worse."""
    if letters:
        error, constant = error.sum(-1, keepdim=True), constant.sum(-1, keepdim=True)
    return 100 * (1 - error / constant).mean(-1)


def measure(state, task, groups, weights):
    """Keep every setting to check comparisons at equal regularization strength."""
    y, clips, index = task
    letters = index is not None
    x = state[index] if letters else state
    g = groups[clips]
    validation = ridge_errors(x, y, g == 0, g == 1, PENALTIES)
    scores = [score(e.sum(0), c.sum(0), letters).item() for e, c, _ in validation]

    def by_clip(values):
        out = torch.zeros(len(groups), values.shape[1], dtype=torch.float64)
        return out.index_add_(0, clips[g == 2], values.double())

    fits = {}
    held = ridge_errors(x, y, g != 2, g == 2, PENALTIES)
    for penalty, val, (e, c, prediction) in zip(PENALTIES, scores, held, strict=True):
        sse, ref = by_clip(e), by_clip(c)
        result = dict(score=score(sse.sum(0), ref.sum(0), letters).item(), penalty=penalty,
                      validation_score=val)
        samples = score(weights @ sse, weights @ ref, letters)
        if letters:
            correct = prediction.argmax(1) == y[g == 2].argmax(1)
            result["accuracy"] = 100 * correct.double().mean().item()
        else:
            result["by_target"] = dict(zip(TARGETS, (100 * (1 - sse.sum(0) / ref.sum(0))).tolist()))
        fits[penalty] = result, samples
    return fits


def difference(base, adapted):
    before, draws0 = base
    after, draws1 = adapted
    ci = torch.quantile(draws1 - draws0, torch.tensor([0.025, 0.975], dtype=torch.float64))
    return dict(base=before, adapted=after, delta=after["score"] - before["score"], ci95=ci.tolist())


def compare(base, adapted):
    def best(*models):
        return max(PENALTIES, key=lambda p: sum(m[p][0]["validation_score"] for m in models))

    result = difference(base[best(base)], adapted[best(adapted)])
    common = best(base, adapted)
    result["matched"] = difference(base[common], adapted[common])
    result["fixed_penalty_deltas"] = {p: adapted[p][0]["score"] - base[p][0]["score"]
                                      for p in PENALTIES}
    return result


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("states", type=Path)
    ap.add_argument("alignment", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    states = torch.load(args.states, mmap=True, map_location="cpu", weights_only=True)
    meta = states["metadata"]
    rows = sorted(sample(), key=lambda r: len(r["wav"]))
    cache = json.loads(args.alignment.read_bytes())
    if (states["ids"] != [identity(r) for r in rows] or cache["aligner"] != ALIGNER
            or set(states["ids"]) != set(cache["timings"])):
        raise ValueError("The encoder inputs and the alignment inputs differ")
    groups = split(rows)
    weights = bootstrap(rows, groups)
    stride = 320 if meta["model"] == "whisper" else 1280
    tasks = build_tasks(rows, states["lengths"], cache["timings"], stride)
    meta.update(aligner=ALIGNER, alignment_sha256=hashlib.sha256(args.alignment.read_bytes()).hexdigest(),
                torchaudio=str(torchaudio.__version__), samples_per_frame=stride, bootstrap=len(weights),
                penalties=PENALTIES, recordings=len(rows), validation=int((groups == 1).sum()),
                held_out=Counter(r["domain"] for r in rows if r["test"]),
                frames=len(tasks["acoustic"][0]), letters=len(tasks["character"][0]),
                held_out_letters=int((groups[tasks["character"][1]] == 2).sum()),
                held_out_frames=int((groups[tasks["acoustic"][1]] == 2).sum()))
    original, adapted = states["states"]["base"], states["states"]["adapted"]
    report = dict(metadata=meta, comparisons={})
    if "gated" in adapted:
        changed = (adapted["gated"] != adapted["output"]).any(1).split(states["lengths"])
        meta["changed_after_gate"] = sum(bool(c.any()) for c in changed)
        meta["held_out_changed_after_gate"] = sum(bool(c.any()) for r, c in zip(rows, changed) if r["test"])
        report["gate_vs_first_pass"] = {}
    outputs = {}
    for key in [*meta["blocks"], "output"]:
        state, reference = adapted[key], original[key]
        if state.shape != reference.shape or len(state) != meta["frames"]:
            raise ValueError("Mismatched features")
        entry = {}
        for task, data in tasks.items():
            if task == "uniform" and key != "output":
                continue
            before = measure(reference, data, groups, weights)
            after = measure(state, data, groups, weights)
            entry[task] = compare(before, after)
            if key == "output" and "gated" in adapted:
                final = measure(adapted["gated"], data, groups, weights)
                outputs[task] = compare(before, final)
                report["gate_vs_first_pass"][task] = compare(after, final)
        report["comparisons"][key] = entry
        print(key, {k: round(v["delta"], 3) for k, v in entry.items()}, flush=True)
    if outputs:
        report["comparisons"]["gated"] = outputs
        print("gated", {k: round(v["delta"], 3) for k, v in outputs.items()}, flush=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
