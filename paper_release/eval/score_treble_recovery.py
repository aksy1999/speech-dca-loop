"""How well can we recover the *same* unmodified speech targets as input noise increases?"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from paper_release.eval.probe_alignment import ALIGNER
from paper_release.eval.score_encoder_probes import PENALTIES, TARGETS, acoustic_targets, letter_targets
from paper_release.eval.treble_paired import CONDITIONS
from paper_release.eval.treble_states import BLOCKS


REFERENCE = "treble10_farfield"
REPEATS = 5000


def partition(sources, repeats=REPEATS):
    """Disjoint speakers. Resample held-out speakers with all their recordings, within split."""
    domains = defaultdict(set)
    for domain, speaker in sources:
        domains[domain].add(speaker)
    generator = torch.Generator().manual_seed(3830)
    held, val, draws = [], [], []
    for _, speakers in sorted(domains.items()):
        order = sorted(speakers, key=lambda s: hashlib.sha256(s.encode()).digest())
        n = round(len(order) / 4)
        held.extend(order[:n])
        val.extend(order[n:n + round(len(order) * .15)])
        idx = torch.randint(n, (repeats, n), generator=generator)
        counts = torch.zeros(repeats, n, dtype=torch.double)
        draws.append(counts.scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.double)))
    if len(set(s for _, s in sources)) != sum(map(len, domains.values())):
        raise ValueError("Speaker appears in multiple source splits")
    group = torch.tensor([2 if s in held else int(s in val) for _, s in sources])
    cluster = torch.tensor([held.index(s) if s in held else -1 for _, s in sources])
    return group, cluster, torch.cat(draws, dim=1)


def character_task(timings, parts, lengths, stride):
    """Map reference letter centers to the nearest valid frame in their own chunk."""
    positions = defaultdict(list)
    offset = 0
    for (i, a, b), n in zip(parts, lengths, strict=True):
        positions[i].append((a, b, n, offset))
        offset += n
    if set(positions) != set(range(len(timings))):
        raise ValueError("Missing recordings in the alignment or encoder states")
    letters, indices, clips = [], [], []
    for i, (text, times, samples) in enumerate(timings):
        chunks = sorted(positions[i])
        if ([c[0] for c in chunks] + [samples] != [0] + [c[1] for c in chunks]
                or any(b <= a or n <= 0 for a, b, n, _ in chunks)):
            raise ValueError("Encoder chunks must cover the whole recording exactly once")
        labels, _, _ = letter_targets(text, times, samples, sum(p[2] for p in chunks), stride)
        letters.append(labels)
        clips.extend([i] * len(times))
        for t in times:
            a, _, n, start = next(p for p in chunks if p[0] <= t < p[1])
            indices.append(start + min((t - a + stride // 2) // stride, n - 1))
    return torch.cat(letters), torch.tensor(clips), torch.tensor(indices)


def tasks(ref, lengths):
    """Build all targets once. Letter positions and spectra never depend on the noisy input."""
    features, bands, frames = [], [], []
    for (i, _, _), mel, n in zip(ref["parts"], ref["spectra"], lengths, strict=True):
        features.append(acoustic_targets(mel, n))
        bands.append(F.adaptive_avg_pool1d(mel, n).T)
        frames.extend([i] * n)
    return {
        "acoustic": (torch.cat(features), torch.tensor(frames), None),
        "log_mel": (torch.cat(bands), torch.tensor(frames), None),
        "character": character_task(ref["timings"], ref["parts"], lengths, 1280),
    }


def fit(x, y, train):
    a, b = x[train].float(), y[train]
    mean, sd = a.mean(0), a.std(0).clamp_min(1e-5)
    a = (a - mean) / sd
    prior = b.mean(0)
    gram = (a.T @ a / len(a)).double()
    rhs = (a.T @ (b - prior) / len(a)).double()
    eye = torch.eye(len(gram), device=x.device, dtype=gram.dtype)
    w = [torch.linalg.solve(gram + p * eye, rhs).float() for p in PENALTIES]
    return mean, sd, prior, w


def errors(x, y, params, letters):
    mean, sd, prior, coeffs = params
    z = (x.float() - mean) / sd
    residual = y - prior
    errors = [residual.square()] + [(residual - z @ w).square() for w in coeffs]
    if letters:
        errors = [e.sum(1, keepdim=True) for e in errors]
    return torch.stack(errors, dim=1)


def scores(totals):
    return 100 * (1 - totals[..., 1:, :] / totals[..., :1, :])


def measure(states, task, partitioned, device, transfer=False, conditions=(REFERENCE, *CONDITIONS[:2])):
    group, cluster, draws = partitioned
    y, clips, index = task
    letters = index is not None
    y = y.to(device)
    groups = group[clips].to(device)
    held = cluster[clips][group[clips] == 2]

    def features(condition):
        v = states[condition]
        return (v if index is None else v[index]).to(device)

    results = {}
    for key in conditions:
        x = features(key)
        params = fit(x, y, groups == 0)
        val = errors(x[groups == 1], y[groups == 1], params, letters)
        validation = scores(val.double().sum(0)).mean(-1).cpu()
        params = fit(x, y, groups != 2)
        tests = [key]
        if transfer and key == REFERENCE:
            tests += list(CONDITIONS[:2])
        for test in tests:
            inputs = x if key == test else features(test)
            err = errors(inputs[groups == 2], y[groups == 2], params, letters).cpu().double()
            by_speaker = torch.zeros(draws.size(1), *err.shape[1:], dtype=torch.double)
            by_speaker.index_add_(0, held, err)
            avg = scores(by_speaker.sum(0))
            boot = scores((draws @ by_speaker.flatten(1)).view(len(draws), *err.shape[1:]))
            name = test if key == test else "transfer_" + test
            results[name] = validation, avg, boot
    return results


def interval(samples):
    q = torch.quantile(samples, torch.tensor([.025, .975], dtype=torch.double), dim=0)
    return q.movedim(0, -1).tolist()


def compare(fits, pairs, task):
    """Use one shared penalty per task/condition, chosen without any test scores."""
    report = {}
    reference = {}
    for key in next(iter(fits.values())):
        rows = {k: v[key] for k, v in fits.items()}
        idx = int(sum(v[0] for v in rows.values()).argmax())
        entry = dict(penalty=PENALTIES[idx], scores={}, comparisons={})
        for name, (val, avg, _) in rows.items():
            best = int(val.argmax())
            summary = dict(score=float(avg[idx].mean()), independent_score=float(avg[best].mean()),
                           independent_penalty=PENALTIES[best], fixed_scores=avg.mean(1).tolist())
            if task == "acoustic":
                summary["features"] = dict(zip(TARGETS, avg[idx].tolist(), strict=True))
            entry["scores"][name] = summary
        for a, b in pairs:
            delta = rows[b][1][idx] - rows[a][1][idx]
            diff = rows[b][2][:, idx] - rows[a][2][:, idx]
            comparison = dict(delta=float(delta.mean()), ci95=interval(diff.mean(-1)))
            # Pair *across* noise conditions as well: did the gap grow under noise?
            if key == REFERENCE:
                reference[a, b] = delta.mean(), diff.mean(-1)
            elif (a, b) in reference:
                d0, samples0 = reference[a, b]
                comparison["change_from_unmodified"] = dict(
                    delta=float(delta.mean() - d0), ci95=interval(diff.mean(-1) - samples0))
            if task == "acoustic":
                comparison["features"] = {
                    k: dict(delta=d, ci95=ci)
                    for k, d, ci in zip(TARGETS, delta.tolist(), interval(diff), strict=True)
                }
            entry["comparisons"][b + "_minus_" + a] = comparison
        report[key] = entry
    return report


def stability(states, ref, lengths, partitioned):
    """Same-frame similarity minus similarity half a clip away. Constant embeddings give zero."""
    _, cluster, draws = partitioned
    speakers = cluster[[p[0] for p in ref["parts"]]]
    valid = speakers >= 0
    features = {}
    for key, x in states.items():
        features[key] = [F.normalize(chunk.float(), dim=-1)
                         for chunk, keep in zip(x.split(lengths), valid, strict=True) if keep]
    report = {}
    for key in CONDITIONS[:2]:
        counts = torch.zeros(draws.size(1), 3, dtype=torch.double)
        for s, x, y in zip(speakers[valid], features[REFERENCE], features[key], strict=True):
            counts[s, 0] += (x * y).sum()
            counts[s, 1] += (x.roll(len(x) // 2, dims=0) * y).sum()
            counts[s, 2] += len(x)
        aligned, shifted, n = counts.sum(0).tolist()
        a, b, m = (draws @ counts).T
        report[key] = (dict(aligned=aligned / n, shifted=shifted / n, contrast=(aligned - shifted) / n),
                       (a - b) / m)
    return report


def read_states(work, name, ref, lengths):
    states = {}
    for key in CONDITIONS:
        cache = torch.load(work / f"{name}-{key}.pt", mmap=True, weights_only=True)
        if (cache["digest"] != ref["digests"][key] or cache["parts"] != ref["parts"]
                or cache["lengths"] != lengths or len(cache["state"]) != sum(lengths)):
            raise ValueError("Mismatched states or reference")
        states[key] = cache["state"]
    return states


@torch.inference_mode()
def analyze(work, experiment, device):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = torch.load(work / "reference.pt", weights_only=True)
    lengths = torch.load(work / f"original-{REFERENCE}.pt", mmap=True, weights_only=True)["lengths"]
    split = partition(ref["speakers"])
    group, _, draws = split
    data = tasks(ref, lengths)
    meta = dict(aligner=ALIGNER, repeats=len(draws), penalties=PENALTIES,
                records=torch.bincount(group).tolist(), speakers=len(set(ref["speakers"])),
                held_speakers=draws.size(1), chunks=len(lengths), frames=sum(lengths),
                held_frames=int((group[data["acoustic"][1]] == 2).sum()),
                held_letters=int((group[data["character"][1]] == 2).sum()))
    if experiment == "layers":
        groups = [[f"original_{k}", f"adapted_{k}"] for k in BLOCKS]
        modes = ["paper"]
    elif experiment == "loop":
        groups = [["pass1", "gated", "no_dca_pass1", "no_dca_gated"]]
        modes = ["loop", "loop_bypass"]
    else:
        groups = [["original", "finetune", "adapted", "bypass"]]
        modes = ["paper", "finetune", "bypass"]
    meta["models"] = {k: json.loads((work / f"{k}.json").read_text()) for k in modes}
    if any(item["audio_text_sha256"] != ref["digests"] for item in meta["models"].values()):
        raise ValueError("Input hash mismatch")
    if experiment == "loop" and meta["models"]["loop"] != meta["models"]["loop_bypass"]:
        raise ValueError("Both loop settings must use the same checkpoint and threshold")
    report = dict(metadata=meta)
    for names in groups:
        pairs = [(names[0], names[1])]
        if experiment == "outputs":
            pairs += [(a, "adapted") for a in ("original", "finetune", "bypass")]
        elif experiment == "loop":
            pairs += [("no_dca_pass1", "pass1"), ("no_dca_gated", "gated"),
                      ("no_dca_pass1", "no_dca_gated"), ("no_dca_pass1", "gated")]
        key = names[0].split("_")[-1] if experiment == "layers" else "output"
        results = {}
        states = {k: read_states(work, k, ref, lengths) for k in names}
        if experiment == "loop":
            ids = torch.tensor([p[0] for p in ref["parts"]]).repeat_interleave(torch.tensor(lengths))
            for condition in CONDITIONS:
                results[condition] = {}
                for prefix in ("", "no_dca_"):
                    changed = (states[prefix + "pass1"][condition] != states[prefix + "gated"][condition]).any(1)
                    changed_ids = ids[changed].unique()
                    results[condition][prefix + "changed"] = len(changed_ids)
                    results[condition][prefix + "held_changed"] = int((group[changed_ids] == 2).sum())
        for task, target in data.items():
            if experiment == "layers" and task == "log_mel":
                continue
            fits = {name: measure(x, target, split, device, experiment != "layers") for name, x in states.items()}
            results[task] = compare(fits, pairs, task)
            print(key, task, {k: round(v["score"], 3) for k, v in results[task]["treble10_snr5db"]["scores"].items()},
                  flush=True)
        if experiment != "layers":
            fits = {name: stability(x, ref, lengths, split) for name, x in states.items()}
            results["stability"] = {}
            for c in CONDITIONS[:2]:
                scores = {k: v[c][0] for k, v in fits.items()}
                comparisons = {
                    b + "_minus_" + a: dict(delta=scores[b]["contrast"] - scores[a]["contrast"],
                                             ci95=interval(fits[b][c][1] - fits[a][c][1]))
                    for a, b in pairs
                }
                results["stability"][c] = dict(scores=scores, comparisons=comparisons)
        report[key] = results
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("experiment", choices=("outputs", "layers", "loop"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    result = analyze(args.work, args.experiment, args.device)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
