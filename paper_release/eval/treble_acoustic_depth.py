"""Acoustic or character prediction at every Whisper Turbo and Parakeet block on noisy Treble10."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torchaudio
import transformers

from paper_release.eval.probe_alignment import ALIGNER, transcript
from paper_release.eval.probe_states import CHECKPOINTS, load_pair
from paper_release.eval.score_encoder_probes import PENALTIES, acoustic_targets
from paper_release.eval.score_treble_recovery import REFERENCE, REPEATS, character_task, compare, measure, partition
from paper_release.eval.treble_paired import CACHE_DIR, CKPT_DIR, digest, load
from paper_release.eval.treble_reference import metadata
from paper_release.eval.treble_states import chunks, fingerprint


METHOD = {"whisper": "_run_enc_layer", "parakeet": "_run_conformer_block"}
STRIDE = {"whisper": 320, "parakeet": 1280}
READOUT = {"whisper": "enc_readout_dca", "parakeet": "readout_dca"}
NOISY = "treble10_snr5db"


@contextmanager
def observe(name, original, adapted, variant):
    """Capture first-pass outputs; remove only the cross-layer updates for the bypass."""
    blocks = {}
    with ExitStack() as stack:
        if variant == "original":
            def hook(number):
                def save(module, args, result):
                    blocks[number] = result[0] if isinstance(result, tuple) else result
                return save

            for i, block in enumerate(original.encoder.layers, 1):
                stack.enter_context(block.register_forward_hook(hook(i)))
        else:
            if variant == "bypass":
                stack.enter_context(patch.object(adapted, "enc_dca", None))
                stack.enter_context(patch.object(adapted, READOUT[name], None))
            method = getattr(adapted, METHOD[name])

            def capture(layer, *args, **kwargs):
                value = method(layer, *args, **kwargs)
                blocks.setdefault(layer + 1, value)
                return value

            stack.enter_context(patch.object(adapted, METHOD[name], capture))
        yield blocks


def forward(name, original, adapted, variant, wavs, device):
    if name == "whisper":
        mel, mask = adapted.extract_gpu_whisper_mel_30s(wavs, device)
        args = (mel, mask)
    else:
        mel, mask, raw = adapted.extract_gpu_parakeet_mel(wavs, device)
        args = (mel, mask, raw)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        if variant == "original":
            if name == "whisper":
                base = original.encoder(mel.bfloat16())
            else:
                base = original.encoder(mel, attention_mask=mask)
                mask = base.attention_mask.bool()
            return [base.last_hidden_state], mask
        encoded = adapted.encode_cortical(*args, enc_loops=2)
        return encoded["e_passes"], encoded.get("out_mask", mask).bool()


def collect(name, original, adapted, variant, parts, rows, device, batch):
    # Keep just one variant on the host. A clip of L samples has at most ceil(L/stride)
    # valid frames; the encoder's actual mask determines which frames we score.
    stride = STRIDE[name]
    capacity = sum((b - a + stride - 1) // stride for _, a, b in parts)
    lengths, values, changed = [], {}, set()
    cursor = 0
    with observe(name, original, adapted, variant) as blocks:
        for start in range(0, len(parts), batch):
            items = parts[start:start + batch]
            wavs = [rows[i]["wav"][a:b] for i, a, b in items]
            blocks.clear()
            passes, mask = forward(name, original, adapted, variant, wavs, device)
            if set(blocks) != set(range(1, len(original.encoder.layers) + 1)):
                raise ValueError("Missing encoder blocks")
            if variant == "adapted":
                top = blocks[len(blocks)]
                # Whisper normalizes the last block before adding the readout delta.
                # Keep that normalization in both sides of the readout comparison.
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    blocks["pre_readout"] = (adapted.whisper.model.encoder.layer_norm(top)
                                             if name == "whisper" else top)
            sizes = mask.sum(1)
            if (not torch.equal(mask, torch.arange(mask.size(1), device=device)[None] < sizes[:, None])
                    or not sizes.all()):
                raise ValueError("Invalid frame mask")
            lengths.extend(sizes.tolist())
            blocks["out"] = passes[-1]
            if variant != "original":
                blocks["first"] = passes[0]
                diff = ((passes[0] != passes[-1]).any(-1) & mask).any(1)
                changed.update(items[i][0] for i in diff.nonzero().flatten().tolist())
            stop = cursor + int(sizes.sum())
            for k, h in blocks.items():
                if k not in values:
                    values[k] = torch.empty(capacity, h.size(-1), dtype=h.dtype, device="cpu")
                values[k][cursor:stop].copy_(h[mask])
            cursor = stop
            if start % (batch * 10) == 0 or start == batch:
                print(name, variant, "captured", len(lengths), flush=True)
    return {k: v[:cursor] for k, v in values.items()}, lengths, changed


def make_targets(rows, parts, lengths):
    spec = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160,
                                               n_mels=80, mel_scale="slaney", norm="slaney")
    features = []
    for (i, a, b), n in zip(parts, lengths, strict=True):
        mel = spec(torch.from_numpy(rows[i]["wav"][a:b])).clamp_min(1e-10).log()
        features.append(acoustic_targets(mel, n))
    ids = torch.tensor([i for i, _, _ in parts]).repeat_interleave(torch.tensor(lengths))
    return torch.cat(features), ids, None


def summarize(fits, depth, task="acoustic"):
    """Keep direct access to block one out of the model scores and penalty selection."""
    report = {}
    for k in [*range(1, depth + 1), "out"]:
        variants = {v: fits[v][k] for v in ("original", "bypass", "adapted")}
        pairs = [("original", "adapted"), ("bypass", "adapted"), ("original", "bypass")]
        if k == "out":
            variants.update({v + "_first": fits[v]["first"] for v in ("bypass", "adapted")})
            variants["pre_readout"] = fits["adapted"]["pre_readout"]
            pairs.extend([("adapted_first", "adapted"), ("bypass_first", "adapted_first"),
                          ("pre_readout", "adapted_first"), ("bypass_first", "pre_readout")])
        report[k] = compare(variants, pairs, task)[NOISY]
        if task == "acoustic" and k != 1:
            access = {"original": fits["original"][k], "with_block1": fits["access"][k]}
            report[k]["access_control"] = compare(access, [("original", "with_block1")], "acoustic")[NOISY]
    return report


def checked_timings(ref, rows, speakers, hashes):
    if ref["speakers"] != speakers or any(ref["digests"][k] != h for k, h in hashes.items()):
        raise ValueError("Alignment and encoder inputs do not match")
    for row, (text, _, samples) in zip(rows, ref["timings"], strict=True):
        if samples != len(row["wav"]) or text != transcript(row["text"]):
            raise ValueError("Reference timing order does not match the recordings")
    return ref["timings"]


@torch.inference_mode()
def run(work, name, batch, device, task="acoustic"):
    torch.manual_seed(3830)
    torch.backends.cuda.matmul.allow_tf32 = False
    filename, _, tau = CHECKPOINTS[name]
    path = CKPT_DIR / filename
    suites = load(work)
    rows, noisy = suites[REFERENCE], suites[NOISY]
    del suites
    parts = chunks(rows, max_seconds=30)
    speakers = metadata(rows)
    split = partition(speakers)
    groups, _, draws = split
    hashes = {NOISY: digest(noisy), REFERENCE: digest(rows)}
    if task == "character":
        timings = checked_timings(torch.load(work / "reference.pt", weights_only=True),
                                  rows, speakers, hashes)
    original, adapted = load_pair(name, path, Path(CACHE_DIR), device)
    adapted.cfg.clarity_gate_tau = tau
    if not (adapted.has_dca and adapted.has_loop and adapted.enc_dca and getattr(adapted, READOUT[name])):
        raise ValueError("Expected both block and output DCA and a gated loop")
    revision = Path(CACHE_DIR) / ("models--" + adapted.cfg.base_model_id.replace("/", "--")) / "refs/main"
    depth = len(original.encoder.layers)
    meta = dict(model=name, original=adapted.cfg.base_model_id, revision=revision.read_text().strip(),
                checkpoint=filename, checkpoint_sha256=fingerprint(path), torch=str(torch.__version__),
                transformers=transformers.__version__, device=str(device), batch=batch, threshold=tau, blocks=depth,
                dca_blocks=sorted(int(i) + 1 for i in adapted.enc_dca),
                records=torch.bincount(groups).tolist(), held_speakers=draws.size(1), chunks=len(parts),
                repeats=REPEATS, penalties=PENALTIES, condition=NOISY, reference=REFERENCE,
                audio_text_sha256=hashes, changed={})
    fits = {"access": {}}
    for variant in ("original", "adapted", "bypass"):
        states, lengths, changed = collect(name, original, adapted, variant, parts, noisy, device, batch)
        if variant == "original":
            reference_lengths = lengths
            held_frames = sum(n for (i, _, _), n in zip(parts, lengths, strict=True) if groups[i] == 2)
            meta.update(frames=sum(lengths), held_frames=held_frames)
            if task == "character":
                target = character_task(timings, parts, lengths, STRIDE[name])
                meta.update(task=task, aligner=ALIGNER, samples_per_frame=STRIDE[name],
                            alignment_sha256=hashlib.sha256(json.dumps(timings).encode()).hexdigest(),
                            letters=len(target[1]), held_letters=int((groups[target[1]] == 2).sum()))
            else:
                target = make_targets(rows, parts, lengths)
        elif lengths != reference_lengths:
            raise ValueError("Variants disagree on valid frame counts")
        else:
            meta["changed"][variant] = dict(total=len(changed), held=sum(int(groups[i]) == 2 for i in changed))
        fits[variant] = {}
        for k, state in states.items():
            fits[variant][k] = measure({NOISY: state}, target, split, device, conditions=(NOISY,))
            if task == "acoustic" and variant == "original" and k != 1:
                # Illustrative access control, not a DCA output. Give a separate linear
                # predictor both real states of the unmodified model, with twice the inputs.
                augmented = torch.cat([state, states[1]], dim=1)
                fits["access"][k] = measure({NOISY: augmented}, target, split, device, conditions=(NOISY,))
                del augmented
            print(name, variant, "scored", k, flush=True)
        del states, state
    return dict(metadata=meta, blocks=summarize(fits, depth, task))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("name", choices=METHOD)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", choices=("acoustic", "character"), default="acoustic")
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--device", type=torch.device, default="cuda:0")
    args = parser.parse_args()
    report = run(args.work, args.name, args.batch, args.device, args.task)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
