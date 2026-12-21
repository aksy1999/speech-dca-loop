"""Single-pass, inference-only weight edits and confidence traces for ASR fusion."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import torch
from torch.nn.utils import parametrize

from paper_release.eval.eval_all_unified_benchmarks import build_model_for_eval
from paper_release.eval.evaluate_openasr_pdf_table import LIVE_PUBLIC_7_KEYS
from paper_release.models.train_v3_transfer import load_openasr_faithful_dev10


WEIGHTS = {
    "cohere": ("cohere", "best_cohere_v9_stage1_enc_pure_r1_hollow.pt"),
    "cohere_pack": ("cohere", "best_cohere_v9_stage1_enc_pure_r1_hollow.pt"),
    "stage": ("whisper", "best_v3_stageai_all_dca_s101_full_cdr_ppc.pt"),
    "stage_pack": ("whisper", "best_v3_stageai_all_dca_s101_full_cdr_ppc.pt"),
    "musci": ("qwen_asr", "best_v3_musci2b_all_dca_s101_full_cdr_ppc.pt"),
    "musci_en": ("qwen_asr", "best_v3_musci2b_all_dca_s101_full_cdr_ppc.pt"),
    "stage_new": ("whisper", "best_v3_routes_stageai_s3830_full_cdr_ppc.pt"),
    "stage_new_pack": ("whisper", "best_v3_routes_stageai_s3830_full_cdr_ppc.pt"),
    "stage_cov_pack": ("whisper", "best_v3_routes_stageai_s3830_full_cdr_ppc.pt"),
    "musci_new": ("qwen_asr", "best_v3_routes_musci_s3830_full_cdr_ppc.pt"),
}
DEV_COUNTS = (600, 340, 700, 800, 406, 600, 500)
DEVICE = torch.device("cuda:0")


class SkewTriangle(torch.nn.Module):
    """Store only the independent entries used by the Cayley transform."""
    def __init__(self, width):
        super().__init__()
        self.width = width

    def right_inverse(self, weight):
        i, j = torch.tril_indices(self.width, self.width, -1, device=weight.device)
        return 0.5 * (weight[..., i, j] - weight[..., j, i])

    def forward(self, values):
        i, j = torch.tril_indices(self.width, self.width, -1, device=values.device)
        out = values.new_zeros((*values.shape[:-1], self.width, self.width))
        out[..., i, j] = values
        out[..., j, i] = -values
        return out


@torch.no_grad()
def pack_rotations(model):
    for layer in list(model.modules()):
        if hasattr(layer, "cayley_L"):
            parametrize.register_parametrization(layer, "cayley_L", SkewTriangle(layer.cayley_L.shape[-1]))


@torch.no_grad()
def fold_cohere(model):
    layers = model.cohere.model.encoder.layers
    for index, pack in model.base_enc_lora.items():
        layer = layers[int(index)]
        for name, delta in pack.named_children():
            if name.startswith("ff2_"):
                proj = getattr(layer.feed_forward2, name[4:] + "_proj")
            else:
                proj = getattr(layer.self_attn, name + "_proj")
            update = delta.lora_B.weight.float() @ delta.lora_A.weight.float()
            proj.weight.copy_(proj.weight.float() + delta.scale * update)
        # Forward visits each index; the residual branch now has no adapter.
        model.base_enc_lora[index] = None


def compensate(weight, mean, covariance, keep, drop):
    """Project the removed channels' varying component onto retained channels."""
    covariance = covariance.float()
    cross = covariance[keep][:, drop]
    retained = covariance[keep][:, keep]
    retained.diagonal().add_(retained.diagonal().mean().clamp_min(1e-7) * .01)
    projection = torch.linalg.solve(retained, cross)
    delta = weight[:, drop] @ projection.T
    return weight[:, keep] + delta, weight[:, drop] @ mean[drop] - delta @ mean[keep]


@torch.no_grad()
def prune_stage(model, wavs, remove=896, preserve_covariance=False):
    """Retain high-variance FFN channels and fold the others' mean into the bias."""
    layers = model.whisper.model.encoder.layers
    stats = []
    mel, valid = model.extract_gpu_whisper_mel_30s(wavs, DEVICE)

    def measure(layer, inputs):
        if preserve_covariance:
            # Whisper attends to all 1500 positions, including the padded tail.
            # The pre-hook runs in the encoder's BF16 autocast context. Accumulate
            # the covariance in FP32 for the subsequent regularized linear solve.
            with torch.autocast(inputs[0].device.type, enabled=False):
                x = inputs[0].flatten(0, 1).float()
                mean = x.mean(0)
                x = x - mean
                cov = (x.T @ x) / len(x)
            stats.append((cov.diagonal(), mean, cov))
        else:
            variance, mean = torch.var_mean(inputs[0][valid].float(), dim=0, unbiased=False)
            stats.append((variance, mean, None))

    hooks = [block.fc2.register_forward_pre_hook(measure) for block in layers]
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.encode_cortical(mel, valid, enc_loops=1)
    finally:
        for hook in hooks:
            hook.remove()
    for layer, (variance, mean, cov) in zip(layers, stats, strict=True):
        up, down = layer.fc1, layer.fc2
        importance = variance * down.weight.float().square().sum(0)
        order = importance.argsort(stable=True)
        drop, keep = order[:remove], order[remove:].sort().values
        if cov is not None:
            new_weight, correction = compensate(down.weight.float(), mean, cov, keep, drop)
        else:
            new_weight = down.weight[:, keep]
            correction = down.weight[:, drop].float() @ mean[drop]
        down.bias.copy_(down.bias.float() + correction)
        up.weight = torch.nn.Parameter(up.weight[keep], requires_grad=False)
        up.bias = torch.nn.Parameter(up.bias[keep], requires_grad=False)
        down.weight = torch.nn.Parameter(new_weight.to(down.weight.dtype).contiguous(), requires_grad=False)
        up.out_features = down.in_features = len(keep)


@torch.no_grad()
def fold_encoder(model, arch, scale):
    """Program W <- W + scale * B @ A once, then remove the low-rank factors."""
    if arch == "whisper":
        layers, packs = model.whisper.model.encoder.layers, model.base_enc_lora
    else:
        layers, packs = model.qwen_asr.model.audio_tower.layers, model.base_audio_lora
    for index, pack in packs.items():
        layer = layers[int(index)]
        for name, delta in pack.named_children():
            projection = (getattr(layer, name) if name in ("fc1", "fc2")
                          else getattr(layer.self_attn, name + "_proj"))
            update = delta.lora_B.weight.float() @ delta.lora_A.weight.float()
            projection.weight.copy_(projection.weight.float() + scale * delta.scale * update)
    packs.clear()
    model.ppc_head = None
    if arch == "whisper":
        model.apex_loop_lora = None
    else:
        model.apex_audio_lora = None
    model.has_loop = model.is_ppc = False
    model.cfg.max_enc_loops = model.cfg.max_dec_loops = 1


class ShortlistInput(torch.nn.Module):
    """Translate original tokenizer IDs to the rows kept in the shared embedding."""
    def __init__(self, weight, indices):
        super().__init__()
        self.weight = torch.nn.Parameter(weight.index_select(0, indices), requires_grad=False)
        reverse = indices.new_full((weight.shape[0],), -1)
        reverse[indices] = torch.arange(len(indices), device=indices.device)
        self.register_buffer("reverse", reverse)

    def forward(self, ids):
        return torch.nn.functional.embedding(self.reverse[ids], self.weight)


class ShortlistOutput(torch.nn.Module):
    def __init__(self, embedding, indices):
        super().__init__()
        self.weight = embedding.weight
        self.register_buffer("indices", indices)
        self.size = embedding.reverse.numel()

    def forward(self, hidden):
        logits = torch.nn.functional.linear(hidden, self.weight)
        # Keep the decoder's original token space, including all prompt and stop IDs.
        full = logits.new_full((*logits.shape[:-1], self.size), -torch.inf)
        return full.index_copy_(-1, self.indices, logits)


def shortlist_ids(model, calibration=None, limit=24576):
    """Keep ASCII English tokens, or use a smaller calibration-only ablation."""
    keep = set(model.tokenizer.all_special_ids)
    keep.update(model.prefix_ids.tolist() + model.suffix_ids.tolist())
    keep.update((model.audio_token_id, model.eos_id, model.im_end_id))
    keep.update(range(256))  # Byte fallback.
    if calibration is None:
        keep.update(i for t, i in model.tokenizer.get_vocab().items() if t.replace("Ġ", " ").isascii())
        return sorted(keep)
    if calibration["stream"] != "musci":
        raise ValueError("Shortlist calibration requires Musci Dev-7 hypotheses")
    counts = Counter()
    for split in LIVE_PUBLIC_7_KEYS:
        texts = [s for s, _ in calibration["dev"][split]["hyps"][::2]]
        for row in model.tokenizer(texts, add_special_tokens=False)["input_ids"]:
            counts.update(row)
    order = sorted(counts, key=lambda i: (-counts[i], i))
    for i in order + list(range(limit)):
        if len(keep) >= limit:
            break
        keep.add(i)
    if len(keep) != limit:
        raise ValueError("Prompt and special tokens exceed the vocabulary budget")
    return sorted(keep)


def restrict_vocab(model, keep):
    lm = model.qwen_asr.model.language_model
    head = model.qwen_asr.lm_head
    if lm.embed_tokens.weight is not head.weight or head.bias is not None:
        raise ValueError("Expected a tied Musci input and output vocabulary")
    indices = torch.tensor(keep, device=lm.embed_tokens.weight.device)
    lm.embed_tokens = ShortlistInput(lm.embed_tokens.weight, indices)
    model.qwen_asr.lm_head = ShortlistOutput(lm.embed_tokens, indices)


def make_stream(name, directory, scale=1.0, keep=None, calibration=None, dev=None):
    arch, filename = WEIGHTS[name]
    path = directory / filename
    model = build_model_for_eval(arch, "ours", str(path), DEVICE, None)
    model.requires_grad_(False)
    if arch == "cohere":
        # The existing inference path fuses these deltas with the projections once.
        for pack in model.base_enc_lora.values():
            for delta in pack.children():
                delta.scale *= scale
    else:
        fold_encoder(model, arch, scale)
    if name.endswith("_pack"):
        pack_rotations(model)
        if arch == "cohere":
            fold_cohere(model)
        else:
            wavs = [dev[k][i]["wav"] for k in LIVE_PUBLIC_7_KEYS for i in range(0, 16, 2)]
            prune_stage(model, wavs, preserve_covariance=name == "stage_cov_pack")
    if name == "musci_en":
        restrict_vocab(model, shortlist_ids(model))
    if calibration is not None:
        keep = shortlist_ids(model, calibration)
    if keep is not None:
        if name != "musci":
            raise ValueError("Shortlist is specific to Musci")
        restrict_vocab(model, keep)
    stream = Stream(model, arch)
    stream.keep = keep
    return stream


class Stream:
    def __init__(self, model, arch):
        self.model = model
        self.arch = arch
        self.parameters = sum(p.numel() for p in model.parameters())
        self.special = set(model.tokenizer.all_special_ids)
        self.vocab = {i: t for t, i in model.tokenizer.get_vocab().items()}

    def word_costs(self, ids, probs):
        """Group BPE/SentencePiece posterior costs by whitespace-delimited word."""
        costs = []
        for index, p in zip(ids, probs):
            if index == self.model.eos_id or index == getattr(self.model, "im_end_id", None):
                break
            token = self.vocab.get(index, "")
            if token == "<asr_text>":
                costs.clear()
                continue
            if index in self.special or not token:
                continue
            if not costs or token.startswith(("Ġ", "▁", "Ċ")):
                costs.append(0.0)
            if any(c.isalnum() for c in token.lstrip("Ġ▁Ċ")):
                costs[-1] += -math.log(max(p, 1e-9))
        return costs

    @torch.inference_mode()
    def decode(self, wavs):
        if not wavs:
            return []
        if len(wavs) > 64:
            return [item for i in range(0, len(wavs), 64) for item in self.decode(wavs[i:i + 64])]
        if any(len(w) > 30 * 16000 for w in wavs):
            # Keep each model's original long-form chunking and tail handling.
            output = [None] * len(wavs)
            short = [i for i, w in enumerate(wavs) if len(w) <= 30 * 16000]
            for i, row in zip(short, self.decode([wavs[i] for i in short]), strict=True):
                output[i] = row
            for i, w in enumerate(wavs):
                if output[i] is None:
                    text, = self.model.transcribe([w], DEVICE, num_loops=1)
                    output[i] = (text, [])
            return output

        traces = []

        def capture(rows, probabilities):
            for ids, probs in zip(rows, probabilities.tolist(), strict=True):
                traces.append(self.word_costs(ids, probs))

        if self.arch == "cohere":
            texts = self.model._decode_single_pass_as_clct(wavs, DEVICE, token_trace=capture)
        else:
            decoder = (self.model._decode_under30s_single_pass if self.arch == "whisper"
                       else self.model._decode_single_pass_static_kv)
            texts = decoder(wavs, DEVICE, enc_loops=1, dec_loops=1, token_trace=capture)
        # Never attach a token's confidence to a different word after detokenization.
        return [(s, costs if len(s.split()) == len(costs) else [])
                for s, costs in zip(texts, traces, strict=True)]


def timed_batches(rows, batch_size, decode):
    indices = sorted(range(len(rows)), key=lambda i: len(rows[i]["wav"]))
    out = [None] * len(rows)
    elapsed = 0.0
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        wavs = [rows[i]["wav"] for i in batch]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        predictions = decode(wavs)
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - t0
        for i, pred in zip(batch, predictions, strict=True):
            out[i] = pred
    return out, elapsed


def main():
    parser = argparse.ArgumentParser(description="Cache frozen single-pass predictions on development data only")
    parser.add_argument("stream", choices=WEIGHTS)
    parser.add_argument("--weights", type=Path, default=Path("checkpoints"))
    parser.add_argument("--dev", type=Path, default=Path("checkpoints/openasr_faithful_dev10_clean.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, help="Musci Dev-7 trace for vocabulary pruning")
    parser.add_argument("--scale", type=float, default=1.)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    torch.manual_seed(3830)
    calibration = json.loads(args.calibration.read_bytes()) if args.calibration else None
    dev = load_openasr_faithful_dev10(args.dev)
    assert tuple(len(dev[k]) for k in LIVE_PUBLIC_7_KEYS) == DEV_COUNTS
    stream = make_stream(args.stream, args.weights, args.scale, calibration=calibration, dev=dev)
    print(args.stream, stream.parameters, "parameters", flush=True)
    report = {"stream": args.stream, "parameters": stream.parameters, "scale": args.scale,
              "batch": args.batch, "checkpoint": WEIGHTS[args.stream][1], "keep": stream.keep, "dev": {}}
    stream.decode([r["wav"] for r in dev[LIVE_PUBLIC_7_KEYS[0]][:4]])
    for key in LIVE_PUBLIC_7_KEYS:
        rows = dev[key]
        hyps, elapsed = timed_batches(rows, args.batch, stream.decode)
        duration = sum(len(r["wav"]) for r in rows) / 16000
        report["dev"][key] = {"audio": duration, "seconds": elapsed, "hyps": hyps,
                              "refs": [r["text"] for r in rows]}
        print(key, round(duration / elapsed, 1), "RTFx, traces", sum(bool(x[1]) for x in hyps), flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    # Traces contain private text, not release artifacts.
    with args.out.open("x") as f:
        os.fchmod(f.fileno(), 0o600)
        json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    main()
