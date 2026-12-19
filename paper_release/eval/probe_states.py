"""Capture real first-pass block states and the encoder outputs used for inference."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from transformers import AutoModelForSpeechSeq2Seq, ParakeetForTDT, WhisperForConditionalGeneration

from paper_release.eval.probe_alignment import identity, sample
from paper_release.models.cohere_v5_dca_loop import CohereHDDCALoopModel
from paper_release.models.parakeet_tdt_v3 import ParakeetCorticalV3
from paper_release.models.whisper_v3 import WhisperCorticalV3


# One-based block numbers from the original layer study. Thresholds from the paired evaluation.
CHECKPOINTS = {
    "whisper": ("best_v3_openai_whisper_turbo_abl_full_cdr_ppc.pt",
                (1, 3, 5, 9, 13, 17, 21, 25, 29, 32), 0.30),
    "parakeet": ("best_v3_parakeet_0p6b_v3_full_cdr_ppc.pt",
                 (1, 3, 6, 9, 12, 15, 18, 21, 24), 0.36),
    "cohere": ("best_cohere_v9_stage1_enc_pure_r1_hollow.pt",
               (1, 4, 8, 12, 18, 24, 30, 36, 42, 48), None),
}


def load_pair(name, path, cache, device):
    native, adapted = {
        "whisper": (WhisperForConditionalGeneration, WhisperCorticalV3),
        "parakeet": (ParakeetForTDT, ParakeetCorticalV3),
        "cohere": (AutoModelForSpeechSeq2Seq, CohereHDDCALoopModel),
    }[name]
    # Keep the original model independent: even the backbone can change during fine-tuning.
    model = adapted.from_checkpoint(str(path), cache_dir=str(cache), device=device).eval()
    original = native.from_pretrained(model.cfg.base_model_id, cache_dir=str(cache),
                                      dtype=torch.bfloat16, use_kernels=False).to(device).eval()
    if name != "parakeet":
        original = original.model
    if len(original.encoder.layers) != CHECKPOINTS[name][1][-1]:
        raise ValueError("Unexpected encoder depth")
    return original, model


def capture(blocks, layers, adapted, method, run):
    """Observe the real forward paths; a partial second pass must not replace pass one."""
    baseline, first = {}, {}
    original = getattr(adapted, method)

    def record(i, *args, **kwargs):
        state = original(i, *args, **kwargs)
        if i + 1 in layers:
            first.setdefault(i + 1, state)
        return state

    def hook(i):
        def save(module, args, output):
            baseline[i] = output[0] if isinstance(output, tuple) else output
        return save

    with ExitStack() as stack:
        for layer in layers:
            stack.enter_context(blocks[layer - 1].register_forward_hook(hook(layer)))
        stack.enter_context(patch.object(adapted, method, record))
        result = run()
    if set(baseline) != set(layers) or set(first) != set(layers):
        raise ValueError("Incomplete block capture")
    return baseline, first, result


def encode(name, original, model, wavs, device):
    _, layers, tau = CHECKPOINTS[name]
    if tau is not None:
        model.cfg.clarity_gate_tau = tau
    if name == "whisper":
        mel, mask = model.extract_gpu_whisper_mel_30s(wavs, device)
        method = "_run_enc_layer"

        def run():
            base = original.encoder(mel.bfloat16())
            new = model.encode_cortical(mel, mask, enc_loops=2)
            return base.last_hidden_state, new["e_passes"], mask
    elif name == "parakeet":
        mel, mask, raw = model.extract_gpu_parakeet_mel(wavs, device)
        method = "_run_conformer_block"

        def run():
            base = original.encoder(mel, attention_mask=mask)
            new = model.encode_cortical(mel, mask, raw, enc_loops=2)
            if not torch.equal(base.attention_mask.bool(), new["out_mask"]):
                raise ValueError("Parakeet frame masks differ")
            return base.last_hidden_state, new["e_passes"], new["out_mask"]
    else:
        mel, mask = model.extract_gpu_cohere_raw_mel(wavs, device)
        features = model.standardize_cohere_mel(mel, mask).bfloat16()
        method = "_run_enc_block"

        def run():
            base = original.encoder(features, attention_mask=mask.long())
            new = model.encode_cohere_as_clct(mel, mask, enc_loops=1)
            if not torch.equal(base.attention_mask.bool(), new["enc_mask"]):
                raise ValueError("Cohere frame masks differ")
            return original.multi_modal_projector(base.last_hidden_state), new["e_passes"], new["enc_mask"]

    with torch.autocast(device.type, dtype=torch.bfloat16):
        base, adapted, (out, passes, valid) = capture(original.encoder.layers, layers, model, method, run)
    base["output"], adapted["output"] = out, passes[0]
    if tau is not None:
        adapted["gated"] = passes[-1]
    return base, adapted, valid.bool()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=CHECKPOINTS)
    ap.add_argument("output", type=Path, help="Temporary private state cache; allow several GiB")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(3830)
    filename, layers, tau = CHECKPOINTS[args.model]
    path = Path("checkpoints") / filename
    cache = Path("hf_cache").resolve()
    rows = sorted(sample(), key=lambda r: len(r["wav"]))
    print(f"Loading {filename}", flush=True)
    original, model = load_pair(args.model, path, cache, device)
    states = {"base": defaultdict(list), "adapted": defaultdict(list)}
    lengths = []
    for start in range(0, len(rows), args.batch):
        clips = rows[start:start + args.batch]
        base, adapted, mask = encode(args.model, original, model, [r["wav"] for r in clips], device)
        if any(base[k].shape != adapted[k].shape for k in base):
            raise ValueError("Different shapes for matched representations")
        sizes = mask.sum(1)
        if not torch.equal(mask, torch.arange(mask.size(1), device=device)[None] < sizes[:, None]):
            raise ValueError("Expected right padding")
        lengths.extend(sizes.tolist())
        for variant, tensors in (("base", base), ("adapted", adapted)):
            for key, value in tensors.items():
                states[variant][key].append(value[mask].cpu())
        if start == 0 or (start + len(clips)) % 40 == 0:
            print(f"{args.model}: {len(lengths)}/{len(rows)}", flush=True)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    model_id = model.cfg.base_model_id
    revision = (cache / ("models--" + model_id.replace("/", "--")) / "refs/main").read_text().strip()
    metadata = dict(model=args.model, original=model_id, revision=revision, checkpoint=filename,
                    checkpoint_sha256=digest, blocks=layers, threshold=tau, batch=args.batch,
                    device=str(device), torch=str(torch.__version__), transformers=transformers.__version__)
    torch.save(dict(metadata=metadata, ids=[identity(r) for r in rows], lengths=lengths,
                    states={v: {k: torch.cat(x) for k, x in d.items()} for v, d in states.items()}),
               args.output)


if __name__ == "__main__":
    main()
