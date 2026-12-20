"""Collect paired, unpadded Cohere outputs. The V9 second pass is in the decoder."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from transformers import AutoModelForSpeechSeq2Seq

from paper_release.eval.probe_states import CHECKPOINTS, capture
from paper_release.eval.treble_paired import CACHE_DIR, CKPT_DIR, CONDITIONS, digest, load
from paper_release.models.cohere_v5_dca_loop import CohereHDDCALoopModel
from paper_release.models.cohere_v9_hollow_biloop import CohereV9FullModel


STAGE1 = CHECKPOINTS["cohere"][0]
FILES = {
    "paper": "best_cohere_v9_r1_hollow.pt",
    "finetune": "best_cohere_v5_v9_controlled_abl_data_only.pt",
    "bypass": STAGE1,
    "loop": "best_cohere_v5_r6_v7_as_clct_full_hd_dca_loop.pt",
}
FILES["loop_bypass"] = FILES["loop"]
BLOCKS = (1, 12, 24, 36, 48)
BATCH = 24


def chunks(rows, max_seconds=35):
    # Use exactly the same boundaries under all conditions, including long clips.
    parts = []
    for idx, row in enumerate(rows):
        n = len(row["wav"])
        mid = n // 2560 * 1280 if n > max_seconds * 16000 else n
        parts.append((idx, 0, mid))
        if mid < n:
            parts.append((idx, mid, n))
    if any(b - a > max_seconds * 16000 for _, a, b in parts):
        raise ValueError("Overlong encoder input")
    return sorted(parts, key=lambda p: p[2] - p[1])


def models(mode, device):
    path = CKPT_DIR / FILES[mode]
    kwargs = dict(cache_dir=str(CACHE_DIR), device=device)
    if mode in ("paper", "bypass"):
        path = CKPT_DIR / FILES["paper"]
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if Path(ck["stage1_ckpt_path"]).name != STAGE1:
            raise ValueError("Unexpected V9 encoder checkpoint")
        model = CohereV9FullModel.from_v9_checkpoint(
            str(path), stage1_override=str(CKPT_DIR / STAGE1), **kwargs)
        if mode == "bypass":
            return model.stage1, model, None
        baseline = AutoModelForSpeechSeq2Seq.from_pretrained(
            model.stage1.cfg.base_model_id, cache_dir=str(CACHE_DIR), dtype=torch.bfloat16,
            use_kernels=False, attn_implementation="sdpa").to(device).eval().model
        return model.stage1, model, baseline
    model = CohereHDDCALoopModel.from_checkpoint(str(path), **kwargs)
    if (mode == "finetune" and model.has_dca) or (mode.startswith("loop") and not model.has_loop):
        raise ValueError("Wrong checkpoint for the requested control")
    return model, None, None


def encode(mode, model, full, baseline, wavs, device):
    mel, mask = model.extract_gpu_cohere_raw_mel(wavs, device)
    if mel.dtype != torch.float32:
        raise ValueError("The input spectrogram must be computed in float32")

    def stage1():
        # V9 applies autocast *after* computing the spectrogram. Supply the identical
        # FP32 spectrogram to both paths, even when observing a BF16 encoder block.
        with patch.object(model, "extract_gpu_cohere_raw_mel", return_value=(mel, mask)):
            return full.encode_stage1_with_ctc8(wavs, device)

    if mode == "paper":
        features = model.standardize_cohere_mel(mel, mask).bfloat16()

        def run():
            orig = baseline.encoder(features, attention_mask=mask.long())
            new = stage1()
            if not torch.equal(orig.attention_mask.bool(), new["enc_mask"]):
                raise ValueError("Cohere masks differ")
            return baseline.multi_modal_projector(orig.last_hidden_state), new

        with torch.autocast(device.type, dtype=torch.bfloat16):
            before, after, (out, ed) = capture(baseline.encoder.layers, BLOCKS, model, "_run_enc_block", run)
        states = {"original": out, "adapted": ed["e_out"]}
        states.update({f"original_{k}": v for k, v in before.items()})
        states.update({f"adapted_{k}": v for k, v in after.items()})
    else:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            if mode == "bypass":
                # Keep preprocessing, adapters, differential attention and projection fixed.
                with patch.object(model, "enc_dca", None):
                    ed = stage1()
            elif mode == "loop_bypass":
                with patch.object(model, "enc_dca", None):
                    ed = model.encode_cohere_as_clct(mel, mask, enc_loops=2)
            else:
                ed = model.encode_cohere_as_clct(mel, mask, enc_loops=2 if mode == "loop" else 1)
        states = {mode: ed["e_out"]}
        if mode.startswith("loop"):
            first, second = ed["e_passes"]
            prefix = "no_dca_" if mode == "loop_bypass" else ""
            states = {prefix + "pass1": first, prefix + "gated": second}
    return states, ed["enc_mask"].bool()


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def extract(work, mode):
    torch.manual_seed(3830)
    device = torch.device("cuda:0")
    model, full, baseline = models(mode, device)
    suites = load(work)
    parts = chunks(suites["treble10_farfield"])
    mid = model.cfg.base_model_id
    revision = Path(CACHE_DIR) / ("models--" + mid.replace("/", "--")) / "refs/main"
    files = [FILES["paper"], STAGE1] if mode in ("paper", "bypass") else [FILES[mode]]
    meta = dict(model=mid, revision=revision.read_text().strip(), batch=BATCH, torch=str(torch.__version__),
                spectrogram="float32",
                transformers=transformers.__version__, blocks=BLOCKS, mode=model.cfg.ablation_mode,
                checkpoint_sha256={name: fingerprint(CKPT_DIR / name) for name in files},
                threshold=model.cfg.clarity_tau if mode.startswith("loop") else None, audio_text_sha256={})
    for key in CONDITIONS:
        rows = suites[key]
        meta["audio_text_sha256"][key] = digest(rows)
        states = defaultdict(list)
        lengths = []
        for start in range(0, len(parts), BATCH):
            wavs = [rows[i]["wav"][a:b] for i, a, b in parts[start:start + BATCH]]
            values, valid = encode(mode, model, full, baseline, wavs, device)
            sizes = valid.sum(1)
            if not torch.equal(valid, torch.arange(valid.size(1), device=device)[None] < sizes[:, None]):
                raise ValueError("Expected valid frames followed by padding")
            lengths.extend(sizes.tolist())
            for name, matrix in values.items():
                states[name].append(matrix[valid].cpu())
            if start % 480 == 0:
                print(mode, key, len(lengths), flush=True)
        for name, blocks in states.items():
            torch.save(dict(parts=parts, lengths=lengths, state=torch.cat(blocks), digest=meta["audio_text_sha256"][key]),
                       work / f"{name}-{key}.pt")
        print(mode, key, len(lengths), sum(lengths), flush=True)
    (work / f"{mode}.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("modes", nargs="+", choices=FILES)
    args = parser.parse_args()
    for mode in args.modes:
        extract(args.work, mode)
