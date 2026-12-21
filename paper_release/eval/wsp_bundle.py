"""Export/reload the frozen ensemble. The exported format needs no private training data."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_model, save_model

from paper_release.eval.wsp_fusion import Ensemble, check_budget
from paper_release.eval.wsp_stream import (
    DEVICE, WEIGHTS, Stream, pack_rotations, restrict_vocab, shortlist_ids,
)
from paper_release.models.cohere_v5_dca_loop import CohereHDDCALoopModel, CohereV5Config
from paper_release.models.qwen_asr_v3 import QwenASRCorticalV3, QwenASRV3Config
from paper_release.models.whisper_v3 import WhisperCorticalV3, WhisperV3Config


BASES = {
    "cohere": ("CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201",
               CohereV5Config, CohereHDDCALoopModel),
    "whisper": ("TheStageAI/thewhisper-large-v3-turbo", "6990767a4b1c15bd7d3a77ba6953236bc8acdb1d",
                WhisperV3Config, WhisperCorticalV3),
    "qwen_asr": ("Musci-research/Musci-ASR-qwen-1019-hf", "90caacb67144e9f105dc1b66964789ae803b6b29",
                 QwenASRV3Config, QwenASRCorticalV3),
}


def export(ensemble, policy, directory):
    check_budget(policy["streams"])
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    notices = Path(__file__).resolve().parents[1] / "notices"
    for name in ("THIRD_PARTY_NOTICES.md", "Apache-2.0.txt", "Whisper-MIT.txt"):
        shutil.copyfile(notices / name, directory / name)
    configs = []
    for i, (stream, source) in enumerate(zip(ensemble.streams, policy["streams"], strict=True)):
        model = stream.model
        repo_id, revision, _, _ = BASES[stream.arch]
        if model.cfg.base_model_id != repo_id or stream.parameters != source["parameters"]:
            raise ValueError("Unexpected source model or parameter count")
        config = asdict(model.cfg)
        if stream.arch == "whisper":
            config["enc_ffn_dim"] = model.whisper.model.encoder.layers[0].fc1.out_features
        configs.append({"config": config, "revision": revision})
        save_model(model, str(directory / f"stream-{i}.safetensors"))
    (directory / "ensemble.json").write_text(json.dumps({"policy": policy, "models": configs}, indent=2))


def load_bundle(directory):
    """Rebuild from pinned public tokenizer/backbone snapshots and strictly load all edited tensors."""
    directory = Path(directory)
    data = json.loads((directory / "ensemble.json").read_bytes())
    policy = data["policy"]
    if check_budget(policy["streams"]) != policy["parameters"]:
        raise ValueError("Incorrect parameter total in export")
    streams = []
    for i, (entry, source) in enumerate(zip(data["models"], policy["streams"], strict=True)):
        name = source["stream"]
        arch, _ = WEIGHTS[name]
        repo, revision, cfg_type, model_type = BASES[arch]
        config = entry["config"]
        if entry["revision"] != revision or config["base_model_id"] != repo:
            raise ValueError("Unexpected upstream revision")
        config["base_model_id"] = snapshot_download(
            repo, revision=revision, cache_dir=os.environ.get("HF_HOME"),
            allow_patterns=["*.json", "*.model", "*.txt", "*.safetensors", "*.jinja"],
        )
        if arch != "cohere":
            config["ablation_mode"] = "cdr_dca_only"
            config["base_enc_lora_layers" if arch == "whisper" else "base_audio_lora_layers"] = 0
        model = model_type(cfg_type(**config), freeze_backbone=True).eval().requires_grad_(False)
        if name.endswith("_pack"):
            pack_rotations(model)
            if arch == "cohere":
                for key in model.base_enc_lora:
                    model.base_enc_lora[key] = None
            elif arch == "whisper":
                for layer in model.whisper.model.encoder.layers:
                    width = config["enc_ffn_dim"]
                    layer.fc1 = torch.nn.Linear(config["d_model"], width, dtype=layer.fc1.weight.dtype)
                    layer.fc2 = torch.nn.Linear(width, config["d_model"], dtype=layer.fc2.weight.dtype)
        elif arch == "cohere":
            for pack in model.base_enc_lora.values():
                for delta in pack.children():
                    delta.scale *= source["scale"]
        if name == "musci_en" or source.get("keep"):
            restrict_vocab(model, source.get("keep") or shortlist_ids(model))
        load_model(model, str(directory / f"stream-{i}.safetensors"), strict=True)
        stream = Stream(model.to(DEVICE).eval().requires_grad_(False), arch)
        if stream.parameters != source["parameters"]:
            raise ValueError(f"Unexpected size after reload: {stream.parameters}")
        streams.append(stream)
    settings = policy["calibration"]
    ensemble = Ensemble(streams, settings["margin"], settings["threshold"])
    if sum(p.numel() for p in ensemble.parameters()) != policy["parameters"]:
        raise ValueError("The resident model size differs from the published total")
    return ensemble


def main():
    from paper_release.eval.wsp_public7 import build
    from paper_release.models.train_v3_transfer import load_openasr_faithful_dev10

    parser = argparse.ArgumentParser()
    parser.add_argument("policy", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("checkpoints"))
    parser.add_argument("--routes", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    os.umask(0o077)
    torch.manual_seed(3830)
    policy = json.loads(args.policy.read_bytes())
    model = build(policy, args.weights, args.routes)
    sample = load_openasr_faithful_dev10(args.weights / "openasr_faithful_dev10_clean.pt")
    waves = [row["wav"] for split in sample.values() for row in split[1:6:2]]
    expected = [stream.decode(waves) for stream in model.streams]
    export(model, policy, args.directory)
    print("Exported", policy["parameters"], "parameters", flush=True)
    del model
    torch.cuda.empty_cache()
    restored = load_bundle(args.directory)
    for stream, before in zip(restored.streams, expected, strict=True):
        if stream.decode(waves) != before:
            raise RuntimeError(f"Changed hypotheses or confidences after reload of {stream.arch}")
    print("Round trip matched:", len(waves), "examples per stream")


if __name__ == "__main__":
    main()
