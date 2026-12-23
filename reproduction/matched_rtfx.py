"""Paired Public-10 throughput and WER using speech-dca-loop at 262bc31.

Run on one otherwise idle H100 per process. The original checkpoint is loaded
independently through the same inference class, never by switching DCA off on
fine-tuned weights. Only trusted local model and waveform caches are accepted.
"""
import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time


COUNTS = {
    "ami_cleaned": 7715, "earnings22_cleaned_aa_chunked": 341, "gigaspeech_cleaned": 18757,
    "spgispeech": 39341, "urgent2024": 1000, "monsoon_en_in": 2102, "voxpopuli_cleaned_aa": 628,
    "urgent2024_clean": 1000, "librispeech_test_clean": 2620, "librispeech_test_other": 2939,
}
MODELS = {
    "whisper": ("whisper", "openai/whisper-large-v3-turbo", "v3_openai_whisper_turbo_abl_full_cdr_ppc", .30),
    "distil": ("whisper", "distil-whisper/distil-large-v3.5", "v3_distil_whisper_v3p5_v34_full_cdr_ppc", .30),
    "parakeet": ("parakeet_tdt", "nvidia/parakeet-tdt-0.6b-v3", "v3_parakeet_0p6b_v3_full_cdr_ppc", .36),
    "qwen": ("qwen_asr", "Qwen/Qwen3-ASR-0.6B-hf", "v3_qwen06b_v11_s101_full_cdr_ppc", .36),
    "cohere": ("cohere_v9", "CohereLabs/cohere-transcribe-2.0", "cohere_v9_r1_hollow", .05),
    "musci": ("qwen_asr", "Musci-research/Musci-ASR-qwen-1019-hf", "v3_musci2b_all_dca_s101_full_cdr_ppc", .24),
    "stageai": ("whisper", "TheStageAI/thewhisper-large-v3-turbo", "v3_stageai_all_dca_s101_full_cdr_ppc", .24),
    "oruk": ("qwen_v2", "oruk/oruk-fourier-2b", "oruk_fourier_2b_stage2", .25),
}
MODES = ("original", "one_pass", "conditional")
CONTROLS = {
    "whisper": "v3_whisper_turbo_v11_abl_s101",
    "parakeet": "v3_parakeet06b_v11_abl_s101",
    "distil": "v3_distil_whisper_v3p5",
    "cohere": "cohere_v5_v9_controlled_abl",
}
SELECTED = {k: ("one_pass" if k in ("qwen", "cohere") else "conditional") for k in MODELS}
TREBLE = "treble10_snr5db"
TREBLE_HASH = "cde23440bbec85638596debcf78347aa6f4dc80cf97a86a1ff47635186e64069"
BATCH = 64
STAGE1 = "best_cohere_v9_stage1_enc_pure_r1_hollow.pt"


def check_exclusive():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if not gpu.isdigit():
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one physical GPU index")
    pids = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True)
    if set(pids.split()) - {str(os.getpid())}:
        raise RuntimeError("GPU is shared; discard this incomplete split and resume on an idle GPU")


def batches(rows, expected):
    if len(rows) != expected or any(r["idx"] != i or r["wav"] is None or not len(r["wav"])
                                    for i, r in enumerate(rows)):
        raise ValueError("Expected every clip in original single-rank order")
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["wav"]))
    return [order[i:i+BATCH] for i in range(0, len(order), BATCH)]


def models(name, weights, device, *, controls=True):
    import torch
    from paper_release.eval.eval_all_unified_benchmarks import CACHE_DIR, build_model_for_eval
    from paper_release.models.cohere_v9_hollow_biloop import CohereV9FullModel

    arch, original, stem, tau = MODELS[name]
    path = weights / f"best_{stem}.pt"
    if arch == "cohere_v9":
        adapted = CohereV9FullModel.from_v9_checkpoint(
            str(path), cache_dir=CACHE_DIR, device=device, stage1_override=str(weights / STAGE1))
        adapted.h_cfg.word_margin_tau = tau
        adapted.h_cfg.word_nll_tau = .28
        core = adapted.stage1
    else:
        adapted = build_model_for_eval(arch, "ours", str(path), device, None, clarity_tau=tau)
        core = adapted
    if core.cfg.base_model_id != original:
        raise ValueError(f"Wrong base checkpoint for {name}")

    if arch == "qwen_v2":
        # Keep the same packed encoder and static decoder as the Oruk checkpoint.
        # Empty milestone lists bypass every DCA block; the only remaining
        # residual is the output update. The single-pass model has no critic.
        class NoUpdate(torch.nn.Module):
            def forward_delta(self, *args, **kwargs):
                return 0.

        cfg = replace(core.cfg, audio_milestones=(), llm_milestones=(),
                      enable_snr_bandwidth_router=False, max_delib_loops=1)
        plain = type(core)(cfg, cache_dir=CACHE_DIR)
        plain.audio_readout_stsdca = NoUpdate()
        plain.cond_extractor = None
        if plain.audio_stsdca or plain.llm_stsdca or hasattr(plain, "draft_critic"):
            raise ValueError("Oruk baseline must not run learned additions")
    else:
        # data_only constructs the unmodified backbone without DCA or looping.
        # Do not load a data-only fine-tuning checkpoint. B=0 makes BA zero.
        cfg = replace(core.cfg, ablation_mode="data_only", max_enc_loops=1)
        if hasattr(cfg, "max_dec_loops"):
            cfg.max_dec_loops = 1
        plain = type(core)(cfg, cache_dir=CACHE_DIR)
        if plain.has_dca or plain.has_loop or not core.has_dca:
            raise ValueError("Incorrect baseline/adaptation mode")
        factors = [p for k, p in plain.named_parameters() if k.endswith("lora_B.weight")]
        if not factors or any(torch.count_nonzero(p).item() for p in factors):
            raise ValueError("Original models must have zero LoRA updates")
    if arch == "cohere_v9":
        # The V9 first pass is shared across all three modes. Its second-stage
        # decoder is never called for the original or the one-pass control.
        baseline = CohereV9FullModel(plain, adapted.h_cfg)
    else:
        baseline = plain
    if type(baseline) is not type(adapted):
        raise ValueError("Mismatched inference classes")
    baseline = baseline.to(device).eval().requires_grad_(False)
    adapted = adapted.eval().requires_grad_(False)
    group = {"original": (baseline, 1), "one_pass": (adapted, 1), "conditional": (adapted, 2)}
    if controls and name in CONTROLS:
        for mode, suffix, passes in (("lora", "data_only", 1), ("scalar", "vanilla_dca_loop", 2)):
            filename = weights / f"best_{CONTROLS[name]}_{suffix}.pt"
            control = type(core).from_checkpoint(str(filename), cache_dir=CACHE_DIR, device=device)
            if control.cfg.ablation_mode != suffix or control.cfg.base_model_id != original:
                raise ValueError(f"Incorrect control: {filename}")
            if arch == "cohere_v9":
                # Cohere's scalar control uses two encoder passes, not the V9
                # second decoder. Reuse V9's first decoder on its encoder output.
                control.cfg.clarity_tau = 0.
                control = cohere_control(control, adapted.h_cfg, passes).to(device)
            else:
                control.cfg.enable_v4_wpe = False
            group[mode] = (control.eval().requires_grad_(False), passes)
    for mode, (model, _) in group.items():
        candidate = getattr(model, "stage1", model)
        for attr in ("mel_filters", "w_mel_filters", "prefix_ids", "suffix_ids", "suffix_ids_p1",
                     "suppress_token_ids", "durations_tbl"):
            if hasattr(core, attr) and not torch.equal(getattr(core, attr).cpu(), getattr(candidate, attr).cpu()):
                raise ValueError(f"{mode}: different feature or decoding settings: {attr}")
        for attr in ("prompt_prefix", "prompt_ids_verbatim", "begin_suppress", "eos_id", "blank_id"):
            if getattr(core, attr, None) != getattr(candidate, attr, None):
                raise ValueError(f"{mode}: different token settings: {attr}")
    return group


def cohere_control(stage, config, passes):
    import torch
    from paper_release.models.cohere_v9_hollow_biloop import CohereV9FullModel

    class Control(CohereV9FullModel):
        def encode_stage1_with_ctc8(self, wav_list, device):
            mel, mask = self.stage1.extract_gpu_cohere_raw_mel(wav_list, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.stage1.encode_cohere_as_clct(mel, mask, enc_loops=passes)

        def transcribe(self, wav_list, device, num_loops):
            if num_loops != passes:
                raise ValueError("Unexpected number of encoder passes")
            return super().transcribe(wav_list, device, num_loops=1)

    return Control(stage, config)


def run_split(group, rows, key, device):
    import torch

    groups = batches(rows, 3085 if key == TREBLE else COUNTS[key])
    modes = tuple(group)
    texts = {m: [None] * len(rows) for m in modes}
    times = {m: [] for m in modes}
    last_check = 0.
    for i, indices in enumerate(groups):
        if time.monotonic() - last_check > 12:
            check_exclusive()
            last_check = time.monotonic()
        waves = [rows[j]["wav"] for j in indices]
        # Same batches, same GPU; rotate who runs first.
        offset = i % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            model, passes = group[mode]
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            predictions = model.transcribe(waves, device, num_loops=passes)
            torch.cuda.synchronize(device)
            times[mode].append(time.perf_counter() - start)
            for j, pred in zip(indices, predictions, strict=True):
                if not isinstance(pred, str):
                    raise ValueError(f"Bad prediction in {key}")
                texts[mode][j] = pred
        if (i + 1) % 50 == 0:
            print(key, i + 1, "/", len(groups), flush=True)
    check_exclusive()
    manifest = [{k: r[k] for k in ("text", "parent_id", "chunk_index") if k in r} for r in rows]
    return dict(split=key, seconds=times, manifest=manifest, predictions=texts,
                audio_samples=sum(len(r["wav"]) for r in rows),
                order_sha256=hashlib.sha256(json.dumps(groups).encode()).hexdigest())


def write_atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(path)


def measure(args):
    if not args.preflight:
        check_exclusive()
    import numpy as np
    import torch
    import transformers
    from paper_release.eval.eval_all_unified_benchmarks import CACHE_DIR

    torch.manual_seed(3830)
    device = torch.device("cpu" if args.preflight else "cuda:0")
    if not args.preflight and "H100" not in torch.cuda.get_device_name(device):
        raise ValueError("Expected an NVIDIA H100")
    name = args.name
    arch, original, stem, tau = MODELS[name]
    revision = (Path(CACHE_DIR) / ("models--" + original.replace("/", "--")) / "refs/main").read_text().strip()
    settings = dict(model=name, original=original, revision=revision, checkpoint=f"best_{stem}.pt",
                    threshold=tau, batch=BATCH, torch=torch.__version__, transformers=transformers.__version__,
                    gpu="CPU" if args.preflight else torch.cuda.get_device_name(device), arch=arch,
                    selected=SELECTED[name], control_prefix=CONTROLS.get(name))
    if arch == "cohere_v9":
        settings.update(stage1=STAGE1, nll_threshold=.28)
    print("Loading", settings, flush=True)
    group = models(name, args.weights, device)
    if args.preflight:
        print("Verified", name, list(group))
        return
    check_exclusive()
    rng = np.random.default_rng(3830)
    with torch.inference_mode():
        for length in (32000, 128000):
            dummy = [rng.normal(0, .01, length).astype(np.float32) for _ in range(4)]
            for mode, (model, passes) in group.items():
                if len(model.transcribe(dummy, device, num_loops=passes)) != len(dummy):
                    raise ValueError("Warmup lost a clip")
        torch.cuda.synchronize()
        print("Warmup complete", flush=True)
        for key in (TREBLE, *COUNTS):
            path = args.work / f"{key}.json"
            if path.exists():
                if json.loads(path.read_bytes())["settings"] != settings:
                    raise ValueError("Incompatible run in output folder")
                continue
            source = args.treble if key == TREBLE else args.cache / f"ws1_r0_{key}.pt"
            rows = torch.load(source, map_location="cpu", weights_only=False)
            if key == TREBLE:
                from paper_release.eval.treble_paired import digest
                if digest(rows) != TREBLE_HASH:
                    raise ValueError("Treble10 audio does not match the paper")
            report = run_split(group, rows, key, device)
            del rows
            write_atomic(path, dict(report, settings=settings))
            print(name, key, {m: round(sum(t), 2) for m, t in report["seconds"].items()}, flush=True)


def timing(samples, times):
    if any(not math.isfinite(t) or t <= 0 for t in times):
        raise ValueError("Invalid batch time")
    seconds = math.fsum(times)
    return dict(seconds=seconds, rtfx=samples / 16000 / seconds)


def score(args):
    from normalizer.eval_utils import align_manifests, merge_chunked_manifest

    report = {"sets": {}}
    total_samples = 0
    modes = MODES + (("lora", "scalar") if args.name in CONTROLS else ())
    times = {m: [] for m in modes}
    for key, count in {**COUNTS, TREBLE: 3085}.items():
        data = json.loads((args.work / f"{key}.json").read_bytes())
        if (data["split"] != key or data["settings"]["model"] != args.name
                or report.setdefault("settings", data["settings"]) != data["settings"]
                or len(data["manifest"]) != count or data["settings"]["batch"] != BATCH):
            raise ValueError(f"Inconsistent input: {key}")
        samples = data["audio_samples"]
        if key != TREBLE:
            total_samples += samples
        result = dict(clips=count, audio_samples=samples, order_sha256=data["order_sha256"])
        manifests = []
        for m in modes:
            rows = [dict(r, pred_text=h, time=None, duration=None)
                    for r, h in zip(data["manifest"], data["predictions"][m], strict=True)]
            merged = merge_chunked_manifest(rows)
            if len(merged) != (6 if key == "earnings22_cleaned_aa_chunked" else count):
                raise ValueError("Bad recording count")
            manifests.append(merged)
        scores = align_manifests(manifests, language="en", num_workers=6)
        for mode, metrics in zip(modes, scores, strict=True):
            elapsed = data["seconds"][mode]
            if len(elapsed) != math.ceil(count / BATCH):
                raise ValueError("Bad batch count")
            if key != TREBLE:
                times[mode].extend(elapsed)
            result[mode] = dict(wer=100 * metrics["err_rate"], words=metrics["ref_len"],
                                edits=metrics["total"], **timing(samples, elapsed))
        report["sets"][key] = result
        print(key, [round(result[m]["wer"], 3) for m in modes], flush=True)
    report["summary"] = {}
    for mode in modes:
        per_set = [report["sets"][key][mode]["wer"] for key in COUNTS]
        report["summary"][mode] = dict(public7=statistics.mean(per_set[:7]), public10=statistics.mean(per_set),
                                       treble5=report["sets"][TREBLE][mode]["wer"],
                                       **timing(total_samples, times[mode]))
    print(report["summary"], flush=True)
    write_atomic(args.work / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("--weights", type=Path, default=Path("checkpoints"))
    parser.add_argument("--cache", type=Path, default=Path("/dev/shm/oasr_v118_eval_cache"))
    parser.add_argument("--treble", type=Path, default=Path("treble5.pt"))
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    args.work.mkdir(exist_ok=True, parents=True)
    (score if args.score else measure)(args)
