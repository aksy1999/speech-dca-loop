"""Deadlock-Free Parallel 3-GPU Clean-Ground-Truth & Treble10 Far-Field Robustness Benchmark
(`paper_release/eval/eval_clean_gt_and_treble_robustness.py`).

Evaluates Base vs. Ours (+ DCA + Looping) on clean-reference (`LibriSpeech`, ~0% label noise)
speech across six standardized acoustic conditions following Treble Technologies FFASR & URGENT:
  1. `ls_other_clean`     : Dry `LibriSpeech test-other` (2,939 utts)
  2. `ls_other_codec_8khz`: Telephone `8 kHz` G.711 mu-law codec (`LibriSpeech test-other`)
  3. `ls_other_codec_5khz`: Severe `5 kHz` narrowband rolloff + mu-law (`LibriSpeech test-other`)
  4. `treble10_farfield`  : Public `treble-technologies/Treble10-Speech` (`speech_mono`, all 3,085
                            wave-simulated DG-FEM room utterances across 10 furnished rooms)
  5. `treble10_snr10db`   : `Treble10-Speech` Far-Field + `10 dB` MUSAN noise (FFASR Mid-SNR)
  6. `treble10_snr5db`    : `Treble10-Speech` Far-Field + `5 dB` MUSAN noise (FFASR Low-SNR)
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from typing import Dict, List

os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio.functional as AF
import transformers

transformers.PreTrainedModel.set_use_kernels = lambda self, *a, **kw: None
torch.set_num_threads(2)
torch.backends.mkldnn.enabled = False
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "pydeps", ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from normalizer.eval_utils import score_manifest
from paper_release.utils.hub_datasets import DATA_ROOT, load_full_test_split
from paper_release.utils.hub_datasets import run_dist_wav_list_eval
from paper_release.data.multicond_dataset import _mulaw_codec_quantize
from paper_release.eval.eval_all_unified_benchmarks import build_model_for_eval
from paper_release.models.qwen_asr_v2 import QwenASRDeliberationSTSDCAV2
from paper_release.models.train_v3_transfer import CACHE_DIR, CKPT_DIR, RESULTS_DIR, load_musan_noise_clips

SHM_ROB = Path("/dev/shm/oasr_robustness_cache")


def _degrade_codec(wav: np.ndarray, sr_low: int, cutoff_hz: float) -> np.ndarray:
    L = len(wav)
    if L < 800:
        return wav
    sp = np.fft.rfft(wav)
    freqs = np.fft.rfftfreq(L, d=1.0 / 16000.0)
    roll = 1.0 / (1.0 + ((freqs / cutoff_hz) ** 16))
    filt = np.fft.irfft(sp * roll, n=L).astype(np.float32)
    tw = torch.from_numpy(filt).unsqueeze(0)
    res = AF.resample(AF.resample(tw, 16000, sr_low), sr_low, 16000).squeeze(0).numpy().astype(np.float32)
    res = res[:L] if len(res) >= L else np.pad(res, (0, L - len(res)))
    return _mulaw_codec_quantize(res, mu=255.0)


def _add_deterministic_snr_noise(wav: np.ndarray, noise_bank: List[np.ndarray], snr_db: float, idx: int) -> np.ndarray:
    L = len(wav)
    if L < 800 or not noise_bank:
        return wav
    rng = random.Random(20261212 + idx * 7919 + int(snr_db * 100))
    nb = noise_bank[idx % len(noise_bank)]
    if len(nb) >= L:
        s0 = rng.randint(0, len(nb) - L)
        noise = nb[s0 : s0 + L]
    else:
        noise = np.resize(nb, L)
    sig_rms = float(np.sqrt(np.mean(wav * wav) + 1e-8))
    n_rms = float(np.sqrt(np.mean(noise * noise) + 1e-8))
    out = wav + noise * ((sig_rms / max(1e-6, n_rms)) * (10.0 ** (-snr_db / 20.0)))
    pk = float(np.max(np.abs(out)) + 1e-8)
    if pk > 0.98:
        out = out * (0.95 / pk)
    return out.astype(np.float32)


def ensure_shm_robustness_suites() -> None:
    SHM_ROB.mkdir(parents=True, exist_ok=True)
    suites_pt = SHM_ROB / "all_6_suites.pt"
    if suites_pt.exists():
        return

    print("[ROBUSTNESS] Building & caching 6 clean-GT + Treble10 suites into /dev/shm...", flush=True)
    musan_cache = CKPT_DIR / "musan_1000_cache.pt"
    noise_bank = torch.load(musan_cache, map_location="cpu", weights_only=False) if musan_cache.exists() else load_musan_noise_clips(400)

    ls_other = load_full_test_split(
        "librispeech_test_other",
        "parquet",
        str(DATA_ROOT / "hf-audio__open-asr-leaderboard/librispeech/test.other-00000-of-00001.parquet"),
        rank=0,
        world_size=1,
    )
    c8_rows = [
        {"idx": i, "wav": _degrade_codec(r["wav"], 8000, 3600.0), "text": r["text"], "audio_filepath": f"c8_{i}"}
        for i, r in enumerate(ls_other)
    ]
    c5_rows = [
        {"idx": i, "wav": _degrade_codec(r["wav"], 5000, 2350.0), "text": r["text"], "audio_filepath": f"c5_{i}"}
        for i, r in enumerate(ls_other)
    ]

    payload = {
        "ls_other_clean": ls_other,
        "ls_other_codec_8khz": c8_rows,
        "ls_other_codec_5khz": c5_rows,
        **treble_suites(noise_bank),
    }
    tmp = SHM_ROB / f".tmp_{os.getpid()}_suites.pt"
    torch.save(payload, tmp)
    os.replace(tmp, suites_pt)
    print(f"[ROBUSTNESS] Cached all 6 suites ({len(payload['treble10_farfield'])} Treble10 + {len(ls_other)} LS-Other) -> {suites_pt}", flush=True)


def treble_shard(filename, folder=None):
    """Use the same two mono files for the waveform, speaker and alignment paths."""
    local = (folder or DATA_ROOT / "treble-technologies__Treble10-Speech") / filename
    if folder is not None or local.is_file():
        return str(local)
    return hf_hub_download("treble-technologies/Treble10-Speech", filename, repo_type="dataset",
                           revision="ecbe24d87ac4225e4da0cffa598c3cdd9a7a9de9", cache_dir=CACHE_DIR)


def treble_suites(noise_bank: List[np.ndarray], *, folder=None) -> Dict[str, List[dict]]:
    """Rebuild only the paired Treble10 conditions, preserving shard order and noise seeds."""
    if not noise_bank:
        raise ValueError("MUSAN clips are required; refusing to label unmodified audio as noisy")
    shard_names = ["data/speech_mono-00000-of-00002.parquet", "data/speech_mono-00001-of-00002.parquet"]
    treble_rows: List[dict] = []
    g_idx = 0
    for sn in shard_names:
        fp = treble_shard(sn, folder)
        t = pq.read_table(fp, columns=["audio", "transcript", "filename"])
        auds = t["audio"].to_pylist()
        txts = t["transcript"].to_pylist()
        fns = t["filename"].to_pylist()
        for i in range(t.num_rows):
            w, sr = sf.read(io.BytesIO(auds[i]["bytes"]), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1).astype(np.float32)
            if int(sr) != 16000:
                w = AF.resample(torch.from_numpy(w).unsqueeze(0), int(sr), 16000).squeeze(0).numpy().astype(np.float32)
            treble_rows.append({"idx": g_idx, "wav": w.astype(np.float32), "text": str(txts[i]), "audio_filepath": str(fns[i])})
            g_idx += 1

    t10_rows = [
        {"idx": i, "wav": _add_deterministic_snr_noise(r["wav"], noise_bank, 10.0, i), "text": r["text"], "audio_filepath": f"t10_{i}"}
        for i, r in enumerate(treble_rows)
    ]
    t5_rows = [
        {"idx": i, "wav": _add_deterministic_snr_noise(r["wav"], noise_bank, 5.0, i), "text": r["text"], "audio_filepath": f"t5_{i}"}
        for i, r in enumerate(treble_rows)
    ]

    return {
        "treble10_farfield": treble_rows,
        "treble10_snr10db": t10_rows,
        "treble10_snr5db": t5_rows,
    }


def run_model_group(group_name: str) -> None:
    device = torch.device("cuda:0")
    tok_p = Path.home() / ".cache" / "huggingface" / "token"
    hf_token = tok_p.read_text().strip() if tok_p.exists() else None

    suites = torch.load(SHM_ROB / "all_6_suites.pt", map_location="cpu", weights_only=False)

    groups = {
        "g1": [
            ("whisper_turbo", "base", "whisper", "stock", "openai/whisper-large-v3-turbo", 1, 48),
            ("whisper_turbo", "ours", "whisper", "ours", str(CKPT_DIR / "best_v3_openai_whisper_turbo_abl_full_cdr_ppc.pt"), 2, 48),
            ("parakeet_0p6b", "base", "parakeet_tdt_vec", "stock", "nvidia/parakeet-tdt-0.6b-v3", 1, 96),
            ("parakeet_0p6b", "ours", "parakeet_tdt_vec", "ours", str(CKPT_DIR / "best_v3_parakeet_0p6b_v3_full_cdr_ppc.pt"), 2, 96),
        ],
        "g2": [
            ("oruk_2b", "base", "qwen_asr", "stock", "oruk/oruk-fourier-2b", 1, 48),
            ("oruk_2b", "ours", "qwen_v2_oruk", "ours", str(CKPT_DIR / "best_oruk_fourier_2b_stage2.pt"), 3, 40),
        ],
        "g3": [
            ("cohere_2p0", "base", "cohere", "stock", "CohereLabs/cohere-transcribe-2.0", 1, 64),
            ("cohere_2p0", "ours", "cohere_v9", "ours", str(CKPT_DIR / "best_cohere_v9_r1_hollow.pt"), 2, 64),
        ],
    }

    part_out: Dict[str, dict] = {}
    for mkey, variant, arch, mode, target, loops, bs in groups[group_name]:
        print(f"=== [{group_name} | {mkey} | {variant.upper()}] ===", flush=True)
        if arch == "qwen_v2_oruk":
            model = QwenASRDeliberationSTSDCAV2.from_checkpoint(target, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
        else:
            c_tau = 0.05 if arch == "cohere_v9" else (0.30 if arch == "whisper" else (0.36 if "parakeet" in arch else None))
            model = build_model_for_eval(arch, mode, target, device, hf_token, clarity_tau=c_tau)
        model.eval()
        sil = [np.zeros((16000 * 3,), dtype=np.float32) for _ in range(4)]
        _ = model.transcribe(sil, device, num_loops=loops)
        torch.cuda.synchronize(device)

        res = {}
        for sname, rows in suites.items():
            fn = lambda ws, _k=loops: model.transcribe(ws, device, num_loops=_k)
            mf, td, tt = run_dist_wav_list_eval(fn, rows, device, rank=0, world_size=1, batch_size=bs)
            sc = score_manifest(mf, language="en", num_workers=4)
            rx = round(td / max(1e-6, tt), 1)
            res[sname] = {"wer": round(float(sc["wer"]), 2), "rtfx": rx, "num_utts": len(mf)}
            print(f"  [{mkey}:{variant}] {sname:22s} -> WER={sc['wer']:6.2f}% | RTFx={rx:6.1f}x", flush=True)

        part_out.setdefault(mkey, {})[variant] = res
        del model
        gc.collect()
        torch.cuda.empty_cache()

    (SHM_ROB / f"res_{group_name}.json").write_text(json.dumps(part_out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", type=str, default="", choices=["", "g1", "g2", "g3"])
    args = ap.parse_args()

    if args.group:
        run_model_group(args.group)
        return

    ensure_shm_robustness_suites()

    py = sys.executable
    e1, e2, e3 = dict(os.environ), dict(os.environ), dict(os.environ)
    e1["CUDA_VISIBLE_DEVICES"] = "1"
    e2["CUDA_VISIBLE_DEVICES"] = "2"
    e3["CUDA_VISIBLE_DEVICES"] = "3"

    p1 = subprocess.Popen([py, "-m", "paper_release.eval.eval_clean_gt_and_treble_robustness", "--group", "g1"], env=e1)
    p2 = subprocess.Popen([py, "-m", "paper_release.eval.eval_clean_gt_and_treble_robustness", "--group", "g2"], env=e2)
    p3 = subprocess.Popen([py, "-m", "paper_release.eval.eval_clean_gt_and_treble_robustness", "--group", "g3"], env=e3)

    rc1, rc2, rc3 = p1.wait(), p2.wait(), p3.wait()
    assert rc1 == 0 and rc2 == 0 and rc3 == 0, f"Group failed: rc=({rc1}, {rc2}, {rc3})"

    merged: Dict[str, dict] = {}
    for g in ("g1", "g2", "g3"):
        part = json.loads((SHM_ROB / f"res_{g}.json").read_text())
        for mk, mv in part.items():
            merged.setdefault(mk, {}).update(mv)

    out_p = RESULTS_DIR / "clean_gt_and_treble10_robustness.json"
    out_p.write_text(json.dumps(merged, indent=2))
    print(f"\n[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
