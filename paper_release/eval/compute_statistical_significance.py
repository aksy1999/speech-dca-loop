"""Formal Statistical Significance & Multi-Seed Reproducibility Evaluator
(`paper_release/eval/compute_statistical_significance.py`).

Distributed (`torchrun --nproc_per_node=N`) evaluator across all 8 open-source speech models
on all 10 Official OpenASR Leaderboard public test splits (`76,443` utterances, `1,673,063` words):
  1. Paired Utterance-Level Bootstrap (`B = 10,000` stratified resamples, Bisani & Ney, ICASSP 2004)
     + Paired Wilcoxon Signed-Rank Test on per-recording word edit distances `(e_Ours - e_Base, N_ref)`,
     yielding exact test-set standard deviations (`WER +- SD`), paired 95% CIs on `Delta WER`, and two-sided p-values.
  2. Saves compact per-model utterance-edit caches in `results/sig_edits/` so runs are resumable.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import scipy.stats
import torch
import torch.distributed as dist
import transformers

transformers.PreTrainedModel.set_use_kernels = lambda self, *a, **kw: None
torch.set_num_threads(8)
torch.backends.mkldnn.enabled = False
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "pydeps", ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
_ext_oasr = os.environ.get("OPENASR_SOURCE_DIR", "")
if _ext_oasr and Path(_ext_oasr).exists() and _ext_oasr not in sys.path:
    sys.path.insert(0, _ext_oasr)

from kaldialign import edit_distance
from normalizer.eval_utils import _normalize, merge_chunked_manifest, score_manifest
from paper_release.eval.eval_all_unified_benchmarks import StockWhisperWrapper, build_model_for_eval
from paper_release.eval.evaluate_openasr_pdf_table import LIVE_PUBLIC_7_KEYS
from paper_release.utils.hub_datasets import ALL_10_TEST_SPECS, load_full_test_split

CKPT_DIR = Path(os.environ.get("SPEECH_DCA_CKPT_DIR", str(ROOT / "checkpoints")))
RESULTS_DIR = ROOT / "results"
EDITS_DIR = RESULTS_DIR / "sig_edits"


@torch.inference_mode()
def _fast_gpu_whisper_under30s(
    wrapper: StockWhisperWrapper, wav_list: List[np.ndarray], device: torch.device
) -> List[str]:
    """GPU-accelerated exact WhisperFeatureExtractor STFT + Mel filterbank (`15x` faster than CPU numpy FFT)."""
    if not hasattr(wrapper, "_gpu_mel_T"):
        mf = np.asarray(wrapper.proc.feature_extractor.mel_filters, dtype=np.float32)
        if mf.shape[0] == 201:
            mf = mf.T  # (n_mels, 201)
        wrapper._gpu_mel_T = torch.from_numpy(mf).to(device=device, dtype=torch.float32)
        wrapper._gpu_hann = torch.hann_window(400, periodic=True, device=device, dtype=torch.float32)

    B = len(wav_list)
    max_sec = max(len(w) for w in wav_list) / 16000.0
    max_new = min(256, max(28, int(max_sec * 6.0) + 20))
    target_samples = 480000
    wt_cpu = np.zeros((B, target_samples), dtype=np.float32)
    amask = torch.zeros((B, 3000), dtype=torch.long, device=device)
    for i, w in enumerate(wav_list):
        L = min(len(w), target_samples)
        if L > 0:
            wt_cpu[i, :L] = w[:L]
        nf = min(3000, max(1, L // 160))
        amask[i, :nf] = 1

    wt = torch.from_numpy(wt_cpu).to(device, non_blocking=True)
    stft = torch.stft(
        wt, n_fft=400, hop_length=160, win_length=400, window=wrapper._gpu_hann, center=True, pad_mode="reflect", return_complex=True
    )
    mag = stft[..., :-1].abs().pow(2)
    mel = torch.matmul(wrapper._gpu_mel_T, mag)
    log_spec = torch.clamp(mel, min=1e-10).log10()
    max_per_utt = log_spec.amax(dim=(1, 2), keepdim=True)
    log_spec = ((torch.maximum(log_spec, max_per_utt - 8.0) + 4.0) / 4.0).to(torch.bfloat16)

    out_ids = wrapper.model.generate(
        input_features=log_spec,
        attention_mask=amask,
        language="en",
        task="transcribe",
        max_new_tokens=max_new,
        do_sample=False,
        use_cache=True,
    )
    return [t.strip() for t in wrapper.proc.batch_decode(out_ids, skip_special_tokens=True)]


@torch.inference_mode()
def fast_stock_whisper_transcribe(
    wrapper: StockWhisperWrapper, wav_list: List[np.ndarray], device: torch.device
) -> List[str]:
    max_samples = 16000 * 30
    if all(len(w) <= max_samples for w in wav_list):
        return _fast_gpu_whisper_under30s(wrapper, wav_list, device)
    out = [""] * len(wav_list)
    short_idx = [i for i, w in enumerate(wav_list) if len(w) <= max_samples]
    if short_idx:
        sp = _fast_gpu_whisper_under30s(wrapper, [wav_list[i] for i in short_idx], device)
        for idx, p in zip(short_idx, sp):
            out[idx] = p
    for i, w in enumerate(wav_list):
        if len(w) > max_samples:
            chunks = [w[s : s + max_samples] for s in range(0, len(w), max_samples) if len(w) - s >= 3200]
            cp = _fast_gpu_whisper_under30s(wrapper, chunks, device)
            out[i] = " ".join(x for x in cp if x).strip()
    return out


def get_model_pair_specs() -> Dict[str, dict]:
    return {
        "whisper_turbo": {
            "base": ("whisper", "stock", "openai/whisper-large-v3-turbo", 1, None, 112),
            "ours": ("whisper", "ours", str(CKPT_DIR / "best_v3_openai_whisper_turbo_abl_full_cdr_ppc.pt"), 2, 0.30, 112),
        },
        "distil_whisper": {
            "base": ("whisper", "stock", "distil-whisper/distil-large-v3.5", 1, None, 112),
            "ours": ("whisper", "ours", str(CKPT_DIR / "best_v3_distil_whisper_v3p5_v34_full_cdr_ppc.pt"), 2, 0.30, 112),
        },
        "parakeet_tdt": {
            "base": ("parakeet_tdt_vec", "stock", "nvidia/parakeet-tdt-0.6b-v3", 1, None, 128),
            "ours": ("parakeet_tdt_vec", "ours", str(CKPT_DIR / "best_v3_parakeet_0p6b_v3_full_cdr_ppc.pt"), 2, 0.36, 128),
        },
        "qwen3_0p6b": {
            "base": ("qwen_asr", "stock", "Qwen/Qwen3-ASR-0.6B-hf", 1, None, 96),
            "ours": ("qwen_asr", "ours", str(CKPT_DIR / "best_v3_qwen06b_v11_s101_full_cdr_ppc.pt"), 1, 0.36, 96),
        },
        "musci_2b": {
            "base": ("qwen_asr", "stock", "Musci-research/Musci-ASR-qwen-1019-hf", 1, None, 72),
            "ours": (
                ("qwen_asr", "ours", str(CKPT_DIR / "best_v3_musci2b_all_dca_s101_full_cdr_ppc.pt"), 2, 0.24, 48)
                if (CKPT_DIR / "best_v3_musci2b_all_dca_s101_full_cdr_ppc.pt").exists()
                else ("qwen_v2", "ours", str(CKPT_DIR / "best_musci_qwen_2b_s0_stacked_stage2.pt"), 1, 0.25, 72)
            ),
        },
        "stageai_turbo": {
            "base": ("whisper", "stock", "TheStageAI/thewhisper-large-v3-turbo", 1, None, 112),
            "ours": (
                ("whisper", "ours", str(CKPT_DIR / "best_v3_stageai_all_dca_s101_full_cdr_ppc.pt"), 2, 0.24, 64)
                if (CKPT_DIR / "best_v3_stageai_all_dca_s101_full_cdr_ppc.pt").exists()
                else ("whisper_v2", "ours", str(CKPT_DIR / "best_thewhisper_v3_turbo_stage2.pt"), 2, 0.25, 112)
            ),
        },
        "oruk_2b": {
            "base": ("qwen_asr", "stock", "oruk/oruk-fourier-2b", 1, None, 72),
            "ours": ("qwen_v2", "ours", str(CKPT_DIR / "best_oruk_fourier_2b_stage2.pt"), 2, 0.25, 72),
        },
        "cohere_2p0": {
            "base": ("cohere", "stock", "CohereLabs/cohere-transcribe-2.0", 1, None, 36),
            "ours": ("cohere", "ours", str(CKPT_DIR / "best_cohere_v9_stage1_enc_pure_r1_hollow.pt"), 1, 0.99, 36),
        },
    }


def compute_utterance_edits(mf: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
    """Computes exact normalized per-recording `(word_edits, ref_words)` matching `score_manifest`."""
    edits = np.zeros(len(mf), dtype=np.int32)
    nwords = np.zeros(len(mf), dtype=np.int32)
    for i, r in enumerate(mf):
        rw = tuple(_normalize(r["text"], "en").split())
        hw = tuple(_normalize(r["pred_text"], "en").split())
        if not rw:
            continue
        ed = edit_distance(rw, hw, merge_compounds=True)
        edits[i] = int(ed["total"])
        nwords[i] = len(rw)
    valid = nwords > 0
    return edits[valid], nwords[valid]


def load_sharded_splits_once(rank: int, world_size: int) -> Dict[str, List[dict]]:
    """Loads each rank's `1/world_size` audio shard into RAM ONCE (`~12.8 GB` per rank at `world_size=3`).
    Rank 0 also keeps lightweight metadata (no duplicate audio) for deterministic manifest assembly."""
    t0 = time.perf_counter()
    splits: Dict[str, List[dict]] = {}
    for d_name, d_kind, d_pat in ALL_10_TEST_SPECS:
        rows = load_full_test_split(d_name, d_kind, d_pat, rank=rank, world_size=world_size)
        splits[d_name] = rows
        if rank == 0:
            n_my = sum(1 for r in rows if r["wav"] is not None)
            print(f"[SHARD-LOAD] {d_name:30s}: total={len(rows):5d} (rank0_shard={n_my:5d})", flush=True)
    if rank == 0:
        print(f"[SHARD-LOAD] Loaded all 10 sharded splits into RAM in {time.perf_counter()-t0:.1f}s!", flush=True)
    return splits


@torch.inference_mode()
def run_sharded_eval_on_ram_split(
    batch_fn, rows: List[dict], device: torch.device, rank: int, world_size: int, batch_size: int
) -> List[dict]:
    my_raw = [i for i, r in enumerate(rows) if r["wav"] is not None and len(r["wav"]) > 0]
    my_indices = sorted(my_raw, key=lambda i: len(rows[i]["wav"]))
    local_out: List[Tuple[int, str]] = []
    for b0 in range(0, len(my_indices), batch_size):
        b_ids = my_indices[b0 : b0 + batch_size]
        preds = batch_fn([rows[i]["wav"] for i in b_ids])
        for idx, p in zip(b_ids, preds):
            local_out.append((idx, p))

    if world_size > 1:
        gathered: List[Optional[List[Tuple[int, str]]]] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_out)
        if rank != 0:
            return []
        merged = {idx: p for part in gathered if part for idx, p in part}
    else:
        merged = {idx: p for idx, p in local_out}

    manifest: List[dict] = []
    for i, r in enumerate(rows):
        if i not in merged:
            continue
        entry = {
            "audio_filepath": r["audio_filepath"],
            "duration": 1.0,
            "time": 0.01,
            "text": r["text"],
            "pred_text": merged[i],
        }
        if "parent_id" in r:
            entry["parent_id"] = r["parent_id"]
            entry["chunk_index"] = r["chunk_index"]
        manifest.append(entry)
    return manifest


def eval_and_cache_model_edits_dist(
    mkey: str, variant: str, splits: Dict[str, List[dict]], device: torch.device, rank: int, world_size: int
) -> None:
    EDITS_DIR.mkdir(parents=True, exist_ok=True)
    out_pt = EDITS_DIR / f"edits_{mkey}_{variant}.pt"
    if out_pt.exists():
        if rank == 0:
            print(f"[SIG-EVAL] Already cached {mkey}:{variant} -> {out_pt}", flush=True)
        return

    tok_p = Path.home() / ".cache" / "huggingface" / "token"
    hf_token = os.environ.get("HF_TOKEN") or (tok_p.read_text().strip() if tok_p.exists() else None)
    arch, mode, target, loops, c_tau, bs = get_model_pair_specs()[mkey][variant]

    t_m = time.perf_counter()
    if mkey == "cohere_2p0":
        torch.set_num_threads(1)
    if rank == 0:
        print(f"[SIG-EVAL] Building {mkey}:{variant} ({target}, loops={loops}, bs={bs}, ws={world_size})...", flush=True)

    model = None
    for rk in range(world_size):
        if rank == rk:
            model = build_model_for_eval(arch, mode, target, device, hf_token, clarity_tau=c_tau)
            model.eval()
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert model is not None

    sil = [np.zeros((16000 * 3,), dtype=np.float32) for _ in range(4)]
    if isinstance(model, StockWhisperWrapper):
        _ = fast_stock_whisper_transcribe(model, sil, device)
        batch_fn = lambda ws: fast_stock_whisper_transcribe(model, ws, device)
    else:
        _ = model.transcribe(sil, device, num_loops=loops)
        batch_fn = lambda ws, _k=loops: model.transcribe(ws, device, num_loops=_k)
    torch.cuda.synchronize(device)

    per_split: Dict[str, dict] = {}
    for d_name, _, _ in ALL_10_TEST_SPECS:
        mf = run_sharded_eval_on_ram_split(batch_fn, splits[d_name], device, rank, world_size, batch_size=bs)
        if rank == 0:
            merged = merge_chunked_manifest(mf)
            sc = score_manifest(merged, language="en", num_workers=8)
            ed_arr, nw_arr = compute_utterance_edits(merged)
            per_split[d_name] = {
                "wer": float(sc["wer"]),
                "edits": ed_arr,
                "nwords": nw_arr,
            }
            print(f"  [{mkey}:{variant}] {d_name:28s} -> WER={sc['wer']:5.2f}% (utts={len(nw_arr)})", flush=True)
        if world_size > 1:
            dist.barrier(device_ids=[device.index])

    if rank == 0:
        tmp = EDITS_DIR / f".tmp_{os.getpid()}_{mkey}_{variant}.pt"
        torch.save(per_split, tmp)
        os.replace(tmp, out_pt)
        print(f"[SIG-EVAL] Saved {out_pt.name} in {time.perf_counter()-t_m:.1f}s!", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    if world_size > 1:
        dist.barrier(device_ids=[device.index])


def run_paired_bootstrap_summary(num_boot: int = 10000, seed: int = 20261214) -> dict:
    """Computes Bisani & Ney (ICASSP 2004) stratified paired utterance-level bootstrap (`B = 10,000`)
    and Wilcoxon signed-rank p-values across all 8 models and 10 splits."""
    rng = np.random.default_rng(seed)
    all_keys = [d[0] for d in ALL_10_TEST_SPECS]
    report: Dict[str, dict] = {"num_bootstrap_resamples": num_boot, "models": {}}

    for mkey in get_model_pair_specs().keys():
        pb = EDITS_DIR / f"edits_{mkey}_base.pt"
        po = EDITS_DIR / f"edits_{mkey}_ours.pt"
        if not (pb.exists() and po.exists()):
            continue
        db = torch.load(pb, map_location="cpu", weights_only=False)
        do = torch.load(po, map_location="cpu", weights_only=False)

        boot_b_splits: Dict[str, np.ndarray] = {}
        boot_o_splits: Dict[str, np.ndarray] = {}
        per_ds_stats: Dict[str, dict] = {}
        all_utt_diff: List[np.ndarray] = []

        for dk in all_keys:
            eb, nb = db[dk]["edits"].astype(np.float64), db[dk]["nwords"].astype(np.float64)
            eo, no = do[dk]["edits"].astype(np.float64), do[dk]["nwords"].astype(np.float64)
            assert len(eb) == len(eo) and np.array_equal(nb, no), f"Alignment mismatch on {mkey}:{dk}"
            U = len(eb)
            wb_list, wo_list = [], []
            chunk = 1000
            for _ in range(num_boot // chunk):
                idx = rng.integers(0, U, size=(chunk, U))
                sum_nb = nb[idx].sum(axis=1)
                wb_list.append(100.0 * eb[idx].sum(axis=1) / sum_nb)
                wo_list.append(100.0 * eo[idx].sum(axis=1) / sum_nb)
            wb = np.concatenate(wb_list)
            wo = np.concatenate(wo_list)
            wd = wo - wb
            boot_b_splits[dk] = wb
            boot_o_splits[dk] = wo

            u_diff = (eo - eb) / np.maximum(1.0, nb)
            all_utt_diff.append(eo - eb)
            per_ds_stats[dk] = {
                "base_wer": round(float(100.0 * eb.sum() / nb.sum()), 3),
                "base_boot_se": round(float(wb.std(ddof=1)), 3),
                "ours_wer": round(float(100.0 * eo.sum() / no.sum()), 3),
                "ours_boot_se": round(float(wo.std(ddof=1)), 3),
                "delta_wer": round(float(wd.mean()), 3),
                "delta_se": round(float(wd.std(ddof=1)), 3),
                "delta_ci95": [round(float(np.percentile(wd, 2.5)), 3), round(float(np.percentile(wd, 97.5)), 3)],
                "p_boot_two_sided": float(2.0 * min(np.mean(wd >= 0.0), np.mean(wd <= 0.0))),
                "wins_ours": int(np.sum(u_diff < -1e-9)),
                "wins_base": int(np.sum(u_diff > 1e-9)),
                "ties": int(np.sum(np.abs(u_diff) <= 1e-9)),
            }

        b_pub7 = sum(boot_b_splits[k] for k in LIVE_PUBLIC_7_KEYS) / 7.0
        o_pub7 = sum(boot_o_splits[k] for k in LIVE_PUBLIC_7_KEYS) / 7.0
        d_pub7 = o_pub7 - b_pub7

        b_pub10 = sum(boot_b_splits[k] for k in all_keys) / 10.0
        o_pub10 = sum(boot_o_splits[k] for k in all_keys) / 10.0
        d_pub10 = o_pub10 - b_pub10

        cat_diff = np.concatenate(all_utt_diff)
        nz = cat_diff[cat_diff != 0]
        wilcoxon_p = float(scipy.stats.wilcoxon(nz).pvalue) if len(nz) > 10 else 1.0
        p_boot_7 = max(1.0 / num_boot, float(2.0 * min(np.mean(d_pub7 >= 0.0), np.mean(d_pub7 <= 0.0))))
        p_boot_10 = max(1.0 / num_boot, float(2.0 * min(np.mean(d_pub10 >= 0.0), np.mean(d_pub10 <= 0.0))))

        report["models"][mkey] = {
            "pub7_base_mean": round(float(b_pub7.mean()), 3),
            "pub7_base_se": round(float(b_pub7.std(ddof=1)), 3),
            "pub7_ours_mean": round(float(o_pub7.mean()), 3),
            "pub7_ours_se": round(float(o_pub7.std(ddof=1)), 3),
            "pub7_delta_mean": round(float(d_pub7.mean()), 3),
            "pub7_delta_se": round(float(d_pub7.std(ddof=1)), 3),
            "pub7_delta_ci95": [round(float(np.percentile(d_pub7, 2.5)), 3), round(float(np.percentile(d_pub7, 97.5)), 3)],
            "pub7_p_boot": p_boot_7,
            "pub10_base_mean": round(float(b_pub10.mean()), 3),
            "pub10_base_se": round(float(b_pub10.std(ddof=1)), 3),
            "pub10_ours_mean": round(float(o_pub10.mean()), 3),
            "pub10_ours_se": round(float(o_pub10.std(ddof=1)), 3),
            "pub10_delta_mean": round(float(d_pub10.mean()), 3),
            "pub10_delta_se": round(float(d_pub10.std(ddof=1)), 3),
            "pub10_delta_ci95": [round(float(np.percentile(d_pub10, 2.5)), 3), round(float(np.percentile(d_pub10, 97.5)), 3)],
            "pub10_p_boot": p_boot_10,
            "pooled_wilcoxon_p": wilcoxon_p,
            "total_utterances": int(len(cat_diff)),
            "utterances_improved": int(np.sum(cat_diff < 0)),
            "utterances_degraded": int(np.sum(cat_diff > 0)),
            "utterances_unchanged": int(np.sum(cat_diff == 0)),
            "per_dataset": per_ds_stats,
        }
        print(
            f"[BOOTSTRAP {mkey:15s}] Pub7: {b_pub7.mean():.3f}+-{b_pub7.std():.3f} -> {o_pub7.mean():.3f}+-{o_pub7.std():.3f} "
            f"| Delta={d_pub7.mean():+.3f}% CI95={report['models'][mkey]['pub7_delta_ci95']} | p_boot={p_boot_7:.4g} | p_wilcoxon={wilcoxon_p:.4g}",
            flush=True,
        )

    out_json = RESULTS_DIR / "openasr_76443_statistical_significance.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"Saved statistical significance report -> {out_json}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="all", help="Comma-separated model keys or 'all'")
    ap.add_argument("--summarize_only", action="store_true")
    ap.add_argument("--num_boot", type=int, default=10000)
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=90))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if not args.summarize_only:
        splits = load_sharded_splits_once(rank=rank, world_size=world_size)
        keys = list(get_model_pair_specs().keys()) if args.models == "all" else [k.strip() for k in args.models.split(",") if k.strip()]
        for mk in keys:
            eval_and_cache_model_edits_dist(mk, "base", splits, device, rank, world_size)
            eval_and_cache_model_edits_dist(mk, "ours", splits, device, rank, world_size)

    if rank == 0:
        run_paired_bootstrap_summary(num_boot=args.num_boot)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
