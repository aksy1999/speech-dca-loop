"""Deadlock-Free Parallel 3-GPU Estimation of Achievable WER / Reference-Noise Floor
Across All 10 Official OpenASR Leaderboard Datasets (`76,443` Utterances)
(`paper_release/eval/estimate_reference_noise_floor.py`).

Runs M = 4 architecturally independent frontier ASR model families across GPUs 1, 2, 3
with ZERO NCCL collective barriers:
  - GPU 1: `TheStageAI/thewhisper-large-v3-turbo` (Seq2Seq) + `ParakeetCorticalV3` (FastConformer-TDT)
  - GPU 2: `oruk/oruk-fourier-2b` (Audio-LLM)
  - GPU 3: `CohereHDDCALoopModel` (`CohereLabs/cohere-transcribe-2.0`, 48L Conformer-GQA)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, List

os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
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

from kaldialign import edit_distance
from normalizer.eval_utils import _normalize, merge_chunked_manifest, score_manifest
from paper_release.utils.hub_datasets import ALL_10_TEST_SPECS, load_full_test_split
from paper_release.utils.hub_datasets import run_dist_wav_list_eval
from paper_release.eval.eval_all_unified_benchmarks import build_model_for_eval
from paper_release.eval.evaluate_openasr_pdf_table import LIVE_PUBLIC_7_KEYS
from paper_release.models.train_v3_transfer import CKPT_DIR, RESULTS_DIR

SHM_DIR = Path("/dev/shm/oasr_floor_cache")


def ensure_shm_splits() -> None:
    SHM_DIR.mkdir(parents=True, exist_ok=True)
    for d_name, d_kind, d_pat in ALL_10_TEST_SPECS:
        fp = SHM_DIR / f"{d_name}.pt"
        if not fp.exists():
            print(f"[SHM-CACHE] Decoding {d_name} once into /dev/shm...", flush=True)
            rows = load_full_test_split(d_name, d_kind, d_pat, rank=0, world_size=1)
            tmp = SHM_DIR / f".tmp_{os.getpid()}_{d_name}.pt"
            torch.save(rows, tmp)
            os.replace(tmp, fp)


def run_worker(worker_key: str) -> None:
    device = torch.device("cuda:0")
    tok_p = Path.home() / ".cache" / "huggingface" / "token"
    hf_token = tok_p.read_text().strip() if tok_p.exists() else None

    specs_map = {
        "stageai": ("whisper", "stock", "TheStageAI/thewhisper-large-v3-turbo", 80),
        "parakeet": ("parakeet_tdt_vec", "ours", str(CKPT_DIR / "best_v3_parakeet_0p6b_v3_full_cdr_ppc.pt"), 96),
        "oruk2b": ("qwen_asr", "stock", "oruk/oruk-fourier-2b", 64),
        "cohere2": ("cohere", "ours", str(CKPT_DIR / "best_cohere_v9_stage1_enc_pure_r1_hollow.pt"), 80),
    }
    arch, mode, target, bs = specs_map[worker_key]
    out_pt = SHM_DIR / f"preds_{worker_key}.pt"
    if out_pt.exists():
        print(f"[WORKER {worker_key}] Already cached -> {out_pt}", flush=True)
        return

    print(f"[WORKER {worker_key}] Loading {target} on {os.environ.get('CUDA_VISIBLE_DEVICES')}...", flush=True)
    model = build_model_for_eval(arch, mode, target, device, hf_token)
    sil = [np.zeros((16000 * 3,), dtype=np.float32) for _ in range(4)]
    _ = model.transcribe(sil, device, num_loops=1)
    torch.cuda.synchronize(device)

    out_mfs: Dict[str, List[dict]] = {}
    for d_name, _, _ in ALL_10_TEST_SPECS:
        rows = torch.load(SHM_DIR / f"{d_name}.pt", map_location="cpu", weights_only=False)
        fn = lambda ws: model.transcribe(ws, device, num_loops=1)
        mf, _, _ = run_dist_wav_list_eval(fn, rows, device, rank=0, world_size=1, batch_size=bs)
        out_mfs[d_name] = merge_chunked_manifest(mf)
        sc = score_manifest(out_mfs[d_name], language="en", num_workers=4)
        print(f"  [{worker_key:8s}] {d_name:30s} -> WER={sc['wer']:5.2f}% ({len(out_mfs[d_name])} recs)", flush=True)
        del rows
        gc.collect()

    torch.save(out_mfs, out_pt)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def compute_split_floor_metrics(manifests_by_fam: List[List[dict]]) -> dict:
    M = len(manifests_by_fam)
    N = len(manifests_by_fam[0])

    model_ref_wers = [float(score_manifest(manifests_by_fam[m], language="en", num_workers=8)["wer"]) for m in range(M)]
    mean_model_ref = sum(model_ref_wers) / float(M)

    norm_refs = [tuple(_normalize(manifests_by_fam[0][i]["text"], "en").split()) for i in range(N)]
    norm_hyps = [[tuple(_normalize(manifests_by_fam[m][i]["pred_text"], "en").split()) for i in range(N)] for m in range(M)]

    pair_wers = []
    for a in range(M):
        for b in range(a + 1, M):
            tot_err_ab, tot_len_ab = 0, 0
            for i in range(N):
                ta, tb = norm_hyps[a][i], norm_hyps[b][i]
                if not ta and not tb:
                    continue
                ed_ab = edit_distance(ta, tb, merge_compounds=True)
                ed_ba = edit_distance(tb, ta, merge_compounds=True)
                tot_err_ab += ed_ab["total"] + ed_ba["total"]
                tot_len_ab += max(1, len(ta)) + max(1, len(tb))
            pair_wers.append(100.0 * tot_err_ab / max(1, tot_len_ab))
    mean_pair_wer = sum(pair_wers) / float(len(pair_wers))
    mom_floor = max(0.0, mean_model_ref - 0.5 * mean_pair_wer)

    tot_ref_words = 0
    oracle_errs = 0
    unanim_4of4_errs = 0
    consensus_3of4_errs = 0

    for i in range(N):
        ref_t = norm_refs[i]
        if not ref_t:
            continue
        tot_ref_words += len(ref_t)
        hyps = [norm_hyps[m][i] for m in range(M)]
        eds = [edit_distance(ref_t, h, merge_compounds=True)["total"] for h in hyps]
        oracle_errs += min(eds)

        if hyps[0] == hyps[1] == hyps[2] == hyps[3]:
            unanim_4of4_errs += eds[0]
            consensus_3of4_errs += eds[0]
        else:
            for m_idx in range(M):
                if hyps.count(hyps[m_idx]) >= 3:
                    consensus_3of4_errs += eds[m_idx]
                    break

    return {
        "num_recordings": N,
        "total_ref_words": tot_ref_words,
        "family_wers": {
            "seq2seq_stageai": round(model_ref_wers[0], 2),
            "tdt_parakeet": round(model_ref_wers[1], 2),
            "audiollm_oruk2b": round(model_ref_wers[2], 2),
            "conformer_cohere2": round(model_ref_wers[3], 2),
        },
        "mean_4family_wer": round(mean_model_ref, 3),
        "mean_pairwise_inter_family_wer": round(mean_pair_wer, 3),
        "mom_irreducible_floor_wer": round(mom_floor, 2),
        "oracle_4family_achievable_wer": round(100.0 * oracle_errs / max(1, tot_ref_words), 2),
        "consensus_3of4_mismatch_wer": round(100.0 * consensus_3of4_errs / max(1, tot_ref_words), 2),
        "unanimous_4of4_exact_utt_mismatch_wer": round(100.0 * unanim_4of4_errs / max(1, tot_ref_words), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default="", choices=["", "stageai", "parakeet", "oruk2b", "cohere2"])
    args = ap.parse_args()

    if args.worker:
        run_worker(args.worker)
        return

    ensure_shm_splits()

    py = sys.executable
    env_base = dict(os.environ)

    # Launch 3 independent GPU workers in parallel across GPUs 1, 2, 3 (NEVER GPU 0!)
    e1, e2, e3 = dict(env_base), dict(env_base), dict(env_base)
    e1["CUDA_VISIBLE_DEVICES"] = "1"
    e2["CUDA_VISIBLE_DEVICES"] = "2"
    e3["CUDA_VISIBLE_DEVICES"] = "3"

    p_g1 = subprocess.Popen(
        ["bash", "-c", f"{py} -m paper_release.eval.estimate_reference_noise_floor --worker parakeet && {py} -m paper_release.eval.estimate_reference_noise_floor --worker stageai"],
        env=e1,
    )
    p_g2 = subprocess.Popen([py, "-m", "paper_release.eval.estimate_reference_noise_floor", "--worker", "oruk2b"], env=e2)
    p_g3 = subprocess.Popen([py, "-m", "paper_release.eval.estimate_reference_noise_floor", "--worker", "cohere2"], env=e3)

    rc1, rc2, rc3 = p_g1.wait(), p_g2.wait(), p_g3.wait()
    assert rc1 == 0 and rc2 == 0 and rc3 == 0, f"Worker failed: rc=({rc1}, {rc2}, {rc3})"

    keys_order = ["stageai", "parakeet", "oruk2b", "cohere2"]
    collected = [torch.load(SHM_DIR / f"preds_{k}.pt", map_location="cpu", weights_only=False) for k in keys_order]

    per_ds = {}
    for d_name, _, _ in ALL_10_TEST_SPECS:
        per_ds[d_name] = compute_split_floor_metrics([collected[m][d_name] for m in range(4)])
        r = per_ds[d_name]
        print(
            f"  [FLOOR SUMMARY] {d_name:30s} | BestSingle={min(r['family_wers'].values()):5.2f}% | "
            f"4FamOracle={r['oracle_4family_achievable_wer']:5.2f}% | MoM-Floor={r['mom_irreducible_floor_wer']:5.2f}%",
            flush=True,
        )

    all10_keys = [dn for dn, _, _ in ALL_10_TEST_SPECS]
    summary = {
        "public_7_mom_floor_avg": round(sum(per_ds[k]["mom_irreducible_floor_wer"] for k in LIVE_PUBLIC_7_KEYS) / 7.0, 2),
        "public_10_mom_floor_avg": round(sum(per_ds[k]["mom_irreducible_floor_wer"] for k in all10_keys) / 10.0, 2),
        "public_7_oracle_4fam_avg": round(sum(per_ds[k]["oracle_4family_achievable_wer"] for k in LIVE_PUBLIC_7_KEYS) / 7.0, 2),
        "public_10_oracle_4fam_avg": round(sum(per_ds[k]["oracle_4family_achievable_wer"] for k in all10_keys) / 10.0, 2),
        "public_7_consensus_3of4_avg": round(sum(per_ds[k]["consensus_3of4_mismatch_wer"] for k in LIVE_PUBLIC_7_KEYS) / 7.0, 2),
        "public_10_consensus_3of4_avg": round(sum(per_ds[k]["consensus_3of4_mismatch_wer"] for k in all10_keys) / 10.0, 2),
        "per_dataset": per_ds,
    }
    out_p = RESULTS_DIR / "openasr_76443_reference_noise_floor.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(
        f"\n[SAVED] {out_p}\n"
        f"  Public-7 MoM Irreducible Floor = {summary['public_7_mom_floor_avg']:.2f}% | 4-Family Oracle = {summary['public_7_oracle_4fam_avg']:.2f}%\n"
        f"  Public-10 MoM Irreducible Floor = {summary['public_10_mom_floor_avg']:.2f}% | 4-Family Oracle = {summary['public_10_oracle_4fam_avg']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
