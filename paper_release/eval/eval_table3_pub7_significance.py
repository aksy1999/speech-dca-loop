"""Computes exact `B = 10,000` paired utterance-level bootstrap significance (`Bisani & Ney, ICASSP 2004`)
on OpenASR `Public-7` (`76,443` utterances) testing `Ours (+ DCA + Looping)` vs. `Data-Only LoRA`
across `Whisper-v3-Turbo`, `Parakeet-TDT-0.6B`, and `Cohere-Transcribe-2.0` (`Table III`)."""
from __future__ import annotations

from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import sys

os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
import transformers

transformers.PreTrainedModel.set_use_kernels = lambda self, *a, **kw: None
torch.set_num_threads(1)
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

from normalizer.eval_utils import merge_chunked_manifest, score_manifest
from paper_release.eval.compute_statistical_significance import (
    CKPT_DIR,
    EDITS_DIR,
    RESULTS_DIR,
    compute_utterance_edits,
    load_sharded_splits_once,
    run_sharded_eval_on_ram_split,
)
from paper_release.eval.eval_all_unified_benchmarks import build_model_for_eval
from paper_release.eval.evaluate_openasr_pdf_table import LIVE_PUBLIC_7_KEYS
from paper_release.utils.hub_datasets import ALL_10_TEST_SPECS


def main() -> None:
    ws = int(os.environ.get("WORLD_SIZE", "1"))
    rk = int(os.environ.get("RANK", "0"))
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    if ws > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=60))
    torch.cuda.set_device(lr)
    device = torch.device(f"cuda:{lr}")
    tok_p = Path.home() / ".cache" / "huggingface" / "token"
    hf_token = os.environ.get("HF_TOKEN") or (tok_p.read_text().strip() if tok_p.exists() else None)

    splits = load_sharded_splits_once(rk, ws)
    data_only_specs = {
        "whisper_turbo": ("whisper", "ours", str(CKPT_DIR / "best_v3_whisper_turbo_v11_abl_s101_data_only.pt"), 112),
        "parakeet_tdt": ("parakeet_tdt_vec", "ours", str(CKPT_DIR / "best_v3_parakeet06b_v11_abl_s101_data_only.pt"), 128),
        "cohere_2p0": ("cohere", "ours", str(CKPT_DIR / "best_cohere_v5_v9_controlled_abl_data_only.pt"), 48),
    }

    for mk, (arch, mode, target, bs) in data_only_specs.items():
        out_pt = EDITS_DIR / f"edits_{mk}_data_only.pt"
        if not out_pt.exists():
            model = None
            for r_i in range(ws):
                if rk == r_i:
                    model = build_model_for_eval(arch, mode, target, device, hf_token)
                    model.eval()
                if ws > 1:
                    dist.barrier(device_ids=[device.index])
            assert model is not None
            sil = [np.zeros((16000 * 3,), dtype=np.float32) for _ in range(4)]
            _ = model.transcribe(sil, device, num_loops=1)
            torch.cuda.synchronize(device)
            per_split = {}
            for d_name, _, _ in ALL_10_TEST_SPECS:
                mf = run_sharded_eval_on_ram_split(lambda w: model.transcribe(w, device, num_loops=1), splits[d_name], device, rk, ws, batch_size=bs)
                if rk == 0:
                    merged = merge_chunked_manifest(mf)
                    sc = score_manifest(merged, language="en", num_workers=4)
                    ea, na = compute_utterance_edits(merged)
                    per_split[d_name] = {"wer": float(sc["wer"]), "edits": ea, "nwords": na}
                    print(f"  [{mk}:data_only] {d_name:28s} -> WER={sc['wer']:5.2f}%", flush=True)
                if ws > 1:
                    dist.barrier(device_ids=[device.index])
            if rk == 0:
                torch.save(per_split, out_pt)
            del model
            gc.collect()
            torch.cuda.empty_cache()

    if rk == 0:
        rng = np.random.default_rng(20261215)
        out_sig = {}
        for mk in data_only_specs:
            dd = torch.load(EDITS_DIR / f"edits_{mk}_data_only.pt", weights_only=False)
            do = torch.load(EDITS_DIR / f"edits_{mk}_ours.pt", weights_only=False)
            bd_s, bo_s = {}, {}
            tot_wins, tot_losses = 0, 0
            for dk in LIVE_PUBLIC_7_KEYS:
                ed_d, nw = dd[dk]["edits"].astype(np.float64), dd[dk]["nwords"].astype(np.float64)
                ed_o = do[dk]["edits"].astype(np.float64)
                tot_wins += int(np.sum(ed_o < ed_d))
                tot_losses += int(np.sum(ed_o > ed_d))
                U = len(nw)
                wd_l, wo_l = [], []
                for _ in range(10):
                    idx = rng.integers(0, U, size=(1000, U))
                    sn = nw[idx].sum(axis=1)
                    wd_l.append(100.0 * ed_d[idx].sum(axis=1) / sn)
                    wo_l.append(100.0 * ed_o[idx].sum(axis=1) / sn)
                bd_s[dk] = np.concatenate(wd_l)
                bo_s[dk] = np.concatenate(wo_l)
            p7_d = sum(bd_s[k] for k in LIVE_PUBLIC_7_KEYS) / 7.0
            p7_o = sum(bo_s[k] for k in LIVE_PUBLIC_7_KEYS) / 7.0
            diff = p7_o - p7_d
            pb = max(1e-4, float(2.0 * min(np.mean(diff >= 0.0), np.mean(diff <= 0.0))))
            out_sig[mk] = {
                "pub7_data_only": round(float(p7_d.mean()), 3),
                "pub7_ours": round(float(p7_o.mean()), 3),
                "delta": round(float(diff.mean()), 3),
                "ci95": [round(float(np.percentile(diff, 2.5)), 3), round(float(np.percentile(diff, 97.5)), 3)],
                "p_boot": pb,
                "wins_ours_vs_data": tot_wins,
                "losses_ours_vs_data": tot_losses,
            }
            print(f"[PUB7 OURS vs DATA-ONLY | {mk}] {p7_d.mean():.3f}% -> {p7_o.mean():.3f}% | delta={diff.mean():+.3f}% CI95={out_sig[mk]['ci95']} | p={pb:.4g} (W/L={tot_wins}/{tot_losses})", flush=True)
        (RESULTS_DIR / "table3_pub7_ours_vs_data_only_significance.json").write_text(json.dumps(out_sig, indent=2))

    if ws > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
