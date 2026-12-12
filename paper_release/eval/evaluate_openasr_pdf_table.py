"""Unified OpenASR v1.18.0 Evaluator (`paper_release/eval/evaluate_openasr_pdf_table.py`).

Evaluates any `WhisperDeliberationSTSDCAV2` or `QwenASRDeliberationSTSDCAV2` checkpoint
across `DEV-400` (`10` dev splits) and all `10` Official Public OpenASR Leaderboard splits
(`76,443` utterances / `167.24h`), reporting:
  - `Public-7 Avg WER %` (exact OpenASR v1.18.0 default public average) + `Pooled RTFx`
  - `10-Public Avg WER %` (all 7 default + `URGENT-Clean`, `LS-Clean`, `LS-Other`)
  - Per-loop marginal gains (`1:1 -> 1:2 -> 1:3`) for the paper's reviewer ablation table
  - Ready-to-paste Markdown row matching `OpenASR_Top5_Under3B_2026-12-05_decoding.pdf`!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from typing import Dict, List

_LRK = os.environ.get("LOCAL_RANK", "0")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/dev/shm/cursor_inductor_r{_LRK}"
os.environ["TRITON_CACHE_DIR"] = f"/dev/shm/cursor_triton_r{_LRK}"
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch._inductor.config as _inductor_cfg
import torch.distributed as dist

_inductor_cfg.compile_threads = 1
torch.set_num_threads(1)

torch.backends.mkldnn.enabled = False
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parents[2]
PYDEPS = ROOT / "pydeps"
OASR_SRC = ROOT
for p in (OASR_SRC, PYDEPS, ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from normalizer.eval_utils import score_manifest
from paper_release.utils.hub_datasets import (
    ALL_10_TEST_SPECS,
    SHORTFORM_8_KEYS,
    load_full_test_split,
)
from paper_release.utils.hub_datasets import run_dist_wav_list_eval
from paper_release.utils.hub_datasets import OPENASR_8_KEYS, load_all_10_dev_splits
from paper_release.models import (
    ParakeetCorticalV3,
    QwenASRCorticalV3,
    WhisperCorticalV3,
)

CACHE_DIR = os.environ.get("HF_HOME", str(ROOT / "hf_cache"))
LIVE_PUBLIC_7_KEYS = [
    "ami_cleaned",
    "earnings22_cleaned_aa_chunked",
    "gigaspeech_cleaned",
    "spgispeech",
    "urgent2024",
    "monsoon_en_in",
    "voxpopuli_cleaned_aa",
]


def evaluate_dev400_v2(
    model,
    dev_splits: Dict[str, list],
    device: torch.device,
    rank: int,
    world_size: int,
    num_loops: int = 1,
    batch_size: int = 80,
) -> dict:
    was_train = model.training
    model.eval()
    wers = {}
    td_tot, tt_tot = 0.0, 0.0
    for sname, items in dev_splits.items():
        rows = [{"audio_filepath": f"{sname}_{i}", "wav": items[i].wav, "duration": len(items[i].wav) / 16000.0, "text": items[i].text} for i in range(len(items))]
        fn = lambda ws, _k=num_loops: model.transcribe(ws, device, num_loops=_k)
        mf, td, tt = run_dist_wav_list_eval(fn, rows, device, rank, world_size, batch_size=batch_size)
        if rank == 0:
            wers[sname] = round(float(score_manifest(mf, language="en", num_workers=6)["wer"]), 3)
            td_tot += td
            tt_tot += tt
    if was_train:
        model.train()
    if rank != 0:
        return {}
    clean_8 = ["libri_dev_clean", "libri_dev_other", "spgi_dev", "tedlium_dev", "ami_dev", "giga_dev", "urgent_dev_clean", "urgent_dev_noisy"]
    return {
        "loops": num_loops,
        "mean_10": round(sum(wers.values()) / 10.0, 3),
        "mean_8_openasr": round(sum(wers[k] for k in OPENASR_8_KEYS) / 8.0, 3),
        "clean_dev_8": round(sum(wers[k] for k in clean_8) / 8.0, 3),
        "rtfx_1xh100": round(td_tot / max(1e-6, tt_tot), 1),
        "wers": wers,
    }


def evaluate_full_openasr_v2(
    model,
    device: torch.device,
    rank: int,
    world_size: int,
    loop_list: List[int],
    batch_size: int = 80,
    preloaded_splits: dict | None = None,
) -> Dict[str, dict]:
    model.eval()
    # Untimed warmup
    sil = [np.zeros((16000 * 3,), dtype=np.float32) for _ in range(min(batch_size, 16))]
    for kl in loop_list:
        _ = model.transcribe(sil[:4], device, num_loops=kl)
    torch.cuda.synchronize(device)

    modes_out = {f"1_{kl}": {"loops": kl, "per_dataset": {}} for kl in loop_list}
    shm_eval_dir = Path("/dev/shm/oasr_v118_eval_cache")
    shm_eval_dir.mkdir(parents=True, exist_ok=True)
    for d_name, d_kind, d_pat in ALL_10_TEST_SPECS:
        if world_size > 1:
            dist.barrier()
        shm_fp = shm_eval_dir / f"ws{world_size}_r{rank}_{d_name}.pt"
        if preloaded_splits is not None:
            rows = preloaded_splits[d_name]
        elif shm_fp.exists():
            rows = torch.load(shm_fp, map_location="cpu", weights_only=False)
        else:
            rows = load_full_test_split(d_name, d_kind, d_pat, rank=rank, world_size=world_size)
            try:
                tmp_fp = shm_eval_dir / f".tmp_{os.getpid()}_ws{world_size}_r{rank}_{d_name}.pt"
                torch.save(rows, tmp_fp)
                os.replace(tmp_fp, shm_fp)
            except Exception:
                pass
        for kl in loop_list:
            mkey = f"1_{kl}"
            fn = lambda ws, _k=kl: model.transcribe(ws, device, num_loops=_k)
            mf, td, tt = run_dist_wav_list_eval(fn, rows, device, rank, world_size, batch_size=batch_size)
            if rank == 0:
                sc = score_manifest(mf, language="en", num_workers=8)
                rtfx_s = round(td / max(1e-6, tt), 1)
                modes_out[mkey]["per_dataset"][d_name] = {
                    "wer": round(float(sc["wer"]), 2),
                    "ins": int(sc.get("ins", 0)),
                    "del": int(sc.get("del", 0)),
                    "sub": int(sc.get("sub", 0)),
                    "audio_length": round(td, 3),
                    "inference_time": round(tt, 4),
                    "single_h100_rtfx": rtfx_s,
                    "num_utts": len(mf),
                }
                print(f"  [OPENASR-EVAL | 1:{kl}] {d_name:30s} -> WER={sc['wer']:6.2f}% | RTFx={rtfx_s:6.1f}x", flush=True)

    if rank == 0:
        for mkey, md in modes_out.items():
            pd = md["per_dataset"]
            kl = int(md["loops"])
            md["active_params"] = model.active_param_count(kl)
            md["public_7_avg"] = round(sum(pd[k]["wer"] for k in LIVE_PUBLIC_7_KEYS) / 7.0, 3)
            md["shortform_8_avg"] = round(sum(pd[k]["wer"] for k in SHORTFORM_8_KEYS) / 8.0, 3)
            md["public_10_avg"] = round(sum(v["wer"] for v in pd.values()) / 10.0, 3)
            tot_a7 = sum(pd[k]["audio_length"] for k in LIVE_PUBLIC_7_KEYS)
            tot_t7 = sum(pd[k]["inference_time"] for k in LIVE_PUBLIC_7_KEYS)
            md["public_7_pooled_rtfx"] = round(tot_a7 / max(1e-6, tot_t7), 1)
            tot_a10 = sum(v["audio_length"] for v in pd.values())
            tot_t10 = sum(v["inference_time"] for v in pd.values())
            md["public_10_pooled_rtfx"] = round(tot_a10 / max(1e-6, tot_t10), 1)
            print(
                f"[OPENASR v1.18 SUMMARY | {mkey}] Public-7={md['public_7_avg']:.3f}% ({md['public_7_pooled_rtfx']:.1f}x) | "
                f"10-Public={md['public_10_avg']:.3f}% ({md['public_10_pooled_rtfx']:.1f}x) | "
                f"AMI={pd['ami_cleaned']['wer']:.2f} Earn={pd['earnings22_cleaned_aa_chunked']['wer']:.2f} "
                f"Giga={pd['gigaspeech_cleaned']['wer']:.2f} SPGI={pd['spgispeech']['wer']:.2f} "
                f"URG={pd['urgent2024']['wer']:.2f} Mon={pd['monsoon_en_in']['wer']:.2f} Vox={pd['voxpopuli_cleaned_aa']['wer']:.2f}",
                flush=True,
            )
    return modes_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["whisper", "qwen_asr", "parakeet_tdt"], required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--loops", type=str, default="1,2,3")
    ap.add_argument("--batch_size", type=int, default=40)
    ap.add_argument("--conf_gate_pass2", type=float, default=None)
    ap.add_argument("--conf_gate_pass3", type=float, default=None)
    ap.add_argument("--clarity_tau", type=float, default=None)
    ap.add_argument("--dev_only", action="store_true")
    ap.add_argument("--skip_dev400", action="store_true")
    ap.add_argument("--out_json", type=str, required=True)
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=45))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    hf_token = tok_path.read_text().strip() if tok_path.exists() else None

    ck_meta = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    is_v3 = str(ck_meta.get("arch", "")).endswith("_v3")
    del ck_meta

    model = None
    for _rk in range(world_size):
        if rank == _rk:
            if is_v3:
                if args.arch == "whisper":
                    model = WhisperCorticalV3.from_checkpoint(args.ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
                elif args.arch == "qwen_asr":
                    model = QwenASRCorticalV3.from_checkpoint(args.ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
                else:
                    model = ParakeetCorticalV3.from_checkpoint(args.ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
            else:
                if args.arch == "whisper":
                    model = WhisperDeliberationSTSDCAV2.from_checkpoint(args.ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
                elif args.arch == "qwen_asr":
                    model = QwenASRDeliberationSTSDCAV2.from_checkpoint(args.ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
                else:
                    model = ParakeetDeliberationSTSDCAV2.from_checkpoint(args.ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert model is not None

    if args.conf_gate_pass2 is not None and hasattr(model.cfg, "conf_gate_pass2"):
        model.cfg.conf_gate_pass2 = float(args.conf_gate_pass2)
    if args.conf_gate_pass3 is not None and hasattr(model.cfg, "conf_gate_pass3"):
        model.cfg.conf_gate_pass3 = float(args.conf_gate_pass3)
    if args.clarity_tau is not None and hasattr(model.cfg, "clarity_gate_tau"):
        model.cfg.clarity_gate_tau = float(args.clarity_tau)

    loop_list = [int(x) for x in args.loops.split(",") if x.strip()]
    dev_out = {}
    if not args.skip_dev400:
        dev_splits = load_all_10_dev_splits(max_per_split=400)
        for kl in loop_list:
            d_res = evaluate_dev400_v2(model, dev_splits, device, rank, world_size, num_loops=kl, batch_size=args.batch_size)
            if rank == 0:
                dev_out[f"1_{kl}"] = d_res
                print(f"[DEV-400 | 1:{kl}] Mean10={d_res['mean_10']:.3f}% | CleanDev8={d_res['clean_dev_8']:.3f}% | RTFx={d_res['rtfx_1xh100']:.1f}x", flush=True)

    payload = {"arch": args.arch, "ckpt": args.ckpt, "dev_400": dev_out}
    if not args.dev_only:
        payload["openasr_public"] = evaluate_full_openasr_v2(model, device, rank, world_size, loop_list, batch_size=args.batch_size)

    if rank == 0:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2))

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
