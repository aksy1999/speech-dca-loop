"""Unified V3 Trainer & Multi-Model Controlled Ablation Runner (`paper_release/models/train_v3_transfer.py`).

Trains and evaluates the **exact same** V3 `CDR-DCA + PPC-Loop` formulation across:
  - Seq2Seq (`--arch whisper`)      : `openai/whisper-large-v3-turbo`, `distil-whisper/distil-large-v3.5`,
                                      `TheStageAI/thewhisper-large-v3-turbo`, `TheStageAI/thewhisper-large-v3`
  - Audio-LLM (`--arch qwen_asr`)   : `Qwen/Qwen3-ASR-0.6B-hf`, `Qwen/Qwen3-ASR-1.7B-hf`,
                                      `Musci-research/Musci-ASR-qwen-1019-hf`, `oruk/oruk-fourier-2b`
  - Transducer (`--arch parakeet_tdt`): `nvidia/parakeet-tdt-0.6b-v3`, `FluidVoice-Labs/fluid-speech-pro`

Supports 4 strictly matched ablation rows (`--ablation_modes`):
  1. `data_only`        : Matched Rank-64 Base LoRA + L2-SP Backbone on identical V3 data/steps (`NO DCA, NO Loop`)
  2. `vanilla_dca_loop` : + Naive Scalar DCA (`dt=0`) + Naive Weight-Tied Loop (`arXiv:2605.23872`)
  3. `cdr_dca_only`     : + Proposed `CDR-DCA` (`12D Sensor + Multi-Horizon DeRev + SO(64) Cayley`, `1:1`)
  4. `full_cdr_ppc`     : + Proposed `CDR-DCA` + `PPC-Loop` (`Parallel Predictive-Coding Cortical Loop` + Clarity Gate)

Selects checkpoints strictly on `OpenASR-Faithful Dev-10` (`Dev-Public-7 Avg`, `0%` eval overlap) and optionally
evaluates once at completion on all `76,443` Official `OpenASR Leaderboard v1.18.0` public utterances.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import gc
import glob
import io
import json
import math
import os
from pathlib import Path
import queue
import random
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

_LRK = os.environ.get("LOCAL_RANK", "0")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"/dev/shm/cursor_inductor_r{_LRK}")
os.environ.setdefault("TRITON_CACHE_DIR", f"/dev/shm/cursor_triton_r{_LRK}")
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import soundfile as sf
import torch
import torch._inductor.config as _inductor_cfg
import torch.distributed as dist
import torch.nn.functional as F
import torchaudio.functional as AF
from torch.utils.data import DataLoader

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

from normalizer.eval_utils import align_manifests
from paper_release.utils.hub_datasets import ALL_10_TEST_SPECS, load_full_test_split
from paper_release.utils.hub_datasets import apply_whisper_specaugment_clean_only
from paper_release.data.multicond_dataset import ROVERMultiConditionDataset, collate_rover_multicond
from paper_release.utils.text_manifold import DEV_PUBLIC_7_KEYS, DEV_PUBLIC_10_KEYS
from paper_release.eval.evaluate_openasr_pdf_table import evaluate_full_openasr_v2
from paper_release.models.parakeet_tdt_v3 import ParakeetCorticalV3, ParakeetTDTV3Config
from paper_release.models.primitives_v3 import L2SPFP32MasterAdamW, auxiliary_ctc_loss, configure_acoustic_routes
from paper_release.models.qwen_asr_v3 import QwenASRCorticalV3, QwenASRV3Config
from paper_release.models.v4_pareto_primitives import DifferentiableLogMelWPEEnhancer, clean_teacher_topk_kl_loss
from paper_release.models.whisper_v3 import WhisperCorticalV3, WhisperV3Config
import transformers
from transformers import Qwen3ASRForConditionalGeneration, WhisperForConditionalGeneration

transformers.PreTrainedModel.set_use_kernels = lambda self, *a, **kw: None

CACHE_DIR = os.environ.get("HF_HOME", str(ROOT / "hf_cache"))
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"


def prepare_or_load_v3_rank_shard(
    rank: int,
    world_size: int,
    device: Optional[torch.device],
    corpus_mode: str = "v2_clean_80k",
    seed: int = 20261207,
) -> List[dict]:
    """Loads unified zero-leakage rank shard (`v2_clean_80k`, `v3_merged_clean`, `cohere_v11_scaled_verified_ws3`, or `cohere_v10_verified_ws3`)."""
    if corpus_mode == "v2_clean_80k":
        cache_80k = CKPT_DIR / f"v2_clean_80k_ws{world_size}"
        my_80k = cache_80k / f"shard_r{rank}.pt"
        if my_80k.exists():
            return torch.load(my_80k, map_location="cpu", weights_only=False)
        recs_80k: List[dict] = []
        v2_dir = CKPT_DIR / "openasr_v2_rover_hardmined_44k"
        if v2_dir.exists():
            for sp in sorted(v2_dir.glob("rover_v2_rank*.pt")):
                for r in torch.load(sp, map_location="cpu", weights_only=False):
                    if min(float(r.get("stage_wer", 1.0)), float(r.get("oruk_wer", 1.0)), float(r.get("fluid_wer", 1.0))) <= 0.20:
                        recs_80k.append(r)
        c36_dir = CKPT_DIR / "clean_openasr_v2_train_36k"
        if c36_dir.exists():
            for sp in sorted(c36_dir.glob("clean_train_rank*.pt")):
                for r in torch.load(sp, map_location="cpu", weights_only=False):
                    recs_80k.append(
                        {
                            "pcm16": r["pcm16"],
                            "text": r["text"],
                            "h_stage": r["text"],
                            "h_oruk": r["text"],
                            "h_fluid": r["text"],
                            "domain": r["domain"],
                            "tag": "unanimous_anchor",
                            "from_clean36k": True,
                            "stage_wer": 0.0,
                            "oruk_wer": 0.0,
                            "fluid_wer": 0.0,
                        }
                    )
        rng_80 = random.Random(20261207)
        if len(recs_80k) < world_size:
            raise ValueError("No complete training shards available; check input corpus paths")
        rng_80.shuffle(recs_80k)
        my_slice = recs_80k[rank::world_size]
        if rank == 0:
            cache_80k.mkdir(parents=True, exist_ok=True)
            for rk_i in range(world_size):
                tmp_p = cache_80k / f".tmp_shard_r{rk_i}.pt"
                torch.save(recs_80k[rk_i::world_size], tmp_p)
                os.replace(tmp_p, cache_80k / f"shard_r{rk_i}.pt")
        del recs_80k
        gc.collect()
        return my_slice
    if corpus_mode == "rover_native_verified":
        shard_dir = CKPT_DIR / f"v3_merged_144k_ws{world_size}"
        my_shard = shard_dir / f"shard_r{rank}.pt"
        if my_shard.exists():
            raw_recs = torch.load(my_shard, map_location="cpu", weights_only=False)
            kept = [
                r for r in raw_recs
                if (not r.get("from_clean36k", False))
                and min(float(r.get("stage_wer", 1.0)), float(r.get("oruk_wer", 1.0)), float(r.get("fluid_wer", 1.0))) <= 0.15
            ]
            del raw_recs
            gc.collect()
            return kept
    if corpus_mode == "v3_merged_clean":
        shard_dir = CKPT_DIR / f"v3_merged_144k_ws{world_size}"
        my_shard = shard_dir / f"shard_r{rank}.pt"
        if my_shard.exists():
            raw_recs = torch.load(my_shard, map_location="cpu", weights_only=False)
            kept = [
                r for r in raw_recs
                if r.get("from_clean36k", False)
                or min(float(r.get("stage_wer", 1.0)), float(r.get("oruk_wer", 1.0)), float(r.get("fluid_wer", 1.0))) <= 1e-4
            ]
            del raw_recs
            gc.collect()
            return kept
    if corpus_mode == "unified_v11_scaled":
        v11_dir = CKPT_DIR / f"cohere_v11_scaled_verified_ws{world_size}"
        if (v11_dir / f"shard_r{rank}.pt").exists():
            return torch.load(v11_dir / f"shard_r{rank}.pt", map_location="cpu", weights_only=False)
    if corpus_mode in ("unified_v11_scaled", "unified_v10_clean"):
        clean0_dir = CKPT_DIR / f"cohere_v10_verified_clean0_ws{world_size}"
        v10_dir = CKPT_DIR / f"cohere_v10_verified_ws{world_size}"
        if (clean0_dir / f"shard_r{rank}.pt").exists():
            return torch.load(clean0_dir / f"shard_r{rank}.pt", map_location="cpu", weights_only=False)
        if (v10_dir / f"shard_r{rank}.pt").exists():
            return torch.load(v10_dir / f"shard_r{rank}.pt", map_location="cpu", weights_only=False)
    shard_dir = CKPT_DIR / f"v3_merged_144k_ws{world_size}"
    my_shard = shard_dir / f"shard_r{rank}.pt"
    if not all((shard_dir / f"shard_r{i}.pt").exists() for i in range(world_size)):
        if rank == 0:
            shard_dir.mkdir(parents=True, exist_ok=True)
            print("[V3 TRAINER] Building one-time pre-sharded 144k train cache on rank 0...", flush=True)
            recs: List[dict] = []
            v3_dir = CKPT_DIR / "openasr_v3_cortical_rover_80k"
            if v3_dir.exists():
                for sp in sorted(v3_dir.glob("rover_v3_rank*.pt")):
                    recs.extend(torch.load(sp, map_location="cpu", weights_only=False))
            v2_dir = CKPT_DIR / "openasr_v2_rover_hardmined_44k"
            if v2_dir.exists():
                for sp in sorted(v2_dir.glob("rover_v2_rank*.pt")):
                    recs.extend(torch.load(sp, map_location="cpu", weights_only=False))
            c36_dir = CKPT_DIR / "clean_openasr_v2_train_36k"
            if c36_dir.exists():
                for sp in sorted(c36_dir.glob("clean_train_rank*.pt")):
                    for r in torch.load(sp, map_location="cpu", weights_only=False):
                        recs.append(
                            {
                                "pcm16": r["pcm16"],
                                "text": r["text"],
                                "h_stage": r["text"],
                                "h_oruk": r["text"],
                                "h_fluid": r["text"],
                                "domain": r["domain"],
                                "tag": "unanimous_anchor",
                                "from_clean36k": True,
                                "stage_wer": 0.0,
                                "oruk_wer": 0.0,
                                "fluid_wer": 0.0,
                            }
                        )
            if len(recs) < world_size:
                raise ValueError("No complete training shards available; check input corpus paths")
            rng = random.Random(seed)
            rng.shuffle(recs)
            for rk_i in range(world_size):
                torch.save(recs[rk_i::world_size], shard_dir / f"shard_r{rk_i}.pt")
            print(f"[V3 TRAINER] Saved {len(recs):,} merged train utts across {world_size} shards!", flush=True)
        if world_size > 1:
            dist.barrier(device_ids=[device.index])

    return torch.load(my_shard, map_location="cpu", weights_only=False)


def load_musan_noise_clips(max_clips: int = 1200) -> List[np.ndarray]:
    """Loads real MUSAN (`musan_slr17`) babble/noise/music wavs for URGENT & meeting noise diversity."""
    wav_paths = sorted(glob.glob(os.environ.get("MUSAN_WAV_GLOB", str(ROOT / "data_cache/musan_slr17/**/*.wav")), recursive=True))
    if not wav_paths:
        return []
    rng = random.Random(202612)
    rng.shuffle(wav_paths)
    clips: List[np.ndarray] = []
    for wp in wav_paths[: max_clips * 2]:
        try:
            w, sr = sf.read(wp, dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1).astype(np.float32)
            if int(sr) != 16000:
                w = AF.resample(torch.from_numpy(w).unsqueeze(0), int(sr), 16000).squeeze(0).numpy().astype(np.float32)
            if len(w) >= 16000 * 2:
                # Keep a random 12s slice so RAM stays compact (~600 MB)
                if len(w) > 16000 * 12:
                    s0 = rng.randint(0, len(w) - 16000 * 12)
                    w = w[s0 : s0 + 16000 * 12]
                clips.append(w.astype(np.float32))
                if len(clips) >= max_clips:
                    break
        except Exception:
            continue
    return clips


def load_openasr_faithful_dev10(dev_pt_path: Path) -> Dict[str, List[dict]]:
    obj = torch.load(dev_pt_path, map_location="cpu", weights_only=False)
    splits_raw = obj["splits"]
    out: Dict[str, List[dict]] = {}
    for k, items in splits_raw.items():
        out[k] = [{"wav": it["pcm16"].astype(np.float32) / 32768.0, "text": it["text"]} for it in items]
    return out


@torch.inference_mode()
def evaluate_faithful_dev10(
    model,
    dev_splits: Dict[str, List[dict]],
    device: torch.device,
    rank: int,
    world_size: int,
    num_loops: Optional[int] = None,
    batch_size: int = 48,
) -> dict:
    was_train = model.training
    model.eval()

    # Warmup GPU kernels once
    w_warm = [x["wav"] for x in dev_splits["librispeech_test_clean"][: min(16, len(dev_splits["librispeech_test_clean"]))]]
    if w_warm:
        _ = model.transcribe(w_warm, device, num_loops=num_loops)
    torch.cuda.synchronize(device)

    per_ds_wer: Dict[str, float] = {}
    tot_aud_s = 0.0
    tot_wall_s = 0.0

    for k in DEV_PUBLIC_10_KEYS:
        items = dev_splits[k]
        indexed = list(enumerate(items))
        my_slice = indexed[rank::world_size]
        my_sorted = sorted(my_slice, key=lambda x: len(x[1]["wav"]))

        loc_res: List[Tuple[int, str, float, float]] = []
        for i in range(0, len(my_sorted), batch_size):
            ch = my_sorted[i : i + batch_size]
            wavs = [x[1]["wav"] for x in ch]
            aud_s = sum(len(w) / 16000.0 for w in wavs)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            preds = model.transcribe(wavs, device, num_loops=num_loops)
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            per_u_dt = dt / max(1, len(ch))
            for (orig_i, it_d), pr in zip(ch, preds, strict=True):
                loc_res.append((orig_i, pr, len(it_d["wav"]) / 16000.0, per_u_dt))

        parts = [None] * world_size
        if world_size > 1:
            dist.all_gather_object(parts, loc_res)
        else:
            parts[0] = loc_res

        if rank == 0:
            merged = [r for part in parts for r in part]
            merged.sort(key=lambda x: x[0])
            if not items or [r[0] for r in merged] != list(range(len(items))):
                raise ValueError(f"Incomplete or duplicated development split: {k}")
            manifest = [
                {"text": items[oi]["text"], "pred_text": hyp, "time": dt_u, "duration": dur_u}
                for oi, hyp, dur_u, dt_u in merged
            ]
            sc = align_manifests([manifest], num_workers=1)[0]
            per_ds_wer[k] = 100 * sc["err_rate"]
            if k in DEV_PUBLIC_7_KEYS:
                tot_aud_s += sum(x[2] for x in merged)
                tot_wall_s += sum(x[3] for x in merged)

    out_summary = None
    if rank == 0:
        d7 = float(np.mean([per_ds_wer[k] for k in DEV_PUBLIC_7_KEYS]))
        d10 = float(np.mean([per_ds_wer[k] for k in DEV_PUBLIC_10_KEYS]))
        rtfx = tot_aud_s / max(1e-6, tot_wall_s)
        out_summary = {
            "dev_public_7_avg": d7,
            "dev_public_10_avg": d10,
            "rtfx_1xh100": round(rtfx, 1),
            "per_dataset": per_ds_wer,
        }

    summaries = [out_summary]
    if world_size > 1:
        dist.broadcast_object_list(summaries, src=0)
    if was_train:
        model.train()
    return summaries[0]


def build_whisper_targets_v3(model: WhisperCorticalV3, texts: List[str], device: torch.device):
    B = len(texts)
    pref = list(model.prompt_prefix)
    Lp = len(pref)
    sp_prefix = " " if getattr(model, "use_leading_space", True) else ""
    seqs, lbls = [], []
    for t in texts:
        toks = model.tokenizer.encode(sp_prefix + t.strip(), add_special_tokens=False)[:300]
        full = pref + toks + [model.eos_id]
        seqs.append(full[:-1])
        lbls.append([-100] * (Lp - 1) + toks + [model.eos_id])
    max_l = min(444, max(len(s) for s in seqs))
    dec_in = torch.full((B, max_l), model.pad_id, device=device, dtype=torch.long)
    dec_am = torch.zeros((B, max_l), device=device, dtype=torch.long)
    labels = torch.full((B, max_l), -100, device=device, dtype=torch.long)
    for i, (s, lb) in enumerate(zip(seqs, lbls)):
        sl = min(max_l, len(s))
        dec_in[i, :sl] = torch.tensor(s[:sl], device=device, dtype=torch.long)
        dec_am[i, :sl] = 1
        labels[i, :sl] = torch.tensor(lb[:sl], device=device, dtype=torch.long)
    return dec_in, dec_am, labels


def build_qwen_targets_v3(model: QwenASRCorticalV3, a_tok_lens: List[int], texts: List[str], device: torch.device):
    in_ids_p, amask_p = model.build_prompt_ids(a_tok_lens, device)
    B, max_p = in_ids_p.shape
    p_lens = amask_p.sum(-1).tolist()
    tgt_list = [model.tokenizer.encode(t.strip(), add_special_tokens=False)[:260] + [model.im_end_id] for t in texts]
    tot_lens = [int(pl) + len(ti) for pl, ti in zip(p_lens, tgt_list)]
    max_tot = max(tot_lens)
    full_ids = torch.full((B, max_tot), model.eos_id, device=device, dtype=torch.long)
    full_am = torch.zeros((B, max_tot), device=device, dtype=torch.long)
    labels = torch.full((B, max_tot), -100, device=device, dtype=torch.long)
    for i, (pl, ti, tl) in enumerate(zip(p_lens, tgt_list, tot_lens)):
        pl = int(pl)
        st = max_tot - tl
        full_am[i, st:] = 1
        full_ids[i, st : st + pl] = in_ids_p[i, max_p - pl :]
        tt = torch.tensor(ti, device=device, dtype=torch.long)
        full_ids[i, st + pl :] = tt
        labels[i, st + pl :] = tt
    return full_ids, full_am, labels


def compute_lyapunov_seq_ce(
    logits_list: List[torch.Tensor],
    labels: torch.Tensor,
    eos_id: int,
    uw: torch.Tensor,
    eos_weight: float = 1.65,
) -> torch.Tensor:
    """Computes uncertainty-calibrated CE on Pass 1 + monotonic Lyapunov contraction across subsequent passes."""
    B, T = labels.shape
    V = logits_list[0].size(-1)
    vm = (labels != -100).float()
    if not bool((labels != -100).any()):
        return logits_list[0].sum() * 0.0

    ce0 = F.cross_entropy(logits_list[0].float().view(-1, V), labels.view(-1), ignore_index=-100, reduction="none").view(B, T)
    eos_boost = torch.where(labels == eos_id, torch.full_like(vm, eos_weight), torch.ones_like(vm)) * vm
    l0 = (((ce0 * eos_boost).sum(-1) / eos_boost.sum(-1).clamp_min(1.0)) * uw).mean()
    if len(logits_list) == 1:
        return l0

    safe_l = labels.masked_fill(labels == -100, 0)
    uw2 = uw.view(B, 1)
    tot = 0.25 * l0
    w_rem = 0.75 / float(len(logits_list) - 1)

    prev_nll = ce0.detach()
    with torch.no_grad():
        lp0 = F.log_softmax(logits_list[0].detach().float(), dim=-1)
        p0 = torch.exp(lp0.gather(-1, safe_l.unsqueeze(-1)).squeeze(-1)).clamp(0.0, 1.0)
        tok_w = torch.where(labels == eos_id, torch.clamp(1.0 + 1.8 * (1.0 - p0), min=eos_weight), 1.0 + 1.8 * (1.0 - p0)) * vm * uw2

    for lg_k in logits_list[1:]:
        cek = F.cross_entropy(lg_k.float().view(-1, V), labels.view(-1), ignore_index=-100, reduction="none").view(B, T)
        wk_ce = (tok_w * cek).sum() / tok_w.sum().clamp_min(1.0)
        mono = (F.relu(cek - prev_nll) * vm * uw2).sum() / (vm * uw2).sum().clamp_min(1.0)
        tot = tot + w_rem * (wk_ce + 0.50 * mono)
        prev_nll = cek.detach()
    return tot


def build_v3_optimizer(
    model: torch.nn.Module,
    dca_lr: float,
    lora_lr: float,
    backbone_lr: float,
    l2sp_wd: float = 0.10,
    ema_decay: float = 0.996,
) -> Tuple[L2SPFP32MasterAdamW, List[float]]:
    dca_gate_p, cayley_p, lora_loop_p, tdt_head_p, bb_p, llm_p = [], [], [], [], [], []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if "cayley_L" in name:
            cayley_p.append(p)
        elif any(k in name for k in ("_dca.", "sensor.", "wpe_enhancer.", "verify_gates.", "derev_bank.")):
            dca_gate_p.append(p)
        elif any(k in name for k in ("base_llm_lora.", "llm_loop_lora.")):
            # Gentle 0.30x LR on Early-Fusion Audio-LLM text LoRA prevents text-only n-gram shortcutting
            llm_p.append(p)
        elif any(
            k in name
            for k in (
                "lora",
                "ppc_head",
                "bridges",
                "ode_",
                "halpern",
                "_k_ln.",
                "_v_ln.",
            )
        ):
            lora_loop_p.append(p)
        elif any(k in name for k in ("parakeet.decoder.", "parakeet.joint.", "multi_modal_projector.")):
            tdt_head_p.append(p)
        else:
            bb_p.append(p)

    groups = []
    if dca_gate_p and dca_lr > 0:
        groups.append({"params": dca_gate_p, "lr": dca_lr, "weight_decay": 0.0, "l2sp": False, "group_name": "dca_loop"})
    if cayley_p and dca_lr > 0:
        groups.append({"params": cayley_p, "lr": dca_lr * 0.5, "weight_decay": 0.005, "l2sp": True, "group_name": "dca_loop"})
    if lora_loop_p and lora_lr > 0:
        groups.append({"params": lora_loop_p, "lr": lora_lr, "weight_decay": 0.005, "l2sp": True, "group_name": "dca_loop"})
    if llm_p and lora_lr > 0:
        groups.append({"params": llm_p, "lr": 0.30 * lora_lr, "weight_decay": 0.005, "l2sp": True, "group_name": "dca_loop"})
    if tdt_head_p:
        if backbone_lr > 0:
            # Give compact 13M TDT predictor+joint a gentle 5x L2-SP trust-region LR so SPGI/URGENT orthography adapts cleanly
            groups.append({"params": tdt_head_p, "lr": min(6.0e-5, backbone_lr * 5.0), "weight_decay": 0.14, "l2sp": True, "group_name": "backbone"})
        else:
            for p in tdt_head_p:
                p.requires_grad_(False)
    if bb_p:
        if backbone_lr > 0:
            groups.append({"params": bb_p, "lr": backbone_lr, "weight_decay": l2sp_wd, "l2sp": True, "group_name": "backbone"})
        else:
            for p in bb_p:
                p.requires_grad_(False)

    opt = L2SPFP32MasterAdamW(groups, ema_decay=ema_decay)
    return opt, [g["lr"] for g in groups]


class ThreadedBatchPrefetcher:
    """Zero-copy GIL-releasing multithreaded batch prefetcher (`scipy`/`numpy` FFT/RIR run across 8 CPU threads)."""

    def __init__(self, dataset: ROVERMultiConditionDataset, batch_size: int, seed: int, num_threads: int = 8, prefetch_batches: int = 16) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.num_threads = num_threads
        self._q: "queue.Queue[dict]" = queue.Queue(maxsize=prefetch_batches)
        self._stop = threading.Event()
        self._prod = threading.Thread(target=self._loop, daemon=True)
        self._prod.start()

    def _loop(self) -> None:
        rng = np.random.default_rng(self.seed)
        N = len(self.dataset)
        with ThreadPoolExecutor(max_workers=self.num_threads) as pool:
            while not self._stop.is_set():
                perm = rng.permutation(N)
                n_full = (N // self.batch_size) * self.batch_size
                for start in range(0, n_full, self.batch_size):
                    if self._stop.is_set():
                        return
                    idxs = [int(x) for x in perm[start : start + self.batch_size]]
                    items = list(pool.map(self.dataset.__getitem__, idxs))
                    batch = collate_rover_multicond(items)
                    while not self._stop.is_set():
                        try:
                            self._q.put(batch, timeout=0.5)
                            break
                        except queue.Full:
                            continue

    def next_batch(self) -> dict:
        return self._q.get()

    def close(self) -> None:
        self._stop.set()


def instantiate_v3_model(
    arch: str,
    base_model_id: str,
    ablation_mode: str,
    lora_rank: int,
    clarity_tau: float,
    freeze_backbone: bool,
    device: torch.device,
    hf_token: Optional[str],
    v4_pareto: bool = False,
    max_enc_loops: int = 2,
    max_dec_loops: int = 1,
    base_enc_lora_layers: int = 16,
    protect_decoder_lm: bool = False,
    all_layer_dca: bool = False,
):
    dec_loops = 3 if v4_pareto else max_dec_loops
    if protect_decoder_lm:
        dec_loops = 1
        freeze_backbone = True
    if arch == "whisper":
        cfg = WhisperV3Config.from_pretrained_id(
            base_model_id,
            ablation_mode=ablation_mode,
            lora_rank=lora_rank,
            max_enc_loops=max_enc_loops,
            max_dec_loops=dec_loops,
            clarity_gate_tau=clarity_tau,
            enable_v4_wpe=v4_pareto,
            all_layer_dca=all_layer_dca,
            cache_dir=CACHE_DIR,
            hf_token=hf_token,
        )
        if base_enc_lora_layers > 0:
            cfg.base_enc_lora_layers = min(cfg.n_enc_layers, base_enc_lora_layers)
        m_w = WhisperCorticalV3(cfg, cache_dir=CACHE_DIR, hf_token=hf_token, freeze_backbone=freeze_backbone).to(device)
        if protect_decoder_lm:
            for pack in m_w.base_dec_lora.values():
                for sub_name in ("sq", "sk", "sv", "sout", "fc1", "fc2"):
                    for p in getattr(pack, sub_name).parameters():
                        p.requires_grad_(False)
            if getattr(m_w, "enc_k_ln", None) is not None:
                for p in m_w.enc_k_ln.parameters():
                    p.requires_grad_(False)
            if getattr(m_w, "enc_v_ln", None) is not None:
                for p in m_w.enc_v_ln.parameters():
                    p.requires_grad_(False)
        return m_w
    if arch == "qwen_asr":
        cfg = QwenASRV3Config.from_pretrained_id(
            base_model_id,
            ablation_mode=ablation_mode,
            lora_rank=lora_rank,
            max_enc_loops=max_enc_loops,
            max_dec_loops=dec_loops,
            clarity_gate_tau=clarity_tau,
            enable_v4_wpe=v4_pareto,
            all_layer_dca=all_layer_dca,
            cache_dir=CACHE_DIR,
            hf_token=hf_token,
        )
        if base_enc_lora_layers > 0:
            cfg.base_audio_lora_layers = min(cfg.n_audio_layers, base_enc_lora_layers)
        m_q = QwenASRCorticalV3(cfg, cache_dir=CACHE_DIR, hf_token=hf_token, freeze_backbone=freeze_backbone).to(device)
        if protect_decoder_lm:
            for p in m_q.base_llm_lora.parameters():
                p.requires_grad_(False)
            if getattr(m_q, "audio_k_ln", None) is not None:
                for p in m_q.audio_k_ln.parameters():
                    p.requires_grad_(False)
            if getattr(m_q, "audio_v_ln", None) is not None:
                for p in m_q.audio_v_ln.parameters():
                    p.requires_grad_(False)
        return m_q
    cfg_p = ParakeetTDTV3Config.from_pretrained_id(
        base_model_id,
        ablation_mode=ablation_mode,
        lora_rank=lora_rank,
        max_enc_loops=max_enc_loops,
        clarity_gate_tau=clarity_tau,
        cache_dir=CACHE_DIR,
        hf_token=hf_token,
    )
    if base_enc_lora_layers > 0:
        cfg_p.base_lora_layers = min(cfg_p.n_layers, base_enc_lora_layers)
    return ParakeetCorticalV3(cfg_p, cache_dir=CACHE_DIR, hf_token=hf_token, freeze_backbone=freeze_backbone).to(device)


def merge_qwen_stage0_into_v3(model: QwenASRCorticalV3, ckpt_path: str, device: torch.device) -> None:
    """Folds a Stage-0 Qwen-ASR checkpoint (`qwen_asr.*` + `control_llm_lora.*`) directly into
    `model.qwen_asr` and syncs `audio_k_ln`/`audio_v_ln`, making Step-0 bit-identical to Stage-0."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    mcfg = ck.get("model_cfg", {})
    if mcfg.get("base_model_id") != model.cfg.base_model_id or mcfg.get("enable_stsdca", False):
        raise ValueError("Expected a matching Qwen data-only checkpoint")
    rk = float(mcfg.get("lora_rank", 48))
    alpha = float(mcfg.get("lora_alpha", rk))
    scale = alpha / max(1.0, rk)

    with torch.no_grad():
        q_sub = {k[len("qwen_asr."):]: v for k, v in sd.items() if k.startswith("qwen_asr.")}
        model.qwen_asr.load_state_dict(q_sub, strict=True)

        lm_layers = model.qwen_asr.model.language_model.layers
        proj_map = {
            "q": lambda lyr: lyr.self_attn.q_proj,
            "k": lambda lyr: lyr.self_attn.k_proj,
            "v": lambda lyr: lyr.self_attn.v_proj,
            "o": lambda lyr: lyr.self_attn.o_proj,
            "gate": lambda lyr: lyr.mlp.gate_proj,
            "up": lambda lyr: lyr.mlp.up_proj,
            "down": lambda lyr: lyr.mlp.down_proj,
        }
        for li in range(len(lm_layers)):
            for p_short, getter in proj_map.items():
                ka = f"control_llm_lora.{li}.{p_short}.lora_A.weight"
                kb = f"control_llm_lora.{li}.{p_short}.lora_B.weight"
                if (ka in sd) != (kb in sd):
                    raise ValueError(f"Partial Stage-0 adapter at {ka}")
                if ka in sd:
                    lin = getter(lm_layers[li])
                    wa = sd[ka].to(device=lin.weight.device, dtype=torch.float32)
                    wb = sd[kb].to(device=lin.weight.device, dtype=torch.float32)
                    lin.weight.copy_((lin.weight.float() + scale * (wb @ wa)).to(lin.weight.dtype))

        if getattr(model, "audio_k_ln", None) is not None and getattr(model, "audio_v_ln", None) is not None:
            for li, blk in enumerate(model.qwen_asr.model.audio_tower.layers):
                model.audio_k_ln[li].load_state_dict(blk.self_attn_layer_norm.state_dict())
                model.audio_v_ln[li].load_state_dict(blk.self_attn_layer_norm.state_dict())
        model.__dict__.pop("_merged_llm_cache", None)
        model.__dict__.pop("_merged_aud_cache", None)
        model.to(device)


def route_microbatches(model, args, step, count):
    """Use one mask for all the microbatches including checkpoint recomputation."""
    if not args.acoustic_routes:
        yield from range(count)
        return
    from paper_release.eval.three_model import placement

    schedule = ("full", "late", "middle", "milestones", "early", "readout")
    route = schedule[(step - 1) % len(schedule)]
    if args.arch == "whisper" and (step - 1) // len(schedule) % 2:
        route += ":encoder"
    with placement(model, route):
        yield from range(count)


def run_ablation_mode(
    ablation_mode: str,
    args: argparse.Namespace,
    my_recs: List[dict],
    musan_clips: List[np.ndarray],
    dev_splits: Dict[str, List[dict]],
    preloaded_test_splits: dict,
    device: torch.device,
    rank: int,
    world_size: int,
    hf_token: Optional[str],
) -> dict:
    mode_seed = int(args.seed) + rank * 1009
    random.seed(mode_seed)
    np.random.seed(mode_seed)
    torch.manual_seed(mode_seed)
    torch.cuda.manual_seed_all(mode_seed)

    eff_bb_lr = 0.0 if args.protect_decoder_lm else args.backbone_lr
    freeze_bb = eff_bb_lr <= 0.0
    model = None
    clean_teacher = None
    owns_clean_teacher = False
    for _rk in range(world_size):
        if rank == _rk:
            model = instantiate_v3_model(
                args.arch,
                args.base_model_id,
                ablation_mode,
                args.lora_rank,
                args.clarity_tau,
                freeze_bb,
                device,
                hf_token,
                v4_pareto=args.v4_pareto,
                max_enc_loops=args.max_enc_loops,
                max_dec_loops=args.max_dec_loops,
                base_enc_lora_layers=args.base_enc_lora_layers,
                protect_decoder_lm=args.protect_decoder_lm,
                all_layer_dca=args.all_layer_dca,
            )
            if args.init_qwen_stage0_ckpt and args.arch == "qwen_asr":
                assert isinstance(model, QwenASRCorticalV3)
                merge_qwen_stage0_into_v3(model, args.init_qwen_stage0_ckpt, device)
            if args.init_v3:
                ck = torch.load(args.init_v3, map_location="cpu", weights_only=False, mmap=True)
                if ck["model_cfg"]["base_model_id"] != args.base_model_id:
                    raise ValueError("Checkpoint and base model differ")
                model.load_state_dict(ck["state_dict"], strict=True)
                del ck
            if args.acoustic_routes:
                configure_acoustic_routes(model, True)
                # Only update cross-layer routing, uncertainty and the pass-specific
                # refinement adapters. Stage-0 and shared low-rank adapters stay fixed.
                for name, p in model.named_parameters():
                    p.requires_grad_(name.startswith((
                        "enc_dca.", "audio_dca.", "enc_readout_dca.", "audio_readout_dca.",
                        "cross_kv_dca.", "sensor.", "ppc_head.", "apex_loop_lora.", "apex_audio_lora.",
                    )))
            if args.clean_teacher_id and args.clean_kd_weight > 0.0:
                if args.clean_teacher_id == "self" and freeze_bb:
                    if args.arch == "whisper":
                        clean_teacher = model.whisper
                    elif args.arch == "qwen_asr":
                        clean_teacher = model.qwen_asr
                else:
                    ct_id = args.base_model_id if args.clean_teacher_id == "self" else args.clean_teacher_id
                    if args.arch == "whisper":
                        clean_teacher = WhisperForConditionalGeneration.from_pretrained(
                            ct_id, dtype=torch.bfloat16, cache_dir=CACHE_DIR, token=hf_token, attn_implementation="sdpa"
                        ).to(device).eval()
                        owns_clean_teacher = True
                    elif args.arch == "qwen_asr":
                        clean_teacher = Qwen3ASRForConditionalGeneration.from_pretrained(
                            ct_id, dtype=torch.bfloat16, cache_dir=CACHE_DIR, token=hf_token, attn_implementation="sdpa"
                        ).to(device).eval()
                        owns_clean_teacher = True
                    if clean_teacher is not None:
                        for p in clean_teacher.parameters():
                            p.requires_grad_(False)
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert model is not None

    if world_size > 1:
        if rank == 0:
            torch.manual_seed(int(args.seed))
        for p in model.parameters():
            if p.requires_grad:
                dist.broadcast(p.data, src=0)

    opt, base_lrs = build_v3_optimizer(
        model, dca_lr=args.dca_lr, lora_lr=args.lora_lr, backbone_lr=eff_bb_lr, l2sp_wd=args.l2sp_wd, ema_decay=args.ema_decay
    )

    mild = args.acoustic_routes or args.mild_augmentation
    aug_cfg = {
        "degrade_prob": 0.36 if mild else (0.50 if args.protect_decoder_lm else (0.65 if args.v4_pareto else 0.55)),
        "rir_reverb_prob": 0.55 if mild else 0.60,
        "wham_urban_noise_prob": 0.65 if mild else 0.70,
        "snr_db_range": [0.0, 18.0] if mild else ([-6.0, 15.0] if args.v4_pareto else [-5.0, 16.0]),
        "narrowband_codec_prob": 0.30 if mild else 0.45,
        "sr_bottleneck_prob": 0.15 if mild else (0.30 if args.v4_pareto else 0.0),
        "cutoff_hz_range": [2800.0, 4400.0] if mild else [2500.0, 4200.0],
        "packet_loss_drop_prob": 0.18 if mild else 0.25,
        "two_speaker_overlap_prob": 0.15 if mild else (0.26 if args.v4_pareto else 0.24),
        "overlap_sir_db_range": [10.0, 19.0] if mild else [8.5, 18.0],
    }

    # In V4 Pareto mode, focus 2x sampling weight onto utterances where this backbone family actually erred (`stage_wer > 0` / `oruk_wer > 0`)
    train_recs = my_recs
    if args.v4_pareto:
        boosted: List[dict] = []
        err_key = "stage_wer" if args.arch == "whisper" else "oruk_wer"
        for r_item in my_recs:
            ew = float(r_item.get(err_key, r_item.get("musci_wer", 0.0)))
            boosted.append(r_item)
            if ew > 1e-4 and ew <= 0.45:
                boosted.append(r_item)
        train_recs = boosted

    ds = None
    for _rk in range(world_size):
        if rank == _rk:
            ds = ROVERMultiConditionDataset(
                train_recs,
                aug_cfg=aug_cfg,
                rir_bank_path=os.environ.get("RIR_BANK_PATH", str(ROOT / "checkpoints/cached_rir_noise_bank_v16.pt")),
                wham_glob=os.environ.get("WHAM_NOISE_GLOB", str(ROOT / "data_cache/wham_noise/data/train-*.parquet")),
                target_arch=args.arch,
                seed=int(args.seed) + rank * 97,
            )
            if musan_clips:
                ds.noises.extend(musan_clips)
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert ds is not None

    dl_gen = torch.Generator()
    dl_gen.manual_seed(int(args.seed) + rank * 31)
    loader = DataLoader(ds, batch_size=args.micro_batch_size, shuffle=True, generator=dl_gen, num_workers=0, collate_fn=collate_rover_multicond, drop_last=True)
    d_iter = iter(loader)

    grad_accum = args.global_batch_size // (args.micro_batch_size * world_size)
    ckpt_path = str(CKPT_DIR / f"best_v3_{args.model_slug}_{ablation_mode}.pt")
    if args.acoustic_routes and Path(ckpt_path).exists():
        raise FileExistsError(ckpt_path)

    dev_bs = 24 if args.arch == "qwen_asr" else 32
    torch.cuda.empty_cache()
    dev0 = evaluate_faithful_dev10(model, dev_splits, device, rank, world_size, num_loops=1, batch_size=dev_bs)
    best_dev7 = float(dev0["dev_public_7_avg"])
    best_dev10 = float(dev0["dev_public_10_avg"])
    best_dev_record = {"step_0": dev0}

    if rank == 0:
        if not args.acoustic_routes:
            model.save_checkpoint(ckpt_path, extra={"step": 0, "dev": dev0, "training_args": vars(args)})
        n_tr = sum(p.numel() for g in opt.param_groups for p in g["params"])
        print(
            f"\n================ [V3 {args.model_slug} | MODE: {ablation_mode}] ================\n"
            f"  trainable={n_tr/1e6:.2f}M | steps={args.steps} | gbs={args.global_batch_size} (mbs={args.micro_batch_size} x accum={grad_accum})\n"
            f"  Step0 Faithful Dev-Pub7={dev0['dev_public_7_avg']:.3f}% | Dev-10={dev0['dev_public_10_avg']:.3f}% | RTFx={dev0['rtfx_1xh100']:.1f}x\n"
            f"  Step0 Splits: {dev0['per_dataset']}",
            flush=True,
        )

    model.train()
    if clean_teacher is not None:
        clean_teacher.eval()
    warmup = min(120, max(20, args.steps // 12))
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        lr_m = (
            (step / float(warmup))
            if step <= warmup
            else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / float(max(1, args.steps - warmup)))))
        )
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * lr_m

        opt.zero_grad()
        step_loss = 0.0
        eff_denoise_w = 0.0 if (ablation_mode == "data_only" or (eff_bb_lr > 0.0 and clean_teacher is None)) else args.denoise_weight
        ctc_w_eff = (args.ctc_weight if ablation_mode == "full_cdr_ppc" else 0.0) * (0.12 + 0.88 * (1.0 - step / float(max(1, args.steps))))

        for _ in route_microbatches(model, args, step, grad_accum):
            try:
                rb = next(d_iter)
            except StopIteration:
                ds.epoch += 1
                d_iter = iter(loader)
                rb = next(d_iter)

            wavs, clean_wavs, is_noisy, tags, texts = (
                rb["wavs"],
                rb["clean_wavs"],
                rb["is_noisy"],
                rb["tags"],
                rb["texts"],
            )
            uw_raw = [
                (0.65 if dom == "ami_sdm_farfield" else 1.0)
                if mild
                else (1.45 if tg == "hard_mined_disagreement" else 1.0)
                for tg, dom in zip(tags, rb["domains"])
            ]
            uw = torch.tensor(uw_raw, device=device, dtype=torch.float32)
            uw = uw / uw.mean().clamp_min(1e-6)

            if args.arch == "whisper":
                assert isinstance(model, WhisperCorticalV3)
                mel, smask = model.extract_gpu_whisper_mel_30s(wavs, device)
                spec_p = 0.0 if args.gt_ce_weight <= 0.05 else 0.30
                mel_in = apply_whisper_specaugment_clean_only(mel, smask, is_noisy, p=spec_p)
                dec_in, dec_am, labels = build_whisper_targets_v3(model, texts, device)

                c_ref = None
                cmel = None
                tk_ids_w, tk_lp_w = None, None
                need_cmel = (eff_denoise_w > 0.0 and any(is_noisy)) or (clean_teacher is not None and args.clean_kd_weight > 0.0)
                if need_cmel:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        cmel, csm = model.extract_gpu_whisper_mel_30s(clean_wavs, device)
                        if eff_denoise_w > 0.0 and any(is_noisy):
                            c_ref = model.whisper.model.encoder(cmel.to(torch.bfloat16)).last_hidden_state.detach()
                        if clean_teacher is not None and args.clean_kd_weight > 0.0:
                            from transformers.modeling_outputs import BaseModelOutput
                            enc_clean = c_ref if c_ref is not None and clean_teacher is model.whisper else clean_teacher.model.encoder(cmel.to(torch.bfloat16)).last_hidden_state.detach()
                            t_logits = clean_teacher(
                                encoder_outputs=BaseModelOutput(last_hidden_state=enc_clean),
                                decoder_input_ids=dec_in,
                                decoder_attention_mask=dec_am,
                            ).logits
                            t_logp = F.log_softmax(t_logits.float(), dim=-1)
                            tk_lp_w, tk_ids_w = torch.topk(t_logp, k=32, dim=-1)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_w = model.forward_train(mel_in, smask, dec_in, dec_am)

                eff_eos_w = 1.0 if args.clean_teacher_id else 1.65
                l_tot = args.gt_ce_weight * compute_lyapunov_seq_ce(out_w["all_logits"], labels, model.eos_id, uw, eos_weight=eff_eos_w)  # type: ignore[arg-type]

                if tk_ids_w is not None and tk_lp_w is not None:
                    anch_w = (
                        torch.ones((len(tags), 1), device=device, dtype=torch.bool)
                        if args.gt_ce_weight <= 0.05
                        else torch.tensor([tg != "hard_mined_disagreement" for tg in tags], device=device, dtype=torch.bool).unsqueeze(1)
                    )
                    vm_kd = labels.ne(-100) & anch_w
                    if bool(vm_kd.any()):
                        l_kd = sum(
                            clean_teacher_topk_kl_loss(lg_k, tk_ids_w, tk_lp_w, vm_kd, temperature=1.0)
                            for lg_k in out_w["all_logits"]  # type: ignore[union-attr]
                        ) / float(len(out_w["all_logits"]))  # type: ignore[arg-type]
                        l_tot = l_tot + args.clean_kd_weight * l_kd

                mel_enh_w = out_w.get("mel_enh")
                if mel_enh_w is not None and cmel is not None and model.wpe_enhancer is not None and any(is_noisy):
                    act_f = (smask.sum(-1) * 2).clamp(4, mel.size(-1))
                    l_tot = l_tot + 0.15 * DifferentiableLogMelWPEEnhancer.compute_clean_mel_loss(mel_enh_w, cmel, active_frames=act_f)

                ctc_lps: List[torch.Tensor] = out_w["ctc_log_probs"]  # type: ignore[assignment]
                if ctc_lps and ctc_w_eff > 0.0:
                    l_ctc = auxiliary_ctc_loss(model, texts, ctc_lps, smask.sum(-1).tolist())
                    l_tot = l_tot + ctc_w_eff * l_ctc

                if c_ref is not None:
                    e_p1_w: torch.Tensor = out_w["e_pass1"]  # type: ignore[assignment]
                    e_fin: torch.Tensor = out_w["e_final"]  # type: ignore[assignment]
                    ny_m = torch.tensor(is_noisy, device=device, dtype=torch.bool).unsqueeze(1) & smask
                    if bool(ny_m.any()):
                        zc = F.normalize(c_ref[ny_m].float(), dim=-1)
                        d1 = 1.0 - (F.normalize(e_p1_w[ny_m].float(), dim=-1) * zc).sum(-1)
                        df = 1.0 - (F.normalize(e_fin[ny_m].float(), dim=-1) * zc).sum(-1)
                        l_den = 0.25 * d1.mean() if (not model.has_loop) else (0.30 * d1.mean() + 0.70 * F.relu(df - d1.detach() + 0.02).mean())
                        l_tot = l_tot + eff_denoise_w * l_den

            elif args.arch == "qwen_asr":
                assert isinstance(model, QwenASRCorticalV3)
                feats, fmask, a_lens = model.extract_gpu_qwen_mel(wavs, device)
                for bi, ny in enumerate(is_noisy):
                    if not ny and feats.size(-1) > 40:
                        f0 = int(torch.randint(0, 100, (1,)).item())
                        feats[bi, f0 : f0 + 20, :] = 0.0

                c_ref_q = None
                cf_q = None
                tk_ids_q, tk_lp_q = None, None
                full_ids, full_am, labels_q = build_qwen_targets_v3(model, a_lens, texts, device)
                need_cf_q = (eff_denoise_w > 0.0 and any(is_noisy)) or (clean_teacher is not None and args.clean_kd_weight > 0.0)
                if need_cf_q:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        cf_q, cm_q, _ = model.extract_gpu_qwen_mel(clean_wavs, device)
                        if eff_denoise_w > 0.0 and any(is_noisy):
                            c_ref_q = model.encode_audio_cortical(cf_q, cm_q, bypass_adapters=True)["a_passes"][0].detach()  # type: ignore[index]
                        if clean_teacher is not None and args.clean_kd_weight > 0.0:
                            tq_logits = clean_teacher(
                                input_ids=full_ids,
                                attention_mask=full_am,
                                input_features=cf_q.to(torch.bfloat16),
                                input_features_mask=cm_q,
                            ).logits[:, :-1, :].contiguous()
                            tq_logp = F.log_softmax(tq_logits.float(), dim=-1)
                            tk_lp_q, tk_ids_q = torch.topk(tq_logp, k=32, dim=-1)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ed_q = model.encode_audio_cortical(feats, fmask, force_all_loops=True)
                    a_passes_q: List[torch.Tensor] = ed_q["a_passes"]  # type: ignore[assignment]
                    cv_q: Optional[torch.Tensor] = ed_q["cond_vec"]  # type: ignore[assignment]
                    proj = model.qwen_asr.model.multi_modal_projector
                    if len(a_passes_q) == 1 and model.cfg.max_dec_loops <= 1:
                        lg_only = model.forward_llm_train(ed_q["audio_embeds"], full_ids, full_am, cv_q, dec_loops=1)  # type: ignore[arg-type]
                        all_lg_q = [x[:, :-1, :].contiguous() for x in lg_only]
                    else:
                        lg_e1 = model.forward_llm_train(proj(a_passes_q[0]), full_ids, full_am, cv_q, dec_loops=1)[0]
                        mid_lgs_q = [
                            model.forward_llm_train(proj(ap_m), full_ids, full_am, cv_q)[-1]
                            for ap_m in a_passes_q[1:-1]
                        ]
                        lg_fin_list = model.forward_llm_train(ed_q["audio_embeds"], full_ids, full_am, cv_q)  # type: ignore[arg-type]
                        all_lg_q = (
                            [lg_e1[:, :-1, :].contiguous()]
                            + [x[:, :-1, :].contiguous() for x in mid_lgs_q]
                            + [x[:, :-1, :].contiguous() for x in (lg_fin_list if len(a_passes_q) > 1 else lg_fin_list[1:])]
                        )

                lbl_s = labels_q[:, 1:].contiguous()
                eff_eos_q = 1.0 if args.clean_teacher_id else 1.65
                l_tot = args.gt_ce_weight * compute_lyapunov_seq_ce(all_lg_q, lbl_s, model.im_end_id, uw, eos_weight=eff_eos_q)

                if tk_ids_q is not None and tk_lp_q is not None:
                    anch_q = (
                        torch.ones((len(tags), 1), device=device, dtype=torch.bool)
                        if args.gt_ce_weight <= 0.05
                        else torch.tensor([tg != "hard_mined_disagreement" for tg in tags], device=device, dtype=torch.bool).unsqueeze(1)
                    )
                    vm_kd_q = lbl_s.ne(-100) & anch_q
                    if bool(vm_kd_q.any()):
                        l_kd_q = sum(
                            clean_teacher_topk_kl_loss(lg_k, tk_ids_q, tk_lp_q, vm_kd_q, temperature=1.0)
                            for lg_k in all_lg_q
                        ) / float(len(all_lg_q))
                        l_tot = l_tot + args.clean_kd_weight * l_kd_q

                mel_enh_q = ed_q.get("mel_enh")
                if mel_enh_q is not None and cf_q is not None and model.wpe_enhancer is not None and any(is_noisy):
                    act_fq = fmask.sum(-1).to(torch.long).clamp(4, feats.size(-1))
                    l_tot = l_tot + 0.15 * DifferentiableLogMelWPEEnhancer.compute_clean_mel_loss(mel_enh_q, cf_q, active_frames=act_fq)

                ctc_q: List[torch.Tensor] = ed_q["ctc_log_probs"]  # type: ignore[assignment]
                if ctc_q and ctc_w_eff > 0.0:
                    l_ctc_q = auxiliary_ctc_loss(model, texts, ctc_q, a_lens)
                    l_tot = l_tot + ctc_w_eff * l_ctc_q

                if c_ref_q is not None and c_ref_q.size(0) == a_passes_q[-1].size(0):
                    tok_ny = torch.repeat_interleave(
                        torch.tensor(is_noisy, device=device, dtype=torch.bool),
                        torch.tensor(a_lens, device=device, dtype=torch.long),
                    )
                    if bool(tok_ny.any()):
                        zc = F.normalize(c_ref_q[tok_ny].float(), dim=-1)
                        d1 = 1.0 - (F.normalize(a_passes_q[0][tok_ny].float(), dim=-1) * zc).sum(-1)
                        df = 1.0 - (F.normalize(a_passes_q[-1][tok_ny].float(), dim=-1) * zc).sum(-1)
                        l_den_q = d1.mean() if (not model.has_loop) else (0.35 * d1.mean() + 0.65 * F.relu(df - d1.detach() + 0.02).mean())
                        l_tot = l_tot + eff_denoise_w * l_den_q

            else:
                assert isinstance(model, ParakeetCorticalV3)
                nmel, mmask, lmel = model.extract_gpu_parakeet_mel(wavs, device)
                for bi, ny in enumerate(is_noisy):
                    if not ny and nmel.size(1) > 40:
                        f0 = int(torch.randint(0, 100, (1,)).item())
                        nmel[bi, :, f0 : f0 + 20] = 0.0

                tok_lists = [model.tokenizer.encode(t.strip(), add_special_tokens=False)[:220] or [0] for t in texts]
                max_u = max(len(x) for x in tok_lists)
                lbs = torch.full((len(texts), max_u), model.pad_id, device=device, dtype=torch.long)
                llens = torch.tensor([len(x) for x in tok_lists], device=device, dtype=torch.long)
                for bi, xl in enumerate(tok_lists):
                    lbs[bi, : len(xl)] = torch.tensor(xl, device=device, dtype=torch.long)

                c_ref_p = None
                if eff_denoise_w > 0.0 and any(is_noisy):
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        cnm, cmm, _ = model.extract_gpu_parakeet_mel(clean_wavs, device)
                        c_ref_p = model.parakeet.encoder(input_features=cnm.to(torch.bfloat16), attention_mask=cmm).last_hidden_state.detach()

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ed_p = model.encode_cortical(nmel, mmask, lmel, force_all_loops=True)
                    p_passes: List[torch.Tensor] = ed_p["pool_passes"]  # type: ignore[assignment]
                    e_passes_p: List[torch.Tensor] = ed_p["e_passes"]  # type: ignore[assignment]
                    elens: torch.Tensor = ed_p["enc_lens"]  # type: ignore[assignment]
                    omask: torch.Tensor = ed_p["out_mask"]  # type: ignore[assignment]
                    safe_ll = torch.minimum(llens, (elens - 1).clamp_min(1))

                    nlls_p = [model.compute_tdt_nll_per_utt(pp, elens, lbs, safe_ll) for pp in p_passes]
                    if len(nlls_p) == 1:
                        l_tot = (nlls_p[0] * uw).mean()
                    else:
                        l_tot = 0.25 * (nlls_p[0] * uw).mean()
                        w_rp = 0.75 / float(len(nlls_p) - 1)
                        prev_np = nlls_p[0].detach()
                        for nk in nlls_p[1:]:
                            l_tot = l_tot + w_rp * ((nk + 0.50 * F.relu(nk - prev_np)) * uw).mean()
                            prev_np = nk.detach()

                ctc_p: List[torch.Tensor] = ed_p["ctc_log_probs"]  # type: ignore[assignment]
                if ctc_p and ctc_w_eff > 0.0:
                    ctc_cat = torch.cat([lbs[bi, : int(safe_ll[bi].item())] for bi in range(len(texts))], dim=0)
                    l_ctc_p = sum(
                        F.ctc_loss(lp.transpose(0, 1), ctc_cat, elens, safe_ll, blank=model.blank_id, zero_infinity=True)
                        for lp in ctc_p
                    ) / float(len(ctc_p))
                    l_tot = l_tot + ctc_w_eff * l_ctc_p

                if c_ref_p is not None:
                    Tm = min(omask.size(1), c_ref_p.size(1))
                    ny_p = torch.tensor(is_noisy, device=device, dtype=torch.bool).unsqueeze(1) & omask[:, :Tm]
                    if bool(ny_p.any()):
                        zc = F.normalize(c_ref_p[:, :Tm][ny_p].float(), dim=-1)
                        d1 = 1.0 - (F.normalize(e_passes_p[0][:, :Tm][ny_p].float(), dim=-1) * zc).sum(-1)
                        df = 1.0 - (F.normalize(e_passes_p[-1][:, :Tm][ny_p].float(), dim=-1) * zc).sum(-1)
                        l_den_p = 0.25 * d1.mean() if (not model.has_loop) else (0.30 * d1.mean() + 0.70 * F.relu(df - d1.detach() + 0.02).mean())
                        l_tot = l_tot + eff_denoise_w * l_den_p

            (l_tot / float(grad_accum)).backward()
            step_loss += float(l_tot.detach().item()) / float(grad_accum)

        if world_size > 1:
            for g in opt.param_groups:
                for p in g["params"]:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"] if p.grad is not None], 1.0, error_if_nonfinite=True)
        opt.step()

        if rank == 0 and (step == 1 or step % 10 == 0):
            mv = opt.compute_fp32_movement_stats()
            print(
                f"  [{ablation_mode} Step {step:04d}/{args.steps}] loss={step_loss:.4f} | "
                f"bb_drift={mv['backbone_fp32_rel_delta_pct']:.4f}% | ad_rms={mv['dca_loop_fp32_rms_delta']:.5f} | wall={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            opt.swap_to_ema_weights()
            eval_lps = [1, model.cfg.max_enc_loops] if (model.has_loop and model.cfg.max_enc_loops > 1) else [1]
            step_ev = {}
            for lp in eval_lps:
                step_ev[f"loop_{lp}"] = evaluate_faithful_dev10(model, dev_splits, device, rank, world_size, num_loops=lp, batch_size=dev_bs)

            if clean_teacher is not None:
                clean_teacher.eval()
            cur_d7, cur_d10, best_loop = min(
                (ev["dev_public_7_avg"], ev["dev_public_10_avg"], key) for key, ev in step_ev.items()
            )
            best_dev_record[f"step_{step}"] = step_ev
            is_best = (cur_d7, cur_d10) < (best_dev7, best_dev10)
            if args.acoustic_routes and "best_step" not in best_dev_record:
                # Keep a trained candidate even if the untouched control wins.
                is_best = True
            if is_best:
                best_dev7 = cur_d7
                best_dev10 = cur_d10
                best_dev_record["best_step"] = step
                best_dev_record["best_loop"] = best_loop
                best_dev_record["best_dev"] = step_ev
                if rank == 0:
                    model.save_checkpoint(ckpt_path + ".tmp", extra={"step": step, "dev": step_ev, "training_args": vars(args)})
                    os.replace(ckpt_path + ".tmp", ckpt_path)

            if rank == 0:
                msg = " | ".join(
                    f"L={lp}: Pub7={step_ev[f'loop_{lp}']['dev_public_7_avg']:.3f}% (10P={step_ev[f'loop_{lp}']['dev_public_10_avg']:.3f}%, {step_ev[f'loop_{lp}']['rtfx_1xh100']:.1f}x)"
                    for lp in eval_lps
                )
                print(f"  >> [Step {step:04d} EMA] {msg} {'*** BEST ***' if is_best else ''}", flush=True)
            opt.restore_live_weights()

    del model, opt
    if owns_clean_teacher and clean_teacher is not None:
        del clean_teacher
    clean_teacher = None
    gc.collect()
    torch.cuda.empty_cache()
    if world_size > 1:
        dist.barrier(device_ids=[device.index])

    mode_out = {"checkpoint": ckpt_path, "seed": int(args.seed), "faithful_dev10": best_dev_record}

    if args.eval_full_openasr:
        best_model = None
        for _rk in range(world_size):
            if rank == _rk:
                if args.arch == "whisper":
                    best_model = WhisperCorticalV3.from_checkpoint(ckpt_path, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
                elif args.arch == "qwen_asr":
                    best_model = QwenASRCorticalV3.from_checkpoint(ckpt_path, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
                else:
                    best_model = ParakeetCorticalV3.from_checkpoint(ckpt_path, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
            if world_size > 1:
                dist.barrier(device_ids=[device.index])
        assert best_model is not None

        req_loops = [int(x.strip()) for x in args.eval_loops.split(",") if x.strip()]
        oasr_loops = [lp for lp in req_loops if lp == 1 or (best_model.has_loop and lp <= best_model.cfg.max_enc_loops)]
        if not oasr_loops:
            oasr_loops = [1]
        if args.eval_batch_size > 0:
            bs_full = args.eval_batch_size
        else:
            bs_full = 96 if args.arch == "parakeet_tdt" else (64 if "0.6B" in args.base_model_id else (48 if args.arch == "qwen_asr" else 80))
        oasr_res = evaluate_full_openasr_v2(
            best_model, device, rank, world_size, loop_list=oasr_loops, batch_size=bs_full, preloaded_splits=None
        )
        mode_out["openasr_public_76443"] = oasr_res
        del best_model
        gc.collect()
        torch.cuda.empty_cache()

    return mode_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, required=True, choices=["whisper", "qwen_asr", "parakeet_tdt"])
    ap.add_argument("--base_model_id", type=str, required=True)
    ap.add_argument("--model_slug", type=str, required=True)
    ap.add_argument("--ablation_modes", type=str, default="full_cdr_ppc", help="Comma-separated subset of: data_only,vanilla_dca_loop,cdr_dca_only,full_cdr_ppc")
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--eval_every", type=int, default=400)
    ap.add_argument("--global_batch_size", type=int, default=96)
    ap.add_argument("--micro_batch_size", type=int, default=8)
    ap.add_argument("--lora_rank", type=int, default=64)
    ap.add_argument("--base_enc_lora_layers", type=int, default=16)
    ap.add_argument("--max_enc_loops", type=int, default=2)
    ap.add_argument("--max_dec_loops", type=int, default=1)
    ap.add_argument("--protect_decoder_lm", action="store_true", help="Freeze causal decoder/LLM self-attn+MLP LoRA and backbone to preserve calibrated language priors")
    ap.add_argument("--all_layer_dca", action="store_true", help="Place DCA in all encoder blocks after the first. LoRA coverage is configured separately.")
    ap.add_argument("--init_qwen_stage0_ckpt", type=str, default="", help="Optional Stage-0 Qwen-ASR checkpoint to fold into frozen base weights before All-Layer Audio DCA training")
    ap.add_argument("--init_v3", default="", help="Strictly load a matching V3 checkpoint before training")
    ap.add_argument("--acoustic_routes", action="store_true", help="Train only DCA and uncertainty-localized looping")
    ap.add_argument("--mild_augmentation", action="store_true")
    ap.add_argument("--train_index", default="", help="Overlap-filtered single-device training index")
    ap.add_argument("--dev_limit", type=int, default=0, help="Deterministic per-split sample for intermediate checks")
    ap.add_argument("--seed", type=int, default=20261207, help="Random seed for adapter init, shuffling, and RIR/noise augmentation")
    ap.add_argument("--eval_batch_size", type=int, default=0, help="Matched evaluation batch size (0 = auto-matched to Base)")
    ap.add_argument("--eval_loops", type=str, default="1,2", help="Comma-separated encoder loops to evaluate on OpenASR-76443")
    ap.add_argument("--dca_lr", type=float, default=1.0e-3)
    ap.add_argument("--lora_lr", type=float, default=6.0e-4)
    ap.add_argument("--backbone_lr", type=float, default=8.0e-6)
    ap.add_argument("--l2sp_wd", type=float, default=0.10)
    ap.add_argument("--ctc_weight", type=float, default=0.30)
    ap.add_argument("--denoise_weight", type=float, default=1.25)
    ap.add_argument("--clarity_tau", type=float, default=0.24)
    ap.add_argument("--ema_decay", type=float, default=0.985)
    ap.add_argument("--v4_pareto", action="store_true", help="Enable V4 DifferentiableLogMelWPEEnhancer + 3-pass deep decoder verification loop")
    ap.add_argument("--clean_teacher_id", type=str, default="", help="Same-tokenizer Clean-Audio Teacher HF ID (e.g. 'self')")
    ap.add_argument("--clean_kd_weight", type=float, default=0.0, help="Weight on exact Top-32 Clean-Audio Teacher Logit KL across all loops")
    ap.add_argument("--gt_ce_weight", type=float, default=1.0, help="Weight on ground-truth sequence CE (e.g. 0.25 with strong self-clean KD)")
    ap.add_argument("--corpus_mode", type=str, default="v2_clean_80k", choices=["v2_clean_80k", "rover_native_verified", "v3_merged_clean", "unified_v11_scaled", "unified_v10_clean", "v3_merged"])
    ap.add_argument("--eval_full_openasr", action="store_true")
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if min(args.micro_batch_size, args.global_batch_size, args.steps, args.eval_every) <= 0:
        ap.error("Batch sizes, steps and evaluation period must be positive")
    if args.global_batch_size % (args.micro_batch_size * world_size):
        ap.error("Global batch must be divisible by micro batch times world size")
    if args.init_v3 and args.init_qwen_stage0_ckpt:
        ap.error("Select only one initialization checkpoint")
    if args.acoustic_routes and (
        args.base_model_id not in {"TheStageAI/thewhisper-large-v3-turbo", "Musci-research/Musci-ASR-qwen-1019-hf", "oruk/oruk-fourier-2b"}
        or not args.protect_decoder_lm or args.ablation_modes != "full_cdr_ppc" or not args.train_index
        or args.v4_pareto or args.max_dec_loops != 1 or args.max_enc_loops != 2
    ):
        ap.error("Acoustic routes require an audited community model, protected decoder and two encoder passes")
    if args.train_index and (world_size != 1 or args.corpus_mode != "v2_clean_80k"):
        ap.error("The audited index is for the single-device 80k shard")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=90))

    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    hf_token = tok_path.read_text().strip() if tok_path.exists() else None
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_clean_pt = CKPT_DIR / "openasr_faithful_dev10_clean.pt"
    dev_pt = dev_clean_pt if dev_clean_pt.exists() else (CKPT_DIR / "openasr_faithful_dev10_v3.pt")
    assert dev_pt.exists(), f"Missing {dev_pt}! Run verify_zero_leakage.py first."

    my_recs = prepare_or_load_v3_rank_shard(rank, world_size, device, corpus_mode=args.corpus_mode, seed=args.seed)
    if args.train_index:
        from paper_release.data.prepare_three_model import checked_records

        index = json.loads(Path(args.train_index).read_text())
        my_recs = checked_records(my_recs, index)
        args.training_sha256 = index["training_sha256"]
    if len(my_recs) < args.micro_batch_size:
        raise ValueError("Training shard smaller than one microbatch")
    musan_cache = CKPT_DIR / "musan_1000_cache.pt"
    if not musan_cache.exists() and rank == 0:
        torch.save(load_musan_noise_clips(max_clips=1000), musan_cache)
    if world_size > 1:
        dist.barrier(device_ids=[device.index])
    musan_clips = torch.load(musan_cache, map_location="cpu", weights_only=False) if musan_cache.exists() else []
    dev_splits = load_openasr_faithful_dev10(dev_pt)
    if args.dev_limit:
        dev_splits = {k: random.Random(3830).sample(v, min(len(v), args.dev_limit)) for k, v in dev_splits.items()}
    preloaded_test: dict = {}

    if rank == 0:
        print(
            f"[V3 TRAINER | {args.model_slug}] Loaded {len(my_recs)*world_size:,} train utts "
            f"+ {len(musan_clips)} MUSAN clips + {sum(len(v) for v in dev_splits.values()):,} Faithful-Dev10 utts",
            flush=True,
        )

    modes = [m.strip() for m in args.ablation_modes.split(",") if m.strip()]
    out_json = RESULTS_DIR / f"v3_transfer_{args.model_slug}.json"
    all_report = json.loads(out_json.read_text()) if (rank == 0 and out_json.exists()) else {
        "arch": args.arch,
        "base_model_id": args.base_model_id,
        "model_slug": args.model_slug,
        "modes": {},
    }

    for m_name in modes:
        m_res = run_ablation_mode(
            m_name, args, my_recs, musan_clips, dev_splits, preloaded_test, device, rank, world_size, hf_token
        )
        if rank == 0:
            all_report["modes"][m_name] = m_res
            out_json.write_text(json.dumps(all_report, indent=2))
        if world_size > 1:
            dist.barrier(device_ids=[device.index])

    if world_size > 1:
        dist.barrier(device_ids=[device.index])
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
