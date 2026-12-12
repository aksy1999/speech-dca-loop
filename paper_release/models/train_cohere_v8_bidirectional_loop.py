"""On-Policy `MWER` + Iterative Token-Edit Trainer & Official 76,443 Evaluator for `CohereV8FullModel`
(`Single-Model Bidirectional Multi-Depth HD-DCA Deliberation Looped Transformer`,
`paper_release/models/train_cohere_v8_bidirectional_loop.py`).

STRICTLY SINGLE-MODEL (`CohereLabs/cohere-transcribe-2.0`) — ZERO ENSEMBLES, ZERO EXTERNAL MODELS.

For each multi-condition `(degraded + clean)` batch:
  1. Frozen Stage-1 `CohereHDDCALoopModel` extracts 8-Tap `HD-DCA` Conformer states + Layer-8 CTC + Layer-24 WB
     and rolls out `K = 4` on-policy candidate trajectories `(Cand_0 == Greedy, Cand_1..3 == Diverse Top Beams)`.
  2. Computes exact `EnglishTextNormalizer` Word Error Rate `WER(Cand_k, Ref)` + Levenshtein token-edit labels
     `(KEEP=0, DELETE=1, SUBSTITUTE=2 -> target_bpe_id)` for every candidate.
  3. Trains the `4`-Block x `3`-Loop Non-Causal Bidirectional `SO(128)` `HD-DCA` Deliberator (`CohereBiHDDCALoopDeliberator`)
     jointly with:
       - Minimum Word Error Rate (`MWER`) Expected-Risk Loss,
       - Pairwise WER-Proportional Margin Ranking Loss,
       - Iterative Token-Edit `KEEP / DELETE / SUBSTITUTE` Cross-Entropy + Vocabulary Replacement CE
         (augmented with controlled synthetic insertion/substitution corruptions on unanimous clips so 100% of
         batches provide dense discriminative & token-editing supervision!).
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

_LRK = os.environ.get("LOCAL_RANK", "0")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/dev/shm/cursor_inductor_cohere_v8_r{_LRK}"
os.environ["TRITON_CACHE_DIR"] = f"/dev/shm/cursor_triton_cohere_v8_r{_LRK}"
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

torch.set_num_threads(1)
torch.backends.mkldnn.enabled = False
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "pydeps", ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from paper_release.utils.text_manifold import normalize_for_wer
from paper_release.eval.evaluate_openasr_pdf_table import evaluate_full_openasr_v2
from paper_release.models.cohere_v5_dca_loop import CohereHDDCALoopModel
from paper_release.models.cohere_v8_bidirectional_loop import (
    CohereV8BiLoopConfig,
    CohereV8FullModel,
    compute_token_edit_targets,
)
from paper_release.models.primitives_v3 import L2SPFP32MasterAdamW
from paper_release.models.train_cohere_v5_dca_loop import (
    CohereSelfCleanMultiCondDataset,
    ThreadedBatchPrefetcher,
    evaluate_cohere_faithful_dev10,
)
from paper_release.models.train_v3_transfer import CACHE_DIR, CKPT_DIR, RESULTS_DIR, load_openasr_faithful_dev10


def _norm_wer(ref_s: str, hyp_s: str) -> float:
    rw, hw = normalize_for_wer(ref_s).split(), normalize_for_wer(hyp_s).split()
    n, m = len(rw), len(hw)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prv, dp[0] = dp[0], i
        ri = rw[i - 1]
        for j in range(1, m + 1):
            t = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prv + (0 if ri == hw[j - 1] else 1))
            prv = t
    return float(dp[m]) / float(n)


def build_v8_deliberator_optimizer(
    model: CohereV8FullModel,
    dca_lr: float = 5.0e-4,
    lora_lr: float = 3.0e-4,
    ema_decay: float = 0.995,
) -> Tuple[L2SPFP32MasterAdamW, List[float]]:
    dca_p, cayley_p, lora_p = [], [], []
    seen = set()
    for name, p in model.deliberator.named_parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if "cayley_L" in name:
            cayley_p.append(p)
        elif any(k in name for k in ("_dca.", "diff_attn_lambda", "speech_key_bias", "mwer_heads.", "edit_action_heads.", "tok_meta_proj.", "susp_norm.", "mean_norm.")):
            dca_p.append(p)
        else:
            lora_p.append(p)

    groups = []
    if dca_p:
        groups.append({"params": dca_p, "lr": dca_lr, "weight_decay": 0.002, "l2sp": False, "group_name": "dca_loop"})
    if cayley_p:
        groups.append({"params": cayley_p, "lr": dca_lr * 0.5, "weight_decay": 0.004, "l2sp": True, "group_name": "dca_loop"})
    if lora_p:
        groups.append({"params": lora_p, "lr": lora_lr, "weight_decay": 0.004, "l2sp": True, "group_name": "dca_loop"})

    opt = L2SPFP32MasterAdamW(groups, ema_decay=ema_decay)
    return opt, [g["lr"] for g in groups]


def synthesize_contrastive_corruption_cand(
    orig_ids: List[int],
    orig_meta: List[Tuple[float, float]],
    orig_nll: float,
    tokenizer,
    rng: random.Random,
    halluc_tail_pool: List[List[int]],
) -> Tuple[str, List[int], List[Tuple[float, float]], float]:
    """When all `K` beams happen to be identical on an easy clip, synthesizes 1 realistic ASR failure mode
    (`trailing hallucination`, `repeated stutter word`, or `neighboring BPE substitution`) for slot `K-1`
    so every batch trains both `DELETE` / `SUBSTITUTE` and `MWER` ranking!
    """
    if len(orig_ids) < 3:
        return tokenizer.decode(orig_ids, skip_special_tokens=True).strip(), list(orig_ids), list(orig_meta), orig_nll + 0.15

    ids_c = list(orig_ids)
    meta_c = list(orig_meta)
    mode = rng.random()
    if mode < 0.45 and halluc_tail_pool:
        # Realistic trailing boundary hallucination (`e.g. "must.", "thank you.", "you know"`)
        tail = rng.choice(halluc_tail_pool)
        ids_c = (ids_c + tail)[:250]
        meta_c = (meta_c + [(-1.8, 0.08)] * len(tail))[:250]
    elif mode < 0.75:
        # Realistic stutter / repeated token insertion
        pos = rng.randrange(len(ids_c))
        ids_c.insert(pos, ids_c[pos])
        meta_c.insert(pos, (-1.4, 0.10))
    else:
        # Single-token acoustic substitution (`nearby token ID`)
        pos = rng.randrange(len(ids_c))
        pert = max(260, min(16000, ids_c[pos] + rng.choice([-3, -2, -1, 1, 2, 3])))
        ids_c[pos] = pert
        meta_c[pos] = (-2.1, 0.06)

    txt_c = tokenizer.decode(ids_c, skip_special_tokens=True).strip()
    return txt_c, ids_c[:250], meta_c[:250], orig_nll + rng.uniform(0.03, 0.18)


def compute_v8_deliberation_loss(
    dout: Dict[str, List[torch.Tensor]],
    cand_wers: torch.Tensor,          # [B, K] float
    act_targets: torch.Tensor,        # [N, U] int64 (-100 on padding)
    sub_targets: torch.Tensor,        # [N, U] int64 (-100 except SUBSTITUTE/MLM positions)
) -> torch.Tensor:
    risk_list = dout["risk_scores"]
    act_list = dout["action_logits"]
    voc_list = dout["vocab_logits"]

    B, K = cand_wers.shape
    M = len(risk_list)
    loop_weights = [0.20, 0.30, 0.50] if M == 3 else ([1.0 / M] * M)
    cls_w = torch.tensor([1.0, 2.2, 2.2], device=cand_wers.device, dtype=torch.float32)

    tot_loss = torch.zeros((), device=cand_wers.device, dtype=torch.float32)
    prev_loop_loss = None

    w_mean = cand_wers.mean(dim=-1, keepdim=True)
    w_span = cand_wers.max(dim=-1).values - cand_wers.min(dim=-1).values
    has_diff = w_span > 1e-4

    for m_i in range(M):
        r_bk = risk_list[m_i].float().view(B, K)  # lower risk = better candidate!

        # 1. Expected Minimum Word Error Rate (`MWER`) Loss
        l_mwer = torch.zeros((), device=cand_wers.device)
        if bool(has_diff.any()):
            p_cand = F.softmax(-r_bk[has_diff] / 0.25, dim=-1)
            l_mwer = (p_cand * (cand_wers[has_diff] - w_mean[has_diff])).sum(dim=-1).mean() * 4.0

        # 2. Pairwise Margin Ranking Loss (`r_good < r_bad - margin`)
        # Vectorized over all `(i, j)` pairs in `K x K`:
        w_diff = cand_wers.unsqueeze(2) - cand_wers.unsqueeze(1)  # [B, K, K]: >0 when `j` is better than `i` (`w_i > w_j`)
        pair_mask = w_diff > 1e-4  # `i` is worse, `j` is better -> want `r_j + margin <= r_i`
        l_rank = torch.zeros((), device=cand_wers.device)
        if bool(pair_mask.any()):
            margin = torch.clamp(2.5 * w_diff, min=0.05, max=0.65)
            r_viol = F.relu(r_bk.unsqueeze(1) - r_bk.unsqueeze(2) + margin)  # `r_j - r_i + margin`
            l_rank = r_viol[pair_mask].mean() * 2.0

        # 3. Direct Calibrated Risk Regression (`keeps risk well-bounded!`)
        l_cal = F.smooth_l1_loss(torch.sigmoid(r_bk) * 0.5, cand_wers.clamp(0.0, 0.5))

        # 4. Token-Level `KEEP / DELETE / SUBSTITUTE` Classification CE
        act_lg = act_list[m_i].float()  # [N, U, 3]
        l_act = F.cross_entropy(act_lg.view(-1, 3), act_targets.view(-1), weight=cls_w, ignore_index=-100)

        # 5. Bidirectional Replacement Vocabulary CE on `SUBSTITUTE` positions
        l_voc = torch.zeros((), device=cand_wers.device)
        has_sub = sub_targets != -100
        if bool(has_sub.any()):
            voc_lg = voc_list[m_i].float()
            l_voc = F.cross_entropy(voc_lg[has_sub], sub_targets[has_sub])

        lm_cur = l_mwer + l_rank + 0.5 * l_cal + 0.65 * l_act + 0.45 * l_voc
        if prev_loop_loss is not None:
            lm_cur = lm_cur + 0.25 * F.relu(lm_cur - prev_loop_loss + 0.003)
        prev_loop_loss = lm_cur.detach()
        tot_loss = tot_loss + loop_weights[m_i] * lm_cur

    return tot_loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1_ckpt", type=str, required=True)
    ap.add_argument("--run_tag", type=str, default="v8_bi_hddca_loop")
    ap.add_argument("--corpus_dir", type=str, default=str(CKPT_DIR / "cohere_v7_aligned_ws3"))
    ap.add_argument("--eval_only_ckpt", type=str, default="")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval_every", type=int, default=400)
    ap.add_argument("--global_batch_size", type=int, default=72)
    ap.add_argument("--micro_batch_size", type=int, default=12)
    ap.add_argument("--num_candidates", type=int, default=4)
    ap.add_argument("--dca_lr", type=float, default=5.0e-4)
    ap.add_argument("--lora_lr", type=float, default=3.0e-4)
    ap.add_argument("--degrade_prob", type=float, default=0.55)
    ap.add_argument("--ema_decay", type=float, default=0.995)
    ap.add_argument("--eval_full_openasr", action="store_true")
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=90))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    tok_p = Path.home() / ".cache" / "huggingface" / "token"
    hf_token = tok_p.read_text().strip() if tok_p.exists() else None
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.eval_only_ckpt:
        ev_mod = None
        for _rk in range(world_size):
            if rank == _rk:
                ev_mod = CohereV8FullModel.from_checkpoint(
                    args.eval_only_ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device, stage1_override=args.stage1_ckpt
                )
            if world_size > 1:
                dist.barrier(device_ids=[device.index])
        assert ev_mod is not None
        oasr_res = evaluate_full_openasr_v2(ev_mod, device, rank, world_size, loop_list=[1, 3], batch_size=36, preloaded_splits=None)
        if rank == 0:
            out_fp = RESULTS_DIR / f"cohere_v8_eval_{Path(args.eval_only_ckpt).stem}.json"
            out_fp.write_text(json.dumps(oasr_res, indent=2))
            print(f"[V8 EVAL DONE] Saved -> {out_fp}", flush=True)
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
            dist.destroy_process_group()
        return

    model = None
    for _rk in range(world_size):
        if rank == _rk:
            s1 = CohereHDDCALoopModel.from_checkpoint(args.stage1_ckpt, cache_dir=CACHE_DIR, hf_token=hf_token, device=device)
            model = CohereV8FullModel(s1, CohereV8BiLoopConfig(num_candidates=args.num_candidates)).to(device)
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert model is not None

    if world_size > 1:
        for p in model.deliberator.parameters():
            if p.requires_grad:
                dist.broadcast(p.data, src=0)

    opt, base_lrs = build_v8_deliberator_optimizer(model, dca_lr=args.dca_lr, lora_lr=args.lora_lr, ema_decay=args.ema_decay)

    dev_pt = CKPT_DIR / "openasr_faithful_dev10_v3.pt"
    my_shard = Path(args.corpus_dir) / f"shard_r{rank}.pt"
    musan_cache = CKPT_DIR / "musan_1000_cache.pt"

    my_recs = None
    musan_clips = None
    dev_splits = None
    for _rk in range(world_size):
        if rank == _rk:
            raw_r = torch.load(my_shard, map_location="cpu", weights_only=False)
            # Strip `word_spans` in RAM to save ~12 GB per rank!
            for r_x in raw_r:
                r_x.pop("word_spans", None)
            my_recs = [r_x for r_x in raw_r if float(r_x.get("cohere_err_wer", 0.0)) <= 0.22]
            musan_clips = torch.load(musan_cache, map_location="cpu", weights_only=False) if musan_cache.exists() else []
            dev_splits = load_openasr_faithful_dev10(dev_pt)
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert my_recs is not None and musan_clips is not None and dev_splits is not None

    ds = None
    for _rk in range(world_size):
        if rank == _rk:
            ds = CohereSelfCleanMultiCondDataset(
                my_recs,
                rir_bank_path=os.environ.get("RIR_BANK_PATH", str(ROOT / "checkpoints/cached_rir_noise_bank_v16.pt")),
                wham_glob=os.environ.get("WHAM_NOISE_GLOB", str(ROOT / "data_cache/wham_noise/data/train-*.parquet")),
                musan_clips=musan_clips,
                degrade_prob=args.degrade_prob,
                crop_prob=0.0,
                seed=20261210 + rank * 197,
            )
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert ds is not None

    prefetcher = ThreadedBatchPrefetcher(ds, batch_size=args.micro_batch_size, seed=20261210 + rank * 991, num_threads=3, prefetch=8)
    grad_accum = max(1, args.global_batch_size // (args.micro_batch_size * world_size))
    ckpt_path = str(CKPT_DIR / f"best_cohere_v8_{args.run_tag}.pt")

    halluc_phrases = [
        " must.", " photographers.", " thank you.", " you know,", " I mean,", " right?", " Thank you for watching.", " on a positive note,"
    ]
    halluc_tail_pool = [model.stage1.tokenizer.encode(hp, add_special_tokens=False) for hp in halluc_phrases]
    halluc_tail_pool = [x for x in halluc_tail_pool if x]

    torch.cuda.empty_cache()
    dev0_l1 = evaluate_cohere_faithful_dev10(model, dev_splits, device, rank, world_size, num_loops=1, batch_size=36)  # type: ignore[arg-type]
    dev0_l3 = evaluate_cohere_faithful_dev10(model, dev_splits, device, rank, world_size, num_loops=3, batch_size=36)  # type: ignore[arg-type]
    best_dev7 = min(float(dev0_l1["dev_public_7_avg"]), float(dev0_l3["dev_public_7_avg"]))
    best_record: dict = {"step_0": {"loop_1": dev0_l1, "loop_3": dev0_l3}}

    if rank == 0:
        model.save_checkpoint(ckpt_path, args.stage1_ckpt, extra={"step": 0, "dev": best_record["step_0"]})
        n_tr = sum(p.numel() for g in opt.param_groups for p in g["params"])
        print(
            f"\n================ [Cohere-2.0 V8 Bi-HD-DCA-Loop ({args.run_tag})] ================\n"
            f"  deliberator_trainable={n_tr/1e6:.2f}M | steps={args.steps} | gbs={args.global_batch_size} (mbs={args.micro_batch_size} x accum={grad_accum})\n"
            f"  Step0 L=1: Pub7={dev0_l1['dev_public_7_avg']:.3f}% (10P={dev0_l1['dev_public_10_avg']:.3f}%, {dev0_l1['rtfx_1xh100']:.1f}x) | "
            f"L=3: Pub7={dev0_l3['dev_public_7_avg']:.3f}% (10P={dev0_l3['dev_public_10_avg']:.3f}%, {dev0_l3['rtfx_1xh100']:.1f}x)\n"
            f"  Step0 Splits(L=3): {dev0_l3['per_dataset']}",
            flush=True,
        )

    model.train()
    emb_w = model.stage1.cohere.model.decoder.embed_tokens.weight
    proj_w = model.stage1.cohere.proj_out.weight
    warmup = min(120, max(20, args.steps // 12))
    rng = random.Random(20261210 + rank * 37)
    t0 = time.perf_counter()
    K = args.num_candidates

    for step in range(1, args.steps + 1):
        lr_m = (
            (step / float(warmup))
            if step <= warmup
            else (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / float(max(1, args.steps - warmup)))))
        )
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * lr_m

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum):
            rb = prefetcher.next_batch()
            wavs = rb["wavs"]
            texts = rb["texts"]
            B = len(wavs)
            max_sec = max(len(w) for w in wavs) / 16000.0
            max_new = min(260, max(32, int(max_sec * 6.2) + 20))

            # 1. On-policy Stage-1 encoding + `K=4` candidate rollout (`no_grad`)
            with torch.no_grad():
                ed = model.encode_stage1_with_ctc8(wavs, device)
                h_g, ids_g, meta_g, nll_g, _ = model._decode_greedy_with_lexical_uncertainty(ed, max_new, device)
                beam_cands = model._decode_beamk_candidates(ed, max_new, K=K, device=device)

                superset_groups = []
                cand_wers_cpu = np.zeros((B, K), dtype=np.float32)
                for b_i in range(B):
                    g_cand = (h_g[b_i], ids_g[b_i], meta_g[b_i], nll_g[b_i])
                    chosen = [g_cand]
                    seen_s = {h_g[b_i]}
                    for bc in beam_cands[b_i]:
                        if bc[0] not in seen_s and len(chosen) < K:
                            chosen.append(bc)
                            seen_s.add(bc[0])
                    while len(chosen) < K:
                        # Inject realistic boundary-hallucination / stutter / substitution negative for rich training!
                        syn_c = synthesize_contrastive_corruption_cand(
                            ids_g[b_i], meta_g[b_i], nll_g[b_i], model.stage1.tokenizer, rng, halluc_tail_pool
                        )
                        chosen.append(syn_c)
                    superset_groups.append(chosen)
                    for k_i in range(K):
                        cand_wers_cpu[b_i, k_i] = _norm_wer(texts[b_i], chosen[k_i][0])

                pk = model.build_deliberation_batch_tensors(ed, list(range(B)), superset_groups, device)
                flat_ids: List[List[int]] = pk["flat_ids"]  # type: ignore[assignment]
                U_max = pk["cand_ids"].size(1)              # type: ignore[union-attr]
                N = B * K

                act_tgt = torch.full((N, U_max), -100, device=device, dtype=torch.long)
                sub_tgt = torch.full((N, U_max), -100, device=device, dtype=torch.long)
                ref_toks = [model.stage1.tokenizer.encode(t.strip(), add_special_tokens=False)[:250] for t in texts]
                for b_i in range(B):
                    r_ids = ref_toks[b_i]
                    for k_i in range(K):
                        gi = b_i * K + k_i
                        c_ids = flat_ids[gi]
                        if c_ids:
                            acts_g, subs_g = compute_token_edit_targets(c_ids, r_ids)
                            L_c = len(c_ids)
                            act_tgt[gi, :L_c] = torch.tensor(acts_g, device=device, dtype=torch.long)
                            sub_tgt[gi, :L_c] = torch.tensor(subs_g, device=device, dtype=torch.long)

                cand_wers_t = torch.from_numpy(cand_wers_cpu).to(device)

            # 2. Differentiable `M=3` Bidirectional `HD-DCA` Deliberation Pass
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dout = model.deliberator.forward_deliberation(
                    pk["cand_ids"], pk["cand_mask"], pk["tok_meta"], pk["phys_12"],  # type: ignore[arg-type]
                    pk["e_out"], pk["taps"], pk["enc_mask"], pk["struct_prior"],     # type: ignore[arg-type]
                    pk["cond_vec"], emb_w, proj_w                                    # type: ignore[arg-type]
                )
                loss = compute_v8_deliberation_loss(dout, cand_wers_t, act_tgt, sub_tgt)

            (loss / float(grad_accum)).backward()
            step_loss += float(loss.detach().item()) / float(grad_accum)

        if world_size > 1:
            for g in opt.param_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

        grad_params = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
        gn = torch.nn.utils.clip_grad_norm_(grad_params, 1.0)
        if torch.isfinite(gn):
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)

        if rank == 0 and (step == 1 or step % 50 == 0):
            mv = opt.compute_fp32_movement_stats()
            print(
                f"  [V8 Bi-Loop Step {step:04d}/{args.steps}] loss={step_loss:.4f} | "
                f"ad_rms={mv['dca_loop_fp32_rms_delta']:.5f} | wall={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            opt.swap_to_ema_weights()

            ev_l3 = evaluate_cohere_faithful_dev10(model, dev_splits, device, rank, world_size, num_loops=3, batch_size=36)  # type: ignore[arg-type]
            cur_d7 = float(ev_l3["dev_public_7_avg"])
            is_best = cur_d7 < best_dev7
            if is_best:
                best_dev7 = cur_d7
                best_record["best_step"] = step
                best_record["best_dev_l3"] = ev_l3
                if rank == 0:
                    model.save_checkpoint(ckpt_path, args.stage1_ckpt, extra={"step": step, "dev": ev_l3})

            if rank == 0:
                print(
                    f"  >> [V8 Step {step:04d} EMA] L=3: Pub7={ev_l3['dev_public_7_avg']:.3f}% "
                    f"(10P={ev_l3['dev_public_10_avg']:.3f}%, {ev_l3['rtfx_1xh100']:.1f}x) {'*** BEST ***' if is_best else ''}\n"
                    f"     Splits(L=3): {ev_l3['per_dataset']}",
                    flush=True,
                )
            opt.restore_live_weights()
            model.train()

    prefetcher.close()
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    if world_size > 1:
        dist.barrier(device_ids=[device.index])

    out_json = RESULTS_DIR / f"cohere_v8_{args.run_tag}.json"
    out_data: dict = {"stage1_ckpt": args.stage1_ckpt, "checkpoint": ckpt_path, "faithful_dev10": best_record}

    if args.eval_full_openasr:
        best_m = None
        for _rk in range(world_size):
            if rank == _rk:
                best_m = CohereV8FullModel.from_checkpoint(
                    ckpt_path, cache_dir=CACHE_DIR, hf_token=hf_token, device=device, stage1_override=args.stage1_ckpt
                )
            if world_size > 1:
                dist.barrier(device_ids=[device.index])
        assert best_m is not None
        oasr_res = evaluate_full_openasr_v2(best_m, device, rank, world_size, loop_list=[1, 3], batch_size=36, preloaded_splits=None)
        out_data["openasr_public_76443"] = oasr_res
        del best_m
        gc.collect()
        torch.cuda.empty_cache()

    if rank == 0:
        out_json.write_text(json.dumps(out_data, indent=2))
        print(f"[SAVED V8 REPORT] {out_json}", flush=True)

    if world_size > 1:
        dist.barrier(device_ids=[device.index])
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
