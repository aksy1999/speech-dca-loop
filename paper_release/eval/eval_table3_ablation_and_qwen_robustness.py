"""Evaluates:
  1. `Qwen3-ASR-0.6B` (`Base` vs `Ours`) across all 6 Clean-Reference Codec & `Treble10` Far-Field Robustness Suites
     (completing the 4 Official Foundation Model Families in Figure 5 while preserving `Oruk-2B` for Appendix B).
  2. All 5 Controlled Ablation Rows (`1. Base`, `2. + Data-Only LoRA`, `3. + Naive Scalar DCA + Weight-Tied Loop`,
     `4. + Proposed DCA Only (1:1)`, `5. + Proposed DCA + Looping (1:2)`) across `Whisper-v3-Turbo`,
     `Parakeet-TDT-0.6B`, and `Cohere-Transcribe-2.0` on `Treble10 + 5 dB` (`3,090` clean-reference noisy far-field
     utterances), with exact `B = 10,000` paired utterance-level bootstrap 95% CIs and two-sided p-values
     (`Row 4 vs Row 2`, `Row 5 vs Row 4`, and `Row 5 vs Row 2`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Tuple

os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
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

from kaldialign import edit_distance
from normalizer.eval_utils import _normalize, score_manifest
from paper_release.eval.eval_all_unified_benchmarks import StockWhisperWrapper, build_model_for_eval
from paper_release.eval.compute_statistical_significance import fast_stock_whisper_transcribe
from paper_release.eval.eval_clean_gt_and_treble_robustness import SHM_ROB, ensure_shm_robustness_suites
from paper_release.utils.hub_datasets import run_dist_wav_list_eval

CKPT_DIR = Path(os.environ.get("SPEECH_DCA_CKPT_DIR", str(ROOT / "checkpoints")))
RESULTS_DIR = ROOT / "results"


def _utt_edits(mf: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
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
    v = nwords > 0
    return edits[v], nwords[v]


def _paired_boot(e_a: np.ndarray, e_b: np.ndarray, nw: np.ndarray, num_boot: int = 10000, seed: int = 20261215) -> dict:
    """Paired bootstrap of `WER(B) - WER(A)` (`negative means B improves over A`)."""
    rng = np.random.default_rng(seed)
    U = len(nw)
    ea = e_a.astype(np.float64)
    eb = e_b.astype(np.float64)
    nwf = nw.astype(np.float64)
    wa_l, wb_l = [], []
    for _ in range(num_boot // 1000):
        idx = rng.integers(0, U, size=(1000, U))
        sn = nwf[idx].sum(axis=1)
        wa_l.append(100.0 * ea[idx].sum(axis=1) / sn)
        wb_l.append(100.0 * eb[idx].sum(axis=1) / sn)
    wa = np.concatenate(wa_l)
    wb = np.concatenate(wb_l)
    wd = wb - wa
    p_two = max(1.0 / num_boot, float(2.0 * min(np.mean(wd >= 0.0), np.mean(wd <= 0.0))))
    return {
        "wer_a": round(float(100.0 * ea.sum() / nwf.sum()), 2),
        "wer_b": round(float(100.0 * eb.sum() / nwf.sum()), 2),
        "delta": round(float(wd.mean()), 3),
        "ci95": [round(float(np.percentile(wd, 2.5)), 3), round(float(np.percentile(wd, 97.5)), 3)],
        "p_boot": p_two,
        "wins_b": int(np.sum(eb < ea)),
        "wins_a": int(np.sum(eb > ea)),
    }


def _eval_rows_with_spec(spec: tuple, rows: List[dict], device: torch.device, hf_token: str | None) -> Tuple[float, float, np.ndarray, np.ndarray]:
    arch, mode, target, loops, tau, bs = spec
    model = build_model_for_eval(arch, mode, target, device, hf_token, clarity_tau=tau)
    model.eval()
    sil = [np.zeros((16000 * 3,), dtype=np.float32) for _ in range(4)]
    if isinstance(model, StockWhisperWrapper):
        _ = fast_stock_whisper_transcribe(model, sil, device)
        fn = lambda ws: fast_stock_whisper_transcribe(model, ws, device)
    else:
        _ = model.transcribe(sil, device, num_loops=loops)
        fn = lambda ws, _k=loops: model.transcribe(ws, device, num_loops=_k)
    torch.cuda.synchronize(device)

    mf, td, tt = run_dist_wav_list_eval(fn, rows, device, rank=0, world_size=1, batch_size=bs)
    sc = score_manifest(mf, language="en", num_workers=4)
    ed, nw = _utt_edits(mf)
    rx = round(td / max(1e-6, tt), 1)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return round(float(sc["wer"]), 2), rx, ed, nw


def run_lane(lane: str) -> None:
    device = torch.device("cuda:0")
    tok_p = Path.home() / ".cache" / "huggingface" / "token"
    hf_token = os.environ.get("HF_TOKEN") or (tok_p.read_text().strip() if tok_p.exists() else None)
    suites = torch.load(SHM_ROB / "all_6_suites.pt", map_location="cpu", weights_only=False)
    t5_rows = suites["treble10_snr5db"]
    t10_rows = suites["treble10_snr10db"]

    if lane == "gpu1_whisper_and_qwen_rob":
        # 1. Qwen3-ASR-0.6B across all 6 Clean-Reference + Treble10 Robustness Suites
        qw_rob: Dict[str, dict] = {}
        for var, sp in [
            ("base", ("qwen_asr", "stock", "Qwen/Qwen3-ASR-0.6B-hf", 1, None, 80)),
            ("ours", ("qwen_asr", "ours", str(CKPT_DIR / "best_v3_qwen06b_v11_s101_full_cdr_ppc.pt"), 2, 0.20, 80)),
        ]:
            arch, mode, target, loops, tau, bs = sp
            m = build_model_for_eval(arch, mode, target, device, hf_token, clarity_tau=tau)
            m.eval()
            sil = [np.zeros((16000 * 3,), dtype=np.float32) for _ in range(4)]
            _ = m.transcribe(sil, device, num_loops=loops)
            torch.cuda.synchronize(device)
            res = {}
            for sname, srows in suites.items():
                mf, td, tt = run_dist_wav_list_eval(lambda ws, _k=loops: m.transcribe(ws, device, num_loops=_k), srows, device, 0, 1, batch_size=bs)
                sc = score_manifest(mf, language="en", num_workers=4)
                res[sname] = {"wer": round(float(sc["wer"]), 2), "rtfx": round(td / max(1e-6, tt), 1), "num_utts": len(mf)}
                print(f"  [qwen3_0p6b:{var}] {sname:22s} -> WER={sc['wer']:6.2f}%", flush=True)
            qw_rob[var] = res
            del m
            gc.collect()
            torch.cuda.empty_cache()
        (SHM_ROB / "qwen06b_rob.json").write_text(json.dumps(qw_rob, indent=2))

        # 2. Whisper-v3-Turbo 5-Row Controlled Ablation on Treble10 + 5 dB (and 10 dB)
        wt_specs = {
            "r1_base": ("whisper", "stock", "openai/whisper-large-v3-turbo", 1, None, 80),
            "r2_data_only": ("whisper", "ours", str(CKPT_DIR / "best_v3_whisper_turbo_v11_abl_s101_data_only.pt"), 1, None, 80),
            "r3_naive_loop": ("whisper", "ours", str(CKPT_DIR / "best_v3_whisper_turbo_v11_abl_s101_vanilla_dca_loop.pt"), 2, None, 80),
            "r4_dca_only": ("whisper", "ours", str(CKPT_DIR / "best_v3_openai_whisper_turbo_abl_full_cdr_ppc.pt"), 1, 1.0, 80),
            "r5_dca_loop": ("whisper", "ours", str(CKPT_DIR / "best_v3_openai_whisper_turbo_abl_full_cdr_ppc.pt"), 2, 0.18, 80),
        }
        wt_ed = {}
        for rk, sp in wt_specs.items():
            w5, rx5, e5, nw5 = _eval_rows_with_spec(sp, t5_rows, device, hf_token)
            wt_ed[rk] = {"wer_5db": w5, "rtfx": rx5, "edits": e5, "nwords": nw5}
            print(f"  [WT-ABL {rk:15s}] Treble10+5dB WER={w5:6.2f}% (RTFx={rx5:.1f}x)", flush=True)
        torch.save(wt_ed, SHM_ROB / "abl_t5_whisper.pt")

    elif lane == "gpu2_parakeet_abl":
        pk_loop_ckpt = CKPT_DIR / "best_v3_parakeet06b_clean_s202_fix_full_cdr_ppc.pt"
        if not pk_loop_ckpt.exists():
            pk_loop_ckpt = CKPT_DIR / "best_v3_parakeet_0p6b_v3_full_cdr_ppc.pt"
        pk_specs = {
            "r1_base": ("parakeet_tdt_vec", "stock", "nvidia/parakeet-tdt-0.6b-v3", 1, None, 96),
            "r2_data_only": ("parakeet_tdt_vec", "ours", str(CKPT_DIR / "best_v3_parakeet06b_v11_abl_s101_data_only.pt"), 1, None, 96),
            "r3_naive_loop": ("parakeet_tdt_vec", "ours", str(CKPT_DIR / "best_v3_parakeet06b_v11_abl_s101_vanilla_dca_loop.pt"), 2, None, 96),
            "r4_dca_only": ("parakeet_tdt_vec", "ours", str(pk_loop_ckpt), 1, 1.0, 96),
            "r5_dca_loop": ("parakeet_tdt_vec", "ours", str(pk_loop_ckpt), 2, 0.08, 96),
        }
        pk_ed = {}
        for rk, sp in pk_specs.items():
            w5, rx5, e5, nw5 = _eval_rows_with_spec(sp, t5_rows, device, hf_token)
            pk_ed[rk] = {"wer_5db": w5, "rtfx": rx5, "edits": e5, "nwords": nw5}
            print(f"  [PK-ABL {rk:15s}] Treble10+5dB WER={w5:6.2f}% (RTFx={rx5:.1f}x)", flush=True)
        torch.save(pk_ed, SHM_ROB / "abl_t5_parakeet.pt")

    elif lane == "gpu3_cohere_abl":
        co_specs = {
            "r1_base": ("cohere", "stock", "CohereLabs/cohere-transcribe-2.0", 1, None, 48),
            "r2_data_only": ("cohere", "ours", str(CKPT_DIR / "best_cohere_v5_v9_controlled_abl_data_only.pt"), 1, None, 48),
            "r3_naive_loop": ("cohere", "ours", str(CKPT_DIR / "best_cohere_v5_v9_controlled_abl_vanilla_dca_loop.pt"), 2, 0.0, 48),
            "r4_dca_only": ("cohere", "ours", str(CKPT_DIR / "best_cohere_v9_stage1_enc_pure_r1_hollow.pt"), 1, 0.99, 48),
            "r5_dca_loop": ("cohere_v9", "ours", str(CKPT_DIR / "best_cohere_v9_r1_hollow.pt"), 2, 0.05, 48),
        }
        co_ed = {}
        for rk, sp in co_specs.items():
            w5, rx5, e5, nw5 = _eval_rows_with_spec(sp, t5_rows, device, hf_token)
            co_ed[rk] = {"wer_5db": w5, "rtfx": rx5, "edits": e5, "nwords": nw5}
            print(f"  [CO-ABL {rk:15s}] Treble10+5dB WER={w5:6.2f}% (RTFx={rx5:.1f}x)", flush=True)
        torch.save(co_ed, SHM_ROB / "abl_t5_cohere.pt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", type=str, default="")
    ap.add_argument("--summarize_only", action="store_true")
    args = ap.parse_args()

    if args.lane:
        run_lane(args.lane)
        return

    if not args.summarize_only:
        ensure_shm_robustness_suites()

        py = sys.executable
        lanes = [
            ("1", "gpu1_whisper_and_qwen_rob"),
            ("2", "gpu2_parakeet_abl"),
            ("3", "gpu3_cohere_abl"),
        ]
        procs = []
        for gpu_id, lname in lanes:
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gpu_id
            env["OMP_NUM_THREADS"] = "1"
            procs.append(subprocess.Popen([py, "-m", "paper_release.eval.eval_table3_ablation_and_qwen_robustness", "--lane", lname], env=env))

        rcs = [p.wait() for p in procs]
        assert all(r == 0 for r in rcs), f"Lane failure: {rcs}"

    # 1. Update clean_gt_and_treble10_robustness.json with Qwen3-0.6B (preserving Oruk-2B too!)
    rob_p = RESULTS_DIR / "clean_gt_and_treble10_robustness.json"
    rob_j = json.loads(rob_p.read_text()) if rob_p.exists() else {}
    rob_j["qwen3_0p6b"] = json.loads((SHM_ROB / "qwen06b_rob.json").read_text())
    rob_p.write_text(json.dumps(rob_j, indent=2))
    print(f"[SAVED] Updated {rob_p} with qwen3_0p6b!", flush=True)

    # 2. Summarize Table III Paired Bootstrap Significance on Treble10 + 5 dB
    abl_summary: Dict[str, dict] = {}
    for mkey, fn in [("whisper_turbo", "abl_t5_whisper.pt"), ("parakeet_tdt", "abl_t5_parakeet.pt"), ("cohere_2p0", "abl_t5_cohere.pt")]:
        d = torch.load(SHM_ROB / fn, map_location="cpu", weights_only=False)
        nw = d["r1_base"]["nwords"]
        rows_out = {rk: {"wer_5db": d[rk]["wer_5db"], "rtfx": d[rk]["rtfx"]} for rk in d}
        comparisons = {
            "dca_vs_data": _paired_boot(d["r2_data_only"]["edits"], d["r4_dca_only"]["edits"], nw),
            "loop_vs_dca": _paired_boot(d["r4_dca_only"]["edits"], d["r5_dca_loop"]["edits"], nw),
            "loop_vs_data": _paired_boot(d["r2_data_only"]["edits"], d["r5_dca_loop"]["edits"], nw),
            "naive_vs_data": _paired_boot(d["r2_data_only"]["edits"], d["r3_naive_loop"]["edits"], nw),
        }
        abl_summary[mkey] = {"rows_treble10_5db": rows_out, "paired_bootstrap": comparisons}
        print(f"=== [ABLATION SIGNIFICANCE: {mkey}] ===", flush=True)
        for ck, cv in comparisons.items():
            print(f"  {ck:15s}: {cv['wer_a']:5.2f}% -> {cv['wer_b']:5.2f}% | delta={cv['delta']:+.3f}% CI95={cv['ci95']} | p={cv['p_boot']:.4g} (W/L={cv['wins_b']}/{cv['wins_a']})", flush=True)

    out_abl = RESULTS_DIR / "table3_ablation_treble10_significance.json"
    out_abl.write_text(json.dumps(abl_summary, indent=2))
    print(f"[SAVED] {out_abl}", flush=True)


if __name__ == "__main__":
    main()
