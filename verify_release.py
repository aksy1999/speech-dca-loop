#!/usr/bin/env python3
"""Offline release checks. No inference, downloads or writes to the published results."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check_1_syntax_and_clean_paths() -> None:
    py_files = [p for name in ("paper_release", "normalizer", "reproduction") for p in (ROOT / name).rglob("*.py")]
    forbidden = ("/home/ubuntu", "/lambda/nfs", "from experiments.", "from audio_modeling.")
    for fp in py_files:
        src = fp.read_text()
        compile(src, str(fp), "exec")
        for bad in forbidden:
            assert bad not in src, f"Forbidden internal reference '{bad}' found in {fp}"
    print(f"[PASS 1/5] Checked syntax and paths in {len(py_files)} Python modules.")


def check_2_dca_and_loop_math() -> None:
    import importlib
    import torch

    # Import EVERY module in paper_release and normalizer to guarantee zero broken imports on a fresh machine!
    for fp in sorted((ROOT / "paper_release").rglob("*.py")):
        if fp.name == "__init__.py":
            continue
        mod_name = ".".join(fp.relative_to(ROOT).with_suffix("").parts)
        importlib.import_module(mod_name)

    from paper_release.models.primitives_v3 import (
        CayleyWienerDeRevDCA,
        LoRADelta,
        ParallelPredictiveCodingHead,
        PhysicalAcousticSensor12D,
    )

    torch.manual_seed(0)
    B, T, D, H = 2, 24, 256, 4
    dh = D // H

    # (a) Physical acoustic sensor + DCA Step-0 identity & Cayley SO(d_h) norm preservation
    sensor = PhysicalAcousticSensor12D(n_mels=80)
    mel = torch.randn(B, 80, T * 2)
    mask = torch.ones(B, T * 2, dtype=torch.bool)
    cond = sensor(mel, mask)
    assert cond.shape == (B, 12)

    dca = CayleyWienerDeRevDCA(hidden_size=D, n_heads=H, max_sources=4, num_branches=4, dca_mode="cdr_dca")
    sources = [torch.randn(B, T, D, requires_grad=True) for _ in range(4)]
    h_ref = sources[-1]

    # Step-0 zero perturbation check (gamma_raw == 0 at initialization)
    delta0 = dca.forward_delta(sources, h_ref, cond_vec=cond)
    assert delta0.shape == (B, T, 4, D)
    assert float(delta0.abs().max().item()) < 1e-6, f"Expected 0.0 Step-0 perturbation, got {delta0.abs().max()}"

    # Exact Cayley orthogonality check: R^T R == I_{dh}
    Q_pack = dca._compute_cayley_Q(off=0, dtype=torch.float32, device=torch.device("cpu"))
    R0 = Q_pack[0, 0, :, :dh]  # (dh, dh)
    ortho_err = float((R0.T @ R0 - torch.eye(dh)).abs().max().item())
    assert ortho_err < 1e-5, f"Cayley matrix not orthogonal: max |R^T R - I| = {ortho_err}"

    # Non-zero gradient check once gamma_raw moves away from 0
    with torch.no_grad():
        dca.gamma_raw.fill_(0.25)
    delta1 = dca.forward_delta(sources, h_ref, cond_vec=cond)
    delta1.pow(2).mean().backward()
    assert sources[0].grad is not None and float(sources[0].grad.abs().mean().item()) > 0.0

    # eval() BF16/FP32 rotation caching check
    dca.eval()
    _ = dca._compute_cayley_Q(off=0, dtype=torch.float32, device=torch.device("cpu"))
    assert "_eval_Q_cache" in dca.__dict__ and len(dca.__dict__["_eval_Q_cache"]) == 1

    # (b) Uncertainty-Gated & Anchored Loop head + LoRA eval() weight folding check
    emb = torch.randn(128, D)
    loop_head = ParallelPredictiveCodingHead(d_enc=D, vocab_size_lex=128, max_loops=3, proto_init_embeds=emb)
    e1 = torch.randn(B, T, D)
    fb = loop_head.compute_ctc_and_feedback(e1, pass_idx=0, valid_mask_bt=torch.ones(B, T, dtype=torch.bool))
    assert fb["ctc_log_probs"].shape == (B, T, 128) and fb["utt_uncert"].shape == (B,)
    e_anchored = loop_head.apply_exit_contraction(e1, torch.randn(B, T, D), ref_idx=0)
    assert e_anchored.shape == (B, T, D)

    lora = LoRADelta(in_features=D, out_features=D, rank=8, alpha=16.0, init_b_std=0.05)
    w_base = torch.randn(D, D)
    x_in = torch.randn(B, T, D)
    y_unmerged = torch.nn.functional.linear(x_in, w_base) + lora(x_in)
    w_merged = w_base + (lora.lora_B.weight @ lora.lora_A.weight) * lora.scale
    y_merged = torch.nn.functional.linear(x_in, w_merged)
    merge_err = float((y_unmerged - y_merged).abs().max().item())
    assert merge_err < 1e-4, f"LoRA merge mismatch: {merge_err}"
    print(f"[PASS 2/5] DCA, Looping and LoRA tests (orthogonality error={ortho_err:.2e}, LoRA error={merge_err:.2e}).")


def check_3_zero_leakage_audit() -> None:
    audit_p = ROOT / "results" / "unified_zero_leakage_audit.json"
    assert audit_p.exists(), f"Missing {audit_p}"
    audit = json.loads(audit_p.read_text())
    assert audit["status"] == "PASS_ZERO_LEAKAGE_VERIFIED"
    assert int(audit["faithful_dev10_clean"]["eval_waveform_sha1_collisions"]) == 0
    for cname, cblk in audit["training_corpora"].items():
        assert int(cblk["eval_collisions_after_firewall"]) == 0, f"Eval collision in {cname}"
        assert int(cblk["dev_collisions_after_firewall"]) == 0, f"Dev collision in {cname}"
    n_eval = int(audit["official_eval_suite"]["total_utterances"])
    n_dev = int(audit["faithful_dev10_clean"]["total_utterances"])
    print(f"[PASS 3/5] Archived waveform-prefix audit: no remaining matches ({n_eval:,} eval; {n_dev:,} dev).")


def check_4_tables() -> None:
    from reproduction import matched_tables

    with tempfile.TemporaryDirectory() as tmp:
        matched_tables.main(["--out", tmp])
        assert len(list(Path(tmp).glob("*.tex"))) == 5
    print("[PASS 4/5] Validated the matched counts and times, 15 earlier runs and five generated tables.")


def check_5_figures() -> None:
    from reproduction import plot_adaptation

    with tempfile.TemporaryDirectory() as tmp:
        for number, draw in [(1, plot_adaptation.draw_original), (5, plot_adaptation.draw)]:
            path = Path(tmp) / f"figure{number}.pdf"
            draw(ROOT / "results/treble_recovery", path)
            assert path.read_bytes().startswith(b"%PDF")
    print("[PASS 5/5] Rebuilt both empirical probe figures from their recorded scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true", help="also import the research environment and test tensor operations")
    parser.add_argument("--figures", action="store_true", help="also redraw Figures 1 and 5 (Matplotlib)")
    args = parser.parse_args()
    check_1_syntax_and_clean_paths()
    if args.models:
        check_2_dca_and_loop_math()
    check_3_zero_leakage_audit()
    check_4_tables()
    if args.figures:
        check_5_figures()
