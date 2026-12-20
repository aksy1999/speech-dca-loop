"""Offline checks for the matched Treble10 diagnostics; no trained models are loaded."""

import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from paper_release.eval.eval_clean_gt_and_treble_robustness import _add_deterministic_snr_noise, treble_suites
from paper_release.eval.score_treble_recovery import (
    REFERENCE, character_task, compare, measure, partition, stability, tasks,
)
from paper_release.eval.treble_acoustic_depth import NOISY, checked_timings, collect, make_targets, observe, summarize
from paper_release.eval.treble_paired import CONDITIONS, load
from paper_release.eval.treble_states import chunks, encode


class TrebleTests(unittest.TestCase):
    def test_character_frames_follow_native_stride_and_chunk_order(self):
        parts = [(0, 2560, 5120), (0, 0, 2560)]
        timings = [("AB|BA", [160, 161, 2559, 2560], 5120)]
        for stride, n, expected in ((320, 8, [9, 9, 15, 0]), (1280, 2, [2, 2, 3, 0])):
            y, ids, index = character_task(timings, parts, [n, n], stride)
            self.assertEqual(y.argmax(1).tolist(), [0, 1, 1, 0])
            self.assertEqual(ids.tolist(), [0] * 4)
            self.assertEqual(index.tolist(), expected)
        with self.assertRaisesRegex(ValueError, "cover the whole recording"):
            character_task(timings, parts[1:], [8], 320)

    def test_reference_timings_belong_to_this_audio_and_transcript(self):
        hashes = {REFERENCE: "room", NOISY: "mixture"}
        speakers = [("dev", "s")]
        ref = dict(speakers=speakers, digests=hashes, timings=[("A", [100], 1280)])
        rows = [dict(wav=np.zeros(1280), text="a")]
        self.assertEqual(checked_timings(ref, rows, speakers, hashes), ref["timings"])
        for bad in (dict(digests={**hashes, NOISY: "other"}), dict(speakers=[("dev", "t")]),
                    dict(timings=[("B", [100], 1280)]), dict(timings=[("A", [100], 1279)])):
            with self.assertRaises(ValueError):
                checked_timings({**ref, **bad}, rows, speakers, hashes)

    def test_character_scores_do_not_use_the_extra_access_control(self):
        split = partition([("a", str(i)) for i in range(50)], 40)
        x = torch.arange(50)[:, None].float() % 2
        task = (torch.cat((x, 1-x), 1), torch.arange(50), torch.arange(50))
        fit = measure({NOISY: x}, task, split, "cpu", conditions=(NOISY,))
        fits = {v: dict.fromkeys([1, "out", "first", "pre_readout"], fit)
                for v in ("original", "adapted", "bypass")}
        for block in summarize(fits, 1, task="character").values():
            self.assertNotIn("access_control", block)
            self.assertNotIn("features", block["scores"]["original"])
            self.assertGreater(block["scores"]["adapted"]["score"], 99.)
            self.assertEqual(block["comparisons"]["adapted_minus_original"]["ci95"], [0., 0.])

    def test_bypass_preserves_first_block_results_and_restores_both_updates(self):
        for name, method, readout in (("whisper", "_run_enc_layer", "enc_readout_dca"),
                                     ("parakeet", "_run_conformer_block", "readout_dca")):
            model = SimpleNamespace(enc_dca="block", has_dca=True)
            setattr(model, method, lambda i, x: x)
            setattr(model, readout, "output")
            with observe(name, None, model, "bypass") as blocks:
                self.assertIsNone(model.enc_dca)
                self.assertIsNone(getattr(model, readout))
                self.assertTrue(model.has_dca)
                getattr(model, method)(0, "first pass")
                getattr(model, method)(0, "second pass")
                self.assertEqual(blocks, {1: "first pass"})
            self.assertEqual(model.enc_dca, "block")
            self.assertEqual(getattr(model, readout), "output")

    def test_unpadded_block_and_gated_output(self):
        device = torch.device("cpu")
        model = SimpleNamespace(_run_conformer_block=lambda i, x: x)
        base = SimpleNamespace(encoder=SimpleNamespace(layers=[None]))
        mask = torch.tensor([[True, False], [True, True]])
        x = torch.tensor([[[1], [99]], [[2], [3]]])
        model.extract_gpu_parakeet_mel = lambda *_: (x, mask, None)

        def run(mel, mask, raw, enc_loops):
            state = model._run_conformer_block(0, mel)
            first = state + 1
            final = first.clone()
            final[1] = model._run_conformer_block(0, first[1] + 2)
            return dict(e_passes=[first, final], out_mask=mask)

        model.encode_cortical = run
        rows = [dict(wav=np.ones(n, np.float32)) for n in (1280, 2560)]
        states, sizes, changed = collect("parakeet", base, model, "adapted", chunks(rows), rows, device, 2)
        self.assertEqual((sizes, changed), ([1, 2], {1}))
        self.assertEqual(states[1].flatten().tolist(), [1, 2, 3])
        torch.testing.assert_close(states[1], states["pre_readout"])
        self.assertEqual(states["first"].flatten().tolist(), [2, 3, 4])
        self.assertEqual(states["out"].flatten().tolist(), [2, 5, 6])
        mask[0] = torch.tensor([False, True])
        with self.assertRaisesRegex(ValueError, "Invalid frame mask"):
            collect("parakeet", base, model, "adapted", chunks(rows), rows, device, 2)

    def test_whisper_window_keeps_both_halves_in_one_recording(self):
        rows = [dict(wav=np.zeros(31 * 16000, np.float32))]
        self.assertEqual(len(chunks(rows)), 1)
        parts = chunks(rows, max_seconds=30)
        self.assertEqual(len(parts), 2)
        self.assertEqual(sum(b - a for _, a, b in parts), len(rows[0]["wav"]))
        y, ids, _ = make_targets(rows, parts, [2, 3])
        self.assertEqual(ids.tolist(), [0] * 5)
        self.assertEqual(y.shape, (5, 4))
        self.assertTrue(torch.isfinite(y).all())

    def test_extra_access_is_not_part_of_the_adapted_score(self):
        split = partition([("a", str(i)) for i in range(50)], 40)
        x = torch.linspace(-1., 1., 50)[:, None]
        task = x.repeat(1, 4), torch.arange(50), None
        bad, good = [measure({NOISY: v}, task, split, "cpu", conditions=(NOISY,))
                     for v in (torch.zeros_like(x), x)]
        fits = {k: dict.fromkeys([1, 2, "out", "first", "pre_readout"], bad)
                for k in ("original", "adapted", "bypass")}
        fits["access"] = {2: good, "out": good}
        result = summarize(fits, 2)
        self.assertNotIn("access_control", result[1])
        for k in (2, "out"):
            self.assertGreater(result[k]["access_control"]["scores"]["with_block1"]["score"], 99.)
            self.assertNotIn("with_block1", result[k]["scores"])
            for delta in result[k]["comparisons"].values():
                self.assertEqual(delta["ci95"], [0., 0.])
                self.assertNotIn("change_from_unmodified", delta)

    def test_bypass_changes_only_dca_and_keeps_the_fp32_spectrogram(self):
        mel, mask = torch.ones(1, 2, 3), torch.ones(1, 3, dtype=torch.bool)
        extract = Mock(return_value=(mel, mask))
        model = SimpleNamespace(enc_dca="enabled", extract_gpu_cohere_raw_mel=extract)

        def stage1(wavs, device):
            self.assertIsNone(model.enc_dca)
            self.assertIs(model.extract_gpu_cohere_raw_mel(wavs, device)[0], mel)
            return {"e_out": mel.transpose(1, 2), "enc_mask": mask}

        full = SimpleNamespace(encode_stage1_with_ctc8=stage1)
        encode("bypass", model, full, None, [], torch.device("cpu"))
        extract.assert_called_once()
        self.assertEqual(model.enc_dca, "enabled")
        self.assertIs(model.extract_gpu_cohere_raw_mel, extract)

    def test_encoder_control_records_both_passes_without_swapping_them(self):
        mel = torch.ones(1, 2, 3)
        mask = torch.ones(1, 3, dtype=torch.bool)
        model = SimpleNamespace(enc_dca="enabled", extract_gpu_cohere_raw_mel=lambda *_: (mel, mask))

        def run(mel, mask, enc_loops):
            self.assertEqual(enc_loops, 2)
            x = mel.transpose(1, 2) * (1 if model.enc_dca is None else 3)
            return dict(e_passes=[x, x + 1], e_out=x + 1, enc_mask=mask)

        model.encode_cohere_as_clct = run
        outputs = {}
        for mode in ("loop_bypass", "loop"):
            states, _ = encode(mode, model, None, None, [], torch.device("cpu"))
            outputs.update({k: int(v[0, 0, 0]) for k, v in states.items()})
        self.assertEqual(outputs, {"no_dca_pass1": 1, "no_dca_gated": 2, "pass1": 3, "gated": 4})

    def test_noise_levels_and_determinism(self):
        with self.assertRaises(ValueError):
            treble_suites([])
        rng = np.random.default_rng(4)
        x = rng.normal(0, .05, 32000).astype("float32")
        bank = [rng.normal(0, .05, 48000).astype("float32")]
        for db in (5, 10):
            y = _add_deterministic_snr_noise(x, bank, db, 0)
            np.testing.assert_array_equal(y, _add_deterministic_snr_noise(x, bank, db, 0))
            self.assertAlmostEqual(10 * np.log10((x ** 2).sum() / ((y - x) ** 2).sum()), db, places=3)

    @patch("paper_release.eval.treble_paired.N", 1)
    def test_reject_mispaired_or_unchanged_audio(self):
        with tempfile.TemporaryDirectory() as path:
            suites = {k: [dict(idx=0, text="A", wav=np.ones(3) * i)] for i, k in enumerate(CONDITIONS)}
            work = Path(path)
            torch.save(suites, work / "suites.pt")
            load(work)
            for key, value in (("text", "B"), ("wav", suites[REFERENCE][0]["wav"]), ("idx", 1)):
                wrong = {**suites, CONDITIONS[0]: [{**suites[CONDITIONS[0]][0], key: value}]}
                torch.save(wrong, work / "suites.pt")
                with self.assertRaises(ValueError):
                    load(work)

    def test_all_samples_and_letters_including_long_recordings(self):
        n = 36 * 16000
        parts = chunks([{"wav": np.zeros(n)}])
        self.assertEqual(sum(b - a for _, a, b in parts), n)
        self.assertEqual(parts[0][2], parts[1][1])
        self.assertEqual(parts[0][2] % 1280, 0)
        ref = dict(parts=parts[::-1], spectra=[torch.ones(80, 30)] * 2, timings=[("AB", [10, n - 1], n)])
        data = tasks(ref, [225, 225])
        self.assertEqual(data["character"][2].tolist(), [225, 224])
        self.assertEqual(len(data["acoustic"][0]), 450)
        self.assertEqual(len(data["log_mel"][0]), 450)

    def test_paired_resampling_by_speaker(self):
        speakers = [(d, d + str(i)) for d in ("a", "b") for i in range(20) for _ in range(2)]
        groups, clusters, weights = partition(speakers, 40)
        self.assertEqual(torch.bincount(groups).tolist(), [48, 12, 20])
        self.assertTrue(torch.equal(groups[::2], groups[1::2]))
        self.assertTrue(torch.equal(clusters[::2], clusters[1::2]))
        self.assertTrue(torch.equal(groups == 2, clusters >= 0))
        self.assertTrue((weights.view(40, 2, 5).sum(2) == 5).all())

    def test_reference_only_transfer_and_matched_comparison(self):
        split = partition([("a", str(i)) for i in range(50)], 40)
        x = torch.linspace(-1., 1., 50)[:, None]
        states = {k: x if k == REFERENCE else -x for k in CONDITIONS}
        y = x.repeat(1, 4)
        fit = measure(states, (y, torch.arange(50), None), split, "cpu", True)
        same = compare(dict(a=fit, b=fit), [("a", "b")], "acoustic")
        noisy = CONDITIONS[0]
        self.assertGreater(same[noisy]["scores"]["a"]["score"], 99.)
        self.assertLess(same["transfer_" + noisy]["scores"]["a"]["score"], 0.)
        self.assertEqual(same[noisy]["comparisons"]["b_minus_a"]["ci95"], [0., 0.])
        robust = measure({k: x for k in CONDITIONS}, (y, torch.arange(50), None), split, "cpu", True)
        paired = compare(dict(a=fit, b=robust), [("a", "b")], "acoustic")
        for k in (noisy, "transfer_" + noisy):
            result = paired[k]["comparisons"]["b_minus_a"]
            self.assertEqual(result["change_from_unmodified"]["ci95"], result["ci95"])
        self.assertGreater(paired["transfer_" + noisy]["comparisons"]["b_minus_a"]["delta"], 100.)
        y[split[0] == 2] *= -1
        changed = measure(states, (y, torch.arange(50), None), split, "cpu", True)
        for k in fit:
            torch.testing.assert_close(fit[k][0], changed[k][0])

    def test_constant_state_has_no_frame_contrast(self):
        split = partition([("a", str(i)) for i in range(12)], 40)
        states = {k: torch.ones(24, 4) for k in CONDITIONS}
        ref = dict(parts=[(i, 0, 2560) for i in range(12)])
        out = stability(states, ref, [2] * 12, split)
        self.assertEqual(out[CONDITIONS[0]][0]["contrast"], 0.)


if __name__ == "__main__":
    unittest.main()
