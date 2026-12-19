"""Offline checks for the matched Treble10 diagnostics; no trained models are loaded."""

import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from paper_release.eval.eval_clean_gt_and_treble_robustness import _add_deterministic_snr_noise, treble_suites
from paper_release.eval.score_treble_recovery import REFERENCE, compare, measure, partition, stability, tasks
from paper_release.eval.treble_paired import CONDITIONS, load
from paper_release.eval.treble_states import chunks, encode


class TrebleTests(unittest.TestCase):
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
