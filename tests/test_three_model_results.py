"""Verify the published aggregates without model weights, CUDA, or evaluation data."""

import hashlib
import json
from pathlib import Path
import statistics
import unittest


RESULTS = Path(__file__).resolve().parents[1] / "results" / "three_model"
INPUTS = {
    "ami_cleaned": 7715,
    "earnings22_cleaned_aa_chunked": 341,
    "gigaspeech_cleaned": 18757,
    "spgispeech": 39341,
    "urgent2024": 1000,
    "monsoon_en_in": 2102,
    "voxpopuli_cleaned_aa": 628,
}


class ThreeModelResults(unittest.TestCase):
    def test_selection_and_public_scores(self):
        for model in ("stageai", "musci", "oruk"):
            with self.subTest(model=model):
                tag = f"routes_{model}_s3830"
                training = json.loads((RESULTS / f"v3_transfer_{tag}.json").read_text())["modes"]["full_cdr_ppc"]
                dev_bytes = (RESULTS / f"{tag}_dev.json").read_bytes()
                dev = json.loads(dev_bytes)
                scores = json.loads((RESULTS / f"{tag}_dev_public7.json").read_text())
                self.assertEqual(training["seed"], 3830)
                self.assertEqual(Path(training["checkpoint"]).name, dev["checkpoint"])
                self.assertEqual(hashlib.sha256(dev_bytes).hexdigest(), scores["lock_sha256"])
                floor = 0.9 * dev["reference_dev"]["rtfx"]
                eligible = [r for r in dev["finalists"] if r["loops"] == 2 and r["refined"] and r["rtfx"] >= floor]
                winner = min(eligible, key=lambda r: (r["dev7"], -r["rtfx"]))
                for key in ("placement", "tau", "loops", "loop_mix", "tied", "dev7", "rtfx"):
                    self.assertEqual(dev["locked"][key], winner[key])

                control = scores["reference"]["1_2"]
                for run in (control, scores["candidate"]["1_1"], scores["candidate"]["1_2"]):
                    splits = run["per_dataset"]
                    self.assertEqual({k: s["num_utts"] for k, s in splits.items()}, INPUTS)
                    for name, s in splits.items():
                        for field in ("num_recordings", "total_ref_words", "audio_length"):
                            self.assertEqual(s[field], control["per_dataset"][name][field])
                        self.assertEqual(s["total_errors"], s["ins"] + s["del"] + s["sub"])
                        self.assertAlmostEqual(s["wer"], 100 * s["total_errors"] / s["total_ref_words"])
                    totals = run["public_7_totals"]
                    self.assertEqual(totals["num_recordings"], 69549)
                    self.assertEqual(totals["total_ref_words"], 1548677)
                    for field, total in totals.items():
                        self.assertEqual(total, sum(s[field] for s in splits.values()))
                    self.assertAlmostEqual(run["public_7_avg"], statistics.mean(s["wer"] for s in splits.values()))
                    rtfx = sum(s["audio_length"] for s in splits.values()) / sum(s["inference_time"] for s in splits.values())
                    self.assertEqual(run["public_7_pooled_rtfx"], round(rtfx, 1))
