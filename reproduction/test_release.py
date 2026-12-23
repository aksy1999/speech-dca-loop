"""Offline checks of the paper tables, the fresh-run importer and public evaluation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from reproduction import evaluate, matched_tables as tables


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(Path(tables.__file__).with_name("matched_results.json").read_bytes())

    def test_fresh_reports_produce_the_same_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for name, report in self.data.items():
                target = work / name
                target.mkdir()
                summary = dict(report)
                conditions = dict(settings=report["settings"], sets=summary.pop("conditions"))
                (target / "summary.json").write_text(json.dumps(summary))
                (target / "conditions.json").write_text(json.dumps(conditions))
            collected = tables.collect(work)
            self.assertEqual(self.data, collected)
            tables.validate(collected)
            conditions["settings"]["batch"] = 8
            (target / "conditions.json").write_text(json.dumps(conditions))
            with self.assertRaisesRegex(ValueError, "settings differ"):
                tables.collect(work)

    def test_recorded_results_and_controls(self):
        tables.validate(self.data)
        main = tables.main_table(self.data)
        self.assertIn("Qwen3-ASR", main)
        self.assertIn("669.0 & 330.6", main)
        self.assertEqual(main.count(r"\pm"), 61)  # Caption plus 12 WER rows for five models.
        self.assertIn(r"8.25 & \textbf{5.63}{\footnotesize$\,\pm\,$0.08}", main)
        self.assertIn(r"Public-7 WER & 8.25 & \textbf{5.59} &", main)
        self.assertNotIn(r"\pm", main.split("Selected configurations")[-1])
        self.assertNotIn("Qwen3-ASR", tables.ablation_table(self.data))
        self.assertIn("Qwen3-ASR", tables.robustness_table(self.data))
        self.assertIn("Public-10 & 76,108 & 1,673,063 & 4.38 & 3.30 & 2.87 & 2.74", tables.agreement_table())
        stats = tables.previous_stats()
        expected = {
            "public7": [(5.63, .08), (5.74, .05), (6.07, .04), (6.43, .05), (4.36, .05)],
            "public10": [(4.91, .07), (5.11, .04), (5.20, .02), (5.58, .01), (3.75, .03)],
        }
        for key, pairs in expected.items():
            self.assertEqual([tuple(round(x, 2) for x in stats[k][key]) for k in tables.MAIN], pairs)

    def test_reject_wrong_order_or_counts(self):
        self.data["whisper"]["sets"]["ami_cleaned"]["order_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "order"):
            tables.validate(self.data)
        self.setUp()
        self.data["qwen"]["sets"]["ami_cleaned"]["original"]["edits"] += 1
        with self.assertRaisesRegex(ValueError, "counts"):
            tables.validate(self.data)

    def test_public_decoder_returns_to_recording_order(self):
        model = Mock()
        model.transcribe.side_effect = lambda wavs, device, num_loops: [w[0] for w in wavs]
        rows = [{"wav": [k] * n} for n, k in [(5, "a"), (1, "b"), (2, "c")]]
        result = evaluate.predict(rows, {"stock": (model, 1)}, None, 2)
        self.assertEqual(result, {"stock": ["a", "b", "c"]})
        model.transcribe.side_effect = lambda *a, **kw: []
        with self.assertRaises(ValueError):
            evaluate.predict(rows, {"stock": (model, 1)}, None, 2)
