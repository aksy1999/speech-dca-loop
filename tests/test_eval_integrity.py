"""Offline CPU regression tests: python -B -m unittest discover -s tests -p test_eval_integrity.py

Use synthetic audio and fixed alignment results; exercise the release's actual
chunk merger, count aggregation, sharding, reporting and threshold controls.
No checkpoints, downloads, GPU or model packages are required.
"""
import io
import json
import os
import re
import sys
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


# Scope the lightweight inference stand-ins to these imports, not the test process.
torch = MagicMock()
torch.nn.Module = object
torch.no_grad.return_value = torch.inference_mode.return_value = lambda fn: fn
deps = {
    "torch": torch,
    "torch.distributed": torch.distributed,
    "numpy": SimpleNamespace(zeros=lambda *a, **kw: [""], float32=float, asarray=lambda x, dtype: dtype(x)),
    "regex": re,
    "kaldialign": MagicMock(),
}
with patch.dict(sys.modules, deps), patch.dict(os.environ):
    # Avoid attaching mocked submodules to real packages imported by other tests.
    for name in list(sys.modules):
        if name in ("paper_release", "normalizer") or name.startswith(("paper_release.", "normalizer.")):
            del sys.modules[name]
    from normalizer import eval_utils
    from paper_release.eval import eval_all_unified_benchmarks as unified
    from paper_release.eval import evaluate_openasr_pdf_table as pdf
    from paper_release.utils import hub_datasets as hub


CPU = SimpleNamespace(type="cpu")
EARNINGS = "earnings22_cleaned_aa_chunked"


def row(pred="red green bad", ref="Red, green blue.", **kwargs):
    return {"audio_filepath": pred, "wav": [pred], "text": ref, **kwargs}


def splits(keys):
    data = {key: [row()] for key in keys}
    data[EARNINGS] = [
        row("green", "Red, green.", parent_id="call", chunk_index=1),
        row("red", "Red, green.", parent_id="call", chunk_index=0),
    ]
    return data


def alignment(ref, hyp, *, merge_compounds):
    assert merge_compounds
    # The call is exact only when its chunks are sorted and joined once.
    sub = int(ref != hyp)
    return {"total": sub, "ref_len": len(ref), "ins": 0, "del": 0, "sub": sub}


class Model:
    def __init__(self, **config):
        self.cfg = SimpleNamespace(**config)
        self.training = True

    def eval(self):
        self.training = False
        return self

    def train(self):
        self.training = True

    def transcribe(self, wavs, device, num_loops):
        assert not self.training
        return [w[0] for w in wavs]

    def active_param_count(self, k):
        return 100 * k


class CoverageTests(unittest.TestCase):
    def test_wrong_count_invalid_transcripts_and_empty_inputs(self):
        for output in ([], ["a"], ["a", "b", "c"], "ab", None, ["a", None]):
            with self.subTest(output=output), self.assertRaises(ValueError):
                hub.run_dist_wav_list_eval(lambda _: output, [row(), row()], CPU, 0, 1)
        for rows in ([], [row(wav=None)], [row(wav=[])], [row(idx=0), row(idx=0)], [row(idx=1)]):
            with self.assertRaises(ValueError):
                hub.run_dist_wav_list_eval(lambda ws: [""] * len(ws), rows, CPU, 0, 1)
        mf, _, _ = hub.run_dist_wav_list_eval(lambda _: [""], [row()], CPU, 0, 1)
        self.assertEqual(mf[0]["pred_text"], "")

    def test_ragged_whisper_checks_short_and_long_subbatches(self):
        self.assertEqual(hub.transcribe_whisper_batch(None, None, [], CPU), [])
        for outputs in ([[]], [["short"], ["missing second chunk"]]):
            with patch.object(hub, "_whisper_under30s", side_effect=outputs), self.assertRaises(ValueError):
                hub.transcribe_whisper_batch(None, None, [range(8), range(500_000)], CPU)

    def test_exact_gather_and_input_order_with_nonlocal_audio_absent(self):
        rows = [row(wav=["long", 0, 0]), row(wav=None), row("short")]
        response = (1, "remote", 0.5, 0.01)

        def gather(remote):
            def collect(parts, local):
                self.assertEqual([item[0] for item in local], [2, 0])
                parts[:] = [local, remote]
            return patch.object(hub.dist, "all_gather_object", collect)

        def run():
            return hub.run_dist_wav_list_eval(lambda ws: [w[0] for w in ws], rows, CPU, 0, 2, batch_size=1)

        with gather([response]):
            mf, duration, _ = run()
            self.assertEqual([r["pred_text"] for r in mf], ["long", "remote", "short"])
            self.assertAlmostEqual(duration, 0.5 + 4 / 16000)
        for remote in (None, [], [response, response], [(3, "", 1, 1)], [(0, "", 1, 1)]):
            with self.subTest(remote=remote), gather(remote), self.assertRaises(ValueError):
                run()

    def test_invalid_earnings_sessions(self):
        rows = splits([])[EARNINGS]
        for bad in ([rows[0]], [rows[1]] * 2, [rows[0], row()], [rows[0], dict(rows[1], text="other")]):
            with self.assertRaises(ValueError):
                pdf.score_openasr_manifest(bad)


class ScoreTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(eval_utils, "_normalize", lambda text, lang: hub.EN_NORM(text)))
        stack.enter_context(patch.object(eval_utils, "edit_distance", alignment))
        stack.enter_context(redirect_stdout(io.StringIO()))

    def test_public7_only_is_unrounded_macro_wer_with_session_counts(self):
        model = Model(max_enc_loops=2)
        data = splits(pdf.LIVE_PUBLIC_7_KEYS)
        report = pdf.evaluate_full_openasr_v2(model, CPU, 0, 1, [1, 2], preloaded_splits=data, public7_only=True)
        self.assertTrue(model.training)
        for result in report.values():
            self.assertEqual(set(result["per_dataset"]), set(pdf.LIVE_PUBLIC_7_KEYS))
            self.assertNotIn("public_10_avg", result)
            self.assertNotIn("shortform_8_avg", result)
            self.assertAlmostEqual(result["public_7_avg"], 6 * (100 / 3) / 7, places=12)
            self.assertEqual(result["per_dataset"]["ami_cleaned"]["wer"], 100 / 3)
            earn = result["per_dataset"][EARNINGS]
            self.assertEqual((earn["num_utts"], earn["num_recordings"], earn["total_ref_words"], earn["wer"]), (2, 1, 2, 0))
            self.assertEqual(result["public_7_totals"], {
                "num_utts": 8, "num_recordings": 7, "total_ref_words": 20,
                "total_errors": 6, "sub": 6, "ins": 0, "del": 0,
            })

    def test_default_ten_and_faithful_dev(self):
        data = splits(k for k, _, _ in hub.ALL_10_TEST_SPECS)
        model = Model()
        full = pdf.evaluate_full_openasr_v2(model, CPU, 0, 1, [1], preloaded_splits=data)["1_1"]
        self.assertAlmostEqual(full["public_10_avg"], 30.0)
        self.assertAlmostEqual(full["shortform_8_avg"], 7 * (100 / 3) / 8)
        dev = unified.evaluate_faithful_dev10(model, data, CPU, 0, 1, num_loops=1)
        self.assertEqual(dev["dev_public_7_avg"], full["public_7_avg"])
        self.assertEqual(dev["dev_public_7_totals"], full["public_7_totals"])
        self.assertTrue(model.training)

    def test_warmup_and_zero_denominator_fail_closed(self):
        model = Model()
        with patch.object(model, "transcribe", return_value=[]), self.assertRaises(ValueError):
            pdf.evaluate_full_openasr_v2(model, CPU, 0, 1, [1], preloaded_splits={})
        self.assertTrue(model.training)
        with self.assertRaises(ValueError):
            pdf.score_openasr_manifest([{"text": "", "pred_text": ""}])

    def test_locked_dev_bundle_and_legacy_rows(self):
        raw = {"splits": {"dev": [{"pcm16": -16384, "text": "x"}, row(), SimpleNamespace(wav=[0], text="y")]}}
        with patch.object(hub.torch, "load", return_value=raw), patch.dict(os.environ, SPEECH_DCA_DEV10_PT=__file__):
            items = hub.load_all_10_dev_splits()["dev"]
        self.assertEqual([r["wav"] for r in items], [-0.5, ["red green bad"], [0]])

    def test_unified_cli_reports_public7_after_restoring_v2_defaults(self):
        model = Model(max_delib_loops=2, conf_gate_pass2=0.61, conf_gate_pass3=0.4)
        data = splits(k for k, _, _ in hub.ALL_10_TEST_SPECS)
        args = ["eval", "--arch", "qwen_v2", "--mode", "ours", "--target", "checkpoint",
                "--public7_only", "--tau_sweep_dev", "0.15,0.25", "--out_json", "unused"]

        def load_public(name, *args, **kwargs):
            self.assertIn(name, pdf.LIVE_PUBLIC_7_KEYS)
            self.assertEqual((model.cfg.conf_gate_pass2, model.cfg.conf_gate_pass3), (0.61, 0.4))
            return data[name]

        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", args))
            stack.enter_context(patch.dict(os.environ, WORLD_SIZE="1", RANK="0"))
            stack.enter_context(patch.dict(sys.modules, transformers=MagicMock()))
            stack.enter_context(patch.object(torch, "device", return_value=CPU))
            stack.enter_context(patch.object(unified, "get_hf_token", return_value=None))
            stack.enter_context(patch.object(unified, "load_openasr_faithful_dev10", return_value=data))
            stack.enter_context(patch.object(pdf, "load_full_test_split", load_public))
            importer = stack.enter_context(patch.object(pdf, "import_module"))
            importer.return_value.QwenASRDeliberationSTSDCAV2.from_checkpoint.return_value = model
            stack.enter_context(patch.object(unified.Path, "mkdir"))
            write = stack.enter_context(patch.object(unified.Path, "write_text"))
            unified.main()
        importer.assert_called_once_with("paper_release.models.qwen_asr_v2")
        report = json.loads(write.call_args.args[0])
        self.assertEqual(report["loops"], [1, 2])
        self.assertEqual(set(report["tau_pareto_dev10"]), {"tau_0.150", "tau_0.250"})
        self.assertIn("openasr_public_7", report)
        self.assertNotIn("openasr_public_76443", report)


class ControlTests(unittest.TestCase):
    def test_loop_limits(self):
        for model, limit in (
            (Model(max_delib_loops=2), 2), (Model(enable_stsdca=False, max_delib_loops=3), 1),
            (Model(max_enc_loops=3, max_dec_loops=1), 3), (Model(max_enc_loops=2), 2),
        ):
            self.assertEqual(pdf.resolve_eval_loops(model), list(range(1, limit + 1)))
            for invalid in ([], [0], [-1], [1, 1], [limit + 1]):
                with self.assertRaises(ValueError):
                    pdf.evaluate_full_openasr_v2(model, CPU, 0, 1, invalid, preloaded_splits={})
        model.has_loop = False
        self.assertEqual(pdf.resolve_eval_loops(model), [1])

    def test_v2_gates_are_both_swept_and_restored(self):
        model = Model(conf_gate_pass2=0.57, conf_gate_pass3=0.44, max_delib_loops=2)
        gates = []

        def evaluate(*args, **kwargs):
            gates.append((model.cfg.conf_gate_pass2, model.cfg.conf_gate_pass3))
            return {}

        with patch.object(unified, "evaluate_faithful_dev10", evaluate):
            report = unified.sweep_dev_thresholds(model, {}, CPU, 1, 2, 2, 1, [0.25, 0.2501])
        self.assertEqual(gates, [(0.25, 0.2), (0.2501, 0.2501 * 0.8)])
        self.assertEqual(set(report), {"tau_0.250", "tau_0.2501"})
        self.assertEqual((model.cfg.conf_gate_pass2, model.cfg.conf_gate_pass3), (0.57, 0.44))

    def test_sweep_restores_explicit_override_on_error(self):
        def fail(model, *args, **kwargs):
            model.ppc_head.exit_threshold = 0.17
            raise RuntimeError("interrupted")

        for model in (Model(clarity_gate_tau=0.2), Model(conf_gate_pass2=0.2, conf_gate_pass3=0.1), Model(clarity_tau=0.3)):
            model.ppc_head = SimpleNamespace(exit_threshold=None)
            pdf.set_clarity_tau(model, 0.35)
            before = vars(model.cfg).copy()
            with patch.object(unified, "evaluate_faithful_dev10", fail), self.assertRaises(RuntimeError):
                unified.sweep_dev_thresholds(model, {}, CPU, 0, 1, 2, 1, [0.17])
            self.assertEqual(vars(model.cfg), before)
            self.assertIsNone(model.ppc_head.exit_threshold)

    def test_cli_help_and_invalid_combinations_before_device_setup(self):
        for module, extra, code in (
            (pdf, ["--help"], 0), (unified, ["--help"], 0),
            (unified, ["--arch", "qwen_v2", "--target", "x", "--mode", "ours",
                       "--tau_sweep_dev", "0.3", "--skip_dev", "--out_json", "unused"], 2),
            (pdf, ["--arch", "whisper", "--ckpt", "x", "--loops", "1,1", "--out_json", "unused"], 2),
        ):
            with patch.object(sys, "argv", ["eval", *extra]), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exit:
                    module.main()
                self.assertEqual(exit.exception.code, code)


if __name__ == "__main__":
    unittest.main()
