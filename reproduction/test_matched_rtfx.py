"""Small, offline checks of the comparison protocol; no models are downloaded."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from reproduction.matched_rtfx import BATCH, COUNTS, MODES, TREBLE, batches, check_exclusive, run_split, score, timing


class ProtocolTests(unittest.TestCase):
    def test_complete_sorted_batches(self):
        rows = [dict(idx=i, wav=[i] * (129 - i)) for i in range(129)]
        groups = batches(rows, 129)
        self.assertEqual([len(b) for b in groups], [BATCH, BATCH, 1])
        self.assertEqual(sum(groups, []), list(reversed(range(129))))
        rows[-1]["idx"] = 0
        with self.assertRaises(ValueError):
            batches(rows, len(rows))
        with self.assertRaises(ValueError):
            batches(rows, len(rows) + 1)

    @patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "2"})
    @patch("reproduction.matched_rtfx.subprocess.check_output", return_value="7\n9\n")
    def test_foreign_process_invalidates_time(self, query):
        with self.assertRaisesRegex(RuntimeError, "GPU is shared"):
            check_exclusive()

    def test_throughput_pools_seconds(self):
        self.assertEqual(timing(100 * 16000, [.2, .8])["rtfx"], 100.)
        for value in [float("nan"), 0., float("inf"), -.1]:
            with self.assertRaises(ValueError):
                timing(100, [value])

    def test_rotating_paired_order_and_timer_boundaries(self):
        sequence = []

        class Decoder:
            def __init__(self, name):
                self.name = name

            def transcribe(self, waves, device, num_loops):
                sequence.append((self.name, num_loops, tuple(w[0] for w in waves)))
                return [str(w[0]) for w in waves]

        group = {m: (Decoder(m), 2 if m == "conditional" else 1) for m in MODES}
        rows = [dict(idx=i, wav=[i] * (129 - i), text="ref") for i in range(129)]
        sync = Mock()
        torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=sync))
        with patch.dict(COUNTS, {"demo": 129}), patch("reproduction.matched_rtfx.check_exclusive"), \
                patch.dict(sys.modules, torch=torch), patch("time.perf_counter", side_effect=range(18)):
            report = run_split(group, rows, "demo", None)
        self.assertEqual(sync.call_count, 18)
        for i in range(3):
            block = sequence[i * 3:(i + 1) * 3]
            self.assertEqual(tuple(a[0] for a in block), MODES[i:] + MODES[:i])
            self.assertEqual(len({a[2] for a in block}), 1)
        for mode in MODES:
            self.assertEqual(report["predictions"][mode], list(map(str, range(129))))
            self.assertEqual(report["seconds"][mode], [1., 1., 1.])

    def test_treble_is_excluded_from_both_public_means_and_rtfx(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = {f"set{i}": 1 for i in range(10)}
            for idx, (split, count) in enumerate({**splits, TREBLE: 3085}.items()):
                data = dict(settings=dict(model="qwen", batch=BATCH), split=split, order_sha256="order",
                            manifest=[dict(text="a")] * count, audio_samples=16000 * count,
                            seconds={k: [0.5] * ((count + BATCH - 1) // BATCH) for k in MODES},
                            predictions={k: ["a"] * count for k in MODES})
                (root / f"{split}.json").write_text(json.dumps(data))
            fake = [[dict(err_rate=i / 100, ref_len=100, total=i)] * 3 for i in range(11)]
            scorer = SimpleNamespace(align_manifests=Mock(side_effect=fake), merge_chunked_manifest=lambda x: x)
            with patch("reproduction.matched_rtfx.COUNTS", splits), patch.dict(sys.modules, {"normalizer.eval_utils": scorer}):
                score(SimpleNamespace(name="qwen", work=root))
            result = json.loads((root / "summary.json").read_text())
            for mode in MODES:
                self.assertEqual(result["summary"][mode],
                                 dict(public7=3., public10=4.5, treble5=10., seconds=5., rtfx=2.))


if __name__ == "__main__":
    unittest.main()
