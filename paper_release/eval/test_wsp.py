"""Synthetic CPU checks. No model download or evaluation audio is needed."""
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from paper_release.eval.wsp_fusion import Ensemble, check_budget, combine
from paper_release.eval.wsp_public7 import bootstrap, merge, paired_counts, partition
from paper_release.eval.wsp_stream import ShortlistInput, ShortlistOutput, compensate, pack_rotations


class WeightTests(unittest.TestCase):
    def test_channel_projection_preserves_mean_and_reduces_variation_error(self):
        x = torch.tensor([[1., 2., 3.], [2., 1., 5.], [4., 4., 9.], [1., 3., 3.]])
        weight = torch.tensor([[1., 1., 2.]])
        mean, keep, drop = x.mean(0), torch.tensor([0, 1]), torch.tensor([2])
        new, bias = compensate(weight, mean, torch.cov(x.T).bfloat16(), keep, drop)
        baseline = x[:, keep] @ weight[:, keep].T + weight[:, drop] @ mean[drop]
        actual, expected = x[:, keep] @ new.T + bias, x @ weight.T
        self.assertTrue(torch.allclose(actual.mean(0), expected.mean(0)))
        self.assertLess((actual - expected).norm(), (baseline - expected).norm())

    def test_packed_skew_reconstructs_exact_cayley_argument(self):
        matrix = torch.randn(2, 3, 4, 8, 8)
        layer = torch.nn.Module()
        layer.cayley_L = torch.nn.Parameter(matrix.clone(), requires_grad=False)
        pack_rotations(layer)
        self.assertEqual(sum(p.numel() for p in layer.parameters()), 2 * 3 * 4 * 28)
        self.assertTrue(torch.equal(layer.cayley_L, (matrix - matrix.transpose(-1, -2)) * .5))

    def test_tied_projection_is_counted_once_and_preserves_token_ids(self):
        weight = torch.randn(10, 4)
        ids = torch.tensor([0, 2, 5, 9])
        embedding = ShortlistInput(weight, ids)
        output = ShortlistOutput(embedding, ids)
        both = torch.nn.ModuleList([embedding, output])
        self.assertEqual(sum(p.numel() for p in both.parameters()), 16)
        x = embedding(ids)
        self.assertTrue(torch.equal(x, weight[ids]))
        y = output(x)
        self.assertTrue(torch.allclose(y[:, ids], x @ weight[ids].T))
        self.assertTrue(y[:, [1, 3, 4, 6, 7, 8]].isneginf().all())

    def test_budget_includes_conditional_experts_and_blocks_nc(self):
        streams = [Mock(model=torch.nn.Linear(width, 1, bias=False)) for width in (3, 5)]
        model = Ensemble(streams, margin=1., threshold=10.)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 8)
        main = {"stream": "cohere", "parameters": 2_300_000_000}
        stage = {"stream": "stage", "parameters": 890_000_000}
        self.assertEqual(check_budget([main, stage]), 3_190_000_000)
        with self.assertRaises(ValueError):
            check_budget([main, stage, dict(main, stream="musci")])
        with self.assertRaises(ValueError):
            check_budget([main, dict(stage, stream="oruk_nc")])


class FusionTests(unittest.TestCase):
    def test_paired_delta_sign_and_denominator(self):
        def row(text):
            return {"text": "take a seat", "pred_text": text}

        self.assertEqual(paired_counts((row("take a seat"), row("take a sheet"))), (3, 0, 1))
        rows = np.array([[2, 0, 1], [2, 0, 1], [4, 1, 3]])
        draws = bootstrap(rows, np.random.default_rng(1), repeats=32)
        self.assertTrue(np.all(draws == -50.))

    def test_gate_preserves_order_and_skips_confident_audio(self):
        main, second = Mock(), Mock()
        main.decode.return_value = [("take a sheet", [.01, .01, .95]), ("easy", [.05])]
        second.decode.return_value = [("take a seat", [.02, .01, .05])]
        system = Ensemble([main, second], margin=.15, threshold=.7)
        self.assertEqual(system.transcribe(["a", "b"]), ["take a seat", "easy"])
        second.decode.assert_called_once_with(["a"])
        main.decode.return_value = [("easy", [.05])]
        self.assertEqual(system.transcribe(["b"]), ["easy"])
        second.decode.assert_called_once()

    def test_do_not_erase_content_or_apply_bad_alignment(self):
        words = "A very long sentence with many words."
        for alt in [("", []), ("Words.", [.01]), ("wrong length", [.01])]:
            self.assertEqual(combine((words, [1.] * 7), alt, .05), words)
        self.assertEqual(combine(("Hello!", [.8]), ("hello", [.01]), .05), "Hello!")

    def test_witness_only_on_disagreements(self):
        first, second, third = Mock(), Mock(), Mock()
        first.decode.return_value = [("go left", [.01, .55]), ("stop", [.8])]
        second.decode.return_value = [("go right", [.01, .55]), ("Stop!", [.4])]
        third.decode.return_value = [("go right", [])]
        system = Ensemble([first, second, third], .2, .5)
        self.assertEqual(system.transcribe([0, 1]), ["go right", "stop"])
        third.decode.assert_called_once_with([0])

    def test_sharding_preserves_whole_batches_and_covers_every_clip(self):
        rows = [{"idx": i, "wav": [1] * n} for i, n in enumerate((5, 4, 7, 1, 5, 2, 8))]
        batches = list(partition(rows, 3, 1, 0))
        striped = [batch for rank in range(2) for batch in partition(rows, 3, 2, rank)]
        self.assertCountEqual(batches, striped)
        self.assertEqual(sorted(i for b in striped for i in b), list(range(len(rows))))
        with self.assertRaises(ValueError):
            merge([{"rows": [{"idx": 0}, {"idx": 0}]}], 2)
        with self.assertRaises(ValueError):
            list(partition([{"idx": 0, "wav": None}], 1, 1, 0))


if __name__ == "__main__":
    unittest.main()
