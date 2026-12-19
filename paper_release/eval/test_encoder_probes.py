"""Small offline checks; no recordings, pretrained weights or GPU required."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from paper_release.eval.probe_alignment import DOMAINS, align, transcript
from paper_release.eval.probe_states import capture
from paper_release.eval.score_encoder_probes import (
    PENALTIES, acoustic_targets, bootstrap, compare, letter_targets, measure, score, split,
)


class ProbeTests(unittest.TestCase):
    def test_alignment_preserves_repeats_and_skips_blanks(self):
        self.assertEqual(transcript("It's 2!"), "IT'S|TWO")
        path = torch.tensor([1, 2, 0, 2, 3, 1, 1])
        probs = (20 * F.one_hot(path, 4).float()).log_softmax(-1)
        times = align(probs, "ABB|A", ("-", "A", "B", "|"))
        self.assertEqual(times, [200, 520, 1160, 1960])
        y, frames, _ = letter_targets("ABB|A", times, 2400, 2, 1280)
        self.assertEqual(frames.tolist(), [0, 0, 1, 1])
        self.assertEqual(y.argmax(1).tolist(), [0, 1, 1, 0])
        with self.assertRaises(ValueError):
            letter_targets("ABB|A", times[:-1], 2400, 2, 1280)

    def test_acoustic_quantities(self):
        mel = torch.tensor([[0., 1.], [1., 2.], [3., 4.], [5., 6.]])
        expected = torch.tensor([[3.5, 0., -0.5, 0.], [3.5, 1., -0.5, 0.9]])
        torch.testing.assert_close(acoustic_targets(mel, 2), expected)

    def test_first_pass_survives_partial_second_pass(self):
        block = torch.nn.Identity()
        model = SimpleNamespace(layer=lambda i, x: x + 1)
        x = torch.zeros(2, 5, 3)

        def run():
            block(x)
            model.layer(0, x)
            return model.layer(0, x[:1] + 1)

        base, first, last = capture([block], [1], model, "layer", run)
        torch.testing.assert_close(base[1], x)
        torch.testing.assert_close(first[1], x + 1)
        torch.testing.assert_close(last, x[:1] + 2)
        self.assertFalse(block._forward_hooks)

    def test_resample_only_held_out_clips_within_source(self):
        rows = [dict(domain=d, key=i, test=i < 3) for d in DOMAINS for i in range(12)]
        groups = split(rows)
        weights = bootstrap(rows, groups, repeats=25)
        self.assertTrue((weights[:, groups != 2] == 0).all())
        self.assertTrue((weights.view(25, len(DOMAINS), 12).sum(2) == 3).all())
        self.assertEqual(int((groups == 1).sum()), 2 * len(DOMAINS))

    def test_negative_scores_are_not_clipped(self):
        for letters in (False, True):
            err = 2 * torch.ones(4)
            self.assertEqual(score(err, torch.ones_like(err), letters).item(), -100.)

    def test_held_out_targets_do_not_set_penalties(self):
        groups = torch.tensor([0] * 20 + [1] * 8 + [2] * 6)
        clips = torch.arange(len(groups))
        x = torch.linspace(-1., 1., len(groups))[:, None]
        y = x.repeat(1, 4)
        weights = (groups == 2).double().repeat(5, 1)
        fits = measure(x, (y, clips, None), groups, weights)
        same = compare(fits, fits)
        self.assertEqual(same["ci95"], [0., 0.])
        self.assertGreater(same["base"]["score"], 99.)
        y[groups == 2] *= -1
        modified = measure(x, (y, clips, None), groups, weights)
        diff = compare(fits, modified)
        self.assertEqual(diff["adapted"]["penalty"], min(PENALTIES))
        self.assertEqual(diff["matched"]["base"]["penalty"], diff["matched"]["adapted"]["penalty"])
        self.assertLess(diff["adapted"]["score"], 0)


if __name__ == "__main__":
    unittest.main()
