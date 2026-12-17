import unittest
from types import SimpleNamespace

import torch
from torch import nn

from paper_release.eval.three_model import placement
from paper_release.models.primitives_v3 import (
    CayleyWienerDeRevDCA,
    ParallelPredictiveCodingHead,
    auxiliary_ctc_loss,
    encode_texts_to_ctc_targets,
)


class Tokenizer:
    tokens = ["seat", "sheet", "s", "sh", "e", "a", "t", "ee", "!"]

    def get_vocab(self):
        return {s: i for i, s in enumerate(self.tokens)}

    def encode(self, text, add_special_tokens=False):
        self.last = text
        return [self.tokens.index(s) for s in text.split()]

    def convert_ids_to_tokens(self, index):
        return self.tokens[index]


class RouteTests(unittest.TestCase):
    def test_ctc_retains_words_and_repeats(self):
        tokenizer = Tokenizer()
        ids = {i: i for i in range(2, 8)}
        labels, sizes = encode_texts_to_ctc_targets(
            tokenizer, ["seat", "sheet", "s ! t", "s s", "s s"], ids, [4, 3, 3, 2, 3]
        )
        self.assertEqual(sizes.tolist(), [4, 3, 3, 0, 2])
        self.assertEqual(labels.tolist(), [2, 4, 5, 6, 3, 7, 6, 2, 0, 6, 2, 2])
        self.assertEqual(tokenizer.last, "s s")
        model = SimpleNamespace(tokenizer=tokenizer, orig_to_ctc=ids,
                                cfg=SimpleNamespace(ctc_lex_vocab=8), use_leading_space=True)
        logits = torch.randn(2, 4, 9, requires_grad=True)
        loss = auxiliary_ctc_loss(model, ["s s", "seat"], [logits.log_softmax(-1)], [2, 4])
        self.assertTrue(loss.isfinite())
        loss.backward()
        self.assertEqual(logits.grad[0].abs().sum().item(), 0)
        self.assertGreater(logits.grad[1].abs().sum().item(), 0)
        self.assertEqual(tokenizer.last, " seat")

    def test_competition_has_gradients_and_reloads(self):
        m = CayleyWienerDeRevDCA(8, 2, 3, enable_temporal_derev=False)
        m.competitive = True
        x = torch.randn(2, 4, 8)
        y = m.forward_delta([x, x.flip(1)], x)
        self.assertEqual(y.abs().max().item(), 0)
        y.sum().backward()
        self.assertGreater(m.gamma_raw.grad.norm().item(), 0)
        m.eval()
        with torch.no_grad():
            m.gamma_raw.fill_(0.1)
            before = m.forward_delta([x, x.flip(1)], x)
            m.load_state_dict({**m.state_dict(), "cayley_L": torch.randn_like(m.cayley_L)})
            after = m.forward_delta([x, x.flip(1)], x)
            self.assertFalse(torch.allclose(before, after))

    def test_uncertain_rows_and_padding(self):
        torch.manual_seed(2)
        head = ParallelPredictiveCodingHead(8, 17).eval()
        head.local_feedback = True
        head.reentry_alpha.data.fill_(0.5)
        x = torch.randn(2, 9, 8)
        mask = torch.arange(9)[None, :] < torch.tensor([[4], [9]])
        all_rows = head.compute_ctc_and_feedback(x, 0, mask)
        self.assertFalse(all_rows["reentry_delta"][0, 4:].any())
        head.exit_threshold = all_rows["utt_uncert"].mean().item()
        kept = all_rows["utt_uncert"] >= head.exit_threshold
        self.assertEqual(kept.sum().item(), 1)
        delta = head.compute_ctc_and_feedback(x, 0, mask)["reentry_delta"]
        torch.testing.assert_close(delta[kept], all_rows["reentry_delta"][kept])
        self.assertFalse(delta[~kept].any())
        head.vel_restore_raw.data.fill_(0.4)
        clip = torch.arange(3.0)[:, None].expand(-1, 8)
        a = head.apply_exit_contraction(clip, -clip, 0, (torch.arange(3), 1, 3))
        b = head.apply_exit_contraction(clip, -clip, 0, (torch.arange(3), 1, 5))
        torch.testing.assert_close(a, b)

    def test_routes_are_reversible(self):
        model = nn.Module()
        model.cfg = SimpleNamespace(n_enc_layers=32)
        model.enc_dca = nn.ModuleDict({str(i): nn.Identity() for i in range(1, 32)})
        model.enc_readout_dca = nn.Identity()
        model.cross_kv_dca = nn.Identity()
        with placement(model, "milestones:encoder"):
            self.assertEqual(len(model.enc_dca), 8)
            self.assertIsNone(model.cross_kv_dca)
        self.assertEqual(len(model.enc_dca), 31)
        self.assertIsNotNone(model.cross_kv_dca)
