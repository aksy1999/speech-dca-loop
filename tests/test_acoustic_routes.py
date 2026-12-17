import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from paper_release.data.prepare_three_model import checked_records, fingerprints
from paper_release.eval import three_model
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

    @torch.inference_mode()
    def test_mixed_feedback_under_autocast_matches_all_active(self):
        torch.manual_seed(2)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        head = ParallelPredictiveCodingHead(8, 17).eval().to(device)
        head.reentry_alpha.fill_(0.5)
        x = torch.randn(2, 9, 8, device=device)
        mask = torch.arange(9, device=device)[None] < torch.tensor([[4], [9]], device=device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16):
            for local in (False, True):
                head.local_feedback = local
                head.exit_threshold = None
                all_rows = head.compute_ctc_and_feedback(x, 0, mask)
                head.exit_threshold = all_rows["utt_uncert"].mean().item()
                kept = all_rows["utt_uncert"] >= head.exit_threshold
                self.assertEqual(kept.sum().item(), 1)
                mixed = head.compute_ctc_and_feedback(x, 0, mask)["reentry_delta"]
                torch.testing.assert_close(mixed[kept], all_rows["reentry_delta"][kept])
                self.assertFalse(mixed[~kept].any())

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
        model.ppc_head = ParallelPredictiveCodingHead(8, 17)
        learned = model.ppc_head.halpern_logit.detach().clone()
        with placement(model, "milestones:encoder", loop_mix=0.85):
            self.assertEqual(len(model.enc_dca), 8)
            self.assertIsNone(model.cross_kv_dca)
            self.assertAlmostEqual(model.ppc_head.halpern_logit[0].sigmoid().item(), 0.85)
        torch.testing.assert_close(model.ppc_head.halpern_logit, learned)
        self.assertEqual(len(model.enc_dca), 31)
        self.assertIsNotNone(model.cross_kv_dca)

    def test_index_pins_audio_and_text_in_order(self):
        rows = [{"pcm16": np.arange(n, dtype=np.int16), "text": str(n)} for n in (12, 43)]
        digest = hashlib.sha256()
        for row in rows:
            digest.update(fingerprints(row["pcm16"])[0])
            digest.update(hashlib.sha256(row["text"].encode()).digest())
        index = dict(indices=[0, 1], source_count=2, training_sha256=digest.hexdigest())
        self.assertEqual(checked_records(rows, index), rows)
        for change in ({"indices": []}, {"indices": [1, 0]}, {"source_count": 1}):
            with self.assertRaises(ValueError):
                checked_records(rows, index | change)
        rows[0]["text"] = "changed"
        with self.assertRaises(ValueError):
            checked_records(rows, index)

    def test_selection_respects_speed_and_handles_infeasible_floor(self):
        runs = [dict(dev7=5.1, rtfx=140), dict(dev7=5.3, rtfx=310), dict(dev7=5.2, rtfx=290)]
        self.assertIs(three_model.pick(runs, 275), runs[2])
        self.assertIs(three_model.pick(runs, 350), runs[1])
        self.assertIs(three_model.pick(runs, 0), runs[0])

    def test_lock_survives_resume_and_rejects_different_inputs(self):
        model = nn.Module().eval()
        model.acoustic_routes = True
        model.cfg = SimpleNamespace(base_model_id="oruk/oruk-fourier-2b", n_audio_layers=24)
        model.audio_dca = nn.ModuleDict({"1": nn.Identity(), "22": nn.Identity()})
        model.apex_audio_lora = nn.Identity()
        reference = nn.Module()
        reference.cfg = SimpleNamespace(conf_gate_pass2=0.1)

        def fake_trial(model, dev, device, batch, layout, loops, tau, loop_mix=None, *, tied=False):
            wer = 4.0 if layout == "late" else 5.0
            return dict(placement=layout, loops=loops, tau=tau, loop_mix=loop_mix, tied=tied,
                        refined=5, thresholds=[0.4, 0.8], dev7=wer - 0.1 * tied, rtfx=70 if tau < 0.4 else 100)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(three_model, "load_v3", return_value=model),
            patch("paper_release.eval.evaluate_openasr_pdf_table.load_evaluation_checkpoint", return_value=reference),
            patch.object(three_model, "development", return_value={}),
            patch.object(three_model, "measure", return_value=dict(rtfx=100)),
            patch.object(three_model, "trial", side_effect=fake_trial),
            patch.object(three_model, "public_scores", side_effect=lambda m, *_: {"tied": getattr(m, "apex_audio_lora", True) is None}) as public,
        ):
            root = Path(tmp)
            args = SimpleNamespace(checkpoint=root / "candidate", dev=root / "dev", out=root / "lock.json",
                                   select=True, public7=False, batch=16, limit=3)
            for path in (args.checkpoint, args.dev, root / three_model.REFERENCES[model.cfg.base_model_id][0]):
                path.touch()
            three_model.experiment(args, "cpu")
            public.assert_not_called()
            locked = json.loads(args.out.read_text())["locked"]
            self.assertEqual((locked["placement"], locked["loops"], locked["tau"]), ("late", 2, 0.4))
            self.assertTrue(locked["tied"])
            args.public7 = True
            with patch.object(three_model, "select", side_effect=AssertionError):
                three_model.experiment(args, "cpu")
                three_model.experiment(args, "cpu")
                self.assertEqual(public.call_count, 2)
                self.assertTrue(json.loads((root / "lock_public7.json").read_text())["candidate"]["tied"])
                self.assertIsNotNone(model.apex_audio_lora)
                args.checkpoint.write_text("changed")
                with self.assertRaises(ValueError):
                    three_model.experiment(args, "cpu")
