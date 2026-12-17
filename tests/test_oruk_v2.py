"""CPU-only regression tests for the released Oruk/Musci controls. No downloads."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from transformers import Qwen3ASRConfig

from paper_release.models import qwen_asr_v2 as v2

CPU = torch.device("cpu")


class Tokenizer:
    eos_token_id = 0

    def convert_tokens_to_ids(self, _):
        return 1

    def encode(self, text, add_special_tokens=False):
        if "<|audio_pad|>" in text:
            return [29, 30, 31]
        return list(map(int, text.split()))

    def batch_decode(self, rows, skip_special_tokens):
        return [" ".join(str(t) for t in row if 1 < t < 29) for row in rows]


def tiny_model(enable_stsdca=True):
    """Real, randomly initialized Qwen layers; only the HF loading calls are mocked."""
    config = Qwen3ASRConfig(
        audio_token_id=30, eos_token_id=0, pad_token_id=0,
        audio_config={"d_model": 16, "encoder_layers": 2, "encoder_attention_heads": 2,
                      "encoder_ffn_dim": 32, "output_dim": 16, "downsample_hidden_size": 4},
        text_config={"hidden_size": 16, "num_hidden_layers": 4, "num_attention_heads": 2,
                     "num_key_value_heads": 1, "head_dim": 8, "vocab_size": 32, "intermediate_size": 32},
    )
    qwen = v2.Qwen3ASRForConditionalGeneration(config)
    cfg = v2.QwenASRV2Config(
        enable_stsdca=enable_stsdca,
        d_audio=16, n_audio_heads=2, n_audio_layers=2, audio_milestones=(1,),
        d_llm=16, n_llm_subheads=2, n_llm_layers=4, n_kv_heads=1, head_dim=8,
        llm_milestones=(), llm_loop_start=1, llm_loop_end=3,
        bridge_bottleneck=8, ode_bottleneck=8, lora_rank=2, lora_alpha=2.0,
    )
    filters = np.random.default_rng(7).random((201, 128), dtype=np.float32)
    processor = SimpleNamespace(tokenizer=Tokenizer(), feature_extractor=SimpleNamespace(mel_filters=filters))
    with patch.object(v2.AutoProcessor, "from_pretrained", return_value=processor), \
         patch.object(v2.Qwen3ASRForConditionalGeneration, "from_pretrained", return_value=qwen):
        return v2.QwenASRDeliberationSTSDCAV2(cfg).eval()


class OrukV2Tests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            self.model = tiny_model()

    def test_mel_and_condition_ignore_batch_padding(self):
        model = self.model
        rng = np.random.default_rng(3)
        w = rng.normal(size=4000).astype("float32")
        short = [np.zeros(n, np.float32) for n in (0, 1, 200, 320, 639)]
        solo, smask, slens = model.extract_gpu_qwen_mel([w], CPU)
        mixed, mask, lengths = model.extract_gpu_qwen_mel([w, *short, rng.normal(size=34000)], CPU)
        self.assertEqual(lengths[:-1], slens + [1] * len(short))
        self.assertEqual(mask.sum(-1).tolist(), [25] + [4] * len(short) + [212])
        self.assertTrue(mixed.isfinite().all())
        self.assertFalse(mixed.transpose(1, 2)[~mask.bool()].any())
        torch.testing.assert_close(mixed[0, :, :100], solo[0], rtol=0, atol=0)

        # Existing single-clip reflection and duration semantics are preserved.
        spec = torch.stft(torch.from_numpy(w), 400, 160, window=model.hann_win, return_complex=True)
        log_mel = (spec[:, :-1].abs().square().T @ model.mel_filters).T.clamp_min(1e-10).log10()
        expected = (log_mel.clamp_min(log_mel.max() - 8) + 4) / 4
        torch.testing.assert_close(solo[0, :, :25], expected.bfloat16())
        legacy = v2.AcousticConditionExtractor()(solo, smask)
        mixed.masked_fill_(~mask[:, None, :].bool(), torch.nan)
        torch.testing.assert_close(model.cond_extractor(mixed, mask)[:1], legacy)

    @torch.no_grad()
    def test_active_audio_routes_match_mixed_and_single_windows(self):
        model = self.model
        for module in (model.audio_readout_stsdca, model.audio_stsdca["1"]):
            module.gamma_raw.fill_(0.5)
            module.cond_mlp[-1].weight.fill_(0.1)
        rng = np.random.default_rng(6)
        waves = [rng.normal(size=n) for n in (7, 2700, 17000, 35000)]

        def encode(batch):
            features, mask, lengths = model.extract_gpu_qwen_mel(batch, CPU)
            features.masked_fill_(~mask[:, None, :].bool(), torch.nan)
            out, _, counts, cond = model.encode_audio(features, mask, return_cond=True)
            self.assertEqual(counts.tolist(), lengths)
            return out, cond

        batched = encode(waves)
        singles = [encode([w]) for w in waves]
        for got, parts in zip(batched, zip(*singles)):
            torch.testing.assert_close(got, torch.cat(parts), rtol=1e-4, atol=1e-5)

    def test_packed_window_derivatives_match_unpadded_edges(self):
        h = torch.tensor([1., 4., 9., 16., 1000., 25., 30., -6., 3., 4.])[:, None].requires_grad_()
        indices = torch.tensor([0, 1, 2, 3, 7, 14, 15, 21, 22, 23])
        v, lap = self.model._packed_differentials(h, indices, 4, 7)
        self.assertEqual(v.flatten().tolist(), [3., 4., 6., 7., 0., 0., 0., 9., 5., 1.])
        self.assertEqual(lap.flatten().tolist(), [2., 2., 2., 2., 0., 0., 0., -8., -8., -8.])
        (v[:4] + lap[:4]).sum().backward()
        self.assertFalse(h.grad[4:].any())

    def test_halpern_gradient_and_legacy_reload(self):
        model = self.model
        gates = (*model.llm_ode_mid, *model.llm_ode_end)
        dampers = (*model.llm_halpern_mid, *model.llm_halpern_end)
        for gate, damper in zip(gates, dampers):
            x = torch.zeros(1, 2, 16, dtype=torch.bfloat16)
            u, _ = gate(x, x + 1)
            y, weight = damper(u, x)
            self.assertTrue(0 < weight < 0.001)
            y.sum().backward()
            self.assertTrue((damper.logit.grad.abs() > 0).all())
            damper.load_state_dict({"logit": torch.full_like(damper.logit, -6.5)}, strict=True)
            torch.testing.assert_close(damper(x, x + 1)[0], x, rtol=0, atol=0)

    def test_merges_are_lazy_and_invalidated(self):
        model = self.model

        def merge(p):
            return model._get_merged_llm_cache(CPU, torch.float32, p)

        self.assertEqual(merge(0), {})
        cache = merge(1)
        self.assertNotIn("p2_l1", cache)
        before = cache["p1_l1"]["q"][0]
        self.assertIs(merge(1)["p1_l1"]["q"][0], before)
        with torch.no_grad():
            model.llm_ref_lora["p1_l1"].q.lora_B.weight.fill_(1.)
        self.assertFalse(torch.equal(merge(2)["p1_l1"]["q"][0], before))
        self.assertIn("p2_l1", merge(2))
        model.load_state_dict(model.state_dict())
        self.assertNotIn("_merged_llm_cache", vars(model))
        merge(1)
        model.to(CPU)
        self.assertNotIn("_merged_llm_cache", vars(model))
        merge(1)
        model.train()
        self.assertNotIn("_merged_llm_cache", vars(model))

    def test_control_uses_only_base_adapters(self):
        control = tiny_model(enable_stsdca=False)
        with patch.object(control, "_decode_llm_pass_static_kv", wraps=control._decode_llm_pass_static_kv) as decode:
            control.transcribe([np.zeros(160, dtype=np.float32)], CPU, num_loops=3)
        decode.assert_called_once()
        self.assertFalse(decode.call_args.kwargs["return_confidence"])
        self.assertIn("ctrl_l1", control._merged_llm_cache)

    def test_decode_confidence_limits_and_repetition(self):
        model = self.model
        phrase = list(range(2, 10))
        natural = [12, 13, 14, 15] + phrase * 2 + [16]
        scripts = [[0], [29, 1], [2, 0], natural + [1], [4, 5] * 15, [6, 7, 8, 9]]
        step = 0

        def head(_):
            nonlocal step
            logits = torch.zeros(len(scripts), 1, 32)
            for i, seq in enumerate(scripts):
                token = seq[step] if step < len(seq) else 0
                # Deliberately uncertain EOS and one uncertain interior token.
                logits[i, 0, token] = 0.1 if token < 2 or (i == 3 and step == 5) else 10.0
            step += 1
            return logits

        with patch.object(model.qwen_asr.lm_head, "forward", side_effect=head), \
             patch.object(model.draft_critic, "forward", side_effect=AssertionError("unused critic")):
            texts, confidence, risk = model._decode_llm_pass_static_kv(
                [torch.zeros(1, 16)] * len(scripts), [1] * len(scripts), CPU,
                max_new_tokens=[30, 30, 30, 30, 30, 2],
            )
        self.assertEqual(texts, ["", "", "2", " ".join(map(str, natural)), "4 5", "6 7"])
        self.assertEqual(step, len(natural) + 1)
        self.assertTrue((confidence[[0, 1, 4, 5]] == 0).all())
        self.assertTrue((confidence[[2, 3]] > 0.99).all())
        self.assertTrue(risk[:2].isinf().all())
        self.assertLess(risk[2], 0.01)

    def test_pass_three_gates_and_unique_candidate_alignment(self):
        model = self.model
        lengths = [1, 2, 3, 4, 5]
        audio = [torch.full((n, 16), i) for i, n in enumerate(lengths)]
        cond = torch.arange(len(lengths))[:, None]
        model.extract_gpu_qwen_mel = lambda wavs, device: (None, None, lengths)
        model.encode_audio = lambda *args, **kwargs: (torch.cat(audio), [], lengths, cond)
        calls, scored = [], []

        def check_batch(embeds, lens, cv):
            ids = [int(a[0, 0]) for a in embeds]
            self.assertEqual(lens, [lengths[i] for i in ids])
            self.assertEqual(cv.flatten().tolist(), ids)
            return ids

        def decode(embeds, lens, device, pass_idx, max_new_tokens, cond_vec, return_confidence):
            calls.append((check_batch(embeds, lens, cond_vec), max_new_tokens, return_confidence))
            return [
                (["a", "b", "c", "", "z"], torch.tensor([.9, .2, .2, 0., .1]), None),
                (["B", "C", "d", ""], torch.tensor([.50, .20, .8, 0.]), None),
                (["C", ""], None, None),
            ][pass_idx]

        def score(embeds, lens, cv, candidates, num_loops, device):
            scored.append((num_loops, check_batch(embeds, lens, cv), candidates))
            return torch.tensor([1., 0.])

        model._decode_llm_pass_static_kv = decode
        model._score_qwen_candidates_calibrated = score
        wavs = [np.zeros(n * 16000, np.float32) for n in (1, 0, 2, 3, 4, 100)]
        self.assertEqual(model.transcribe(wavs, CPU, num_loops=3), ["a", "", "B", "C", "d", "z"])
        self.assertEqual(calls, [
            ([0, 1, 2, 3, 4], [30, 36, 42, 48, 512], True),
            ([1, 2, 3, 4], [36, 42, 48, 512], True),
            ([2, 4], [42, 512], False),
        ])
        self.assertEqual(scored, [(2, [1, 1], ["b", "B"]), (3, [2, 2], ["c", "C"])])
        calls.clear()
        model.cfg.max_delib_loops = 1
        self.assertEqual(model.transcribe(wavs, CPU, 3), ["a", "", "b", "c", "", "z"])
        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0][-1])
        self.assertEqual(model.transcribe([wavs[1]], CPU, 3), [""])

    def test_rerank_matches_shifted_nll_and_critic_requires_opt_in(self):
        model = self.model
        audio = [torch.zeros(2, 16), torch.ones(1, 16)]
        args = (audio, [2, 1], None, ["2 3", "4"], 2, CPU)
        with torch.no_grad():
            ids = torch.tensor([[29, 30, 30, 31, 2, 3], [0, 0, 29, 30, 31, 4]])
            labels = torch.tensor([[-100, -100, -100, 2, 3, 1], [-100, -100, -100, -100, 4, 1]])
            logits = model.forward_llm_from_audio_embeds(torch.cat(audio), ids, ids.ne(0), num_loops=2)
            losses = [nn.functional.cross_entropy(x.transpose(1, 2), labels, reduction="none") for x in logits]
            expected = sum(losses).sum(1) / 2 / torch.tensor([3., 2.]).pow(1.03)
        with patch.object(model.draft_critic, "forward", return_value=(None, torch.ones(2))) as critic:
            scores = model._score_qwen_candidates_calibrated(*args)
            torch.testing.assert_close(scores, expected)
            critic.assert_not_called()
            model.cfg.use_legacy_critic = True
            reranked = model._score_qwen_candidates_calibrated(*args)
            torch.testing.assert_close(reranked, scores + model.cfg.critic_risk_weight)
            critic.assert_called_once()
            _, features, mask, _ = critic.call_args.args
            prob = logits[-1][0, 3:5].softmax(-1)
            torch.testing.assert_close(features[0, :2, 0], prob[torch.arange(2), [2, 3]])
            self.assertEqual(mask.tolist(), [[False, False, True], [False, True, True]])

    def test_rerank_covers_long_targets_across_vocab_projection_chunks(self):
        model = self.model
        audio = [torch.zeros(1, 16)]
        with patch.object(model.qwen_asr.lm_head, "forward", wraps=model.qwen_asr.lm_head.forward) as head:
            model._score_qwen_candidates_calibrated(audio, [1], None, ["2 " * 300], 1, CPU)
        self.assertEqual([call.args[0].shape[0] for call in head.call_args_list], [256, 45])
