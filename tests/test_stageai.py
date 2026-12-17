"""Offline StageAI regressions with a tiny, randomly initialized Whisper."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperProcessor

from paper_release.eval.three_model import placement
from paper_release.models.primitives_v3 import CayleyWienerDeRevDCA, configure_acoustic_routes
from paper_release.models.whisper_v3 import (
    WhisperCorticalV3,
    WhisperV3Config,
    _StageAIGenerationGuard,
    compute_spectro_temporal_differentials,
    trim_degenerate_ngram_tails,
)


CPU = torch.device("cpu")


def tiny_model(enc_loops=2, dec_loops=1):
    cfg = WhisperV3Config(
        base_model_id="TheStageAI/thewhisper-large-v3-turbo", ablation_mode="full_cdr_ppc",
        d_model=8, enc_ffn_dim=16, dec_ffn_dim=16, n_enc_layers=4, n_dec_layers=4,
        n_heads=2, head_dim=4, num_mel_bins=8, enc_milestones=(1, 2, 3),
        enc_apex_layers=2, base_enc_lora_layers=4, max_enc_loops=enc_loops,
        max_dec_loops=dec_loops, ctc_lex_vocab=16, lora_rank=4, lora_alpha=4.0,
    )
    hf_cfg = WhisperConfig(
        vocab_size=96, num_mel_bins=8, d_model=8, encoder_layers=4, decoder_layers=4,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=16,
        decoder_ffn_dim=16, max_source_positions=16, max_target_positions=96,
        decoder_start_token_id=1, eos_token_id=2, pad_token_id=2, dropout=0.4,
    )
    backbone = WhisperForConditionalGeneration(hf_cfg)
    backbone.generation_config.begin_suppress_tokens = [0, 2]
    backbone.generation_config.suppress_tokens = [0]
    tokenizer = SimpleNamespace(
        get_vocab=lambda: {f"word{i}": i for i in range(8, 88)},
        convert_tokens_to_ids=lambda _: 93,
        encode=lambda *a, **kw: [],
        batch_decode=lambda rows, **kw: [" ".join(map(str, row)) for row in rows],
    )
    processor = SimpleNamespace(
        feature_extractor=SimpleNamespace(mel_filters=np.zeros((201, 8))),
        tokenizer=tokenizer, get_decoder_prompt_ids=lambda **kw: [(1, 3), (2, 4), (3, 5)],
    )
    with patch.object(WhisperProcessor, "from_pretrained", return_value=processor), \
            patch.object(WhisperForConditionalGeneration, "from_pretrained", return_value=backbone):
        model = WhisperCorticalV3(cfg, freeze_backbone=True)
    if dec_loops == 1:  # mirror --protect_decoder_lm
        for pack in model.base_dec_lora.values():
            for name in ("sq", "sk", "sv", "sout", "fc1", "fc2"):
                getattr(pack, name).requires_grad_(False)
        model.enc_k_ln.requires_grad_(False)
        model.enc_v_ln.requires_grad_(False)
    return model


class StageAITest(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(37)
        self.mel = torch.randn(2, 8, 32)
        self.mask = torch.arange(16)[None] < torch.tensor([[8], [16]])
        self.ids = torch.tensor([[1, 3, 4, 5, 11, 2], [1, 3, 4, 5, 12, 13]])
        self.attn = self.ids.ne(2).long()

    def test_protected_passes_match_clean_teacher_at_initialization(self):
        for loops in (1, 2):
            with self.subTest(loops=loops):
                model = tiny_model(enc_loops=loops).eval().train()
                self.assertFalse(model.use_leading_space)
                self.assertFalse(model.whisper.training)
                teacher = model.whisper(
                    input_features=self.mel, decoder_input_ids=self.ids,
                    decoder_attention_mask=self.attn, use_cache=False,
                ).logits
                with patch.object(model, "decode_logits_train", wraps=model.decode_logits_train) as decode:
                    out = model.forward_train(self.mel, self.mask, self.ids, self.attn, dec_loops=2)
                self.assertEqual(decode.call_count, loops)
                self.assertEqual(len(out["all_logits"]), loops)
                self.assertEqual(len(out["ctc_log_probs"]), loops)
                for logits in out["all_logits"]:
                    torch.testing.assert_close(logits, teacher, atol=1e-5, rtol=1e-4)
                loss = sum(x.square().mean() for x in out["all_logits"] + out["ctc_log_probs"])
                loss.backward()
                self.assertTrue(all(p.grad is None for p in model.whisper.parameters()))
                self.assertIsNone(model.base_dec_lora["0"].sq.lora_B.weight.grad)
                self.assertIsNotNone(model.base_dec_lora["0"].cq.lora_B.weight.grad)
                self.assertIsNotNone(model.ppc_head.ctc_head.weight.grad)

    @torch.no_grad()
    def test_tied_loop_reuses_shared_adapters_and_restores_second_pass(self):
        model = tiny_model().eval()
        model.apex_loop_lora["p1_l3"].fc2.lora_B.weight.normal_(std=0.5)

        def passes():
            return model.encode_cortical(self.mel, self.mask, force_all_loops=True)["e_passes"]

        first, untied = passes()
        self.assertFalse(torch.allclose(first, untied))
        with placement(model, "full", tied=True):
            # Zero feedback must reproduce the same state with tied weights.
            torch.testing.assert_close(passes()[1], first)
            model.ppc_head.reentry_alpha.fill_(0.8)
            self.assertFalse(torch.allclose(passes()[1], first))
            model.ppc_head.reentry_alpha.zero_()
        torch.testing.assert_close(passes()[1], untied)

    def test_each_supervised_encoder_state_uses_its_own_bands(self):
        model = tiny_model(enc_loops=3).train()
        with torch.no_grad():
            model.ppc_head.reentry_alpha.copy_(torch.tensor([0.5, -0.6]))
        with patch.object(model, "decode_logits_train", wraps=model.decode_logits_train) as decode:
            model.forward_train(self.mel, self.mask, self.ids, self.attn)
        self.assertEqual(decode.call_count, 3)
        self.assertIsNot(decode.call_args_list[1].args[1], decode.call_args_list[2].args[1])
        for call in decode.call_args_list:
            state, bands = call.args[:2]
            self.assertEqual(len(bands), 11)
            torch.testing.assert_close(tuple(bands[-2:]), compute_spectro_temporal_differentials(state))

    @torch.no_grad()
    def test_mixed_clarity_batch_splices_all_cross_attention_bands(self):
        model = tiny_model(enc_loops=3).eval()
        configure_acoustic_routes(model, True)
        # Exercise the trained paths; zero-initialized DCA would hide misrouted conditions.
        for module in model.modules():
            if isinstance(module, CayleyWienerDeRevDCA):
                module.gamma_raw.fill_(0.25)
                module.cond_mlp[-1].weight.normal_(std=0.1)
        model.ppc_head.reentry_alpha.fill_(0.8)
        first = model.encode_cortical(self.mel, self.mask, enc_loops=1)
        full = model.encode_cortical(self.mel, self.mask, force_all_loops=True)
        feedback = model.ppc_head.compute_ctc_and_feedback

        def mixed(state, step, **kwargs):
            self.assertEqual(state.size(0), 2 if step == 0 else 1)
            result = feedback(state, step, **kwargs)
            if step == 0:
                result["utt_uncert"] = torch.tensor([0.0, 1.0])
            return result

        with patch.object(model.ppc_head, "compute_ctc_and_feedback", side_effect=mixed):
            result = model.encode_cortical(self.mel, self.mask)
        for actual, ref in zip(result["e_passes"], full["e_passes"], strict=True):
            torch.testing.assert_close(actual[0], first["e_out"][0])
            torch.testing.assert_close(actual[1], ref[1])
        for i, expected in enumerate((first, full)):
            torch.testing.assert_close(result["e_out"][i], expected["e_out"][i])
            for actual, ref in zip(result["bands"], expected["bands"], strict=True):
                torch.testing.assert_close(actual[i], ref[i])

    @torch.no_grad()
    def test_nested_eval_reload_invalidates_merged_lora_and_rotations(self):
        model = tiny_model().eval()
        parent = torch.nn.ModuleList([model])
        enc = model._get_merged_enc_weights(CPU, torch.float32)
        dec = model._get_merged_dec_weights(CPU, torch.float32)
        dca = model.enc_dca["1"]
        old_q = dca._compute_cayley_Q(0, torch.float32, CPU)
        state = parent.state_dict()
        for key in ("0.base_enc_lora.0.q.lora_B.weight", "0.base_dec_lora.0.cq.lora_B.weight"):
            state[key] = torch.ones_like(state[key])
        state["0.enc_dca.1.cayley_L"] = torch.zeros_like(dca.cayley_L)
        parent.load_state_dict(state)
        self.assertFalse(torch.equal(enc[0]["q"][0], model._get_merged_enc_weights(CPU, torch.float32)[0]["q"][0]))
        self.assertFalse(torch.equal(dec["p0_l0"]["cq"][0], model._get_merged_dec_weights(CPU, torch.float32)["p0_l0"]["cq"][0]))
        self.assertFalse(torch.equal(old_q, dca._compute_cayley_Q(0, torch.float32, CPU)))

    @torch.no_grad()
    def test_cached_decode_matches_teacher_forcing_with_recurrent_decoder(self):
        model = tiny_model(dec_loops=2).eval()
        model.dec_ode_end[0].w2.bias.fill_(0.4)
        model.dec_loop_lora["p1_l1"].cq.lora_B.weight.normal_(std=0.05)
        model.cross_kv_dca["p1_l1"].gamma_raw.fill_(0.5)
        model.verify_gates["p1_l1"].w_cos.fill_(0.25)
        ids = torch.tensor([model.prompt_prefix + [11, 12]])
        mel, mask = self.mel[:1], self.mask[:1]
        expected = model.forward_train(mel, mask, ids, torch.ones_like(ids))["all_logits"][-1]
        raw = []
        project = model.whisper.proj_out.forward

        def scripted(hidden):
            scores = project(hidden)
            raw.append(scores.clone())
            scores.fill_(-50)
            scores[..., (11, 12, 2)[min(len(raw) - 1, 2)]] = 50
            return scores

        with patch.object(model, "extract_gpu_whisper_mel_30s", return_value=(mel, mask)), \
                patch.object(model.whisper.proj_out, "forward", side_effect=scripted):
            self.assertEqual(model.transcribe([np.zeros(1)], CPU, num_loops=2), ["11 12"])
        torch.testing.assert_close(torch.cat(raw[:3], 1), expected[:, -3:], atol=1e-5, rtol=1e-4)

    def test_generation_budgets_and_diagnostics_are_batch_independent(self):
        model = tiny_model().eval()
        short, long = np.zeros(16000), np.zeros(64000)

        def run(wavs, diagnostics):
            step = 0

            def scores(hidden):
                nonlocal step
                # Tied logits: diagnostics must not change greedy tie-breaking.
                out = hidden.new_zeros(len(wavs), 1, 96)
                out[..., 8 + step : 10 + step] = 6
                step += 1
                return out

            b = len(wavs)
            with patch.object(model, "extract_gpu_whisper_mel_30s", return_value=(self.mel[:b], self.mask[:b])), \
                    patch.object(model.whisper.proj_out, "forward", side_effect=scores):
                return model._decode_under30s_single_pass(wavs, CPU, enc_loops=1, return_diagnostics=diagnostics)

        batch = run([long, short], True)
        alone = run([short], True)
        self.assertEqual([len(h.split()) for h in batch[0]], [66, 40])
        self.assertEqual([part[1] for part in batch], [part[0] for part in alone])
        self.assertEqual(run([short], False), alone[0])
        self.assertEqual(alone[0][0].split()[0], "8")

    def test_suffix_matches_stop_only_the_repeating_row(self):
        for p in (1, 2, 4, 5, 13, 16):
            with self.subTest(period=p):
                unit = list(range(10, 10 + p))
                sequence = [7] + unit * (8 if p <= 4 else 4)
                guard = _StageAIGenerationGuard([np.zeros(96000)] * 2, 96, CPU)
                for i, token in enumerate(sequence):
                    stopped = guard.append(torch.tensor([token, 200 + i]))
                    self.assertEqual(stopped.tolist(), [i == len(sequence) - 1, False])
                self.assertEqual(trim_degenerate_ngram_tails(guard.tokens, (2,))[0], [7] + unit)

    def test_chunk_batches_respect_input_batch_size_and_restore_order(self):
        model = tiny_model().eval()
        chunks = [np.array([i]) for i in range(1, 6)]

        def decode(wavs, device, num_loops):
            self.assertLessEqual(len(wavs), 2)
            return [str(w[0]) for w in wavs]

        with patch("paper_release.models.whisper_v3.split_long_waveform_at_energy_valleys", return_value=chunks), \
                patch.object(model, "_decode_under30s_v4_contrastive_loop", side_effect=decode):
            self.assertEqual(model.transcribe([np.zeros(480001), np.array([6])], CPU), ["1 2 3 4 5", "6"])
