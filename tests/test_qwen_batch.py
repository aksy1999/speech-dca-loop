"""CPU regressions with a tiny randomly initialized Qwen, no downloaded weights."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

from paper_release.eval.three_model import placement
from paper_release.models import qwen_asr_v3 as q
from paper_release.models.primitives_v3 import configure_acoustic_routes


CPU = torch.device("cpu")


def tiny_qwen():
    config = Qwen3ASRConfig(
        audio_config=dict(encoder_layers=3, d_model=8, encoder_ffn_dim=16, encoder_attention_heads=2,
                          downsample_hidden_size=2, output_dim=8, n_window_infer=100),
        text_config=dict(num_hidden_layers=4, hidden_size=8, intermediate_size=16, num_attention_heads=2,
                         num_key_value_heads=1, head_dim=4, vocab_size=64, pad_token_id=0),
        audio_token_id=1, pad_token_id=0, eos_token_id=2,
    )
    backbone = Qwen3ASRForConditionalGeneration(config)
    tokenizer = SimpleNamespace(
        eos_token_id=2, convert_tokens_to_ids=lambda _: 3, encode=lambda *a, **kw: [4, 1, 5],
        get_vocab=lambda: {"word": 6}, batch_decode=lambda rows, **kw: [" ".join(map(str, r)) for r in rows],
    )
    filters = np.random.default_rng(123).random((201, 128), dtype=np.float32)
    processor = SimpleNamespace(tokenizer=tokenizer, feature_extractor=SimpleNamespace(mel_filters=filters))
    cfg = q.QwenASRV3Config(
        base_model_id="oruk/oruk-fourier-2b", d_audio=8, audio_ffn_dim=16, n_audio_heads=2,
        n_audio_layers=3, audio_n_window_infer=100, audio_milestones=(1, 2), audio_apex_layers=2,
        base_audio_lora_layers=2, d_llm=8, n_llm_subheads=2, n_llm_layers=4, n_kv_heads=1, head_dim=4,
        base_llm_lora_start=1, base_llm_lora_end=3, llm_loop_start=1, llm_loop_end=3,
        lora_rank=4, lora_alpha=4, ctc_lex_vocab=8, enable_v4_wpe=True,
    )
    with patch.object(q.AutoProcessor, "from_pretrained", return_value=processor), \
         patch.object(Qwen3ASRForConditionalGeneration, "from_pretrained", return_value=backbone):
        model = q.QwenASRCorticalV3(cfg)
    # Exercise the learned paths: initial zero gates would hide packing mistakes.
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, q.LoRADelta):
                mod.lora_B.weight.normal_(std=0.05)
            if isinstance(mod, q.CayleyWienerDeRevDCA):
                mod.gamma_raw.fill_(0.25)
                mod.cond_mlp[-1].weight.normal_(std=0.1)
                if mod.derev_bank is not None:
                    mod.derev_bank.cond_gate[-1].weight.normal_(std=0.1)
        model.llm_ode_end[0].w2.bias.fill_(0.7)
        model.ppc_head.vel_restore_raw.fill_(0.4)
        model.ppc_head.reentry_alpha.fill_(0.5)
        model.wpe_enhancer.out_gate.fill_(0.2)
    return model.eval()


class QwenBatchTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(42)
        self.model = tiny_qwen()

    def test_packed_differentials_match_unpadded_windows(self):
        lengths = [1, 2, 3, 7, 4, 1]
        x = torch.randn(sum(lengths), 8, requires_grad=True)
        indices, n, width, _ = self.model._audio_window_layout(lengths, x)
        actual = self.model._packed_differentials(x, indices, n, width)
        expected = [q.compute_spectro_temporal_differentials(row[None]) for row in x.split(lengths)]
        for got, parts in zip(actual, zip(*expected)):
            torch.testing.assert_close(got, torch.cat(parts, dim=1)[0])
        sum(t.square().sum() for t in actual).backward()
        self.assertTrue(x.grad.isfinite().all())

    def test_mel_reflects_each_endpoint_and_pads_short_audio(self):
        rng = np.random.default_rng(12)
        wavs = [rng.standard_normal(n).astype(np.float32) for n in (0, 1, 320, 639, 640, 1600, 16003)]
        feats, mask, tokens = self.model.extract_gpu_qwen_mel(wavs, CPU)
        for i, w in enumerate(wavs):
            f, m, t = self.model.extract_gpu_qwen_mel([w], CPU)
            self.assertEqual(int(mask[i].sum()), max(4, len(w) // 160))
            self.assertEqual(tokens[i], t[0])
            torch.testing.assert_close(mask[i, :m.size(1)], m[0])
            torch.testing.assert_close(feats[i, :, :f.size(2)], f[0])
            self.assertFalse(feats[i, :, ~mask[i].bool()].count_nonzero())

    @torch.no_grad()
    def test_gated_apex_compacts_windows_then_scatters_in_original_order(self):
        model = self.model
        configure_acoustic_routes(model, True)
        wavs = [np.random.default_rng(n).standard_normal(n * 160).astype(np.float32) for n in (115, 4, 100, 39)]
        compute = model.ppc_head.compute_ctc_and_feedback

        def feedback(x, step, valid_mask_bt):
            fb = compute(x, step, valid_mask_bt=valid_mask_bt)
            lengths = valid_mask_bt.sum(-1)
            fb["utt_uncert"] = ((lengths == 5) | ((lengths == 15) & (step == 0))).float()
            return fb

        def encode(batch, **kwargs):
            f, m, _ = model.extract_gpu_qwen_mel(batch, CPU)
            return model.encode_audio_cortical(f, m, **kwargs)

        with patch.object(model.ppc_head, "compute_ctc_and_feedback", side_effect=feedback):
            with patch.object(model, "_readout_audio_tower", wraps=model._readout_audio_tower) as readout:
                mixed = encode(wavs)
            # Token count, number of windows, max window, condition rows.
            self.assertEqual([(args[0][-1].size(0), args[2], args[3], args[4].size(0))
                              for args, _ in readout.call_args_list],
                             [(34, 5, 13, 34), (20, 3, 13, 20), (5, 1, 5, 5)])
            singles = [encode([w]) for w in wavs]
            self.assertEqual([len(s["a_passes"]) for s in singles], [2, 1, 1, 3])
            self.assertEqual([tuple(x.shape[:2]) for x in mixed["ctc_log_probs"]], [(4, 15), (4, 15)])
            for key in ("cond_vec", "audio_embeds"):
                torch.testing.assert_close(mixed[key], torch.cat([s[key] for s in singles]), atol=2e-5, rtol=1e-4)
            for step, states in enumerate(mixed["a_passes"]):
                expected = torch.cat([s["a_passes"][min(step, len(s["a_passes"]) - 1)] for s in singles])
                torch.testing.assert_close(states, expected, atol=2e-5, rtol=1e-4)
            forced = encode(wavs[1:3], force_all_loops=True)
            self.assertEqual(len(forced["a_passes"]), 3)
        self.assertIsNone(model._select_audio_rows([3, 4], [5, 2], [False, True], CPU))

    @torch.no_grad()
    def test_tied_apex_reuses_first_pass_projections_but_keeps_feedback(self):
        model = self.model
        x = torch.randn(2, 128, 100)
        mask = torch.ones(2, 100, dtype=torch.bool)

        def passes():
            return model.encode_audio_cortical(x, mask, enc_loops=2, force_all_loops=True)["a_passes"]

        first, untied = passes()
        with placement(model, "full", tied=True):
            anchor, refined = passes()
            torch.testing.assert_close(anchor, first)
            self.assertFalse(torch.allclose(refined, untied))
            self.assertFalse(torch.allclose(refined, anchor))
            model.ppc_head.reentry_alpha.zero_()
            torch.testing.assert_close(passes()[1], anchor)
        self.assertIsNotNone(model.apex_audio_lora)

    def test_training_keeps_all_rows_and_respects_protected_decoder(self):
        model = self.model.train()
        model.cfg.max_enc_loops, model.cfg.max_dec_loops = 2, 1
        model.cfg.clarity_gate_tau = 2.0
        model.wpe_enhancer = None
        configure_acoustic_routes(model, True)
        mask = torch.arange(200)[None] < torch.tensor([[4], [90], [115]])
        features = torch.randn(3, 128, 200).masked_fill(~mask[:, None], 0)
        enc = model.encode_audio_cortical(features, mask, enc_loops=3)
        self.assertEqual([lp.size(0) for lp in enc["ctc_log_probs"]], [3, 3])
        ids, am = model.build_prompt_ids(enc["utt_lens"], CPU)
        logits = model.forward_llm_train(enc["audio_embeds"], ids, am, enc["cond_vec"], dec_loops=2)
        self.assertEqual(len(logits), 1)
        sum(x.square().mean() for x in logits + enc["ctc_log_probs"]).backward()
        for weight in (model.ppc_head.reentry_alpha, model.audio_dca["2"].derev_bank.dw_d1.weight):
            self.assertTrue(weight.grad.isfinite().all())
            self.assertGreater(weight.grad.norm().item(), 0)

    @torch.no_grad()
    def test_recurrent_gqa_matches_static_kv_and_per_row_limits(self):
        model = self.model
        wavs = [np.zeros(n, np.float32) for n in (320, 48000)]
        lens = [1, 3]
        audio = torch.randn(sum(lens), 8)
        ids, mask = model.build_prompt_ids(lens, CPU)
        # Compare both prefill and one generated token to teacher-forced logits.
        ids = torch.nn.functional.pad(ids, (0, 1), value=6)
        mask = torch.nn.functional.pad(mask, (0, 1), value=1)
        expected = model.train().forward_llm_train(audio, ids, mask, None)[-1][:, -2:]
        model.eval()
        logits = []

        def record_and_force_tokens(module, inputs, out):
            logits.append(out)
            forced = torch.zeros_like(out)
            forced[..., len(logits) + 5] = 3.0
            return forced

        with patch.object(model, "extract_gpu_qwen_mel", return_value=(audio, None, lens)), \
             patch.object(model, "encode_audio_cortical", return_value=dict(audio_embeds=audio, cond_vec=None)), \
             model.qwen_asr.lm_head.register_forward_hook(record_and_force_tokens):
            hyps, nll, _ = model._decode_single_pass_static_kv(wavs, CPU, return_diagnostics=True)
        torch.testing.assert_close(torch.cat(logits[:2], dim=1), expected)
        self.assertEqual([len(h.split()) for h in hyps], [28, 42])
        loss = np.log1p(63 * np.exp(-3))
        np.testing.assert_allclose(nll, [loss * n / (n + 1)**0.85 for n in (28, 42)], rtol=1e-5)

    def test_reload_and_decoder_policy(self):
        model = self.model
        model._get_merged_audio_cache(CPU, torch.float32)
        model._get_merged_llm_cache(CPU, torch.float32)
        parent = torch.nn.ModuleList([model])
        parent.load_state_dict(parent.state_dict())
        self.assertFalse(hasattr(model, "_merged_aud_cache"))
        self.assertFalse(hasattr(model, "_merged_llm_cache"))
        model.cfg.enable_v4_wpe = False
        with patch.object(model, "_decode_single_pass_static_kv") as decode:
            for name, loops in (("oruk/oruk-fourier-2b", 2), ("Musci-research/Musci-ASR-qwen-1019-hf", 2),
                                ("Qwen/Qwen3-ASR-0.6B-hf", 1)):
                model.cfg.base_model_id = name
                model.transcribe([np.zeros(320, np.float32)], CPU, num_loops=2)
                self.assertEqual(decode.call_args.kwargs["dec_loops"], loops)
