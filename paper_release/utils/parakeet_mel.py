"""Differentiable GPU Mel Frontend and Fast Batched TDT Greedy Decoder for Parakeet-TDT."""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, ParakeetForTDT
from transformers.models.parakeet.modeling_parakeet import ParakeetRNNTDecoderCache

EPSILON = 1e-5
LOG_ZERO_GUARD_VALUE = float(2**-24)


class ParakeetExactMelFrontend(nn.Module):
    """Differentiable GPU 128-Mel frontend matching `ParakeetFeatureExtractor` to `< 1e-6`."""

    def __init__(self, mel_filters_257x128: torch.Tensor):
        super().__init__()
        self.n_fft = 512
        self.hop_length = 160
        self.win_length = 400
        self.preemphasis = 0.97

        if mel_filters_257x128.shape == (257, 128):
            mel_filters_257x128 = mel_filters_257x128.t().contiguous()
        assert mel_filters_257x128.shape == (128, 257), f"Unexpected mel shape: {mel_filters_257x128.shape}"
        self.register_buffer("mel_filters", mel_filters_257x128.float().contiguous(), persistent=True)
        self.register_buffer("window", torch.hann_window(400, periodic=False, dtype=torch.float32), persistent=False)
        self.noise_var_floor_logit = nn.Parameter(torch.tensor(-18.0, dtype=torch.float32))

    def forward(
        self, wav: torch.Tensor, wav_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev_type = "cuda" if wav.is_cuda else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            wf = wav.float()
            B, T_wav = wf.shape
            device = wf.device
            a_lens = wav_lengths.to(device=device, dtype=torch.long)

            timemask = torch.arange(T_wav, device=device).unsqueeze(0) < a_lens.unsqueeze(1)
            wf = wf.masked_fill(~timemask, 0.0)
            if T_wav > 1:
                w_pre = torch.cat([wf[:, :1], wf[:, 1:] - self.preemphasis * wf[:, :-1]], dim=1)
            else:
                w_pre = wf
            w_pre = w_pre.masked_fill(~timemask, 0.0)

            stft = torch.stft(
                w_pre,
                self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.float(),
                center=True,
                return_complex=True,
                pad_mode="constant",
            )
            mag_sq = stft.real.pow(2) + stft.imag.pow(2)
            mel_power = torch.matmul(self.mel_filters.float(), mag_sq)
            log_mel = torch.log(mel_power + LOG_ZERO_GUARD_VALUE).permute(0, 2, 1).contiguous()

            T_frames = log_mel.size(1)
            feat_lens = torch.floor_divide(a_lens, self.hop_length).clamp(min=2, max=T_frames)
            attn_mask = torch.arange(T_frames, device=device).unsqueeze(0) < feat_lens.unsqueeze(1)
            mask_f = attn_mask.unsqueeze(-1).float()

            with torch.no_grad():
                frame_lrms = log_mel.mean(dim=-1, keepdim=True)
                utt_med = (frame_lrms * mask_f).sum(dim=1, keepdim=True) / feat_lens.view(B, 1, 1).float()
                rel_energy = (frame_lrms - utt_med).clamp(-8.0, 8.0) / 4.0
                flux = torch.zeros_like(rel_energy)
                if T_frames > 1:
                    flux[:, 1:, :] = (log_mel[:, 1:, :] - log_mel[:, :-1, :]).abs().mean(dim=-1, keepdim=True).clamp(0.0, 6.0) / 3.0
                voicing_tilt = (log_mel[:, :, :48].mean(dim=-1, keepdim=True) - log_mel[:, :, 80:].mean(dim=-1, keepdim=True)).clamp(-8.0, 8.0) / 4.0
                mag_eps = (mag_sq + 1e-10).sqrt().permute(0, 2, 1)
                spec_flatness = (torch.log(mag_eps).mean(dim=-1, keepdim=True) - torch.log(mag_eps.mean(dim=-1, keepdim=True) + 1e-10)).clamp(-6.0, 0.0) / 3.0
                raw_cues = torch.cat([rel_energy, flux, voicing_tilt, spec_flatness], dim=-1) * mask_f

            mel_masked = log_mel * mask_f
            mean = (mel_masked.sum(dim=1) / feat_lens.unsqueeze(-1).float()).unsqueeze(1)
            var_floor = F.softplus(self.noise_var_floor_logit.float())
            variance = ((mel_masked - mean).pow(2) * mask_f).sum(dim=1) / (feat_lens - 1).clamp(min=1).unsqueeze(-1).float()
            std = torch.sqrt(variance + var_floor).unsqueeze(1)
            norm_mel = ((log_mel - mean) / (std + EPSILON)) * mask_f

        return norm_mel, attn_mask, raw_cues


class FastStockParakeet(nn.Module):
    """Vectorized batched greedy TDT decoder for `nvidia/parakeet-tdt-0.6b-v3`."""

    def __init__(self, model_dir: str, mel_frontend: nn.Module):
        super().__init__()
        self.parakeet = ParakeetForTDT.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
        self.mel_frontend = mel_frontend
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.blank_id = int(self.parakeet.config.vocab_size) - 1
        self.vocab_size = int(self.parakeet.config.vocab_size)
        self.eval()

    @torch.no_grad()
    def decode_fast(self, wav: torch.Tensor, wav_lengths: torch.Tensor) -> List[str]:
        mel_feats, mel_mask = self.mel_frontend(wav, wav_lengths)[:2]
        compute_dtype = torch.get_autocast_dtype("cuda") if (wav.is_cuda and torch.is_autocast_enabled()) else torch.bfloat16
        enc_out = self.parakeet.encoder(input_features=mel_feats.to(compute_dtype), attention_mask=mel_mask)
        pooler = self.parakeet.encoder_projector(enc_out.last_hidden_state)
        out_mask = self.parakeet.encoder._get_output_attention_mask(mel_mask, target_length=pooler.size(1))
        valid_lens = out_mask.sum(dim=1).long()

        B, T_enc, _ = pooler.shape
        max_sym = self.parakeet.config.max_symbols_per_step
        durations_tbl = torch.tensor(self.parakeet.config.durations, device=wav.device, dtype=torch.long)
        max_steps = min(6 * max(1, T_enc) + 12, 640)

        cache = ParakeetRNNTDecoderCache(self.parakeet.config)
        cur_tok = torch.full((B, 1), self.blank_id, device=wav.device, dtype=torch.long)
        frame_idx = torch.zeros((B,), device=wav.device, dtype=torch.long)
        sym_at_frame = torch.zeros((B,), device=wav.device, dtype=torch.long)
        finished = frame_idx >= valid_lens
        b_arange = torch.arange(B, device=wav.device)

        step_toks: List[torch.Tensor] = []
        for _ in range(max_steps):
            if bool(finished.all()):
                break
            dec_h = self.parakeet.decoder(cur_tok, cache=cache)
            f_c = frame_idx.clamp(max=max(0, T_enc - 1))
            logits = self.parakeet.joint(
                encoder_hidden_states=pooler[b_arange, f_c].unsqueeze(1)[:, :, None, :],
                decoder_hidden_states=dec_h[:, None, :, :],
            ).squeeze(2).squeeze(1)
            pred_tok = logits[:, : self.vocab_size].argmax(dim=-1)
            pred_dur = durations_tbl[logits[:, self.vocab_size :].argmax(dim=-1)]

            is_blank = (pred_tok == self.blank_id) | finished
            emit = ~is_blank
            step_toks.append(torch.where(emit, pred_tok, torch.full_like(pred_tok, self.blank_id)))

            cur_tok = torch.where(emit.unsqueeze(1), pred_tok.unsqueeze(1), cur_tok)
            cache.Rollback(~emit)

            adv = torch.where(is_blank, pred_dur.clamp(min=1), pred_dur)
            sym_at_frame = torch.where(emit & (adv == 0), sym_at_frame + 1, torch.zeros_like(sym_at_frame))
            force_adv = sym_at_frame >= max_sym
            adv = torch.where(force_adv, torch.ones_like(adv), adv)
            sym_at_frame = torch.where(force_adv, torch.zeros_like(sym_at_frame), sym_at_frame)
            frame_idx = frame_idx + torch.where(finished, torch.zeros_like(adv), adv)
            finished = frame_idx >= valid_lens

        if not step_toks:
            return [""] * B
        mat = torch.stack(step_toks, dim=1).cpu().tolist()
        out_strs: List[str] = []
        for row in mat:
            ids = [t for t in row if t != self.blank_id]
            out_strs.append(self.tokenizer.decode(ids, skip_special_tokens=True).strip())
        return out_strs
