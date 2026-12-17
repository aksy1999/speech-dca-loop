"""Multi-Condition Acoustic Dataset (`paper_release/data/multicond_dataset.py`).

Loads the 4-Teacher ROVER + Hard-Mined `train` corpus and applies configurable
multi-condition degradations from `openasr_v2_rover_multicond.yaml`:
  1. Real Room Impulse Response (`RIR`) reverberation,
  2. Real WHAM! urban environmental noise (`train` split) + colored noise (`-5..+16 dB` SNR),
  3. Narrowband `2.6..4.2 kHz` codec rolloff + 8-bit mu-law quantization + mic clipping (`URGENT`),
  4. `20ms..80ms` packet-loss burst dropouts,
  5. Primary-dominant `2`-speaker meeting crosstalk (`+9..+18 dB` SIR) for `AMI` overlap robustness.

Used identically by Stage-0 Data-Only Controls and Stage-1/2/3 V2 Models so reviewers
have a 100% controlled comparison between data novelty and architectural novelty.
"""
from __future__ import annotations

import glob
import io
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyarrow.parquet as pq
import scipy.signal
import soundfile as sf
import torch
import torchaudio.functional as AF
from torch.utils.data import Dataset

from paper_release.utils.text_manifold import normalize_for_wer, project_gt_onto_model_manifold


def _norm_word_wer(ref_s: str, hyp_s: str) -> float:
    rw = normalize_for_wer(ref_s).split()
    hw = normalize_for_wer(hyp_s).split()
    n, m = len(rw), len(hw)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        ri = rw[i - 1]
        for j in range(1, m + 1):
            tmp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ri == hw[j - 1] else 1))
            prev = tmp
    return float(dp[m]) / float(n)


def load_wham_noise_clips(wham_glob: str, max_clips: int = 2500) -> List[np.ndarray]:
    """Loads strictly `train-*.parquet` WHAM! urban noise clips into RAM (`~1.2 GB`)."""
    clips: List[np.ndarray] = []
    for fp in sorted(glob.glob(wham_glob)):
        assert Path(fp).name.lower().startswith("train-"), f"Non-train WHAM shard forbidden: {fp}"
        pf = pq.ParquetFile(fp)
        col = "audio" if "audio" in pf.schema_arrow.names else pf.schema_arrow.names[-1]
        for rb in pf.iter_batches(batch_size=128, columns=[col]):
            for r in rb.to_pylist():
                aud = r.get(col)
                wav = None
                if isinstance(aud, dict) and aud.get("bytes"):
                    wav, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
                elif isinstance(aud, dict) and aud.get("path"):
                    wav, sr = sf.read(aud["path"], dtype="float32")
                if wav is None:
                    continue
                if wav.ndim > 1:
                    wav = wav.mean(axis=1).astype(np.float32)
                if sr != 16000:
                    wav = AF.resample(torch.from_numpy(wav).unsqueeze(0), int(sr), 16000).squeeze(0).numpy().astype(np.float32)
                if len(wav) >= 16000:
                    clips.append(wav.astype(np.float32))
                if len(clips) >= max_clips:
                    return clips
    return clips


def _mulaw_codec_quantize(x: np.ndarray, mu: float = 255.0) -> np.ndarray:
    x_c = np.clip(x, -1.0, 1.0)
    comp = np.sign(x_c) * np.log1p(mu * np.abs(x_c)) / math.log1p(mu)
    quant = np.round((comp + 1.0) * 0.5 * mu) / (0.5 * mu) - 1.0
    return (np.sign(quant) * ((1.0 / mu) * ((1.0 + mu) ** np.abs(quant) - 1.0))).astype(np.float32)


def _extract_clean_wav(rec: dict) -> np.ndarray:
    if "pcm16" in rec:
        return np.array(rec["pcm16"], dtype=np.float32, copy=True) * (1.0 / 32768.0)
    w, _ = sf.read(io.BytesIO(rec["flac_bytes"]), dtype="float32")
    return w.mean(axis=1).astype(np.float32) if w.ndim > 1 else w.astype(np.float32)


class ROVERMultiConditionDataset(Dataset):
    """YAML-configured ROVER + Hard-Mined `train` dataset with paired `(degraded_wav, clean_wav)`."""

    def __init__(
        self,
        records: List[dict],
        aug_cfg: dict,
        rir_bank_path: str,
        wham_glob: Optional[str] = None,
        target_arch: str = "whisper",
        seed: int = 20261205,
    ) -> None:
        self.records = records
        self.aug = aug_cfg
        self.target_arch = target_arch
        self.seed = seed
        self.epoch = 0

        shm_rir = Path("/dev/shm/cached_rir_noise_bank_v16.pt")
        if not shm_rir.exists() and os.environ.get("RANK", "0") == "0":
            import shutil
            tmp = f"{shm_rir}.{os.getpid()}.tmp"
            shutil.copy2(rir_bank_path, tmp)
            os.replace(tmp, shm_rir)
        bank = torch.load(shm_rir if shm_rir.exists() else rir_bank_path, map_location="cpu", weights_only=False)
        self.rirs: List[np.ndarray] = [
            (r.numpy() if torch.is_tensor(r) else np.asarray(r, dtype=np.float32)) for r in bank.get("rirs", [])
        ]
        self.noises: List[np.ndarray] = [
            (n.numpy() if torch.is_tensor(n) else np.asarray(n, dtype=np.float32)) for n in bank.get("noises", [])
        ]
        if wham_glob:
            shm_wham = Path("/dev/shm/wham_2000_cache_v3.pt")
            if shm_wham.exists():
                wham = torch.load(shm_wham, map_location="cpu", weights_only=False)
            else:
                wham = load_wham_noise_clips(wham_glob, max_clips=2000)
                if os.environ.get("RANK", "0") == "0":
                    tmp_w = Path(f"/dev/shm/wham_2000_cache_v3_{os.getpid()}.tmp")
                    torch.save(wham, tmp_w)
                    os.replace(tmp_w, shm_wham)
            if wham:
                self.noises.extend(wham)

    def __len__(self) -> int:
        return len(self.records)

    def _degrade_waveform(self, clean_wav: np.ndarray, idx: int, rng: random.Random) -> np.ndarray:
        L = len(clean_wav)
        if L < 3200:
            return clean_wav
        out = clean_wav.copy()
        sig_rms = float(np.sqrt(np.mean(out * out) + 1e-8))

        # 1) 2-Speaker Background Crosstalk (`+9..+18 dB` SIR so primary talker is unambiguous)
        if len(self.records) > 16 and rng.random() < float(self.aug.get("two_speaker_overlap_prob", 0.22)):
            other_idx = (idx + rng.randint(7, len(self.records) - 1)) % len(self.records)
            bg = _extract_clean_wav(self.records[other_idx])
            if len(bg) > 1600:
                sir_lo, sir_hi = self.aug.get("overlap_sir_db_range", [9.0, 18.0])
                sir_db = rng.uniform(float(sir_lo), float(sir_hi))
                bg_rms = float(np.sqrt(np.mean(bg * bg) + 1e-8))
                scale = (sig_rms / max(1e-6, bg_rms)) * (10.0 ** (-sir_db / 20.0))
                # Overlap across a 35%-75% span of the utterance (`realistic turn-taking / backchannel overlap`)
                span = min(len(bg), int(L * rng.uniform(0.35, 0.75)))
                dst0 = rng.randint(0, max(0, L - span))
                src0 = rng.randint(0, max(0, len(bg) - span))
                out[dst0 : dst0 + span] += bg[src0 : src0 + span] * scale

        # 2) Far-Field Room Impulse Response (`RIR`)
        if self.rirs and rng.random() < float(self.aug.get("rir_reverb_prob", 0.55)):
            rir = self.rirs[rng.randrange(len(self.rirs))].astype(np.float32)
            if len(rir) > 16:
                pk = int(np.argmax(np.abs(rir)))
                rir = rir[: min(len(rir), pk + 8000)]
                rir_n = rir / (np.sqrt(np.sum(rir * rir)) + 1e-8)
                conv = scipy.signal.fftconvolve(out, rir_n, mode="full")
                out = conv[pk : pk + L].astype(np.float32)

        sig_rms = float(np.sqrt(np.mean(out * out) + 1e-8))

        # 3) WHAM! Urban / Environmental / Colored Noise (`-5..+16 dB` SNR)
        if rng.random() < float(self.aug.get("wham_urban_noise_prob", 0.65)):
            if self.noises and rng.random() < 0.75:
                nb = self.noises[rng.randrange(len(self.noises))].astype(np.float32)
                if len(nb) >= L:
                    s0 = rng.randint(0, len(nb) - L)
                    noise = nb[s0 : s0 + L]
                else:
                    noise = np.resize(nb, L)
            else:
                white = np.random.default_rng(rng.getrandbits(32)).standard_normal(L, dtype=np.float32)
                sp_n = np.fft.rfft(white)
                freqs = np.linspace(1.0, 256.0, len(sp_n), dtype=np.float32)
                noise = np.fft.irfft(sp_n / (freqs ** rng.uniform(0.35, 1.25)), n=L).astype(np.float32)
            n_rms = float(np.sqrt(np.mean(noise * noise) + 1e-8))
            snr_lo, snr_hi = self.aug.get("snr_db_range", [-5.0, 16.0])
            snr_db = rng.uniform(float(snr_lo), float(snr_hi))
            out = out + noise * ((sig_rms / max(1e-6, n_rms)) * (10.0 ** (-snr_db / 20.0)))

        # 4) Narrowband Codec Rolloff + Mu-Law / Clipping (`URGENT 2024`)
        if rng.random() < float(self.aug.get("narrowband_codec_prob", 0.40)):
            c_lo, c_hi = self.aug.get("cutoff_hz_range", [2600.0, 4200.0])
            cutoff_hz = rng.uniform(float(c_lo), float(c_hi))
            sp_o = np.fft.rfft(out)
            freqs_o = np.fft.rfftfreq(L, d=1.0 / 16000.0)
            roll = 1.0 / (1.0 + ((freqs_o / cutoff_hz) ** 14))
            out = np.fft.irfft(sp_o * roll, n=L).astype(np.float32)
            if rng.random() < 0.45:
                out = _mulaw_codec_quantize(out)
            if rng.random() < 0.25:
                clip_thr = max(0.08, float(np.percentile(np.abs(out), rng.uniform(96.0, 99.2))))
                out = np.clip(out, -clip_thr, clip_thr) * (0.9 / clip_thr)

        # 5) Packet-Loss Concealment Burst Drops (`20ms..80ms`)
        if rng.random() < float(self.aug.get("packet_loss_drop_prob", 0.25)):
            n_drops = rng.randint(1, 3)
            for _ in range(n_drops):
                d_len = rng.randint(320, 1280)
                if L > d_len + 800:
                    d0 = rng.randint(400, L - d_len - 400)
                    out[d0 : d0 + d_len] *= 0.03

        # URGENT-style 8kHz / 12kHz sample-rate bottleneck (resampled back to 16kHz)
        if rng.random() < float(self.aug.get("sr_bottleneck_prob", 0.28)):
            sr_low = rng.choice([8000, 12000])
            up, down = (1, 2) if sr_low == 8000 else (3, 4)
            low_w = scipy.signal.resample_poly(out, up, down).astype(np.float32)
            out = scipy.signal.resample_poly(low_w, down, up).astype(np.float32)
            out = out[:L] if len(out) >= L else np.pad(out, (0, L - len(out)))

        peak = float(np.max(np.abs(out)) + 1e-8)
        if peak > 0.98:
            out = out * (0.95 / peak)
        return out.astype(np.float32)

    def __getitem__(self, idx: int) -> dict:
        from paper_release.models.v4_pareto_primitives import purify_openasr_target_text

        rec = self.records[idx]
        clean_wav = _extract_clean_wav(rec)
        rng = random.Random(self.seed + idx * 2654435761 + self.epoch * 1000000007)
        dom = rec["domain"]
        p_deg = float(self.aug.get("degrade_prob", 0.50))
        is_noisy = (dom != "ami_sdm_farfield") and (rng.random() < p_deg)
        wav = self._degrade_waveform(clean_wav, idx, rng) if is_noisy else clean_wav

        h_qwen = rec.get("h_oruk") or rec.get("h_musci") or ""
        if self.target_arch == "whisper":
            draft_p1 = purify_openasr_target_text(rec.get("h_stage", ""))
            err_w = float(rec.get("stage_wer", 0.0))
        elif self.target_arch == "parakeet_tdt":
            draft_p1 = purify_openasr_target_text(rec.get("h_fluid", ""))
            err_w = float(rec["fluid_wer"]) if "fluid_wer" in rec else (_norm_word_wer(rec["text"], draft_p1) if draft_p1 else 0.0)
        else:
            draft_p1 = purify_openasr_target_text(h_qwen)
            err_w = float(rec["oruk_wer"]) if "oruk_wer" in rec else float(rec.get("musci_wer", 0.0))

        # Surgical Native-Manifold Target Projection + OpenASR Acronym/Math Purification:
        raw_t = purify_openasr_target_text(rec["text"])
        h_ish = purify_openasr_target_text(rec.get("h_ishiki", ""))
        if h_ish and _norm_word_wer(raw_t, h_ish) <= 1e-4:
            raw_t = h_ish

        if rec.get("from_clean36k", False):
            # Never feed raw lowercase LibriSpeech or uncleaned AMI (`l. c. d.`) when native-cased consensus exists!
            if draft_p1 and _norm_word_wer(raw_t, draft_p1) <= 1e-4:
                tgt_text = draft_p1
            elif draft_p1:
                proj_t, u_w = project_gt_onto_model_manifold(raw_t, draft_p1)
                tgt_text = proj_t if (u_w >= 0.0 and proj_t.strip()) else draft_p1
            else:
                tgt_text = raw_t
            eff_tag = "unanimous_anchor"
        elif draft_p1 and err_w <= 1e-4:
            tgt_text = draft_p1
            eff_tag = "unanimous_anchor"
        elif draft_p1 and err_w > 1e-4:
            proj_t, u_w = project_gt_onto_model_manifold(raw_t, draft_p1)
            if u_w >= 0.0 and proj_t.strip():
                tgt_text = proj_t
            else:
                alt_fmt = purify_openasr_target_text(h_qwen if self.target_arch == "whisper" else rec.get("h_stage", ""))
                if alt_fmt and _norm_word_wer(raw_t, alt_fmt) <= 1e-4:
                    tgt_text = alt_fmt
                else:
                    tgt_text = (raw_t[0].upper() + raw_t[1:] + ("." if raw_t[-1:].isalnum() else "")) if raw_t.islower() else raw_t
            eff_tag = "hard_mined_disagreement"
        else:
            # Fallback to cross-family teacher formatting if draft_p1 was absent
            ref_fmt = purify_openasr_target_text(rec.get("h_stage") or h_qwen or h_ish or raw_t)
            if ref_fmt and _norm_word_wer(raw_t, ref_fmt) <= 1e-4:
                tgt_text = ref_fmt
            elif ref_fmt:
                proj_t, u_w = project_gt_onto_model_manifold(raw_t, ref_fmt)
                tgt_text = proj_t if (u_w >= 0.0 and proj_t.strip()) else raw_t
            else:
                tgt_text = raw_t
            eff_tag = rec.get("tag", "unanimous_anchor")

        return {
            "wav": wav,
            "clean_wav": clean_wav,
            "is_noisy": is_noisy,
            "domain": dom,
            "tag": eff_tag,
            "text": tgt_text,
            "draft_p1": draft_p1 or tgt_text,
            "model_err_wer": err_w,
        }


def collate_rover_multicond(batch: List[dict]) -> dict:
    return {
        "wavs": [x["wav"] for x in batch],
        "clean_wavs": [x["clean_wav"] for x in batch],
        "is_noisy": [bool(x["is_noisy"]) for x in batch],
        "domains": [x["domain"] for x in batch],
        "tags": [x["tag"] for x in batch],
        "texts": [x["text"] for x in batch],
        "drafts_p1": [x["draft_p1"] for x in batch],
        "model_err_wers": [float(x["model_err_wer"]) for x in batch],
    }
