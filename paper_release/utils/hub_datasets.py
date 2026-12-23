"""Portable OpenASR Leaderboard v1.18 & Treble10 Dataset Loader with Automatic Hugging Face Hub Download.

Works out-of-the-box on ANY fresh machine (automatically downloading public Parquet/JSONL splits
from Hugging Face Hub into `./data_cache/` on first run), while also supporting pre-downloaded
local directories via `SPEECH_DCA_DATA_DIR`.
"""
from __future__ import annotations

import glob
import io
import json
import os
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.distributed as dist
import torchaudio.functional as AF

from normalizer import EnglishTextNormalizer

if TYPE_CHECKING:
    from transformers import WhisperForConditionalGeneration

ROOT = Path(__file__).resolve().parents[2]
EN_NORM = EnglishTextNormalizer()


def get_hf_token() -> Optional[str]:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    tok_p = Path.home() / ".cache" / "huggingface" / "token"
    if tok_p.exists():
        val = tok_p.read_text().strip()
        return val if val else None
    return None


def resolve_data_root() -> Path:
    env_dir = os.environ.get("SPEECH_DCA_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return ROOT / "data_cache"


DATA_ROOT = resolve_data_root()

QWEN_EN_PROMPT = (
    "<|im_start|>system\n<|im_end|>\n"
    "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
    "<|im_start|>assistant\nlanguage English<asr_text>"
)

ISHIKI_ASR_1_0_SOTA: Dict[str, float] = {
    "ami_cleaned": 6.12,
    "earnings22_cleaned_aa_chunked": 4.38,
    "gigaspeech_cleaned": 6.67,
    "spgispeech": 1.55,
    "urgent2024": 8.02,
    "urgent2024_clean": 3.84,
    "monsoon_en_in": 2.79,
    "voxpopuli_cleaned_aa": 1.45,
    "librispeech_test_clean": 0.89,
    "librispeech_test_other": 1.82,
}

SHORTFORM_8_KEYS = [
    "ami_cleaned",
    "earnings22_cleaned_aa_chunked",
    "gigaspeech_cleaned",
    "spgispeech",
    "urgent2024",
    "urgent2024_clean",
    "monsoon_en_in",
    "voxpopuli_cleaned_aa",
]

OPENASR_8_KEYS = list(SHORTFORM_8_KEYS)

ALL_10_TEST_SPECS = [
    ("ami_cleaned", "parquet", str(DATA_ROOT / "hf-audio__open-asr-leaderboard/ami_cleaned/test-*.parquet")),
    ("earnings22_cleaned_aa_chunked", "chunked", str(DATA_ROOT)),
    ("gigaspeech_cleaned", "parquet", str(DATA_ROOT / "hf-audio__open-asr-leaderboard/gigaspeech_cleaned/test-*.parquet")),
    ("spgispeech", "parquet", str(DATA_ROOT / "hf-audio__open-asr-leaderboard/spgispeech/test-*.parquet")),
    ("urgent2024", "parquet", str(DATA_ROOT / "hf-audio__open-asr-leaderboard/urgent2024/test-00000-of-00001.parquet")),
    ("urgent2024_clean", "parquet", str(DATA_ROOT / "hf-audio__open-asr-leaderboard/urgent2024_clean/test-00000-of-00001.parquet")),
    ("monsoon_en_in", "parquet", str(DATA_ROOT / "VoiceArena__Monsoon_en_IN_test/data/test-*.parquet")),
    ("voxpopuli_cleaned_aa", "parquet", str(DATA_ROOT / "hf-audio__open-asr-leaderboard/voxpopuli_cleaned_aa/test-00000-of-00001.parquet")),
    ("librispeech_test_clean", "parquet", str(DATA_ROOT / "hf-audio__open-asr-leaderboard/librispeech/test.clean-00000-of-00001.parquet")),
    ("librispeech_test_other", "parquet", str(DATA_ROOT / "hf-audio__open-asr-leaderboard/librispeech/test.other-00000-of-00001.parquet")),
]

_HF_HUB_ALLOW_PATTERNS = {
    "ami_cleaned": ("hf-audio/open-asr-leaderboard", "hf-audio__open-asr-leaderboard", ["ami_cleaned/test-*.parquet"]),
    "gigaspeech_cleaned": ("hf-audio/open-asr-leaderboard", "hf-audio__open-asr-leaderboard", ["gigaspeech_cleaned/test-*.parquet"]),
    "spgispeech": ("hf-audio/open-asr-leaderboard", "hf-audio__open-asr-leaderboard", ["spgispeech/test-*.parquet"]),
    "urgent2024": ("hf-audio/open-asr-leaderboard", "hf-audio__open-asr-leaderboard", ["urgent2024/test-*.parquet"]),
    "urgent2024_clean": ("hf-audio/open-asr-leaderboard", "hf-audio__open-asr-leaderboard", ["urgent2024_clean/test-*.parquet"]),
    "voxpopuli_cleaned_aa": ("hf-audio/open-asr-leaderboard", "hf-audio__open-asr-leaderboard", ["voxpopuli_cleaned_aa/test-*.parquet"]),
    "librispeech_test_clean": ("hf-audio/open-asr-leaderboard", "hf-audio__open-asr-leaderboard", ["librispeech/test.clean-*.parquet"]),
    "librispeech_test_other": ("hf-audio/open-asr-leaderboard", "hf-audio__open-asr-leaderboard", ["librispeech/test.other-*.parquet"]),
    "monsoon_en_in": ("VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN", "VoiceArena__Monsoon_en_IN_test", ["data/test-*.parquet"]),
}


def ensure_openasr_split_downloaded(name: str, data_root: Path = DATA_ROOT) -> None:
    """Automatically downloads a missing OpenASR split from Hugging Face Hub into `data_root`."""
    from huggingface_hub import snapshot_download

    tok = get_hf_token()
    data_root.mkdir(parents=True, exist_ok=True)
    if name == "earnings22_cleaned_aa_chunked":
        p1 = data_root / "ArtificialAnalysis__Earnings22-Cleaned-AA"
        p2 = data_root / "ArtificialAnalysis__Earnings22-Cleaned-AA-chunked"
        if not list(p1.glob("*.jsonl")):
            snapshot_download(
                repo_id="ArtificialAnalysis/Earnings22-Cleaned-AA",
                repo_type="dataset",
                local_dir=str(p1),
                token=tok,
            )
        if not (p2 / "audio").exists():
            snapshot_download(
                repo_id="ArtificialAnalysis/Earnings22-Cleaned-AA-chunked",
                repo_type="dataset",
                local_dir=str(p2),
                token=tok,
            )
        return

    if name in _HF_HUB_ALLOW_PATTERNS:
        repo_id, sub_dir, allow_pats = _HF_HUB_ALLOW_PATTERNS[name]
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(data_root / sub_dir),
            allow_patterns=allow_pats,
            token=tok,
        )


def _decode_audio_16k(aud_obj: object) -> Optional[np.ndarray]:
    if isinstance(aud_obj, dict) and aud_obj.get("bytes"):
        wav, sr = sf.read(io.BytesIO(aud_obj["bytes"]), dtype="float32")
    elif isinstance(aud_obj, dict) and aud_obj.get("path"):
        wav, sr = sf.read(aud_obj["path"], dtype="float32")
    elif isinstance(aud_obj, str):
        wav, sr = sf.read(aud_obj, dtype="float32")
    else:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=1).astype(np.float32)
    if sr != 16000:
        wt = torch.from_numpy(wav).unsqueeze(0)
        wav = AF.resample(wt, orig_freq=int(sr), new_freq=16000).squeeze(0).numpy().astype(np.float32)
    return wav.astype(np.float32)


def load_full_test_split(
    name: str, kind: str, pattern: str, rank: int = 0, world_size: int = 1, *, local_files_only: bool = False
) -> List[dict]:
    """Load a full split; opt out of the automatic Hub fallback for pinned or offline inputs."""
    rows: List[dict] = []
    if kind == "chunked":
        base_dir = Path(pattern)
        parents_fp = base_dir / "ArtificialAnalysis__Earnings22-Cleaned-AA/earnings22_cleaned_aa_v1.jsonl"
        chunks_fp = base_dir / "ArtificialAnalysis__Earnings22-Cleaned-AA-chunked/earnings22_cleaned_aa_chunked_v1.jsonl"
        if not local_files_only and (not parents_fp.exists() or not chunks_fp.exists()):
            ensure_openasr_split_downloaded(name, base_dir)
        aud_dir = base_dir / "ArtificialAnalysis__Earnings22-Cleaned-AA-chunked/audio"
        parents = [json.loads(ln) for ln in parents_fp.read_text().splitlines() if ln.strip()]
        parent_text = {
            p["id"]: (p.get("text") or p.get("transcript") or p.get("sentence") or "") for p in parents
        }
        chunks = [json.loads(ln) for ln in chunks_fp.read_text().splitlines() if ln.strip()]
        for c in chunks:
            ref = str(parent_text[c["parent_id"]])
            nref = EN_NORM(ref).strip()
            if not nref or nref == "ignore time segment in scoring":
                continue
            cur_idx = len(rows)
            wav = _decode_audio_16k(str(aud_dir / c["file_name"])) if (cur_idx % world_size == rank) else None
            rows.append(
                {
                    "idx": cur_idx,
                    "wav": wav,
                    "text": ref,
                    "audio_filepath": str(c["file_name"]),
                    "parent_id": c["parent_id"],
                    "chunk_index": int(c["chunk_index"]),
                }
            )
        return rows

    files = sorted(glob.glob(pattern))
    if not files and not local_files_only:
        ensure_openasr_split_downloaded(name, DATA_ROOT)
        files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Missing shards for {name}: {pattern}")

    g_idx = 0
    for fp in files:
        t = pq.read_table(fp)
        cols = t.column_names
        t_col = next(c for c in ("text", "sentence", "normalized_text", "transcript", "transcription") if c in cols)
        aud_list = t["audio"].to_pylist()
        txt_list = t[t_col].to_pylist()
        id_list = t["id"].to_pylist() if "id" in cols else [f"{name}_{g_idx + i}" for i in range(t.num_rows)]
        for i in range(t.num_rows):
            ref = str(txt_list[i])
            nref = EN_NORM(ref).strip()
            if not nref or nref == "ignore time segment in scoring":
                continue
            cur_idx = len(rows)
            wav = _decode_audio_16k(aud_list[i]) if (cur_idx % world_size == rank) else None
            rows.append(
                {
                    "idx": cur_idx,
                    "wav": wav,
                    "text": ref,
                    "audio_filepath": str(id_list[i]),
                }
            )
        g_idx += t.num_rows
    return rows


def load_all_10_dev_splits(dev_pt_path: Optional[str] = None) -> Dict[str, List[dict]]:
    p = Path(dev_pt_path) if dev_pt_path else (ROOT / "checkpoints" / "openasr_faithful_dev10_clean.pt")
    if not p.exists():
        raise FileNotFoundError(f"Missing Dev-10 file at {p}. Set SPEECH_DCA_DEV10_PT or place openasr_faithful_dev10_clean.pt in checkpoints/.")
    return torch.load(p, map_location="cpu", weights_only=False)


@torch.no_grad()
def _whisper_under30s(
    model: WhisperForConditionalGeneration,
    proc,
    wav_list: List[np.ndarray],
    device: torch.device,
) -> List[str]:
    max_sec = max(len(w) for w in wav_list) / 16000.0
    max_new = min(256, max(28, int(max_sec * 6.0) + 20))
    feats = proc(
        wav_list,
        sampling_rate=16000,
        return_tensors="pt",
        return_attention_mask=True,
    )
    mel = feats["input_features"].to(device, dtype=torch.bfloat16)
    amask = feats.get("attention_mask")
    if amask is not None:
        amask = amask.to(device)
    out_ids = model.generate(
        input_features=mel,
        attention_mask=amask,
        language="en",
        task="transcribe",
        max_new_tokens=max_new,
        do_sample=False,
        use_cache=True,
    )
    return [t.strip() for t in proc.batch_decode(out_ids, skip_special_tokens=True)]


@torch.no_grad()
def transcribe_whisper_batch(
    model: WhisperForConditionalGeneration,
    proc,
    wav_list: List[np.ndarray],
    device: torch.device,
) -> List[str]:
    max_samples = 16000 * 30
    if all(len(w) <= max_samples for w in wav_list):
        return _whisper_under30s(model, proc, wav_list, device)
    out = [""] * len(wav_list)
    short_idx = [i for i, w in enumerate(wav_list) if len(w) <= max_samples]
    if short_idx:
        sp = _whisper_under30s(model, proc, [wav_list[i] for i in short_idx], device)
        for idx, p in zip(short_idx, sp):
            out[idx] = p
    for i, w in enumerate(wav_list):
        if len(w) > max_samples:
            chunks = [w[s : s + max_samples] for s in range(0, len(w), max_samples) if len(w) - s >= 3200]
            cp = _whisper_under30s(model, proc, chunks, device)
            out[i] = " ".join(x for x in cp if x).strip()
    return out


def apply_whisper_specaugment_clean_only(
    mel: torch.Tensor, frame_mask: torch.Tensor, is_noisy_list: List[bool], p: float = 0.55
) -> torch.Tensor:
    out = mel.clone()
    B, F_bins, T = out.shape
    for b in range(B):
        if is_noisy_list[b] or random.random() > p:
            continue
        valid_T = max(16, min(T, int(frame_mask[b].sum().item()) * 2))
        fill_v = float(out[b, :, :valid_T].mean().item())
        for _ in range(2):
            fw = random.randint(4, 14)
            f0 = random.randint(0, F_bins - fw)
            out[b, f0 : f0 + fw, :valid_T] = fill_v
        for _ in range(2):
            tw = random.randint(6, max(8, min(32, valid_T // 14)))
            t0 = random.randint(0, max(1, valid_T - tw))
            out[b, :, t0 : t0 + tw] = fill_v
    return out


@torch.no_grad()
def run_dist_wav_list_eval(
    batch_fn,
    rows: List[dict],
    device: torch.device,
    rank: int,
    world_size: int,
    batch_size: int = 48,
) -> Tuple[List[dict], float, float]:
    my_raw = [
        i
        for i in range(len(rows))
        if (i % world_size == rank) and (rows[i]["wav"] is not None) and (len(rows[i]["wav"]) > 0)
    ]
    my_indices = sorted(my_raw, key=lambda i: len(rows[i]["wav"]))
    local_out: List[Tuple[int, str, float, float]] = []

    for b0 in range(0, len(my_indices), batch_size):
        b_ids = my_indices[b0 : b0 + batch_size]
        wavs = [rows[i]["wav"] for i in b_ids]
        durs = [len(w) / 16000.0 for w in wavs]

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        preds = batch_fn(wavs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        per_t = dt / float(len(b_ids))
        for idx, p, du in zip(b_ids, preds, durs):
            local_out.append((idx, p, du, per_t))

    if world_size > 1:
        gathered: List[Optional[List[Tuple[int, str, float, float]]]] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_out)
        if rank != 0:
            return [], 0.0, 0.0
        merged = {idx: (p, du, tm) for part in gathered if part for idx, p, du, tm in part}
    else:
        merged = {idx: (p, du, tm) for idx, p, du, tm in local_out}

    manifest: List[dict] = []
    tot_dur, tot_tm = 0.0, 0.0
    for i, r in enumerate(rows):
        if i not in merged:
            continue
        p, du, tm = merged[i]
        tot_dur += du
        tot_tm += tm
        entry = {
            "audio_filepath": r["audio_filepath"],
            "duration": du,
            "time": tm,
            "text": r["text"],
            "pred_text": p,
        }
        if "parent_id" in r:
            entry["parent_id"] = r["parent_id"]
            entry["chunk_index"] = r["chunk_index"]
        manifest.append(entry)
    return manifest, tot_dur, tot_tm
