"""Transcript normalization, truecasing, SHA-1 audio hashing, and model-manifold alignment utilities."""
from __future__ import annotations

import difflib
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from normalizer import EnglishTextNormalizer

_EN_NORM = EnglishTextNormalizer()
_FILLER_RE = re.compile(_EN_NORM.ignore_patterns, flags=re.IGNORECASE)
_MOSES_APOS_RE = re.compile(r"\s+('(m|re|ve|ll|d|s|t)\b)", flags=re.IGNORECASE)
_MOSES_NT_RE = re.compile(r"\s+(n't\b)", flags=re.IGNORECASE)
_STANDALONE_I_RE = re.compile(r"\bi(?=(?:['\u2019](?:m|ve|ll|d))?\b)")

_BAD_MARKERS = (
    "<unk>", "[unk]", "(unk)", "<inaudible>", "[inaudible]", "unintelligible",
    "ignore_time_segment", "***", "[foreign]", "crosstalk",
)
_GIGA_PUNCT_MAP = {
    "<COMMA>": ",",
    "<PERIOD>": ".",
    "<QUESTIONMARK>": "?",
    "<EXCLAMATIONPOINT>": "!",
    "<SIL>": " ",
    "<MUSIC>": " ",
    "<NOISE>": " ",
    "<OTHER>": " ",
}
_TRAILING_FRAG_WORDS = {
    "a", "an", "the", "and", "or", "but", "to", "of", "in", "on", "for", "with", "at", "by", "from", "that", "which",
}

RESERVED_DEV_SHARD_BASENAMES = frozenset(
    {
        "train-00023-of-00215.parquet",
        "train-00010-of-00011-b36976c446bc2ee8.parquet",
    }
)


def wav_sha1(wav: np.ndarray) -> str:
    q = np.round(wav[: min(len(wav), 32000)] * 1000.0).astype(np.int16)
    return hashlib.sha1(q.tobytes()).hexdigest()


def clean_raw_transcript(text: str) -> str:
    t = str(text or "")
    for k, v in _GIGA_PUNCT_MAP.items():
        t = t.replace(k, v)
    t = re.sub(r"<[^>]+>", " ", t)
    return " ".join(t.split()).strip()


def normalize_for_wer(text: str) -> str:
    return _EN_NORM(clean_raw_transcript(text)).strip()


def build_or_load_train_truecase_lexicon(cache_path: str, sources: Optional[dict] = None) -> Dict[str, str]:
    cp = Path(cache_path)
    if cp.exists():
        return json.loads(cp.read_text())
    return {}


def _apply_truecase_tokens(text: str, lexicon: Dict[str, str]) -> str:
    out_words = []
    cap_next = True
    for raw_w in text.split():
        m = re.match(r"^([^a-zA-Z0-9']*)([a-zA-Z0-9'.-]+?)([^a-zA-Z0-9']*)$", raw_w)
        if not m:
            out_words.append(raw_w)
            if any(p in raw_w for p in ".?!"):
                cap_next = True
            continue
        lead, core, trail = m.group(1), m.group(2), m.group(3)
        low_core = core.lower()
        if low_core in lexicon:
            cased = lexicon[low_core]
        elif low_core.endswith("'s") and low_core[:-2] in lexicon:
            cased = lexicon[low_core[:-2]] + "'s"
        elif low_core == "i" or low_core.startswith(("i'", "i\u2019")):
            cased = "I" + core[1:]
        else:
            cased = low_core

        if cap_next and cased and cased[0].islower():
            cased = cased[0].upper() + cased[1:]
        cap_next = any(p in trail for p in ".?!")
        out_words.append(f"{lead}{cased}{trail}")
    return " ".join(out_words)


def format_truecase_clean_target(raw_text: str, domain: str, lexicon: Dict[str, str]) -> Optional[str]:
    if not raw_text:
        return None
    s_raw = str(raw_text)
    if any(b in s_raw.lower() for b in _BAD_MARKERS):
        return None

    t = s_raw
    has_giga_punct = any(k in t for k in ("<COMMA>", "<PERIOD>", "<QUESTIONMARK>", "<EXCLAMATIONPOINT>"))
    for k, v in _GIGA_PUNCT_MAP.items():
        t = t.replace(k, v)
    t = re.sub(r"<[^>]+>", " ", t)
    t = _MOSES_NT_RE.sub(r"\1", t)
    t = _MOSES_APOS_RE.sub(r"\1", t)

    norm_orig = normalize_for_wer(t)
    if not norm_orig:
        return None

    t_nofill = _FILLER_RE.sub("", t)
    t_nofill = re.sub(r"\s+([,.;:?!])", r"\1", t_nofill)
    t_nofill = re.sub(r",\s*,+", ",", t_nofill)
    t_nofill = re.sub(r"(^|[.?!]\s*),\s*", r"\1", t_nofill)
    t_nofill = " ".join(t_nofill.split()).strip(" ,;:-")
    if normalize_for_wer(t_nofill) == norm_orig and t_nofill:
        t = t_nofill

    if domain in ("spgi", "earnings22", "vox"):
        cand = t[0].upper() + t[1:] if (t and t[0].islower() and len(t) > 2) else t
    else:
        s = _STANDALONE_I_RE.sub("I", t.lower())
        s = re.sub(r"\s+([,.;:?!])", r"\1", s)
        cand = _apply_truecase_tokens(s, lexicon)
        if cand and cand[-1] not in ".?!,;:":
            last_w = re.sub(r"[^a-zA-Z']", "", cand.split()[-1]).lower()
            if (not has_giga_punct) and (last_w not in _TRAILING_FRAG_WORDS) and len(cand.split()) >= 4:
                cand = cand + "."

    if normalize_for_wer(cand) != norm_orig:
        return None
    return cand


def project_gt_onto_model_manifold(gt_text: str, model_hyp: str) -> Tuple[str, float]:
    norm_gt_words = normalize_for_wer(gt_text).split()
    if not norm_gt_words:
        return gt_text, -1.0
    if not model_hyp or not model_hyp.strip():
        return gt_text, 1.0 if len(norm_gt_words) <= 4 else -1.0

    norm_hyp_words = normalize_for_wer(model_hyp).split()
    if norm_hyp_words == norm_gt_words:
        return model_hyp.strip(), 0.0

    n, m = len(norm_gt_words), len(norm_hyp_words)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        ri = norm_gt_words[i - 1]
        for j in range(1, m + 1):
            tmp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ri == norm_hyp_words[j - 1] else 1))
            prev = tmp
    utt_wer = float(dp[m]) / float(max(1, n))
    if utt_wer <= 1e-6:
        return model_hyp.strip(), 0.0
    if utt_wer > 0.34 and dp[m] >= 3:
        return gt_text, -1.0

    ref_surf = gt_text.split()
    hyp_surf = model_hyp.strip().split()
    ref_keys = [normalize_for_wer(w) for w in ref_surf]
    hyp_keys = [normalize_for_wer(w) for w in hyp_surf]

    sm = difflib.SequenceMatcher(None, ref_keys, hyp_keys, autojunk=False)
    merged: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            merged.extend(hyp_surf[j1:j2])
        elif tag in ("replace", "delete"):
            seg = list(ref_surf[i1:i2])
            if seg and tag == "replace" and j2 > j1:
                last_h = hyp_surf[j2 - 1]
                if last_h and last_h[-1] in ",.;:?!" and seg[-1][-1] not in ",.;:?!":
                    seg[-1] = seg[-1] + last_h[-1]
            merged.extend(seg)

    cand = " ".join(merged).strip()
    if cand and cand[0].islower() and model_hyp[0].isupper():
        cand = cand[0].upper() + cand[1:]

    if not cand or normalize_for_wer(cand).split() != norm_gt_words:
        return gt_text, utt_wer
    return cand, utt_wer


DEV_PUBLIC_7_KEYS = [
    "ami_cleaned",
    "earnings22_cleaned_aa_chunked",
    "gigaspeech_cleaned",
    "spgispeech",
    "urgent2024",
    "monsoon_en_in",
    "voxpopuli_cleaned_aa",
]
DEV_PUBLIC_10_KEYS = DEV_PUBLIC_7_KEYS + [
    "urgent2024_clean",
    "librispeech_test_clean",
    "librispeech_test_other",
]
