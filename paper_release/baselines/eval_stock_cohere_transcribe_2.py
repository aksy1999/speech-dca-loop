"""Official 76,443-Utterance OpenASR v1.18.0 Stock Baseline for `CohereLabs/cohere-transcribe-2.0`
(`paper_release/baselines/eval_stock_cohere_transcribe_2.py`).
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
from typing import List

_LRK = os.environ.get("LOCAL_RANK", "0")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/dev/shm/cursor_inductor_r{_LRK}"
os.environ["TRITON_CACHE_DIR"] = f"/dev/shm/cursor_triton_r{_LRK}"
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

torch.set_num_threads(1)
torch.backends.mkldnn.enabled = False
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "pydeps", ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from paper_release.eval.evaluate_openasr_pdf_table import evaluate_full_openasr_v2
from paper_release.models.train_v3_transfer import CACHE_DIR, RESULTS_DIR


class StockCohereWrapper(torch.nn.Module):
    def __init__(self, model, processor, language: str | None = "en", transcript_mode: str = "verbatim") -> None:
        super().__init__()
        self.model = model
        self.processor = processor
        self.language = language
        self.transcript_mode = transcript_mode
        self._n_params = sum(p.numel() for p in model.parameters())

    def active_param_count(self, num_loops: int = 1) -> int:
        return self._n_params

    @torch.inference_mode()
    def transcribe(self, wav_list: List[np.ndarray], device: torch.device, num_loops: int = 1) -> List[str]:
        if not wav_list:
            return []
        inputs = self.processor.apply_transcription_request(
            wav_list,
            language=self.language,
            transcript_mode=self.transcript_mode,
            sampling_rate=16000,
        )
        chunk_idx = inputs.pop("audio_chunk_index")
        max_sec = max(len(w) for w in wav_list) / 16000.0
        max_new = min(384, max(36, int(max_sec * 6.5) + 28))

        feats = inputs["input_features"].to(device=device, dtype=torch.bfloat16, non_blocking=True)
        amask = inputs["attention_mask"].to(device=device, non_blocking=True)
        dec_ids = inputs["decoder_input_ids"].to(device=device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = self.model.generate(
                input_features=feats,
                attention_mask=amask,
                decoder_input_ids=dec_ids,
                max_new_tokens=max_new,
                num_beams=1,
                do_sample=False,
            )
        decoded = self.processor.decode(gen, skip_special_tokens=True, audio_chunk_index=chunk_idx)
        if isinstance(decoded, str):
            return [decoded.strip()]
        return [t.strip() for t in decoded]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", type=str, default="CohereLabs/cohere-transcribe-2.0")
    ap.add_argument("--out_json", type=str, default=str(RESULTS_DIR / "stock_cohere_transcribe_2_openasr_v1_18.json"))
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=60))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    tok_p = Path.home() / ".cache" / "huggingface" / "token"
    hf_token = tok_p.read_text().strip() if tok_p.exists() else None

    proc = None
    mod = None
    for _rk in range(world_size):
        if rank == _rk:
            proc = AutoProcessor.from_pretrained(args.model_id, cache_dir=CACHE_DIR, token=hf_token)
            mod = AutoModelForSpeechSeq2Seq.from_pretrained(
                args.model_id, dtype=torch.bfloat16, attn_implementation="sdpa", cache_dir=CACHE_DIR, token=hf_token
            ).to(device).eval()
        if world_size > 1:
            dist.barrier(device_ids=[device.index])
    assert proc is not None and mod is not None

    if rank == 0:
        print("=== [1/2] STOCK COHERE-TRANSCRIBE-2.0 OFFICIAL 76,443 EVAL (verbatim / en) ===", flush=True)
    wrap_verb = StockCohereWrapper(mod, proc, language="en", transcript_mode="verbatim")
    res_verb = evaluate_full_openasr_v2(wrap_verb, device, rank, world_size, loop_list=[1], batch_size=64)

    if rank == 0:
        print("=== [2/2] STOCK COHERE-TRANSCRIBE-2.0 OFFICIAL 76,443 EVAL (clean / en) ===", flush=True)
    wrap_clean = StockCohereWrapper(mod, proc, language="en", transcript_mode="clean")
    res_clean = evaluate_full_openasr_v2(wrap_clean, device, rank, world_size, loop_list=[1], batch_size=64)

    if rank == 0:
        out = {
            "model_id": args.model_id,
            "total_params": wrap_verb.active_param_count(1),
            "openasr_public_76443": {
                "verbatim_en": res_verb["1_1"],
                "clean_en": res_clean["1_1"],
            },
        }
        Path(args.out_json).write_text(json.dumps(out, indent=2))

    if world_size > 1:
        dist.barrier(device_ids=[device.index])
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
