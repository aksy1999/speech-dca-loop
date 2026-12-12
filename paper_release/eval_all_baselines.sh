#!/usr/bin/env bash
# Evaluate all 8 open-source Base models on Dev-10 and all 10 OpenASR Public Test Sets (76,443 utterances).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

GPUS="${CUDA_VISIBLE_DEVICES:-0}"
IFS=',' read -r -a GPU_ARR <<< "$GPUS"
NPROC="${#GPU_ARR[@]}"

echo "[Baselines] Running matched-batch evaluation across $NPROC GPU(s) ($GPUS)..."

MODELS=(
  "whisper_turbo:whisper:openai/whisper-large-v3-turbo:80"
  "distil_whisper:whisper:distil-whisper/distil-large-v3.5:80"
  "parakeet_tdt:parakeet_tdt_hf:nvidia/parakeet-tdt-0.6b-v3:96"
  "qwen06b:qwen_asr:Qwen/Qwen3-ASR-0.6B-hf:64"
  "musci2b:qwen_asr:Musci-research/Musci-ASR-qwen-1019-hf:48"
  "stageai:whisper:TheStageAI/thewhisper-large-v3-turbo:80"
  "oruk2b:qwen_asr:oruk/oruk-fourier-2b:48"
  "cohere2:cohere:CohereLabs/cohere-transcribe-2.0:80"
)

for entry in "${MODELS[@]}"; do
  IFS=':' read -r NAME ARCH TARGET BS <<< "$entry"
  echo "=== Evaluating Base Model: $NAME ($TARGET) ==="
  torchrun --standalone --nproc_per_node="$NPROC" -m paper_release.eval.eval_all_unified_benchmarks \
    --arch "$ARCH" \
    --mode stock \
    --target "$TARGET" \
    --batch_size "$BS" \
    --eval_openasr_76443 \
    --out_json "results/repro_base_${NAME}.json"
done
