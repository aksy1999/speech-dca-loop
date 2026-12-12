#!/usr/bin/env bash
# Train and evaluate Speech DCA + Uncertainty-Gated Encoder Looping across any or all of the 8 models.
set -euo pipefail

TARGET_MODEL="${1:-all}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

GPUS="${CUDA_VISIBLE_DEVICES:-0}"
IFS=',' read -r -a GPU_ARR <<< "$GPUS"
NPROC="${#GPU_ARR[@]}"

run_one() {
  local key="$1"
  local arch="$2"
  local base_id="$3"
  echo "=== Training & Evaluating DCA + Looping on: $key ($base_id) ==="
  torchrun --standalone --nproc_per_node="$NPROC" -m paper_release.models.train_v3_transfer \
    --arch "$arch" \
    --base_model_id "$base_id" \
    --ablation_modes full_cdr_ppc \
    --run_tag "repro_${key}" \
    --eval_76k_after_train
}

case "$TARGET_MODEL" in
  whisper_turbo)  run_one "whisper_turbo"  "whisper"     "openai/whisper-large-v3-turbo" ;;
  distil_whisper) run_one "distil_whisper" "whisper"     "distil-whisper/distil-large-v3.5" ;;
  parakeet)       run_one "parakeet"       "parakeet"    "nvidia/parakeet-tdt-0.6b-v3" ;;
  qwen06b)        run_one "qwen06b"        "qwen_asr"    "Qwen/Qwen3-ASR-0.6B-hf" ;;
  musci2b)        run_one "musci2b"        "qwen_asr"    "Musci-research/Musci-ASR-qwen-1019-hf" ;;
  stageai)        run_one "stageai"        "whisper"     "TheStageAI/thewhisper-large-v3-turbo" ;;
  oruk2b)         run_one "oruk2b"         "qwen_asr"    "oruk/oruk-fourier-2b" ;;
  cohere2)        torchrun --standalone --nproc_per_node="$NPROC" -m paper_release.models.cohere_v9_hollow_biloop ;;
  all)
    for m in whisper_turbo distil_whisper parakeet qwen06b musci2b stageai oruk2b cohere2; do
      bash "$0" "$m"
    done
    ;;
  *)
    echo "Usage: bash paper_release/train_unified_dca_loop.sh [all|whisper_turbo|distil_whisper|parakeet|qwen06b|musci2b|stageai|oruk2b|cohere2]"
    exit 1
    ;;
esac
