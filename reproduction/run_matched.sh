#!/usr/bin/env bash
# Fresh matched inference on one idle H100. Model weights must already be restored.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ ${1:-} == --help ]]; then
  echo "CUDA_VISIBLE_DEVICES=0 bash reproduction/run_matched.sh [whisper|distil|parakeet|qwen|cohere|musci|stageai|oruk|all]"
  echo "Requires a prepared cache, the MUSAN bank and all controls for the requested model."
  exit 0
fi
if [[ ! ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]]; then
  echo "Select one idle H100 by physical index with CUDA_VISIBLE_DEVICES." >&2
  exit 2
fi
export HF_HOME="${HF_HOME:-$PWD/hf_cache}"
export HF_HUB_OFFLINE=1
export SPEECH_DCA_DATA_DIR="${SPEECH_DCA_DATA_DIR:-$PWD/data_cache}"
work=${WORK:-$PWD/reproduction-output}
cache=${PUBLIC_CACHE:-$work/cache}
weights=${WEIGHTS:-$PWD/checkpoints}
models=(whisper distil parakeet qwen cohere musci stageai oruk)
case ${1:-all} in
  all) ;;
  whisper|distil|parakeet|qwen|cohere|musci|stageai|oruk) models=("$1") ;;
  *) echo "Unknown model: $1. Use --help." >&2; exit 2 ;;
esac
if [[ ! -f "$work/treble5.pt" || ! -f "$cache/ws1_r0_librispeech_test_other.pt" ]]; then
  echo "Prepare all ten public splits and $work/treble5.pt first (see README)." >&2
  exit 2
fi
python -m reproduction.matched_conditions --weights "$weights" --audio "$work/audio" \
  --libri "$cache/ws1_r0_librispeech_test_other.pt"
for model in "${models[@]}"; do
  python -m reproduction.matched_rtfx "$model" --work "$work/runs/$model" \
    --weights "$weights" --cache "$cache" --treble "$work/treble5.pt"
  python -m reproduction.matched_rtfx "$model" --work "$work/runs/$model" --score
  python -m reproduction.matched_conditions --name "$model" --out "$work/runs" \
    --weights "$weights" --audio "$work/audio"
done
if [[ ${1:-all} == all ]]; then
  python -m reproduction.matched_tables --work "$work/runs" --out "$work/fresh-tables"
fi
