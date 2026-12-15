#!/usr/bin/env bash
# Unified Single-Model DCA + Uncertainty-Gated Encoder Looping Reproduction Suite
# Supports training & evaluating any single model, all 8 models, matched 4-row ablations, or 3-seed retraining significance.
set -euo pipefail

TARGET_MODE="${1:-all}"
SEED="${SEED:-101}"
STEPS="${STEPS:-400}"
EVAL_EVERY="${EVAL_EVERY:-200}"
CORPUS_MODE="${CORPUS_MODE:-v2_clean_80k}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

GPUS="${CUDA_VISIBLE_DEVICES:-0}"
IFS=',' read -r -a GPU_ARR <<< "$GPUS"
NPROC="${#GPU_ARR[@]}"

run_general() {
  local slug="$1"
  local arch="$2"
  local base_id="$3"
  local modes="$4"
  local eval_bs="$5"
  torchrun --standalone --nproc_per_node="$NPROC" -m paper_release.models.train_v3_transfer \
    --arch "$arch" \
    --base_model_id "$base_id" \
    --model_slug "$slug" \
    --ablation_modes "$modes" \
    --corpus_mode "$CORPUS_MODE" \
    --base_enc_lora_layers 16 \
    --max_enc_loops 2 \
    --max_dec_loops 1 \
    --backbone_lr 0.0 \
    --dca_lr 9.0e-4 \
    --lora_lr 5.2e-4 \
    --denoise_weight 1.15 \
    --ctc_weight 0.25 \
    --clarity_tau 0.28 \
    --steps "$STEPS" \
    --eval_every "$EVAL_EVERY" \
    --global_batch_size 96 \
    --micro_batch_size 8 \
    --eval_batch_size "$eval_bs" \
    --eval_loops 1,2 \
    --seed "$SEED" \
    --eval_full_openasr
}

run_domain_tuned() {
  local slug="$1"
  local arch="$2"
  local base_id="$3"
  local mbs="$4"
  local gbs="$5"
  local eval_bs="$6"
  torchrun --standalone --nproc_per_node="$NPROC" -m paper_release.models.train_v3_transfer \
    --arch "$arch" \
    --base_model_id "$base_id" \
    --model_slug "$slug" \
    --ablation_modes full_cdr_ppc \
    --corpus_mode "$CORPUS_MODE" \
    --base_enc_lora_layers 8 \
    --max_enc_loops 2 \
    --max_dec_loops 1 \
    --backbone_lr 5.0e-6 \
    --l2sp_wd 0.12 \
    --clean_teacher_id self \
    --clean_kd_weight 0.45 \
    --gt_ce_weight 1.0 \
    --dca_lr 4.5e-4 \
    --lora_lr 2.5e-4 \
    --denoise_weight 1.20 \
    --ctc_weight 0.22 \
    --clarity_tau 0.40 \
    --ema_decay 0.990 \
    --steps 350 \
    --eval_every 175 \
    --global_batch_size "$gbs" \
    --micro_batch_size "$mbs" \
    --eval_batch_size "$eval_bs" \
    --eval_loops 1,2 \
    --seed "$SEED" \
    --eval_full_openasr
}

case "$TARGET_MODE" in
  whisper_turbo)  run_general      "whisper_turbo_v11_s${SEED}" "whisper"      "openai/whisper-large-v3-turbo"        "full_cdr_ppc" 80 ;;
  distil_whisper) run_general      "distil35_v11_s${SEED}"      "whisper"      "distil-whisper/distil-large-v3.5"     "full_cdr_ppc" 80 ;;
  parakeet)       run_general      "parakeet06b_v11_s${SEED}"   "parakeet_tdt" "nvidia/parakeet-tdt-0.6b-v3"          "full_cdr_ppc" 96 ;;
  qwen06b)        run_domain_tuned "qwen06b_v11_s${SEED}"       "qwen_asr"     "Qwen/Qwen3-ASR-0.6B-hf"               8 96 64 ;;
  musci2b)        run_domain_tuned "musci2b_v11_s${SEED}"       "qwen_asr"     "Musci-research/Musci-ASR-qwen-1019-hf" 6 90 48 ;;
  stageai)        run_domain_tuned "stageai_v11_s${SEED}"       "whisper"      "TheStageAI/thewhisper-large-v3-turbo" 8 96 80 ;;
  oruk2b)         run_domain_tuned "oruk2b_v11_s${SEED}"        "qwen_asr"     "oruk/oruk-fourier-2b"                 6 90 48 ;;
  cohere2)
    torchrun --standalone --nproc_per_node="$NPROC" -m paper_release.models.train_cohere_v5_dca_loop \
      --base_model_id CohereLabs/cohere-transcribe-2.0 \
      --run_tag "v11_s${SEED}" \
      --ablation_modes full_hd_dca_loop \
      --steps "$STEPS" \
      --eval_every "$EVAL_EVERY" \
      --global_batch_size 96 \
      --micro_batch_size 8 \
      --eval_batch_size 80 \
      --max_enc_loops 2 \
      --max_dec_loops 1 \
      --eval_full_openasr
    ;;
  ablations)
    run_general "parakeet06b_v11_abl_s${SEED}"   "parakeet_tdt" "nvidia/parakeet-tdt-0.6b-v3"   "data_only,vanilla_dca_loop,cdr_dca_only,full_cdr_ppc" 96
    run_general "whisper_turbo_v11_abl_s${SEED}" "whisper"      "openai/whisper-large-v3-turbo" "data_only,vanilla_dca_loop,cdr_dca_only,full_cdr_ppc" 80
    torchrun --standalone --nproc_per_node="$NPROC" -m paper_release.models.train_cohere_v5_dca_loop \
      --base_model_id CohereLabs/cohere-transcribe-2.0 \
      --run_tag "v11_abl_s${SEED}" \
      --ablation_modes data_only,vanilla_dca_loop,hd_dca_only,full_hd_dca_loop \
      --steps "$STEPS" \
      --eval_every "$EVAL_EVERY" \
      --global_batch_size 96 \
      --micro_batch_size 8 \
      --eval_batch_size 80 \
      --max_enc_loops 2 \
      --max_dec_loops 1 \
      --eval_full_openasr
    ;;
  multiseed)
    for sd in 101 202 303; do
      SEED="$sd" bash "$0" stageai
      SEED="$sd" bash "$0" oruk2b
      SEED="$sd" bash "$0" parakeet
      SEED="$sd" bash "$0" whisper_turbo
    done
    ;;
  all)
    for m in whisper_turbo distil_whisper parakeet qwen06b musci2b stageai oruk2b cohere2; do
      bash "$0" "$m"
    done
    ;;
  *)
    echo "Usage: bash paper_release/train_unified_dca_loop.sh [all|ablations|multiseed|whisper_turbo|distil_whisper|parakeet|qwen06b|musci2b|stageai|oruk2b|cohere2]"
    exit 1
    ;;
esac
