#!/usr/bin/env bash
# Portable Multi-GPU Paired Utterance-Level Bootstrap (76,443 Utterances, All 8 Models)
# + Multi-Seed Retraining Reproduction Runner
set -euo pipefail
ulimit -s unlimited || true

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}"
export SPEECH_DCA_DATA_DIR="${SPEECH_DCA_DATA_DIR:-$ROOT_DIR/data_cache}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

NPROC="$(echo "$CUDA_VISIBLE_DEVICES" | awk -F',' '{print NF}')"
PY="${PYTHON_BIN:-python3}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs/sig_and_3seed}"
mkdir -p "$LOG_DIR"

echo "[PHASE 1] Running ${NPROC}-GPU Distributed Utterance-Level Paired Bootstrap Across All 8 Models..."
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -m torch.distributed.run --nproc_per_node="$NPROC" --master_port=29671 \
  paper_release/eval/compute_statistical_significance.py --models all \
  2>&1 | tee "$LOG_DIR/01_dist_sig_8models.log"

echo "[PHASE 2] Optional Multi-Seed Retraining Sweep (Seeds 101, 202, 303)..."
for SD in 101 202 303; do
  OMP_NUM_THREADS=8 $PY -m torch.distributed.run --nproc_per_node="$NPROC" --master_port=29672 \
    paper_release/models/train_v3_transfer.py \
    --arch whisper \
    --base_model_id distil-whisper/distil-large-v3.5 \
    --model_slug "distil35_v11_s${SD}" \
    --ablation_modes full_cdr_ppc \
    --corpus_mode v2_clean_80k \
    --base_enc_lora_layers 8 \
    --max_enc_loops 2 \
    --max_dec_loops 1 \
    --backbone_lr 6.0e-6 \
    --l2sp_wd 0.12 \
    --dca_lr 9.0e-4 \
    --lora_lr 5.5e-4 \
    --denoise_weight 0.0 \
    --ctc_weight 0.25 \
    --clarity_tau 0.30 \
    --ema_decay 0.990 \
    --steps 400 \
    --eval_every 200 \
    --global_batch_size 96 \
    --micro_batch_size 16 \
    --eval_batch_size 96 \
    --eval_loops 1,2 \
    --seed "${SD}" \
    --eval_full_openasr 2>&1 | tee "$LOG_DIR/02_distil35_s${SD}.log"
done
