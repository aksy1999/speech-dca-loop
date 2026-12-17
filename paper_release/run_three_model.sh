#!/usr/bin/env bash
# One seed, one optimization trajectory for each requested community checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Set one free GPU explicitly}"
[[ $CUDA_VISIBLE_DEVICES != *,* ]] || { echo "Use a single GPU per process" >&2; exit 2; }
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$PWD:$PWD/pydeps:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$PWD/hf_cache}"
PY="${PYTHON:-python3}"
model="${1:?stageai, musci or oruk}"
tag="routes_${model}_s3830"
case "$model" in
    stageai)
        args=(--arch whisper --base_model_id TheStageAI/thewhisper-large-v3-turbo
              --init_v3 checkpoints/best_v3_stageai_all_dca_s101_full_cdr_ppc.pt
              --micro_batch_size 8 --steps 360 --eval_every 120 --dca_lr 0.0012)
        ;;
    musci)
        args=(--arch qwen_asr --base_model_id Musci-research/Musci-ASR-qwen-1019-hf
              --init_v3 checkpoints/best_v3_musci2b_all_dca_s101_full_cdr_ppc.pt
              --micro_batch_size 4 --steps 360 --eval_every 120 --dca_lr 0.0012)
        ;;
    oruk)
        args=(--arch qwen_asr --base_model_id oruk/oruk-fourier-2b
              --init_qwen_stage0_ckpt checkpoints/best_oruk_fourier_2b_stage0.pt
              --micro_batch_size 4 --steps 480 --eval_every 160 --dca_lr 0.0016)
        ;;
    *) echo "Unknown model: $model" >&2; exit 2 ;;
esac
if [[ ${2:-train} == train || ${2:-train} == fit ]]; then
    [[ -s results/training-index.json ]] || { echo "Run prepare_three_model first" >&2; exit 1; }
    "$PY" -m paper_release.models.train_v3_transfer "${args[@]}" \
        --model_slug "$tag" --acoustic_routes --train_index results/training-index.json \
        --protect_decoder_lm --all_layer_dca --base_enc_lora_layers 32 --lora_rank 48 \
        --seed 3830 --max_enc_loops 2 --max_dec_loops 1 --global_batch_size 24 \
        --backbone_lr 0 --lora_lr 0.00045 --ema_decay 0.96 --ctc_weight 0.08 \
        --clarity_tau 0.70 --denoise_weight 0.3 --clean_teacher_id self \
        --clean_kd_weight 0.40 --gt_ce_weight 0.60 --dev_limit 128
    if [[ ${2:-train} == fit ]]; then exit 0; fi
elif [[ $2 != evaluate ]]; then
    echo "Expected train, fit or evaluate" >&2
    exit 2
fi
"$PY" -m paper_release.eval.three_model --checkpoint "checkpoints/best_v3_${tag}_full_cdr_ppc.pt" \
    --out "results/${tag}_dev.json" --limit 128 --batch 32 --select --public7
