#!/usr/bin/env bash
# Ablation: reconstruction loss only (this is what the shipped 49k encoder used).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PYTHON" train_inversion_encoder.py \
  --dataset journeyDB --batch_size "${BATCH_SIZE:-6}" --timestep 999 \
  --update_scheme full_finetune --lr "${LR:-1e-5}" --iter "${ITER:-100000}" \
  --loss_recon --save_freq 1000 --print_freq 100 "$@"
