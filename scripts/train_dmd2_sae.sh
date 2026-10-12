#!/usr/bin/env bash
# OSVE inversion encoder, DMD2 SD1.5 + JourneyDB, recon + SAE (paper setting).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PYTHON" train_inversion_encoder.py \
  --dataset journeyDB \
  --batch_size "${BATCH_SIZE:-16}" \
  --timestep 999 \
  --update_scheme full_finetune \
  --lr "${LR:-1e-5}" \
  --iter "${ITER:-100000}" \
  --loss_recon \
  --loss_sae \
  --token_perturbation_lambda "${SAE_LAMBDA:-0.1}" \
  --save_freq 1000 --img_freq 1000 --print_freq 100 \
  "$@"
