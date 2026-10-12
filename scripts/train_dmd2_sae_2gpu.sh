#!/usr/bin/env bash
# OSVE inversion encoder on 2x H200 (DDP), DMD2 SD1.5 + JourneyDB, recon + SAE.
#
# --batch_size is PER RANK: 3 x 2 GPUs = global batch 6, matching the shipped
# B_6 checkpoint. DDP gradient averaging over 2 ranks of 3 is mathematically the
# same as one rank of 6, so this is a pure ~1.8x speedup, not a recipe change.
#
#   ./scripts/train_dmd2_sae_2gpu.sh                       # defaults below
#   ITER=20000 BATCH_SIZE=12 ./scripts/train_dmd2_sae_2gpu.sh
#   GPUS=0,1 EXP=my_run ./scripts/train_dmd2_sae_2gpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

GPUS="${GPUS:-0,1}"
NPROC="${NPROC:-$(awk -F',' '{print NF}' <<< "$GPUS")}"

export CUDA_VISIBLE_DEVICES="$GPUS"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false

exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
  train_inversion_encoder.py \
  --dataset journeyDB \
  --batch_size "${BATCH_SIZE:-3}" \
  --timestep 999 \
  --update_scheme full_finetune \
  --update_layers "${UPDATE_LAYERS:-ver1}" \
  --dtype "${DTYPE:-fp32}" \
  --lr "${LR:-1e-5}" \
  --iter "${ITER:-200000}" \
  --loss_recon \
  --loss_sae \
  --token_perturbation_lambda "${SAE_LAMBDA:-0.1}" \
  --grad_norm "${GRAD_NORM:-0}" \
  --save_freq "${SAVE_FREQ:-10000}" \
  --img_freq "${IMG_FREQ:-10000}" \
  --print_freq "${PRINT_FREQ:-500}" \
  ${EXP:+--exp "$EXP"} \
  ${OUTPUT_DIR:+--output_dir "$OUTPUT_DIR"} \
  "$@"
