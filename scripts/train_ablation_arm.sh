#!/usr/bin/env bash
# One arm of the SAE ablation. Everything is fixed to the SHIPPED baseline recipe
# (update_layers ver3, batch 6, lr 1e-5, no grad clipping, bf16) so that the
# recon-only arm doubles as a reproduction check against 49000_unet.pt.
#
#   ARM=recon  GPU=0 ./scripts/train_ablation_arm.sh
#   ARM=sae    GPU=1 ./scripts/train_ablation_arm.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

ARM="${ARM:?set ARM=recon|sae}"
UPDATE_LAYERS="${UPDATE_LAYERS:-ver3}"
GPU="${GPU:-0}"
ITER="${ITER:-15000}"
BATCH_SIZE="${BATCH_SIZE:-6}"        # matches the shipped B_6 checkpoint
TAG="${TAG:-$(date +%Y%m%d_%H%M)}"
OUT="outputs/abl_${ARM}_${UPDATE_LAYERS}_${TAG}"

EXTRA=()
case "$ARM" in
  recon) ;;                                                   # L_recon only
  sae)   EXTRA=(--loss_sae --token_perturbation_lambda 0.1) ;;
  *) echo "ARM must be recon or sae" >&2; exit 1 ;;
esac

mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES="$GPU" setsid nohup "$PYTHON" -u train_inversion_encoder.py \
  --dataset journeyDB \
  --batch_size "$BATCH_SIZE" \
  --timestep 999 \
  --update_scheme full_finetune \
  --update_layers "$UPDATE_LAYERS" \
  --lr 1e-5 \
  --dtype "${DTYPE:-bf16}" \
  --iter "$ITER" \
  --loss_recon "${EXTRA[@]}" \
  --seed 0 \
  --save_freq "${SAVE_FREQ:-2500}" --img_freq "${IMG_FREQ:-2500}" \
  --print_freq "${PRINT_FREQ:-100}" \
  --output_dir "$OUT" < /dev/null > "$OUT/train.log" 2>&1 &
echo "launched ARM=$ARM on GPU $GPU -> $OUT (pid $!)"
