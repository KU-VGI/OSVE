#!/usr/bin/env bash
# A/B two inversion encoders on the same clip + prompts, then score both.
#
#   CKPT_A=/path/a.pt CKPT_B=/path/b.pt LABEL_A=recon LABEL_B=sae \
#     ./scripts/eval_ab_encoders.sh
#
# CKPT_A / CKPT_B default to the shipped recon-only encoder ("default" = whatever
# osve/config.py resolves).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

CKPT_A="${CKPT_A:-default}"; LABEL_A="${LABEL_A:-A}"
CKPT_B="${CKPT_B:?set CKPT_B=/path/to/encoder.pt}"; LABEL_B="${LABEL_B:-B}"
VIDEO="${VIDEO:-examples/wolf.mp4}"
SOURCE="${SOURCE:-wolf}"
TARGETS="${TARGETS:-a tiger|a cheetah|a husky dog}"
MAX_FRAMES="${MAX_FRAMES:-20}"
OUT="${OUT:-outputs/ab_$(date +%Y%m%d_%H%M%S)}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"

IFS='|' read -r -a TARGET_ARR <<< "$TARGETS"

run_one() {  # $1 = ckpt, $2 = label
  local arg=()
  [ "$1" != "default" ] && arg=(--encoder_ckpt "$1")
  CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" edit_video.py \
    --video "$VIDEO" --source_prompt "$SOURCE" \
    --target_prompt "${TARGET_ARR[@]}" \
    --mode "${MODE:-sliding}" --grid_cols "${GRID_COLS:-7}" --stride "${STRIDE:-5}" \
    --max_frames "$MAX_FRAMES" --save_reconstruction --save_source \
    "${arg[@]}" --output_dir "$OUT/$2" --quiet
}

run_one "$CKPT_A" "$LABEL_A"
run_one "$CKPT_B" "$LABEL_B"

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" evaluate.py \
  --run_dir "$OUT/$LABEL_A" --run_dir "$OUT/$LABEL_B" \
  --label "$LABEL_A" --label "$LABEL_B"
