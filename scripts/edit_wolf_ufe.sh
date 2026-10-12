#!/usr/bin/env bash
# Smoke test / example: wolf -> tiger, sliding-window UFE, 40 frames.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PYTHON" edit_video.py \
  --video examples/wolf.mp4 \
  --source_prompt "wolf" \
  --target_prompt ${TARGETS:-tiger cheetah} \
  --mode "${MODE:-sliding}" \
  --grid_cols "${GRID_COLS:-7}" --stride "${STRIDE:-5}" \
  --max_frames "${MAX_FRAMES:-40}" \
  --batch_size "${BATCH_SIZE:-8}" \
  --save_source --save_reconstruction \
  --output_dir "${OUTPUT_DIR:-outputs/wolf_ufe}" \
  "$@"
