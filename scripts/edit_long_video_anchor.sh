#!/usr/bin/env bash
# Long-video path: sliding window + global anchor frame.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PYTHON" edit_video.py \
  --video "${VIDEO:?set VIDEO=/path/to/video.mp4}" \
  --source_prompt "${SOURCE:?set SOURCE=...}" \
  --target_prompt "${TARGET:?set TARGET=...}" \
  --mode sliding --grid_cols "${GRID_COLS:-9}" --stride "${STRIDE:-5}" \
  --max_frames "${MAX_FRAMES:-90}" --use_anchor --anchor_strategy "${ANCHOR:-pixel-m}" \
  --output_dir "${OUTPUT_DIR:-outputs/long_anchor}" "$@"
