#!/usr/bin/env bash
# Gradio demo.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
exec "$PYTHON" demo_app.py --device "${DEVICE:-cuda:0}" --port "${PORT:-7862}" "$@"
