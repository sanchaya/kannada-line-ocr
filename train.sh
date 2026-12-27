#!/usr/bin/env bash
# Train for N minutes (default 60), resuming from ckpt/last.pt if it exists, then score on the test pages.
# Usage: ./train.sh [MINUTES] [FONT_FOLDERS]     e.g. ./train.sh 120 fonts/karnata,fonts/modern
set -euo pipefail
cd "$(dirname "$0")"
MIN=${1:-60}
FONTS=${2:-fonts/karnata,fonts/modern,fonts/open}
if [ "$(uname)" = Darwin ]; then
  BATCH=${BATCH:-64}; WORKERS=${WORKERS:-6}   # Apple silicon: GPU trains, CPU cores draw the lines
else
  BATCH=${BATCH:-32}; WORKERS=${WORKERS:-1}
fi
.venv/bin/python train.py --corpus data/corpus/texts --fonts "$FONTS" --minutes "$MIN" --ckpt ckpt/last.pt --batch "$BATCH" --workers "$WORKERS"
./score.sh
