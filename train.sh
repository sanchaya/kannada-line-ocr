#!/usr/bin/env bash
# Train for N minutes (default 60), resuming from ckpt/last.pt if it exists, then score on the test pages.
# Usage: ./train.sh [MINUTES] [FONT_FOLDERS]     e.g. ./train.sh 120 fonts/karnata,fonts/modern
set -euo pipefail
cd "$(dirname "$0")"
MIN=${1:-60}
FONTS=${2:-fonts/karnata,fonts/modern,fonts/open,fonts/dynasty:1,fonts/extra/nudi:4,fonts/extra/praja:3,fonts/extra/kuvempu-praja:1}
# Nudi and Praja come from Sanchaya's font collection at training time (needs node)
[ -d fonts/extra ] || { command -v node >/dev/null && ./fetch_fonts.sh || echo "node not found: training without Nudi and Praja"; }
if [ "$(uname)" = Darwin ]; then
  BATCH=${BATCH:-64}; WORKERS=${WORKERS:-6}   # Apple silicon: GPU trains, CPU cores draw the lines
else
  BATCH=${BATCH:-32}; WORKERS=${WORKERS:-1}
fi
CKPT=${CKPT:-ckpt/last.pt}
# MINUTES 0 only scores; SEED and BRANCH are set by mac_train.sh; ARCH (lstm or transformer) applies to a new checkpoint only
# Real lines are mixed in: MILE-IISc scans (fetch_scans.sh, data/real-scans) and lines corrected on the test page (real/)
[ -d data/scans ] || ./fetch_scans.sh || echo "could not fetch the scanned lines: training without them"
REAL=$(for d in data/real-scans real; do [ -s $d/lines.tsv ] && echo $d; done | paste -sd, - || true)
# SOK book lines (sok_lines.py; the train workflow fetches them) get their own smaller share
SOK=$([ -s data/sok-lines/lines.tsv ] && echo data/sok-lines || true)
[ "$MIN" = 0 ] || .venv/bin/python train.py --corpus data/corpus/texts --fonts "$FONTS" --minutes "$MIN" --ckpt "$CKPT" --batch "$BATCH" --workers "$WORKERS" ${SEED:+--seed "$SEED"} ${BRANCH:+--branch} ${REAL:+--real "$REAL"} ${SOK:+--sok "$SOK"} ${ARCH:+--arch "$ARCH"}
FONTS="$FONTS" CKPT="$CKPT" ./score.sh
