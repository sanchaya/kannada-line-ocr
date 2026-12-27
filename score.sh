#!/usr/bin/env bash
# Score ckpt/last.pt and Tesseract (best kan model) on the same 16 test pages. Writes score.json.
set -euo pipefail
cd "$(dirname "$0")"
TESS=()
command -v tesseract >/dev/null && TESS=(--tesseract kan --tessdata data/tessdata) || echo "tesseract not installed: scoring the model only (Mac: brew install tesseract)"
.venv/bin/python evaluate.py --data data/mile --ckpt "${CKPT:-ckpt/last.pt}" ${TESS[@]+"${TESS[@]}"} --groups "${FONTS:-fonts/karnata,fonts/modern,fonts/open,fonts/dynasty:1,fonts/extra/nudi:4,fonts/extra/praja:3,fonts/extra/kuvempu-praja:1}" --corpus data/corpus/texts --out "${OUT:-score.json}"
