#!/usr/bin/env bash
# Score ckpt/last.pt and Tesseract (best kan model) on the same 16 test pages. Writes score.json.
set -euo pipefail
cd "$(dirname "$0")"
TESS=()
command -v tesseract >/dev/null && TESS=(--tesseract kan --tessdata data/tessdata) || echo "tesseract not installed: scoring the model only (Mac: brew install tesseract)"
.venv/bin/python evaluate.py --data data/mile --ckpt ckpt/last.pt ${TESS[@]+"${TESS[@]}"} --out score.json
