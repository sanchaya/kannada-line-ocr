#!/usr/bin/env bash
# Download IIIT-INDIC-HW-WORDS-Kannada (IIIT Hyderabad, NLTM OCR, CC BY 4.0) to data/handwriting and write each split's lines.tsv.
# https://ilocr.iiit.ac.in/dataset/19/  The data stays out of this repo; only models trained on it are published, with credit.
set -euo pipefail
cd "$(dirname "$0")"
BASE=https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/kannada/IIIT-INDIC-HW-WORDS-Kannada
mkdir -p data/handwriting
for s in train val test; do
  [ -d data/handwriting/$s ] && continue
  curl -sfL --retry 3 -o data/handwriting/$s.zip "$BASE/$s.zip"
  mkdir -p data/handwriting/$s && unzip -q data/handwriting/$s.zip -d data/handwriting/$s && rm data/handwriting/$s.zip
done
.venv/bin/python handwriting.py prepare data/handwriting/train data/handwriting/val data/handwriting/test
