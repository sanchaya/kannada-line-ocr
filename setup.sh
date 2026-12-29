#!/usr/bin/env bash
# One-time setup: Python environment, Kannada text corpus, test pages, Tesseract's best Kannada model.
# Works on macOS (Apple silicon) and Linux. Needs python3 (3.10 or newer), git and curl.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python -c "from PIL import features; assert features.check('raqm'), 'Pillow cannot shape Kannada: on a Mac run  brew install libraqm  then  .venv/bin/python -m pip install --force-reinstall --no-binary pillow pillow'"
mkdir -p data
# Training text: classical Kannada texts from Sanchaya (CC BY-SA 4.0)
if [ ! -d data/corpus/texts ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/sanchaya/classical-kannada data/corpus
  git -C data/corpus sparse-checkout set texts
fi
# Test pages: 16 pages of the MILE-IISc Kannada OCR benchmark (used for scoring only, never for training)
if [ ! -d data/mile/images ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/MILE-IISc/Kannada-OCR-test-images-with-ground-truth data/mile
  git -C data/mile sparse-checkout set --no-cone $(for p in $(cat pages.txt); do echo "/images/$p.tif /groundtruth/$p.xml"; done)
fi
# Keep the test pages' text out of the training text (two test pages are classical works that are also in the corpus)
.venv/bin/python holdout.py data/corpus/texts data/mile
# ...and the checked SOK test pages' text too (docs/TESTSET.md)
.venv/bin/python testset.py holdout data/corpus/texts
# The letter model that helps read each line (beam search), from the same text
[ -s data/lm.json ] || .venv/bin/python lm.py build data/corpus/texts data/lm.json
# Tesseract's best Kannada model, for the comparison score
mkdir -p data/tessdata
[ -s data/tessdata/kan.traineddata ] || curl -sfL -o data/tessdata/kan.traineddata https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/kan.traineddata
.venv/bin/python -c "import torch; print('PyTorch', torch.__version__, '| Mac GPU (MPS):', torch.backends.mps.is_available(), '| CUDA:', torch.cuda.is_available())"
echo "Setup done."
