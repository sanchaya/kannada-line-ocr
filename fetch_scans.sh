#!/usr/bin/env bash
# Real scanned lines for training: MILE-IISc's pages in Kannada script with checked text and line boxes (Apache-2.0).
# Every 5th page of each set is kept out as its test pages (data/scans/NAME/test.txt); the rest become lines in data/real-scans.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/scans
for name in SanskritPagesUsingKannadaScript TuluDocuments KonkaniDocumentsInKannadaScript; do
  d=data/scans/$name
  [ -d "$d/images" ] || git clone -q --depth 1 "https://github.com/MILE-IISc/$name" "$d"
  ls "$d/images" | sed 's/\.[^.]*$//' | sort > "$d/all.txt"
  awk 'NR%5==0' "$d/all.txt" > "$d/test.txt"
  awk 'NR%5' "$d/all.txt" > "$d/train.txt"
  .venv/bin/python corrections.py --pages "$d" "$d/train.txt" --out data/real-scans
done
