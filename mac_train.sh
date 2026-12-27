#!/usr/bin/env bash
# Train on this Mac alongside GitHub Actions. Starts from the shared model (release "model"), trains on the
# Mac's GPU with its own random lines, scores, and uploads the result as mac.pt to the release "mac".
# The next Actions run averages it with its own checkpoint (merge.py) and keeps whichever reads best.
# Usage: ./mac_train.sh [MINUTES]      Needs: setup.sh once, `brew install gh node` and `gh auth login` once.
set -euo pipefail
cd "$(dirname "$0")"
MIN=${1:-120}
REPO=${REPO:-sanchaya/kannada-line-ocr}
mkdir -p mac
curl -fsSL -o mac/model.pt "https://github.com/$REPO/releases/download/model/last.pt"
# Keep training our own checkpoint while the shared model hasn't moved on since we started it; otherwise start again from it.
if [ -f mac/last.pt ] && .venv/bin/python -c "
import sys, torch
m = torch.load('mac/model.pt', map_location='cpu', weights_only=False)
c = torch.load('mac/last.pt', map_location='cpu', weights_only=False)
sys.exit(0 if c.get('base') == m['step'] else 1)"; then
  echo "Continuing this Mac's checkpoint."; BRANCH=1
else
  echo "Starting from the shared model."; cp mac/model.pt mac/last.pt; BRANCH=
fi
CKPT=mac/last.pt SEED=$RANDOM$RANDOM BRANCH=$BRANCH OUT=mac/score.json bash train.sh "$MIN"
cp mac/last.pt mac/mac.pt
gh release view mac -R "$REPO" >/dev/null 2>&1 || gh release create mac -R "$REPO" --title "Mac training" --notes "Checkpoint trained on a Mac, merged into the model release by the next Actions run."
gh release upload mac -R "$REPO" mac/mac.pt mac/score.json --clobber
echo "Uploaded mac.pt. Start the Actions workflow (minutes 0 to only merge and score) to fold it into the shared model."
