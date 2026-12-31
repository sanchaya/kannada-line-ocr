# Training guide

How the Kannada line OCR model is trained, step by step: on GitHub Actions, on a Mac, or on any computer with a CPU.
For what the model is, see the [model card](MODEL.md). For the story of how it was built, see [WRITEUP.md](../WRITEUP.md).

## In short

- Training never stops for long: each run picks up the last saved model, trains for a set time, scores it and saves it again.
- The model learns from **lines drawn from fonts** (classical Kannada text, set in 66 font files, then roughened to look
  like old print), mixed with **real scanned lines** whose text has been checked: a fifth of each batch since round 4.
  The real lines so far are MILE-IISc's Sanskrit, Tulu and Konkani scans; SOK pages join once they are proofread.
- Every run is scored on the same **16 MILE-IISc test pages**, next to Tesseract's best Kannada model, so any change shows
  up as a number.

## 1. Three ways to train

### On GitHub Actions (free, nothing to install)

1. Open the repo's **Actions** tab, pick **Train Kannada line OCR**, press **Run workflow**.
2. Choose:
   - **minutes**: how long to train. A job may run 6 hours, so keep this at 330 or less. `0` only merges the Mac's model and scores.
   - **fonts**: which font folders to draw from (the default is the full set, see section 3).
   - **arch**: `lstm` (the model on the test page) or `transformer` (trialled on Dec 28: 2.87%, behind the LSTM).
   - **start**: a checkpoint file in the repo to start from instead of the release's (for example `seeds/lstm-r4r5.pt`).
   - **fresh**: start a new model instead of carrying on from the last one. Leave it off.
3. When it ends, the release **model** (or **model-transformer**) holds the new `last.pt`, its `score.json` and
   `history.csv`, a line for every run. The release notes show the score against Tesseract.

The `lstm` and `transformer` runs keep separate releases, so both can run at once. Two runs of the same kind wait for
each other, so they never overwrite each other's work.

Commands, if you use the GitHub CLI:

```
gh workflow run train.yml -R sanchaya/kannada-line-ocr -f minutes=320
gh workflow run train.yml -R sanchaya/kannada-line-ocr -f minutes=320 -f arch=transformer
```

### On a Mac with Apple silicon (faster, uses the Mac's GPU)

Once:

```
brew install libraqm gh node tesseract
git clone https://github.com/sanchaya/kannada-line-ocr && cd kannada-line-ocr
./setup.sh
gh auth login
```

Each time (here for 2 hours):

```
./mac_train.sh 120
```

It downloads the shared model from the release **model**, trains on the Mac's GPU with its own random lines, scores it,
and uploads it as `mac.pt` to the release **mac**. The next Actions run merges it in (section 2).

### On any computer (Linux, Mac or Windows with WSL)

```
./setup.sh             # Python packages, training text, test pages, Tesseract's model, the letter model
./fetch_fonts.sh       # Nudi and Praja fonts (needs node; skip it to train without them)
./train.sh 60          # train 60 minutes, carrying on from ckpt/last.pt if it is there, then score
./score.sh             # score again without training
```

Settings you can change with environment variables: `BATCH` (32 on a CPU, 64 on a Mac), `WORKERS` (processes that draw
lines), `CKPT` (where the model is saved), `ARCH` (`lstm` or `transformer`, for a new model only).

To start from the latest shared model instead of from nothing:

```
mkdir -p ckpt && curl -fL -o ckpt/last.pt https://github.com/sanchaya/kannada-line-ocr/releases/download/model/last.pt
```

## 2. How runs carry on, and how the Mac and Actions are merged

- A checkpoint (`last.pt`) holds the network's weights, the optimiser's state, the step count, the lines seen, the
  character set, the fonts, the architecture and its **base**: the shared model it grew from. It is saved every 10
  minutes and at the end, written to a temporary file first so a stopped run never leaves a broken one.
- Each Actions run downloads the release's `last.pt`, trains, scores and uploads it again.
- When a Mac and Actions both train from the same shared model, `merge.py` averages their weights (a "model soup"),
  scores the average and each of the two on the test pages, and keeps whichever reads best. Checkpoints that grew from
  different bases are not averaged, since that gives nonsense. Only the LSTM is merged; the Mac kit trains the LSTM.
- Each Mac run is given its own random seed, so it draws different lines from Actions.
- At the end of each run the workflow also averages the new checkpoint with the one the run started from, and keeps
  the better of the end, the start and the average. Rounds 3, 5 and 6 each read better averaged than alone
  (round 6: 2.28% alone, 2.08% averaged; round 7: 2.09% alone, 1.93% averaged; round 8: 1.91% averaged).

## 3. The training data

### Drawn lines (most of the training)

`synth.py` draws each line on the fly, so the data never runs out and never repeats:

1. **Text:** a run of 1 to 8 words from [Sanchaya's classical-kannada texts](https://github.com/sanchaya/classical-kannada)
   (CC BY-SA 4.0), sometimes with numbers, dates or punctuation put in. Paragraphs that share text with the test pages
   are removed first (`holdout.py`), so the model never learns the test text.
2. **Font:** picked from the font folders, each folder by its weight (`FOLDER:WEIGHT`; the default weight is its number
   of fonts):

   | folder | fonts | why |
   |---|---|---|
   | `fonts/karnata` | 6 Karnata revival fonts (Kittel, Bandipur, GTN, German and Wesleyan Mission Press) | 19th-century mission-press type |
   | `fonts/modern` | Noto Sans and Serif (regular and bold), Lohit, Gubbi, Navilu | modern print |
   | `fonts/open` | 16 more open font files, Sampige, Benne, Kaveri, Nanni and Devama included | more styles |
   | `fonts/dynasty:1` | Kadamba, Chalukya, Hoysala, Ganga | a small share of old letterforms |
   | `fonts/extra/nudi:4`, `praja:3`, `kuvempu-praja:1` | 21 Nudi, 8 Praja and 4 Kuvempu Praja files | widely used DTP fonts |

   Nudi and Praja come from Sanchaya's font collection when training starts (`fetch_fonts.sh`). Praja and Kuvempu
   Praja are pre-Unicode fonts, so the text is converted to their byte encoding with the tables of Sanchaya's font
   converter before drawing. For the few fonts that draw some conjuncts wrongly, lines with those conjuncts are skipped.
3. **Size and spacing:** 28 to 56 pixels, word gaps of 1 to 4 spaces (as in justified print), and a loose margin half
   the time (as real line crops have). Since round 5, 12% of Kannada lines are letter-spaced (as in headings and
   stretched lines in narrow columns), labelled without the extra spaces.
4. **Old-print look** (`degrade()`), each with its own chance: thicker or thinner ink, a slight tilt, a wavy baseline,
   worn type, blur, the other side of the leaf showing through, grey paper and uneven tone, noise and speckle, a
   low-resolution or black-and-white scan, and JPEG.
5. The line is scaled to 40 pixels high, and its label keeps single spaces.

`make_samples.py` writes a sample of each font, the ones shown on the test page.

### Real scanned lines (a fifth of each batch)

- **MILE-IISc scans** (Apache 2.0): `fetch_scans.sh` fetches their Sanskrit, Tulu and Konkani sets in Kannada script,
  keeps every fifth page out for testing, and writes the line images and their checked text from the other pages to
  `data/real-scans` (2,786 lines).
- **Proofread lines:** the [proofreading page](https://sanchaya.github.io/kannada-line-ocr/proofread.html) (**Save for
  training**) and the test page (**Download corrections**) save each checked line image with its right text. Upload the
  file to `corrections/` on GitHub and the corrections workflow turns it into training lines in `real/` (none yet). This
  is how SOK's pages get into training. By hand:

  ```
  .venv/bin/python corrections.py page1-corrections.json page2-corrections.json --out real
  ```

  `train.sh` mixes in `data/real-scans` and `real/` whenever they are there. 30% of the real lines are roughened a little too.
- **Kept out:** the 16 MILE test pages and the rest of MILE's main Kannada set are never trained on, and the test
  pages' text is removed from the training text (`holdout.py`). The pages of the [SOK test set](TESTSET.md) are kept out the same way
  (`testset.py check` and `testset.py holdout`).

## 4. Settings

| setting | value |
|---|---|
| optimiser | AdamW, learning rate 0.0005, weight decay 0.0001 |
| batch | 32 lines on a CPU, 64 on a Mac |
| loss | CTC (computed on the CPU, also on a Mac, which has no CTC kernel) |
| gradient clipping | 5 |
| real lines | 20% of each batch (`--real-share`) |
| run length | 320 minutes on Actions, about 14,000 steps (450,000 lines) per run |
| saved | every 10 minutes and at the end |

## 5. How it is scored

- **Test set:** 16 pages (477 lines) of the [MILE-IISc Kannada OCR benchmark](https://github.com/MILE-IISc/Kannada-OCR-test-images-with-ground-truth),
  listed in `pages.txt`, used only for scoring. Each line is cut out with MILE's own line box, so the score measures
  reading, not line finding.
- **Measure:** character error rate (CER): the edits needed to turn the reading into the right text, divided by the
  length of the right text. Lower is better. Text is normalised first (NFC, no zero-width joiners, `|` read as `।`).
- **Two readings:** greedy (the likeliest character each time) and with the letter model (section 3 of the model card).
- **Tesseract:** the same lines are read with Tesseract's best Kannada model (`tessdata_best/kan`), for comparison.
- **Per font folder:** the score on freshly drawn lines of each folder shows which typefaces the model still finds hard.
- **Whole pages:** `read_page.py` reads full pages with the same line finder as the test page; on the 14 fully
  transcribed test pages it scores page CER too.
- Extra scoring sets: the MILE Sanskrit, Tulu and Konkani test pages, and 234 other pages of MILE's main set (which has
  no licence, so it is used only for scoring).

## 6. Adding to it

- **A font:** put an open-licence `.ttf` or `.otf` in a folder under `fonts/` (with its licence in `fonts/open/licenses`)
  and add the folder to `--fonts`. Check its lines with `python synth.py data/corpus/texts fonts/yourfolder` (writes
  samples to `out/samples`). Fonts that draw conjuncts wrongly need a rule in `SKIP` in `synth.py`.
- **Text:** add UTF-8 `.txt` files to the training text folder (`data/corpus/texts`), and rebuild the letter model with
  `python lm.py build data/corpus/texts data/lm.json`. Run `holdout.py` again so no test text slips in.
- **Proofread pages:** one image and one text file per page, with the same name, one line of text per printed line.
  Pages with line boxes in MILE's XML form go through `corrections.py --pages`; other pages first need line boxes,
  which `read_page.py --boxes` gives.
- **A new architecture:** add it to `CRNN` in `train.py` with the same input and output shapes. The self-check at the
  bottom of `train.py` tests both.

## 7. Putting a model on the test page

```
gh release download model -R sanchaya/kannada-line-ocr --pattern last.pt --pattern score.json --dir ckpt
.venv/bin/python export_onnx.py ckpt/last.pt ckpt/score.json
```

This writes `docs/model/model.onnx`, the 8-bit `model-int8.onnx` the page loads, `model.json` (characters and scores)
and `lm.json` (the letter model). It checks that ONNX reads like PyTorch before writing. Give the round a name in
`model.json` and push.

## 8. When something goes wrong

| problem | fix |
|---|---|
| `Pillow cannot shape Kannada` | `brew install libraqm`, then `.venv/bin/python -m pip install --force-reinstall --no-binary pillow pillow` |
| `charset changed; start a new checkpoint` | fixed on Dec 28, 2026: `git pull` and run again. The character list is now written out in `synth.py`, the same on every Python; a checkpoint with another list is matched to it character by character |
| `node not found: training without Nudi and Praja` | install node (`brew install node`) and run `./fetch_fonts.sh` |
| `tesseract not installed` | `brew install tesseract` or `sudo apt install tesseract-ocr`; only the comparison needs it |
| a run stops at 6 hours | that is GitHub's limit; the last save is at most 10 minutes old and the next run carries on |
| the Mac's model wasn't merged | it grew from an older shared model; run `./mac_train.sh` again so it starts from the new one |
| the score got worse | the release keeps only the last model, but `history.csv` shows each run; `merge.py` can pick the better of two checkpoints |
