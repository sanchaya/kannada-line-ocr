# Handwriting: teaching the line model to read handwritten Kannada

The print reader on the [test page](https://sanchaya.github.io/kannada-line-ocr/) learned only from printed fonts and
scanned print. This page is about a second copy of the same small model, fine-tuned on real handwritten Kannada, so
that it can read handwriting too. It covers where the handwriting comes from and under what licence, how the model
is trained on it, how it is scored, what the scores mean, its limits, and what we could collect to make it better.

| | |
|---|---|
| Model | the same 2.2-million-parameter CRNN line reader as the [model card](MODEL.md), started from the print model |
| Handwriting it learned from | IIIT-INDIC-HW-WORDS-Kannada: 73,517 handwritten word images by 11 writers (IIIT Hyderabad, CC BY 4.0) |
| Print it keeps reading | drawn print lines and real scanned lines, mixed into every batch |
| Trained on | GitHub Actions' free CPU runners, workflow `handwriting.yml`, release `model-handwriting` |
| Scored on | 3,000 held-out words of the set's own test split, and the 16 MILE-IISc print test pages |
| Scores | 1.72% of characters wrong and 88% of words exactly right on 3,000 held-out words (Tesseract 68.66%); print 2.49% |

## Is there open Kannada handwriting data?

Very little. We looked for handwritten Kannada words or lines that come with text and an open licence, because
nothing without a licence can go into this public project. This is what we found (December 2026):

| Source | What it is | Licence | Used? |
|---|---|---|---|
| [IIIT-INDIC-HW-WORDS-Kannada](https://ilocr.iiit.ac.in/dataset/19/) (IIIT Hyderabad, NLTM OCR / Bhashini) | 102,999 handwritten word images with text; 11 writers; train 73,517, validation 13,752, test 15,730 | CC BY 4.0, stated on its page | **Yes** |
| [IHTR 2022 competition](https://cvit.iiit.ac.in/ihtr2022/dataset.html) | the same kind of Kannada words, shared for the competition | "for this competition only" | No |
| [Kannada-MNIST](https://zenodo.org/records/3359691) | handwritten digits 0 to 9 only | CC BY-SA 4.0 | No: digits only, no letters or words |
| Chars74K and Kaggle "Kannada characters" sets | single handwritten letters | unclear | No |
| GitHub repositories named "Kannada handwriting recognition" | code; data, where there is any, comes without a licence | mostly none | No |
| A Benchmark Kannada Handwritten Document Dataset (Alaei, Nagabhushan and others) | whole handwritten pages | not openly published | No |

So one set is usable, and it is a good one: real people writing ordinary Kannada words on paper, scanned at 600 dpi.

**How we use it without republishing it.** The images are never stored in this repo. `fetch_handwriting.sh`
downloads them from IIIT Hyderabad's own server on the training computer each time, trains, and throws them away.
Only the trained model is published, with credit to the set as CC BY 4.0 asks:

> Santhoshini Gongidi and C. V. Jawahar, *IIIT-INDIC-HW-WORDS: A Dataset for Indic Handwritten Text Recognition*,
> ICDAR 2021. Kannada data from the NLTM OCR project, IIIT Hyderabad, https://ilocr.iiit.ac.in/dataset/19/ (CC BY 4.0).

## How it is trained

The handwriting model is the print model, trained further. Nothing in the network changes: same size, same
characters, same output. Only what it sees during training changes.

1. **Start from the print model.** The first run downloads the newest print checkpoint (release `model`). Later runs
   resume from the last handwriting checkpoint (release `model-handwriting`), unless the run is started with *fresh*.
2. **Prepare the words.** `handwriting.py prepare` reads each split's label file (image name, a tab, the word),
   normalises the text the same way as print (`synth.norm`), and drops words with letters the model has no output for.
3. **Pad and shrink.** Word crops are cut tight to the ink, while the model learned on lines with paper around them.
   Each word gets 8 pixels of its own paper colour on every side and is kept 64 pixels high, so 73,000 words fit in
   the runner's memory. The model then scales it to 40 pixels high, exactly as it does print.
4. **Mix handwriting with print.** `train_handwriting.py` is `train.py` with one change: real lines are read through
   `handwriting.load`. By default 60% of each batch is a handwritten word (or one of the real scanned print lines),
   and 40% is a print line drawn from Sanchaya's fonts and texts. Without the print share a fine-tuned model quickly
   forgets print; with it, one model can read both.
5. **Light roughening.** About a third of the handwritten words also get the same scan wear as print training
   (blur, skew, noise, JPEG), so the model does not learn the set's clean 600 dpi scans too exactly.
6. **Score and publish.** After training, the workflow scores the model on held-out words and on print, and uploads
   the checkpoint, the scores and a history of all runs to the release `model-handwriting`.

One run is 300 minutes on a free 4-core runner. To start one: *Actions → Train handwriting reader → Run workflow*.
The inputs are the minutes, the handwritten share, and *fresh* (start again from the print model).

On your own computer (after `setup.sh`):

```
bash fetch_handwriting.sh                      # about 10 minutes; data/handwriting/{train,val,test}
cp ckpt/last.pt ckpt/handwriting.pt            # start from the print model
.venv/bin/python train_handwriting.py --corpus data/corpus/texts --ckpt ckpt/handwriting.pt \
    --real data/handwriting/train,data/real-scans --real-share 0.6 --minutes 120
.venv/bin/python handwriting.py score --ckpt ckpt/handwriting.pt --split data/handwriting/test --tesseract kan --tessdata data/tessdata
.venv/bin/python read_line.py --ckpt ckpt/handwriting.pt my-word.png
```

## How it is scored

- **Handwriting:** 3,000 words taken from the set's test split by a fixed random draw (the same words every run),
  never seen in training. Two numbers: the **character error rate** (edits needed to turn the reading into the truth,
  divided by the length of the truth) and **words right** (the share read exactly). Tesseract's best Kannada model
  reads the same words, as a comparison.
- **Print:** the same 16 MILE-IISc test pages as the print model, to check that print reading did not get worse.

## Scores

First run (Dec 28, 2026; run 52332984306, 300 minutes, 18,846 steps on top of the print model, handwritten share 0.6).
3,000 held-out handwritten words from the test split:

| | characters wrong | words read exactly right |
|---|---|---|
| Print model before fine-tuning (rounds 4 and 5 averaged) | 53.28% | 4.2% |
| **Handwriting model** | **1.72%** | **88.17%** |
| Handwriting model with the letter model | 1.74% | 88.5% |
| Tesseract, best Kannada model | 68.66% | 2.57% |

Print, on the 16 MILE-IISc test pages: the handwriting model gets 2.49% of characters wrong, against 2.11% for the
print model on the test page and 4.75% for Tesseract. So one model now reads both, and it still reads print better
than Tesseract, but the print model stays the default for printed pages.

What these numbers say:

- **Before fine-tuning, handwriting was out of reach.** The print model got half the letters wrong and Tesseract
  two thirds. Neither had seen handwriting.
- **After one run, about 9 words in 10 are read exactly**, and about 1 letter in 60 is wrong. The paper that
  published the set reports 1.03% for its own, larger model, so ours is close for a 2.2-million-parameter CPU model.
- **The letter model does not help** (1.74% against 1.72%), so the handwriting model is published without it.
- These are scores on the set's own 11 writers; read the limits below before expecting them on other people's writing.

Every run adds a row to `history.csv` in the release
[`model-handwriting`](https://github.com/sanchaya/kannada-line-ocr/releases/tag/model-handwriting), with the scores.

## Try it

Open the [test page with the handwriting model](https://sanchaya.github.io/kannada-line-ocr/try.html?model=model-handwriting).
It reads in your browser like the print model (2.3 MB, 8-bit). For one handwritten word or line, choose
**Single line**; whole handwritten pages need the line finder to cope with sloping lines, which it may not.
The files are in `docs/model-handwriting/`, made with
`OUT=docs/model-handwriting python export_onnx.py last.pt score-print.json score-handwriting.json`.

## Limits: what the score does and does not tell you

- **Eleven writers.** All 103,000 words come from 11 people. The set's paper does not say that the test words are by
  other writers, and its own best model reaches 1% character error on them, which suggests the same writers are in
  both. So the test score says how well the model reads *these* hands. A new person's writing will read worse.
- **Words, not lines or pages.** It learned single words. A handwritten line works if it is cut out on its own; whole
  handwritten pages need a line finder that copes with uneven, sloping lines, which the page reader does not have yet.
- **Neat writing on white paper.** The words were written for the collection, in a marked space, and scanned flat.
  Old letters, notebooks, manuscripts on palm leaf or paper, cursive scrawl and phone photos are all harder.
- **Modern vocabulary.** The set's words are everyday modern Kannada (11,766 different words in training), so old
  spellings and letters that modern writing no longer uses get little handwritten practice.

## What we could collect to do better

The biggest gain would come from more writers, not more words from the same writers. Some ways to get there:

1. **Kaibaraha Sanchaya.** People write Kannada in Sanchaya's handwriting tool with a stylus, finger or touchpad,
   and correct what it recognises. If the tool kept each corrected word's strokes (with the writer's consent and an
   open licence on the collection), every stroke sequence could be drawn as an image in several pen widths and ink
   colours and paired with its text: training data from many more hands than eleven.
2. **A writing form.** A printed A4 sheet with 40 words in boxes, a QR code saying which words they are, and a
   phone photo or scan. Volunteers at a library, college or literature festival could fill hundreds in a day.
   The words can be chosen from the corpus so that every letter and conjunct gets written.
3. **Proofread real handwriting.** Handwritten letters, registers and manuscripts in Servants Of Knowledge scans can be
   cut into lines on the [proofread page](https://sanchaya.github.io/kannada-line-ocr/proofread.html); every checked
   line goes into training the same way proofread print lines do.
4. **A new-writer test set.** A few hundred lines from people who are not in any training data, kept apart for scoring
   only, would give an honest number for "someone new's handwriting".

## Files

| File | What it does |
|---|---|
| `fetch_handwriting.sh` | downloads the three splits from IIIT Hyderabad and writes each split's `lines.tsv` |
| `handwriting.py` | `prepare` (label files to `lines.tsv`), `load` (padded, shrunk words for training), `score` |
| `train_handwriting.py` | `train.py` with handwritten words as the real lines |
| `.github/workflows/handwriting.yml` | the training run on GitHub Actions; publishes to release `model-handwriting` |
