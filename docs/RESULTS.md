# Results

Every score so far, newest first, with its date. Character error rate (CER) is the share of characters read wrong:
lower is better. The [model card](MODEL.md) explains the model; the [training guide](TRAINING.md) shows how to
score a model yourself.

## Printed pages: the 16 MILE-IISc test pages

The main test: 477 lines on 16 pages of the
[MILE-IISc Kannada OCR benchmark](https://github.com/MILE-IISc/kannada-ocr-test-images-with-ground-truth), never used
for training. The benchmark's other 234 pages are never trained on either. What the model does train on: lines drawn
from 66 font files and, since round 4, real scanned lines from MILE-IISc's Sanskrit, Tulu and Konkani sets (every fifth
page kept out and scored below) and any proofread lines saved to the repository. No SOK pages are in training yet;
the [SOK test set](TESTSET.md) will score both engines on SOK's own pages once 40 of its pages are proofread.

| reader | CER | with the letter model | scored |
|---|---|---|---|
| **This model, round 8 averaged with its start** | **1.91%** | 2.08% | Dec 31, 2026 |
| Round 6 averaged with its start | 2.08% | 2.21% | Dec 28, 2026 |
| Rounds 4 and 5 averaged | 2.11% | 2.34% | Dec 28, 2026 |
| This model, round 4 (real scanned lines mixed in) | 2.29% | 2.49% | Dec 28, 2026 |
| This model, round 5 alone (letter-spaced words added) | 2.49% | 2.54% | Dec 28, 2026 |
| This model, transformer | 2.87% | 2.80% | Dec 28, 2026 |
| This model, rounds 2 and 3 averaged | 3.61% | 3.08% | Dec 28, 2026 |
| This model, round 3 alone | 4.34% | 4.02% | Dec 28, 2026 |
| This model, round 2 | 4.27% | 3.50% | Dec 27, 2026 |
| Tesseract 5, best Kannada model | 4.75% | | Dec 27, 2026 |
| EasyOCR | 7.0% | | Dec 27, 2026 |
| This model, round 1 (50 minutes on one computer) | 11.1% | | Dec 27, 2026 |
| Glyph matching against fonts (8 pages) | 19.1% | | Dec 27, 2026 |
| IndicPhotoOCR | 41% | | Dec 27, 2026 |

![Scores on the 16 test pages](how/scores.svg)

## Other printed sets

The model on the test page (round 6 averaged with its start), scored on Dec 28, 2026, with round 2 for comparison.
Sanskrit, Tulu and Konkani use only the pages kept out of training.

| test set | lines | this model | with the letter model | round 2 | Tesseract |
|---|---|---|---|---|---|
| the 16 test pages read whole, line finder included (the 14 fully transcribed; 2.34% on all 16) | 14 pages | **1.80%** | | 4.6% | 5.6% |
| 234 other pages of MILE's main Kannada set | 7,795 | **2.02%** | 2.16% | 5.42% | 3.93% |
| Sanskrit in Kannada script | 155 | **1.44%** | 1.59% | 7.22% | 6.41% |
| Tulu | 345 | **0.72%** | 1.45% | 2.84% | 2.52% |
| Konkani | 196 | **1.85%** | 2.55% | 5.13% | 6.14% |

The model is now ahead of Tesseract on all five, including the 234 pages from 32 books it never saw. With round 2,
Tesseract was still ahead on those 234 pages: the 16 test pages flattered the model then. A 30-minute trial on
Dec 28 that mixed in real scanned lines took the 16 pages to 2.51%, Sanskrit to 3.27%, Tulu to 1.47% and Konkani to
3.39%, ahead of Tesseract on all four. Rounds 4 to 6 train on those lines.

## Handwriting

The handwriting copy of the model (release `model-handwriting`, on the test page with `?model=model-handwriting`),
fine-tuned on IIIT Hyderabad's handwritten Kannada words (CC BY 4.0), scored on Dec 28, 2026 on 3,000 held-out
handwritten words. Details in [Handwriting](HANDWRITING.md).

| reader | CER | words read exactly right |
|---|---|---|
| **Handwriting model** | **1.72%** | **88.17%** |
| Print model before fine-tuning (rounds 4 and 5 averaged) | 53.28% | 4.2% |
| Tesseract, best Kannada model | 68.66% | 2.57% |

On the 16 printed test pages the handwriting model gets 2.49%, so the print model stays the default for print.

## SOK test set

A test set from Servants Of Knowledge's own books is being built: about 50 pages across eras, kinds of book and
languages, checked by hand and never used for training. Every GitHub Actions training run checks that none of its pages or text has
reached the training lines. Its score is published once 40 pages are checked. See the
[SOK test set page](https://sanchaya.github.io/kannada-line-ocr/testset.html).

## Inscriptions and palm leaves

The experimental inscription model on the [inscriptions page](https://sanchaya.github.io/kannada-line-ocr/inscriptions.html),
scored on Dec 28, 2026. Spaces are ignored. Most of these tests are drawn lines, not real photos; real photos with
checked readings are still being gathered.

| test | inscription model | print model | Tesseract |
|---|---|---|---|
| 90 drawn Halmidi lines (stone, leaf, rubbing), restored | **29.6%** | 49.4% | 60.1% |
| the same, not restored | 53.2% | 57.9% | 61.1% |
| published Halmidi hand copy, 15 lines, restored | 81.9% | 90.6% | 89.3% |
| photo of the Halmidi stone, restored | 87.0% | 84.4% | 91.3% |

Real stones and leaves are still mostly read wrong. The full notes are in [HERITAGE.md](../HERITAGE.md).

## Training runs

Each run on GitHub Actions trains for up to 320 minutes on a free computer and carries on from the run before.

| run | network | finished | steps | lines seen | CER on the 16 pages |
|---|---|---|---|---|---|
| round 1 | LSTM | Dec 27, 2026 | | | 11.1% |
| round 2 | LSTM | Dec 27, 2026 | 13,964 | 446,848 | 4.27% |
| round 3 (9 more open fonts, resumed round 2) | LSTM | Dec 28, 2026 | 25,540 | 817,280 | 4.34% |
| rounds 2 and 3 averaged (`merge.py`) | LSTM | Dec 28, 2026 | | | 3.61% |
| round 4 (real scanned lines mixed in, starts from the average) | LSTM | Dec 28, 2026 | 38,292 | 1,225,344 | **2.29%** |
| transformer, first short run | transformer | Dec 28, 2026 | 1,745 | 55,840 | 9.18% |
| transformer, full run | transformer | Dec 28, 2026 | 12,490 | 399,680 | 2.87% |
| round 5 (letter-spaced words added, resumes round 4) | LSTM | Dec 28, 2026 | 45,343 | 1,450,976 | 2.49% |
| rounds 4 and 5 averaged | LSTM | Dec 28, 2026 | 45,343 | 1,450,976 | 2.11% |
| round 6 alone | LSTM | Dec 28, 2026 | 57,694 | 1,846,208 | 2.28% |
| round 6 averaged with its start | LSTM | Dec 28, 2026 | 57,694 | 1,846,208 | 2.08% |
| round 7 alone | LSTM | Dec 29, 2026 | 70,849 | 2,267,168 | 2.09% |
| round 7 averaged with its start | LSTM | Dec 29, 2026 | 70,849 | 2,267,168 | 1.93% |
| round 8 averaged with its start, now on the test page (SOK book lines added) | LSTM | Dec 31, 2026 | 79,309 | 2,537,888 | **1.91%** |

The live runs are on the repo's [Actions page](https://github.com/sanchaya/kannada-line-ocr/actions).
