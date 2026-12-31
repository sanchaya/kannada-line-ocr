# Kannada line OCR: a small trainable recognizer

A small CRNN + CTC model (about 2.2 million parameters) that reads one line of printed Kannada.
It learns mostly from synthetic lines: Kannada text drawn in 66 font files (Karnata revival, modern, open, dynasty,
Nudi and Praja), then roughened to look like old print (ink spread, blur, uneven paper, noise, skew, JPEG). Since
round 4 a fifth of each batch is a real scanned line with checked text (MILE-IISc's Sanskrit, Tulu and Konkani pages
in Kannada script, and lines proofread on the site). It trains on a Mac's GPU, on a plain CPU, or on GitHub Actions,
and each round is scored against Tesseract on the same test lines.
`train.py --arch transformer` swaps the LSTM for a small transformer of the same size; it learned faster in a
45-minute test (10.4% against 14.9%) but reached 2.87% in a full run, behind the LSTM, so the LSTM stays on the test page.

**Now (round 8, Dec 31, 2026):** 1.91% of characters wrong on the 16 MILE-IISc test pages against Tesseract's 4.75%,
and ahead of Tesseract on every other printed set too (all scores in [docs/RESULTS.md](docs/RESULTS.md)). It is reading
all of SOK's Kannada books on the Internet Archive; no SOK page is in its training yet, but proofread SOK lines join it
through `corrections/`.

Try it: [test page](https://sanchaya.github.io/kannada-line-ocr/) · [How it works](https://sanchaya.github.io/kannada-line-ocr/how.html) · full write-up in [WRITEUP.md](WRITEUP.md): idea, design, evaluations, pros, cons and what next.
[Model card](docs/MODEL.md) (what the model is, its scores, limits and licences, and whether it is AI) ·
[Results](docs/RESULTS.md) (every score, with its date) ·
[Training guide](docs/TRAINING.md) (every way to train it, step by step) ·
[Proofreading page](https://sanchaya.github.io/kannada-line-ocr/proofread.html) (check a page's lines and save them for training) ·
[Inscriptions and palm leaves](https://sanchaya.github.io/kannada-line-ocr/inscriptions.html) (an experimental reader, notes in [HERITAGE.md](HERITAGE.md)) ·
[Handwriting](docs/HANDWRITING.md) (fine-tuning it to read handwritten Kannada) ·
[Languages](docs/SPOTTING.md) (tagging each page as Kannada, Sanskrit, Tulu or Konkani, and reading it with that language's letter model and word list).

Kannada corpus: the text of every SOK book from the full read, cleaned, counted and searchable at [corpus.html](https://sanchaya.github.io/kannada-line-ocr/corpus.html); how it is made in [docs/CORPUS.md](docs/CORPUS.md) (`corpus.py`, workflow `corpus.yml`).

SOK test set: about 50 pages from SOK's own books across eras, magazines, verse and Sanskrit, Tulu and Konkani, proofread by hand and kept out of training, to score our model and Tesseract on the pages SOK scans. How it works in [docs/TESTSET.md](docs/TESTSET.md), also at [testset.html](https://sanchaya.github.io/kannada-line-ocr/testset.html) (`testset.py`, workflow `testset.yml`); proofread them at [proofread.html?test=sok](https://sanchaya.github.io/kannada-line-ocr/proofread.html?test=sok).

Typeface and date finder: guesses a page's printing era (five eras from before 1901 to 2006 on) and a year from the look of its letters; 75% of held-out SOK books get the right era, 97% within one era. It also runs on the test page, under the reading of a full page. Guide at [typeface.html](https://sanchaya.github.io/kannada-line-ocr/typeface.html), in [docs/TYPEFACE.md](docs/TYPEFACE.md) (`typeface.py`, workflow `typeface.yml`, release `typeface`).

## Results so far
| round | where | lines seen | character errors on the 16 test pages |
|---|---|---|---|
| Tesseract best `kan` | | | 4.6% (4.75% with Ubuntu's Tesseract on Actions) |
| 1 (50 minutes, Karnata + modern fonts) | 4-core CPU | 110,624 | 11.1% |
| 2 (320 minutes, Karnata + modern fonts) | GitHub Actions | 446,848 | 4.27% (3.50% with the letter model) |
| 2 and 3 averaged (9 more open fonts in round 3) | GitHub Actions | 817,280 | 3.61% (3.08% with the letter model) |
| 4 (real scanned lines mixed in, more fonts) | GitHub Actions | 1,225,344 | 2.29% |
| 4 and 5 averaged (letter-spaced words in round 5) | GitHub Actions | 1,450,976 | 2.11% |
| 6, averaged with its start | GitHub Actions | 1,846,208 | 2.08% |
| 7, averaged with its start | GitHub Actions | 2,267,168 | 1.93% |
| 8, averaged with its start, SOK book lines added (on the test page) | GitHub Actions | 2,537,888 | **1.91%** |

Whole pages read with `read_page.py` (round 6 averaged): 1.80% character errors on the 14 test pages that are fully
transcribed (2.34% on all 16), against Tesseract's 5.6% on the 14. Round 6 also gets 2.02% on 234 other MILE pages
(Tesseract 3.93%) and 1.44%, 0.72% and 1.85% on the held-out Sanskrit, Tulu and Konkani pages (Tesseract 6.41%, 2.52%, 6.14%).

The letter model (a Kannada letter 5-gram from the training text) is used by `read_page.py`, `evaluate.py` and the
test page once `setup.sh` has built `data/lm.json`; `read_page.py --greedy` reads without it. It helped round 2
(4.30% to 3.63% on the 8 pages its settings were not picked on), but since round 4 it makes things slightly worse
(round 8: 2.08% against 1.91%), so the test page reads without it by default.

Rounds 2 and 3 drew some training lines from the text of two test pages (Vaddaradhane and Sahasabhimavijaya are also
in the classical-kannada corpus). On the 436 test lines whose text was never drawn, round 2 gets 4.37%, still under
Tesseract's 4.75%. From round 4, `holdout.py` removes those paragraphs from the training text and the letter model.
The latest checkpoint is in the [model release](https://github.com/sanchaya/kannada-line-ocr/releases/tag/model);
put its `last.pt` in `ckpt/` to read with it or to train on from it.

## What it uses
- **Text:** classical Kannada texts from Sanchaya's classical-kannada repository (CC BY-SA 4.0), fetched by `setup.sh`.
- **Fonts:** `fonts/karnata` (Karnata GTN, F Kittel, Bandipur, German and Wesleyan Mission Press, from fonts.sanchaya.net),
  `fonts/modern` (Noto Sans/Serif Kannada, Lohit, Gubbi, Navilu),
  `fonts/open` (Anek, Badami, Hind Mysuru, Hubballi, Kedage, Kolar, Malige, Sakal Bharati, Tiro Kannada; OFL or GPL, from fonts.sanchaya.net, see `fonts/open/README.md`), `fonts/dynasty` (Kadamba, Chalukya, Hoysala, Ganga).
  From round 4 also Benne, Kaveri, Nanni, Sampige and Devama in `fonts/open` (lines these fonts draw wrongly are left out, see `SKIP` in `synth.py`),
  and Nudi, Praja and Kuvempu Praja, fetched from github.com/sanchaya/fonts by `fetch_fonts.sh` into `fonts/extra`.
  Each folder can take a share: `fonts/dynasty:1` gives the four dynasty fonts the weight of one font. The score lists
  each folder's error rate on drawn lines, so the dynasty fonts are scored on their own.
- **Test pages:** 16 pages of the MILE-IISc Kannada OCR benchmark (`pages.txt`), read as ground-truth line crops.
  They, and the benchmark's other 234 pages, are used only for scoring, never for training. The SOK test set
  (`docs/TESTSET.md`) is kept out of training the same way.
- **Real scanned lines (from round 4):** MILE-IISc's Sanskrit, Tulu and Konkani pages printed in Kannada script
  ([SanskritPagesUsingKannadaScript](https://github.com/MILE-IISc/SanskritPagesUsingKannadaScript),
  [TuluDocuments](https://github.com/MILE-IISc/TuluDocuments),
  [KonkaniDocumentsInKannadaScript](https://github.com/MILE-IISc/KonkaniDocumentsInKannadaScript), Apache 2.0),
  fetched by `fetch_scans.sh`. Every fifth page is kept out for testing; the rest give 2,786 lines in `data/real-scans`.
  In a 30-minute test they took errors on the 16 test pages from 3.46% to 2.51% (see WRITEUP.md).
- **Comparison:** Tesseract 5 with the `tessdata_best` Kannada model (`kan`), run on the same crops with `--psm 7`.

## Run it on a Mac (Apple silicon, uses the GPU)
1. Install the tools once: `brew install python@3.12 git tesseract libraqm`
2. Unzip this folder, open Terminal in it, and run the setup (about 5 minutes, downloads PyTorch and the data):
   ```
   PYTHON=python3.12 bash setup.sh
   ```
   The last line should say `Mac GPU (MPS): True`.
   If it stops with "Pillow cannot shape Kannada", run the command it prints, then `bash setup.sh` again.
3. Train for 60 minutes and score:
   ```
   bash train.sh 60
   ```
4. Run the same command again to keep training. It resumes from `ckpt/last.pt`, so rounds add up.
   To start over, delete the `ckpt` folder.
5. Score only: `bash score.sh` (writes `score.json`).

Train on other fonts by naming the folders: `bash train.sh 60 fonts/karnata,fonts/modern,fonts/dynasty`.
On a Mac, `train.sh` uses batch 64 and 6 workers drawing lines. If the GPU waits on the drawing
(`top` shows Python at full CPU), try `WORKERS=8 bash train.sh 60`; if memory runs short, `BATCH=32 bash train.sh 60`.

## Train on a Mac at the same time as GitHub Actions
`mac_train.sh` lets the Mac and Actions train side by side and adds up their work.
The Mac starts from the shared model in the `model` release, draws its own random lines (a different seed),
trains on its GPU, and uploads its checkpoint as `mac.pt` to a release named `mac`.
The next Actions run averages that checkpoint with its own (`merge.py`, a "model soup"), scores the average and each
input on the test pages, and carries on from whichever reads best. Averaging only works for checkpoints that grew
from the same model, so `merge.py` leaves out a Mac checkpoint that started from an older one.

Once, after the setup above: `brew install gh node`, then `gh auth login` (pick GitHub.com and sign in in the browser).
Then each time:
```
bash mac_train.sh 120
```
trains for 120 minutes and uploads. To fold it in right away, start the Actions workflow with **minutes** `0`:
it merges, scores and updates the `model` release (and the test page's model once exported).
Run `mac_train.sh` again while Actions trains: it keeps training its own checkpoint until the shared model moves on,
then starts again from the new one.

In a test here, two 5-minute CPU runs from round 2 scored 4.12% and 5.86%; their average scored 3.95%.

## Run it on Linux or another CPU machine
Same steps: `bash setup.sh`, then `bash train.sh 60`. Install `tesseract-ocr` with apt for the comparison score.
On a CPU, keep `WORKERS=1` (the default there) so the cores train rather than draw.

## Run it on GitHub Actions
The workflow `.github/workflows/train.yml` runs one round when started from the Actions tab
(**Train Kannada line OCR**, **Run workflow**). It:
1. installs Tesseract and CPU-only PyTorch, and runs `setup.sh`;
2. downloads `last.pt` from the release named `model` (or `model-transformer` when the `arch` input is `transformer`;
   the two can train at the same time), if there is one (tick **fresh** to start a new model);
3. trains for the chosen minutes (default 320; a job may run at most 6 hours), then scores;
4. uploads `last.pt`, `score.json` and `history.csv` to the `model` release, and writes the score in the run summary
   and the release notes.

Start it again to continue from where the last run stopped. Standard runners are free on public repositories;
private repositories use the account's monthly allowance ($12, about 2,000 Linux minutes on the free plan).

## Read whole pages
`.venv/bin/python read_page.py page1.png page2.tif` prints the text of each page, line by line in reading order.
It straightens the scan (up to 5°), removes frames, rules and pictures, splits two-column pages into columns,
finds the lines by their row profile, reads each line with the model, and leaves out a page number that stands on
its own at the top or bottom. Add `--boxes` to print each line's position, `--ckpt` to choose a checkpoint (default
`ckpt/last.pt`), and `--one-column` if a page of verse with a wide gap between half-lines is read in the wrong order.
Tables are still read row by row as text. Add `--words` to mark words found in none of the word lists in
`docs/words` as ⟨word⟩, and to print the share of words found for each page.

## Words to check
The test page underlines words that are in none of the word lists, beside each line's confidence, and gives the share
of words found for both engines. The lists (`docs/words`, with their licences) are Kittel's dictionary headwords
and the words seen three or more times in the classical Kannada texts, from classicalkannada.org (34,647 words,
CC BY-SA 4.0), and the headwords of V. Krishna's Alar dictionary (137,026 words, ODbL). A word counts as found if it,
or the word with up to five aksharas of ending taken off, is in a list, using classicalkannada.org's own lookup
(`lex.js`, ported to `lexicon.py`). On the 16 test pages, 93% of the correct words are found. Of the words round 2
reads (with the letter model), 15% are wrong; of the words it underlines, 49% are wrong, and it underlines 27% of the
wrong ones. Lines the model is at least 90% sure of have 2.5% of characters wrong when every word is found and 4.3%
when a word is underlined, so the two signals point to different lines.

## Train on your own corrected lines
On the [proofreading page](https://sanchaya.github.io/kannada-line-ocr/proofread.html), check every line of a page and
press **Save for training**; on the test page, tap any line of our reading that is wrong, correct it, and press
**Download corrections** (tick "with unchanged lines" to include the lines that were already right). The file holds
each line image with its text and never leaves your device unless you share it. Upload it to `corrections/` on GitHub
and the corrections workflow adds its lines to `real/` for the next training run. By hand:

```
.venv/bin/python corrections.py page-corrections.json --out real    # adds the lines to real/ (PNG files + lines.tsv)
bash train.sh 60                                                     # mixes real/ into training, a fifth of each batch
```

`train.py --real DIR --real-share 0.2` sets the folder and the share. GitHub Actions uses `real/` too if it is
committed to the repository; this repository is public, so commit only scans that may be shown publicly. Keep the
MILE test pages out of `real/`, or the score stops meaning anything.

## Read single lines
`.venv/bin/python read_line.py line1.png line2.png` prints the text of each cropped line image.

## Test page in the browser
`docs/` is a GitHub Pages site: upload a scanned page or a single line and the model reads it in the browser
with ONNX Runtime Web. On a page it straightens the scan, finds the lines by their row profile and reads each.
It removes frames and pictures and splits two-column pages, like `read_page.py`. Tesseract.js (Tesseract's Kannada model) reads the same image beside it.
Each line shows that engine's own confidence, and pasting the correct text shows the character error rate for both.

To show a newer model, export it and commit `docs/model/`:
```
.venv/bin/pip install onnx onnxruntime
.venv/bin/python export_onnx.py ckpt/last.pt score.json
```
Put other models in their own folder under `docs/` and open the page with `?model=FOLDER` to compare them.

## Handwriting

`handwriting.yml` fine-tunes the print model on IIIT Hyderabad's handwritten Kannada words (CC BY 4.0, downloaded on
the runner, never stored here) and publishes to the release `model-handwriting`. Data, training, scores and limits:
[docs/HANDWRITING.md](docs/HANDWRITING.md), also at https://sanchaya.github.io/kannada-line-ocr/handwriting.html.

## Language and script of each page
`langid.py` tags each line and page with its script (Kannada, Latin, or a page we could not read) and, in Kannada
script, its language: Kannada, Sanskrit, Tulu or Konkani, with the share of letters each took on mixed pages. It
tags 97.5% of MILE-IISc's held-out pages right from our own reading (each Sanskrit, Tulu and Konkani book scored
by a spotter built without it). `read_lang.py` then reads a page with its own language's letter model and word list,
and `spot_books.py` tags every page of the re-read of SOK's books (`docs/languages/books.csv`). How it works, scores
and limits: [docs/SPOTTING.md](docs/SPOTTING.md), also at https://sanchaya.github.io/kannada-line-ocr/spotting.html.

## Catalogue help
`catalogue.py` reads the title and imprint pages of each book in the full re-read of SOK's Kannada books (title, author,
editor, translator, publisher, place, year, edition), compares them with each item's Internet Archive record, and lists
what could be filled in or checked, with confidence and a link to the page. Nothing is written to the Archive. The
workflow `catalogue.yml` runs daily; review the list at [catalogue.html](https://sanchaya.github.io/kannada-line-ocr/catalogue.html).
How it works and how well: [docs/CATALOGUE.md](docs/CATALOGUE.md).

## Files
| file | what it does |
|---|---|
| `synth.py` | text sampling, line drawing with Kannada shaping, old-print and worn-scan roughening; `python synth.py CORPUS FONTDIR...` writes samples to `out/samples` |
| `train.py` | the model and training loop; picks CUDA, then the Mac GPU (MPS), then CPU; saves every 10 minutes and at the end |
| `read_page.py` | reads whole pages: straightens, finds lines, reads each |
| `read_line.py` | reads line images with a checkpoint |
| `evaluate.py` | character error rate of a checkpoint and of Tesseract on the test lines |
| `lm.py` | the Kannada letter model and the beam search that reads with it (`python lm.py build data/corpus/texts data/lm.json`) |
| `holdout.py` | removes paragraphs that share text with the test pages from the training text |
| `export_onnx.py` | writes `docs/model/model.onnx`, its 8-bit copy `model-int8.onnx`, and `model.json` (characters, step, score) for the test page |
| `catalogue.py` | catalogue help: reads title and imprint pages from the full re-read and compares them with the Archive records (see docs/CATALOGUE.md) |
| `lexicon.py` | looks up words in the word lists in `docs/words` (`python lexicon.py build` makes the lists) |
| `corrections.py` | turns corrections downloaded from the test page into training lines in `real/` |
| `quantize.py` | stores the model's weights as 8-bit numbers: 2.3 MB instead of 8.9 MB, the same 4.27% on the test pages |
| `make_samples.py` | the training-line samples, font list and sample page shown on the test page (`python make_samples.py data/corpus/texts`) |
| `diagrams.py` | draws the diagrams in `docs/how/` for the How it works page and the write-up |
| `docs/` | the GitHub Pages site: test page, proofreading, How it works, model card, results, training guide, SOK books pages |
| `WRITEUP.md` | how it was built: idea, design, evaluations, pros, cons, what next |
| `merge.py` | averages checkpoints that grew from the same model and keeps the best on the test pages |
| `fetch_fonts.sh`, `legacy_u2a.js` | fetch Nudi and Praja from Sanchaya's font collection; draw Praja and Kuvempu Praja lines by converting Unicode text to their pre-Unicode encodings with Sanchaya's converter (needs node) |
| `fetch_scans.sh` | fetch MILE-IISc's Sanskrit, Tulu and Konkani pages in Kannada script (Apache 2.0), keep every fifth page out for testing, and write the rest as real training lines to `data/real-scans` |
| `make_examples.py` | write the test page's example pages (MILE-IISc test pages, never trained on, with their checked text) and thumbnails to `docs/sample` |
| `setup.sh`, `train.sh`, `score.sh`, `mac_train.sh` | the commands above |

## Licence

Copyright (C) 2026 Sanchaya.

The code and the trained models in this repo (`*.py`, `*.sh`, `*.js`, the site in `docs/` and the model files in `docs/model*`,
`seeds/` and the releases) are free software under the **GNU Affero General Public License v3** ([LICENSE](LICENSE)).
You may use, change and share them; if you change them and let others use your version, including over a network as a website
or service, you must offer them its source under the same licence.

Some parts keep their own licences:

| part | licence |
|---|---|
| fonts in `fonts/` | their own licences: SIL OFL 1.1 or GNU GPL (`fonts/open/licenses`, and the list on the model card) |
| training text | [Sanchaya's classical-kannada texts](https://github.com/sanchaya/classical-kannada), CC BY-SA 4.0 |
| corpus word counts from the SOK re-read | CC BY-SA 4.0 (see `docs/CORPUS.md`) |
| real scanned lines and the test page's example scans | MILE-IISc's Kannada-script sets, Apache 2.0 (`docs/sample/MILE-IISc-LICENSE`) |
| handwriting data (fine-tuned copy only) | IIIT Hyderabad's handwritten Kannada words, CC BY 4.0 |
| word lists in `docs/words` | as listed there (Kittel headwords, words from the classical texts, Alar dictionary under ODbL) |
| tools loaded by the site from a CDN | onnxruntime-web (MIT), Tesseract.js (Apache 2.0), marked (MIT), UTIF.js (MIT) |
