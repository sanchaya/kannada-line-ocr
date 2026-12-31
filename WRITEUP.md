# Kannada line OCR: how it was built

A small Kannada OCR model that runs on an ordinary CPU, trained for free on GitHub Actions, and tested side by side
with Tesseract in the browser. This is the record of what was tried, what worked, and what is next.

- Test page: https://sanchaya.github.io/kannada-line-ocr/
- Visual version of this write-up: https://sanchaya.github.io/kannada-line-ocr/how.html

## Where it stands (Dec 29, 2026)

- **Model on the test page:** round 8 averaged with its start, 1.91% of characters wrong (round 7: 1.93%) on the 16 MILE-IISc test pages
  against Tesseract's 4.75%. It is ahead of Tesseract on every printed set it is scored on: 2.02% against 3.93% on
  234 more MILE pages, and 1.44%, 0.72% and 1.85% against 6.41%, 2.52% and 6.14% on the held-out Sanskrit, Tulu and
  Konkani pages. Whole pages: 1.80% on the 14 fully transcribed test pages (2.34% on all 16), Tesseract 5.6%.
- **What it learned from:** four lines in five are drawn from 66 font files and the classical texts; since round 4 the
  fifth is a real scanned line, so far all from MILE-IISc's Sanskrit, Tulu and Konkani pages in Kannada script
  (2,786 lines). MILE's main Kannada set is only scored, never trained on. No SOK page is in its training yet:
  proofread SOK lines join it once they are saved to `corrections/`.
- **SOK's books:** the model is reading all of SOK's Kannada books on the Internet Archive on GitHub Actions, and that
  reading feeds a word corpus, catalogue suggestions, a page language spotter and a typeface and date finder (trained
  and scored on SOK books). A test set of about 50 SOK pages is being proofread, kept out of training.
- **Other models:** a handwriting model (1.72% of characters wrong on IIIT-H's handwritten test lines) and an
  experimental reader for inscriptions and palm leaves, each on its own page of the site.

Sections 2 to 9 below are the record in the order it happened.

## 1. The idea

Tesseract is the usual open OCR for Kannada, and its best Kannada model gets about 4.6% of characters wrong on
clean modern print. The big neural OCR systems do better but need a GPU, a cloud service or a large download.

The question here was whether a model of a few megabytes, running on any CPU, could read Kannada better than
Tesseract, using only things Sanchaya already has:

- **Fonts:** Sanchaya's collection at fonts.sanchaya.net, including the Karnata revival fonts of 19th-century
  mission-press type, which no other OCR training set has.
- **Text:** Sanchaya's classical-kannada collection of texts (CC BY-SA 4.0).
- **Compute:** GitHub Actions, free for public repositories, and a MacBook's GPU.

The goal is a model that is small enough to run in a browser, beats Tesseract on modern print, and can later be taught
the old printing styles in Servants Of Knowledge's scans.

## 2. Measuring first

Before building anything, existing Kannada OCR was scored on the same pages.

**Test set:** 16 pages from the [MILE-IISc Kannada OCR benchmark](https://github.com/MILE-IISc/Kannada-OCR-test-images-with-ground-truth)
(`pages.txt`), 300 dpi scans with word-level ground truth: modern books, Halegannada verse, letterpress pages,
broken and merged characters. They are used only for scoring, never for training.

**Measure:** character error rate (CER): edits needed to turn the output into the correct text, divided by the length of
the correct text. Lower is better. "Line CER" reads each ground-truth line crop separately, which tests the recogniser alone.
"Page CER" reads the whole page, which also tests line finding.

| Engine | Line CER | Page CER | Notes |
|---|---|---|---|
| Tesseract 5, `tessdata_best` kan | **4.6%** | 5.9% (5.6% on 14 fully transcribed pages) | the bar to beat |
| Tesseract 5, `tessdata_fast` kan | 4.8% | 6.0% | |
| EasyOCR, Kannada | 7.0% | | 16 pages in 4 batches |
| IndicPhotoOCR (PARSeq) | 41% | | made for photos of signs, not book pages |
| Glyph matching against fonts (our experiment) | 19.1% | | 8 pages, Tesseract 8.2% on the same |

PaddleOCR's Kannada model and IIIT-H's CRNN could not be scored here: their model files are hosted on sites this
build machine cannot reach.

## 3. First experiment: glyph matching (did not work)

The first idea was CPU-only pattern matching with no neural network: cut each line into connected components (ink
blobs), match each blob (or group of 1 to 3 blobs) against glyphs rendered from Kannada fonts, and rebuild the Unicode
text from the best matches. As a by-product, the fonts that match best would identify the typeface.

On 8 MILE pages it got **19.1%** CER (18.2% with adaptation to the page) against Tesseract's 8.2% on the same pages.
On clean renders of known text it identified the font 17 times out of 17, but on real scans it voted "Gubbi" almost
every time, so it was not a real typeface identifier either.

Why it fell short: Kannada letters are built from a consonant, vowel signs and subscript consonants that touch,
overlap or break apart differently in every typeface and every scan. Blob boundaries do not line up with characters,
and rendered font glyphs do not look like worn metal type. A model that learns from whole lines handles both.
The code is kept in the `kannada-glyph-match` package for font identification work.

![Glyph matching: cut the line into ink blobs, group them, match against font glyphs, rebuild the text](docs/how/glyph.svg)

## 4. The concept: learn from drawn lines

Real scans with exact transcriptions are scarce. Fonts and text are plentiful. So every training example is made by
a script (`synth.py`):

1. Take 1 to 8 words from the classical-kannada texts, sometimes with a number, a date or an English word mixed in.
2. Pick a font that has every character needed and draw the words at a random size (28 to 56 px), with uneven word gaps
   like justified print.
3. Roughen it like old print: thicker or thinner ink, blur, uneven paper tone, noise, specks, a slight skew, JPEG damage.
   From round 4 also like worn scans: a wavy baseline, broken type with gaps in the strokes, the page behind showing
   through, low-resolution scans enlarged back, and black-and-white scans. This adds about 4 ms a line.
4. Scale to 40 px high. The label is the exact Unicode text (NFC), so it can never be wrong.

An endless supply of such lines is drawn while training, so the model never sees the same line twice.

Two of the test pages are from classical works that are also in the corpus (Vaddaradhane and Sahasabhimavijaya), so
rounds 2 and 3 drew some lines from the same text as 41 of the 477 test lines. Round 2 reads those 41 lines better
(3.45%) than the other 436 (4.37%). From round 4, `holdout.py` removes every corpus paragraph that shares a 20-letter
run with a test line (69 paragraphs of three works) before training and before building the letter model.

![What it learns from: five font groups and the classical texts are drawn into lines, roughened and trained on, with real lines mixed in when there are any](docs/how/data.svg)

## 5. Architecture

![The whole path of a page, from the scan to checked text](docs/how/page.svg)

**Recogniser (`train.py`):** a CRNN with CTC, about 2.2 million parameters (8.9 MB as ONNX).

![The network: six convolution layers, a two-layer bidirectional LSTM, 195 outputs per column, CTC](docs/how/model.svg)

- Input: one text line, 40 px high, any width (up to 1200 px).
- 6 convolution blocks shrink the height from 40 to 1 and the width by 4, so each output column covers 4 pixels.
- 2 bidirectional LSTM layers (192 units each way) read the columns left to right and right to left.
- A linear layer gives, for each column, a score for each of 195 symbols: the Kannada Unicode block, ASCII, dandas,
  quotes and dashes, plus a "blank".
- CTC loss trains it without knowing where each character sits in the line. Reading is greedy: take the best symbol
  per column, merge repeats, drop blanks. Working in Unicode code points means vowel signs, viramas and subscripts come out
  in the right order with no extra rules.
- Confidence: for each character it outputs, the probability the model gave it; a line's confidence is the average.

**Line finder (`read_page.py`, and the same code in `docs/app.js`):** classical row-profile segmentation, no learning.

1. Otsu threshold to black and white.
2. Straighten: try angles from -5 to 5 degrees and keep the one whose row ink profile is sharpest.
3. Drop page-edge columns that are mostly ink (binding shadows).
4. Rows with ink form bands; tiny gaps are closed; bands much thinner than the median (vowel signs and subscripts
   that stand apart) are joined to the nearest line; bands much taller than the median are split at their thinnest rows.
5. Each band is cropped to its ink, padded, and sent to the recogniser.

Page layout comes before step 3 (added after round 3):

- **Frames, rules and pictures:** every connected piece of ink more than 6 letter-heights wide and tall, or a long
  thin rule, is whited out. The letter height is the median height of the ink pieces. Two MILE pages print each verse
  inside a ruled frame; the frame used to be read as lines of text. With it removed, whole-page errors on all 16 pages
  fall from 8.1% to 5.2% (6.6% to 4.2% with the letter model), and the 14 fully transcribed pages are unchanged.
- **Columns:** a recursive cut. A blank vertical band at least 2.5 letter-heights wide, with a fifth of the block on
  each side, splits left from right; a blank horizontal band 2 letter-heights tall splits top from bottom, but only
  where that lets a column split happen below it, so a one-column page stays one block. None of the 16 MILE pages is
  split. Two MILE pages set side by side are read the same as each read alone (0.5% of characters differ). A page of
  verse whose half-lines are set apart by a wide gap would be read as two columns; read_page.py has `--one-column`
  and the test page a switch for that.
- **Page numbers:** a first or last line that reads as digits and punctuation only, narrower than a quarter of the
  page, is left out. Page numbers printed inside a running heading stay, as in the MILE transcriptions.

- **Drawings and specks (added after round 6):** a big piece that is mostly ink (a drawing, not a frame, a rule or a
  table's grid) marks its box, and every smaller piece centred in it, or touching it without being letter-shaped, goes
  too, so the separate strokes and dotted lines of a picture leave with it. A band needs two letter-high pieces, or one
  letter-sized cluster such as a verse number, to count as a line, so a dark page-edge strip, a lone dash or a row of
  specks is no longer read. A part split off a tall band that is far shorter than a line (the subscripts under a title
  in bigger type) is joined back to its line.
- **Neighbouring lines:** each line is read with the ink of other lines whited out of its picture, because the padded
  crop used to take in subscripts from the line above and vowel signs from the line below, which training lines never
  have. On a page with a drawing beside the text, this put right ಒಂದು, ಬೆಟ್ಟದ and ಕೊಟ್ಟದ್ದು.
- Whole-page errors with round 6: 16 MILE pages 2.34% to 2.07%, the 234 other MILE pages 4.35% to 3.82%. On the 42
  SOK test pages, 47 of 1,555 lines go, all of them drawings or edge marks read as nonsense.

Tables are still read row by row.

**Training (`.github/workflows/train.yml`):** a manual GitHub Actions workflow on a free 4-core Linux runner. It runs
for up to 320 minutes, resumes from the checkpoint kept in the repo's `model` release, scores the result on the 16 test
pages beside Tesseract, and saves the new checkpoint, score and history back to that release. The same scripts run on a
Mac (`setup.sh`, `train.sh`, `score.sh`) and use its GPU through PyTorch MPS.

![Training: Actions saves to and resumes from the model release; a Mac trains a copy at the same time and merge.py averages them](docs/how/training.svg)

**Browser test page (`docs/`):** the model is exported to ONNX (`export_onnx.py`, checked against PyTorch to 1e-5) and
run with ONNX Runtime Web. Tesseract.js runs Tesseract's Kannada model beside it. Everything runs in the visitor's
browser; no image is uploaded anywhere.

## 6. Results so far

![Characters wrong on the 16 test pages, for every engine and round](docs/how/scores.svg)

| Round | Training | Lines seen | Line CER | Tesseract on the same machine |
|---|---|---|---|---|
| 1 | 50 minutes on a CPU, Karnata + modern fonts | 110,624 | 11.1% | 4.6% |
| 2 | 320 minutes on GitHub Actions | 446,848 | **4.27%** | 4.75% |
| 2, read with the letter model | the same network, beam search | | **3.50%** | |
| 3 | 320 more minutes, 9 more open fonts | 817,280 | 4.34% | 4.75% |
| 2 and 3 averaged (`merge.py`) | | | 3.61% (3.08% with the letter model) | |
| 4 | real scanned lines and more fonts, from the average | 1,225,344 | 2.29% | 4.75% |
| 4 and 5 averaged | round 5 added letter-spaced words | 1,450,976 | 2.11% | |
| 6, averaged with its start | | 1,846,208 | 2.08% | 4.75% |
| 7, averaged with its start | | 2,267,168 | 1.93% | 4.75% |
| 8, averaged with its start, SOK book lines added | | 2,537,888 | **1.91%** | 4.75% |

Every round is listed with its date in [docs/RESULTS.md](docs/RESULTS.md).

Round 2 is the first time the small model beat Tesseract on these pages, also on the 436 test lines whose text it
never drew (4.37%).

**Reading with a letter model.** The network gives, for every few pixels, a probability for each of 195 characters.
Taking the likeliest character each time (greedy decoding) ignores what Kannada spelling looks like. `lm.py` builds a
letter 5-gram (which letter follows which four, Witten-Bell smoothed) from the held-out training text and keeps the
12 likeliest readings of each line (CTC prefix beam search), scoring each by the network's probability plus 0.3 times
the letter model's plus 0.2 per letter. The settings were picked on 8 test pages; on the other 8, errors fall from
4.30% to 3.63%, and on all 16 from 4.27% to 3.50%. It costs about 2 ms a line in the browser. A bonus for whole words
found in the word list did not help, so the word list is kept for flagging words instead. The test page uses the same
model (3.5 MB, 0.9 MB compressed) and has a switch to compare. Reading whole pages with the line finder,
round 2 gets 4.6% of characters wrong on the 14 fully transcribed pages, against Tesseract's 5.6% on the same pages.
In the browser on one CPU thread it reads a 30-line page in about 3 to 4 seconds, close to Tesseract.js.

**Words to check.** Confidence says how sure the network is of each character; it cannot tell a sure misreading
that makes a word that does not exist. So the test page and `read_page.py --words` look up each word in three lists:
Kittel's dictionary headwords as published on classicalkannada.org (17,626), the words seen three or more times in the
classical texts (with the test pages' paragraphs held out), and the 137,026 headwords of V. Krishna's Alar dictionary
(ODbL). The lookup is classicalkannada.org's own (`lex.js`, ported to `lexicon.py`, the two agree on all 5,493 words
checked): a word counts as found if it, or the word with up to five aksharas of ending taken off, is in a list, after
writing a nasal before a stop as anusvara. On the 16 test pages:

| | Kittel alone | All three lists |
|---|---|---|
| correct words found | 85% | 93% |
| round 2's wrong words that are underlined | 35% | 27% |
| round 2's right words that are underlined | 12% | 5% |
| underlined words that are wrong | 34% | 49% |

15% of all the words round 2 reads are wrong, so an underlined word is about three times as likely to be wrong. Lines
the model is at least 90% sure of have 2.5% of characters wrong when every word is found (288 lines) and 4.3% when a
word is underlined (171 lines); lines with two or more underlined words have 7.4%. Confidence and the word lists hardly
agree on which lines are bad (correlation −0.10), so each finds errors the other misses. The training text gives only
classical words and Kittel is from 1894; Alar adds modern Kannada. A list from modern prose would add more, but none
with a clear open licence was found on GitHub (the lists there carry no licence).

**A smaller download for phones.** `quantize.py` stores each weight as an 8-bit number with one scale per output
channel, and a standard ONNX DequantizeLinear node turns them back into floats when the model loads. The file goes
from 8.9 MB to 2.3 MB and scores the same on the 477 test lines (4.26% greedy, 3.49% with the letter model, against
4.27% and 3.50%). It saves download, not reading time; the test page uses it unless the address has `?full`.
Training a smaller network from this one (distillation) would also make it faster; that is not tried yet.

**A small transformer instead of the LSTM.** `train.py --arch transformer` swaps the two LSTM layers for three
transformer encoder layers (width 256, 4 attention heads, a 7-wide convolution for position), with the same
convolution layers in front, almost the same size (2.19 million parameters against 2.22 million) and the same output.
Both were trained from nothing for 45 minutes on the same CPU, with the same fonts, text and seed, and scored on the
477 test lines:

| | steps in 45 minutes | greedy | with the letter model |
|---|---|---|---|
| LSTM | 1,465 | 14.9% | 13.3% |
| transformer | 1,174 | **10.4%** | **7.8%** |

The transformer takes about a quarter longer per step and still learns much faster, so it was trained beside the
LSTM: the workflow's `arch` input picks which, and each keeps its own release (`model` and `model-transformer`). In a
full 320-minute run it reached 2.87%, behind the LSTM's 2.29% in round 4, so the test page keeps the LSTM.
It exports to ONNX with the newer exporter (the older one fixes attention to one line width), quantizes to 2.5 MB, and
reads a line in about the same time in ONNX Runtime and in the browser.

**Real scans.** MILE-IISc, who made the test pages, also publish three sets of scanned pages printed in Kannada script
with checked text and line boxes, under the Apache 2.0 licence: Sanskrit (60 pages), Tulu (60) and Konkani (40)
documents. Every fifth page of each is kept out for testing; the other 128 pages give 2,786 real lines (102 Konkani
lines with a degree sign or a stray byte-order mark are skipped). Round 2 was trained for 30 more minutes on the same
CPU twice, once with a fifth of each batch taken from these lines and once with drawn lines only:

| test lines | round 2 | 30 min, drawn lines only | 30 min, a fifth real lines | Tesseract |
|---|---|---|---|---|
| 16 MILE Kannada pages (477) | 4.27% | 3.46% | **2.51%** | 4.75% |
| Sanskrit test pages (155) | 7.22% | 6.55% | **3.27%** | 6.41% |
| Tulu test pages (345) | 2.84% | 3.36% | **1.47%** | 2.52% |
| Konkani test pages (196) | 5.13% | 5.72% | **3.39%** | 6.14% |

Real lines help everywhere, also on the Kannada test pages, whose books were not among them; part of that may be
that MILE scanned all these pages the same way, so a test on other scanners' pages (such as SOK's) is still needed.
With the real lines the letter model no longer helps (2.68% against 2.51%; in round 6, 2.21% against 2.08%, so it is
now off by default): its two settings were picked for the
round-2 network and need picking again, and on Tulu, Sanskrit and Konkani a Kannada letter model fits less well
anyway. `fetch_scans.sh` fetches the three sets, keeps the same test pages out and writes the rest to
`data/real-scans`; `train.sh` mixes them in from round 4 on, together with lines corrected on the test page (`real/`).

MILE's main Kannada set has 250 pages with checked text, but no licence, so it is used only for scoring. On the 234
pages that are not among the 16 (7,795 lines from 32 books), round 2 gets 5.42% wrong, 4.48% with the letter model,
and Tesseract 3.93%. So on a wider set of books Tesseract is still ahead, and the 16 test pages flatter this model;
more real lines from more books and scanners are the way to close that gap. After round 6 (Dec 28) the gap is closed: 2.02% against Tesseract's 3.93% on the same 234 pages.

Fonts used for training up to round 3 (23 files, all SIL OFL 1.1 or GNU GPL; all 66 files used now are listed with
samples on the test page):

- Karnata revival: Karnata F Kittel, Karnata Bandipur, Karnata GTN (regular and bold), Karnata German Mission Press,
  Karnata Wesleyan Mission Press.
- Modern: Noto Sans Kannada and Noto Serif Kannada (regular and bold), Lohit Kannada, Gubbi, Navilu.
- Open, added in round 3: Anek Kannada, Badami, Hind Mysuru, Hubballi, Kedage (regular and bold), Kolar, Mallige,
  Sakal Bharati, Tiro Kannada.
- Not used until round 4: the dynasty fonts (Kadamba, Chalukya, Hoysala, Ganga), whose licence is not stated in the
  font files, and which imitate inscriptions rather than printed books.

Round 4 adds Sampige (SIL OFL), Benne, Kaveri, Nanni and Devama (with rules that skip the conjuncts they draw wrongly),
Nudi and Praja (pre-Unicode fonts, drawn by converting the text with Sanchaya's converter), and the dynasty fonts as a
small share, each scored on its own drawn lines.

Fonts on fonts.sanchaya.net that were left out of round 3: proprietary or "free for use" fonts without an open licence
(Akshara Type Studio, Ek, Baraha, Lava, Kohinoor, November, October, Sama, Sandur, Shreelipi, Nirmala UI, Tunga, Raavi,
KPRao, Prakashak, Murty (non-commercial), Sriraju (licence unknown), Ellara (all rights reserved)); Sampige (OFL on the
site, "all rights reserved" in the font file); the Nudi and Praja files, which are pre-Unicode ASCII fonts; Devama (no
Kannada characters mapped); Benne, Kaveri and Nanni, which drew some conjuncts wrongly with this rendering engine; and
display, pixel and handwriting styles that books are not printed in.

## 7. Pros

- Small: 8.9 MB (2.3 MB in 8-bit), runs on any CPU and in a browser tab, no GPU and no server.
- Less than half Tesseract's errors on the main test pages (2.08% against 4.75%), and ahead on every other printed set
  it is scored on.
- Training costs nothing on a public repository, and every run is logged with its score.
- The training data has no copyright or privacy issues and never runs out: text and fonts in, lines out.
- Adding a typeface is copying a font file into a folder. This is how the Karnata revival fonts can teach it 19th-century
  mission-press type that no other OCR has seen.
- Every part is plain and inspectable: about 7,000 lines of Python and JavaScript.

## 8. Cons and limits

- Until round 4 it had never seen a real scan, and the real lines it now sees are all from one scanning project
  (MILE-IISc); no SOK page is in its training yet. Drawn lines miss real damage: bleed-through, torn edges, curved
  pages, faded ink.
- The scores all come from MILE-IISc's scans: 16 test pages, 234 more Kannada pages and the held-out Sanskrit, Tulu and
  Konkani pages. That is enough to compare engines, not to promise a number on other scanners' books; the SOK test set
  is for that.
- The line finder is a simple profile method: it can merge lines on tightly set or tilted pages, and reads tables row by row.
- Its own confidence (around 96%) is not comparable with Tesseract's (80 to 90%); the two are computed differently.
  Compare error rates against correct text instead.
- The sample page on the test page is drawn from a training font, so it flatters this model.
- The word lists catch only about a quarter of the misread words, and underline about one right word in twenty,
  mostly long compounds and English words written in Kannada.
- A GitHub Actions job stops at 6 hours, so long training takes several manual runs.

## 9. What next

1. **Real scans from SOK:** 2,786 real lines from MILE-IISc took errors from 3.46% to 2.51% in 30 minutes, so the
   next gain is more real lines from other scanners and eras: proofread Servants Of Knowledge pages. A test set of about
   50 SOK pages across eras is being proofread (scored once 40 are done), and kept out of training. The proofreading
   page and the test page save checked lines (each line image with its right text); a file uploaded to `corrections/`
   is added to `real/` by a workflow, and `train.py --real` mixes them into a fifth of each batch.
2. **Old print:** score on 19th-century mission-press pages, the case the Karnata revival fonts were added for, and
   add a matching test set.
3. **Better line finding:** columns, frames and page numbers are handled; tables and curved lines are not. A small
   line detector could be trained on drawn pages.
4. **Words:** words in no word list are underlined. The letter model helped round 2 (3.50%) but not the rounds with
   real lines, and fixing an unsure word to its one close listed word changed errors only from 2.29% to 2.285%, so both
   are off. Next: report word error rates.
5. **Bigger model if needed:** the plan written earlier recommends tuning PaddleOCR's 5 MB mobile Kannada recogniser on the
   same drawn lines plus SOK scans, about 40 to 60 GPU hours, if this small model stops improving.
6. **Inscriptions:** an experimental reader for inscriptions and palm leaves is on the site (see `HERITAGE.md`); the
   dynasty fonts' licence is still not stated in the files.
