# Model card: Kannada line OCR

A small network that reads one printed line of Kannada at a time, made by Sanchaya and trained for free on
GitHub Actions. It reads whole pages with a simple line finder in front of it. Try it on the
[test page](https://sanchaya.github.io/kannada-line-ocr/). For how it is trained, see the [training guide](TRAINING.md).

| | |
|---|---|
| Model on the test page | Round 7 averaged with its start (Dec 29, 2026): LSTM, 70,849 steps, 2,267,168 lines seen over all rounds; since round 4 a fifth of each batch is a real scanned line |
| Size | 2.2 million parameters; 2.3 MB in the browser (8-bit), 8.9 MB full |
| Input | a grey image of one line, scaled to 40 pixels high |
| Output | Unicode Kannada text, with a confidence for each line |
| Runs on | any CPU, in a browser tab or with Python; no GPU, no server, no internet once loaded |
| Characters wrong | 1.91% on the 16 MILE-IISc test pages; Tesseract 4.75%. The letter model no longer helps (2.08%), so the test page reads without it by default |

## Is it AI? How is it different from traditional OCR?

**It is machine learning.** The reader is a small neural network that learned to read Kannada from examples: about
450,000 lines per training run, drawn from fonts or scanned, each line image paired with its text. Nobody wrote rules for what a ಕ or a ಕ್ಷ looks like.

**It is not a large language model, and it calls no AI service.** The whole model is about 2 MB.
Once the page has loaded, it runs entirely on your own device, in the browser or on a laptop CPU, with no GPU and no
internet. Your pages are never sent anywhere.

**What it depends on is its training data, not a company.** How well it reads depends on the fonts, texts and
scanned lines it was trained on. Everything needed to retrain it is public: the code, the fonts, the texts and the
training runs. Anyone can retrain it on a free GitHub account or a laptop, so nothing outside can switch it off or change it.

**How it differs:**

| | Older OCR (shape matching) | Tesseract 4 and later | This model | Large cloud AI OCR |
|---|---|---|---|---|
| How it reads | cuts out letters and matches each against stored shapes and features | a small LSTM network, learned from data | a small CNN and LSTM network, learned from data | very large networks, often vision language models |
| Machine learning | little or none | yes | yes | yes |
| Kannada model size | small | 10 MB (best model) | 2.3 MB | far larger, not downloadable |
| Where it runs | your computer | your computer | your browser or computer, offline | the provider's servers |
| Your pages leave your device | no | no | no | yes |
| Trained for | the shapes it was given | many languages, Google's training text | Kannada only, with 19th-century mission-press and dynasty letterforms from fonts | not stated |
| Retrain it yourself | by hand | possible, with effort | one command, free on GitHub Actions | no |
| Cost | free | free | free | per page |

So the honest difference from Tesseract today is not "AI or no AI": both learn from data. The differences are that
this model is trained only for Kannada, including 19th-century and dynasty letterforms; it is about a fifth of the
size; it is fully open and retrainable on free machines; and it adds a Kannada letter model, a word-list check, a
confidence for each line, and corrections on the test page that go back into training.

Older shape-matching OCR struggles with Kannada because a single printed akshara joins a consonant, a vowel sign and
conjuncts below it, so letters can't be cut apart cleanly. Our own first attempt matched glyph shapes from the
fonts and did not work for that reason (see [WRITEUP.md](../WRITEUP.md), section 3). Reading whole lines removes the
need to cut letters apart.

## Architecture

![The model, from line image to text](how/model.svg)

A **CRNN with CTC** (Shi, Bai and Yao, 2015): convolution layers see the letter shapes, a recurrent layer reads them
in order, and CTC turns the result into text without needing to know where each letter starts.

| part | layers | output for a line W pixels wide |
|---|---|---|
| input | grey line, ink bright, paper dark | 1 × 40 × W |
| convolution | 3×3 conv with batch norm and ReLU: 32, then 64 channels, each halving height and width | 64 × 10 × W/4 |
| | 3×3 conv: 128 channels, then 128 and 192, each halving the height only | 192 × 2 × W/4 |
| | 2×1 conv to 256 channels | 256 × 1 × W/4 |
| sequence | 2-layer bidirectional LSTM, 192 units each way, dropout 0.1 | W/4 × 384 |
| output | linear layer to 195 symbols | W/4 × 195 |

Each output column covers 4 pixels of the line. The network has 2,215,363 parameters.

**The transformer variant** (`--arch transformer`) keeps the same convolution layers and replaces the LSTM with three
transformer encoder layers (width 256, 4 attention heads, feed-forward 512, a 7-wide convolution for position):
2,194,755 parameters. Trained from nothing for 45 minutes beside the LSTM, it got 10.4% of characters wrong against
the LSTM's 14.9% (7.8% against 13.3% with the letter model), so it was given full runs of its own (release
`model-transformer`). With real lines mixed in it reached 2.87%, behind round 4 of the LSTM (2.29%), so the test page
keeps the LSTM.

## Characters and labels

- **195 symbols:** a blank (for CTC), 91 Kannada characters (every character of the Unicode block), the 95 printable ASCII
  characters (English, digits, punctuation), and `।`, `॥`, curly quotes and two dashes.
- **Labels are normalised:** Unicode NFC, zero-width joiners and non-joiners removed, `|` read as `।`, single spaces.
  Text in other scripts or with other symbols is skipped in training.

## How a line becomes text

1. **The network** gives, for every column, a probability for each of the 195 symbols.
2. **Greedy reading:** take the likeliest symbol in each column, then join repeats and drop blanks (CTC). This is fast.
3. **With the letter model:** a Kannada letter 5-gram, learned from the training text (which letter follows which four,
   Witten-Bell smoothed), and a CTC beam search that keeps the 12 likeliest readings of the line. Each reading is
   scored by the network's probability plus 0.3 times the letter model's, plus 0.2 per letter. It takes about 2 ms a line.
4. **Confidence:** for each line, the average probability of the characters the greedy reading chose; for a page,
   the average over its lines, weighted by their length. It is this model's own measure, not comparable with Tesseract's.
5. **Word check:** every word is looked up in three word lists (Kittel's headwords from classicalkannada.org, words
   from the classical texts, and V. Krishna's Alar dictionary) with classicalkannada.org's own method; words in none
   are underlined to check first.
   Correcting words from the lists automatically was tried on round 4 and left off. On the 16 test pages, 208 of the
   271 wrong words still pass the lookup (it accepts any word whose stem is listed), and 142 of the 205 underlined
   words are right. Changing an unsure underlined word to the one list word a letter away changed 5 words: 2 for the
   better, 1 for the worse (2.29% to 2.285%). Choosing among nearby list words by the network's own score did no
   better than 2.27%, and only with settings picked on those same pages.

**Pages:** the test page and `read_page.py` straighten the scan, remove frames, rules and pictures, split columns,
find the lines from the ink profile and read each. This part has no learning.

## In the browser

`export_onnx.py` exports the network to ONNX and checks it reads the same as PyTorch. `quantize.py` stores each weight as
an 8-bit number with one scale per output channel: 8.9 MB becomes 2.3 MB, with the same score (4.26% against 4.27%).
The test page runs it with ONNX Runtime Web on one CPU thread, plus a 3.3 MB letter model, and reads a 30-line page in
about 3 to 4 seconds.

## Scores

Character error rate: the share of characters wrong, lower is better. Lines are cut out with the test set's own boxes.

The model on the test page (round 6 averaged with its start), scored on Dec 28, 2026, with round 2 for comparison.
Every score, with its date, is on the [Results](RESULTS.md) page.

| test set | lines | this model | round 2 | Tesseract (best `kan`) |
|---|---|---|---|---|
| 16 MILE-IISc Kannada test pages | 477 | **2.08%** | 4.27% | 4.75% |
| the same pages read whole, line finder included (the 14 fully transcribed pages) | 14 pages | **1.80%** | 4.6% | 5.6% |
| 234 other pages of MILE's main Kannada set | 7,795 | **2.02%** | 5.42% | 3.93% |
| MILE Sanskrit pages in Kannada script (held-out pages) | 155 | **1.44%** | 7.22% | 6.41% |
| MILE Tulu pages (held-out pages) | 345 | **0.72%** | 2.84% | 2.52% |
| MILE Konkani pages (held-out pages) | 196 | **1.85%** | 5.13% | 6.14% |

MILE's main Kannada set (the 16 test pages and the 234 others) is never trained on. The Sanskrit, Tulu and Konkani
sets are trained on, except every fifth page, which is kept out and scored here. On all 16 pages read whole, the model
gets 2.34% (two pages have text the benchmark doesn't transcribe).

**How it got here.** Round 2 had never seen a real scan. A 30-minute trial on Dec 28 that mixed in real scanned lines (a fifth of each
batch) took the 16 test pages from 4.27% to 2.51%, Sanskrit to 3.27%, Tulu to 1.47% and Konkani to 3.39%, ahead of
Tesseract on all four. Round 4 trained with those lines for a full run and scores **2.29%** on the 16 test pages (2.49% with the letter
model, which now hurts slightly). The transformer, trained the same way, scores 2.87%. Round 5 added letter-spaced words and alone scored 2.49%, but the average of rounds 4 and 5 scores **2.11%** (2.54% on whole pages, against round 4's 2.64%), and round 6 started from it. Round 6 alone scores 2.28%; averaged with the checkpoint it started from it scores **2.08%** (2.34% on whole pages). Round 7 trained on from that average; alone it scores 2.09%, and averaged with where it started it scores **1.93%**. Round 8 trained on from that with 3,598 lines from SOK books (1,332 in the type that draws ು as a small ring, read wrongly as ಂ before) and scores **1.91%**, now on the test page; on 234 more MILE-IISc pages it reads ು as ಂ 6 times against round 7's 19. The other sets below are still round 6's scores.

With round 2, the 234 other pages showed that the 16 test pages flattered the model, and Tesseract was ahead there. Round 6 averaged scores 2.02% on those 234 pages against Tesseract's 3.93%, and is ahead on the Sanskrit, Tulu and Konkani test pages too.
Every real line so far comes from MILE-IISc's scans, so a score on SOK's own pages (the [SOK test set](TESTSET.md),
being proofread) is the next check.

## Known limits

- **Not for inscriptions, palm leaves or handwriting.** It reads printed books. Inscriptions and palm leaves have
  their own experimental reader on the [inscriptions page](https://sanchaya.github.io/kannada-line-ocr/inscriptions.html).
  Handwriting has its own fine-tuned copy (1.72% of characters wrong on held-out handwritten words), described in
  [Handwriting](HANDWRITING.md).
- **Old print is untested at scale:** the Karnata revival fonts teach it 19th-century mission-press type, but there
  is no scored test set of such pages yet.
- **The real lines so far come from one scanning project** (MILE-IISc), so pages from other scanners may read worse.
  No SOK page is in training yet: SOK lines join once they are proofread and saved to `corrections/`.
- **Line finding is simple:** it can merge tightly set or tilted lines, and reads tables row by row.
- **Scores rest on one benchmark's scans:** 16 test pages (477 lines) and 234 more from MILE-IISc are enough to compare
  engines, not to promise a number on every book or scanner.

## Licences

| part | licence |
|---|---|
| code and models in this repo | GNU AGPL v3 ([LICENSE](https://github.com/sanchaya/kannada-line-ocr/blob/main/LICENSE)), copyright Sanchaya |
| fonts | SIL OFL 1.1 or GNU GPL for the fonts kept in the repo (listed with licences on the test page); Nudi and Praja are listed as OFL in Sanchaya's font list; the dynasty fonts state no licence |
| training text | [Sanchaya's classical-kannada texts](https://github.com/sanchaya/classical-kannada), CC BY-SA 4.0 |
| real scanned lines | MILE-IISc's Sanskrit, Tulu and Konkani sets, Apache 2.0; proofread lines in `real/`, under their book's terms |
| handwriting (fine-tuned copy only) | IIIT Hyderabad's handwritten Kannada words, CC BY 4.0 |
| test pages | MILE-IISc Kannada OCR benchmark, used for scoring only (no licence stated) |
| word lists | Kittel headwords via classicalkannada.org, words from the classical texts, Alar dictionary (ODbL); see `docs/words` |

## How to cite

> Sanchaya. *Kannada line OCR: a small CRNN reader for printed Kannada, trained on drawn and scanned lines.* 2026.
> https://github.com/sanchaya/kannada-line-ocr

```
@software{sanchaya_kannada_line_ocr_2026,
  author = {{Sanchaya}},
  title  = {Kannada line OCR},
  year   = {2026},
  url    = {https://github.com/sanchaya/kannada-line-ocr}
}
```
