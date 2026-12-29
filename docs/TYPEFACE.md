# Typeface and date finder

`typeface.py` looks at the letters on a scanned Kannada page and guesses two things:

1. **When the page was printed**, as one of five eras and as a year.
2. **What kind of type it looks closest to** among the fonts in this repo: the mission-press revivals (Karnata fonts),
   the pre-Unicode desktop-publishing fonts (Praja, Kuvempu Praja) or the Unicode fonts (Nudi, Noto, Lohit, Tiro and others).

It is meant as a clue for cataloguing, for example for an Internet Archive item with no year or a wrong one, never as
proof. How often it is right is measured on books it never saw, and set out in [How well it works](#how-well-it-works).

## Try it

**In the browser:** open the [test page](index.html) and read a full page. Under the model's reading it says when
the page was probably printed, a likely year, how sure it is and the closest of our type groups. It runs on your
device, like the OCR, and uses the `shape` answer below (the paper measures depend on how each browser decodes
the image). On 24 SOK pages it named the same era as `typeface.py` every time, with the sureness a few points apart
and the year at most 7 years apart (`typeface_check.py`). It reads one page; for a whole book, use the command line
on several pages and average them.

**On the command line:**

```sh
bash setup.sh                                                  # once
gh release download typeface --pattern typeface.pt --dir out/typeface
.venv/bin/python typeface.py guess page1.jpg page2.png
```

For each page it prints the era, the kind of printing that era mostly used, how sure it is, a year, the chance of
each era, and the closest of our type groups (a weak hint, see [Type groups](#type-groups-our-fonts)). There are two answers: `all` uses every measure, `shape` only the
letter shapes (see [Two models](#two-models-letters-alone-and-letters-with-paper)).

```json
{"page": "dli.CiXIV121b_0029.jpg",
 "all":   {"era": "before 1901", "printing": "Early letterpress: mission and early Indian presses", "sure": 1.0, "year": 1865, ...},
 "shape": {"era": "before 1901", ..., "sure": 0.99, "year": 1857, ...},
 "closest_of_our_fonts": {"Unicode font (Nudi, Noto, Lohit, Tiro and others)": 0.96, ...}, "closest_of_our_fonts_note": "weak guess: ..."}
```

That page is from a book the Archive dates 1865 (it was in the training books, so this only shows the output).
A book is best judged from several pages: average their era chances. That is how the book scores below are worked out.

## The five eras

The eras follow the big changes in how Kannada books were printed. The boundaries are round years, so a book near
a boundary can fairly fall either side.

| Era | Years | Printing most books of the era used |
|---|---|---|
| 1 | before 1901 | Early letterpress: mission presses such as the Basel Mission and Wesleyan Mission presses, then the first Indian presses |
| 2 | 1901-1950 | Letterpress with hand-set and hot-metal type |
| 3 | 1951-1985 | Hot-metal letterpress and the first offset printing |
| 4 | 1986-2005 | Desktop publishing with pre-Unicode fonts (the Nudi, Baraha and ShreeLipi years) |
| 5 | 2006 on | Unicode-era desktop publishing and born-digital books |

Lithographed books, early lithographs in particular, are not an era of their own: the collection's records don't say
which books were lithographed, so there is nothing to learn them from. Palm leaves and manuscripts are left out too,
since they are not print (the [inscriptions page](inscriptions.html) reads those).

## What it looks at

Each page is first laid out with the same line finder as the OCR ([read_page.py](../read_page.py)): the page is
straightened, frames and pictures removed, columns split and lines found. Up to 40 of the longest lines are measured,
and the page is described by the average of their measures. Three kinds of measure go in:

**What the OCR model sees (512 numbers).** The OCR model's convolution layers turn each line, scaled to 40 pixels high,
into 256 feature channels along the line. These channels respond to strokes, loops, joins and vowel signs, and were
trained to tell letters apart across all the fonts the OCR learns from. For each channel the finder keeps the mean and the spread along the line.
Two typefaces draw the same letter differently, so these numbers differ between typefaces. They are the biggest part
of the description.

**Letter shapes (9 numbers)**, each measured on the line at its scanned size and divided by the letter height, so the
scan's resolution drops out:

- stroke thickness (from the distance of ink pixels to the paper),
- roughness of the letter edges (worn or broken metal type has ragged edges, digital type smooth ones),
- ink pieces per letter width, and the share of tiny pieces (broken type, specks),
- how much of the line is ink, and the line box's height against the letter height,
- the gaps between letters and words, and the share of wide gaps,
- how much the heights of the ink pieces vary.

**Paper and scan (9 numbers):** the paper's lightness and colour (old paper yellows and browns), its unevenness, how
dark the ink is, the share of pure black and white pixels (a bitonal scan), the letter size against the page width,
the page's shape and how many lines it has.

## How it learns

**Eras and years.** The finder is trained on pages of Servants Of Knowledge's dated Kannada books on the Internet
Archive. The year of each book is the one in its Archive record (`books.csv` in the release `ia-full`).
The workflow [typeface.yml](../.github/workflows/typeface.yml) takes 160 books from each era, spread evenly across
the era's years, and measures 4 pages from the middle of each (past the cover and front matter). Items dated before
1800 are left out, since printing in Kannada only began around 1817 and those are manuscripts.

Three books in ten are kept apart for scoring, chosen by a hash of their identifier so the choice is the same on every
run. The finder never sees any page of those books while learning.

On the other seven in ten, a logistic regression learns the era from the measures and a ridge regression learns the
year. Both are deliberately simple: a few thousand pages are too few for a deep network, and a linear model shows
its uncertainty honestly. The strength of the penalty that keeps the model simple is picked by five-fold
cross-validation over the training books, again by book so that pages of one book are never on both sides.
The model that is published is then trained again on every book.

**Type groups.** Real pages have no font names, so the closest type group is learned the other way round: 60 lines
are drawn in each of our fonts, roughened like an old print (ink spread, blur, broken type, paper tone, noise, as the
OCR training lines are), and a logistic regression learns the group from the OCR model's 512 numbers. Each group
counts the same, whatever its number of fonts. It is then asked about real pages.

## Two models: letters alone, and letters with paper

Paper colour and scan settings say a lot about age, but they say it about the paper and the scanner, not the type.
A 1930 book scanned in black and white loses its yellow paper; a 2010 reprint of a 1890 book has new paper and old
type. So the finder keeps two models:

- **shape**: the OCR model's numbers and the letter shapes only. This is the typeface answer.
- **all**: shapes plus paper and scan. Often a better date, for reasons that are partly not about type.

The scores below give both, so the share that the type alone carries can be seen.

## How well it works

Scored on **241 held-out books** (885 pages) that the finder never saw, with 558 books (2,094 pages)
for training: 799 books and 2,979 pages in all, about 160 books per era. Run of 28 December 2026; every number below
is in `typeface-score.json` in the release `typeface`, with each held-out book, its Archive year and the guess.

### Era

| | Letters only (`shape`) | Letters, paper and scan (`all`) |
|---|---|---|
| Book's era right (4 pages per book) | **75%** | **76%** |
| Book within one era of the right one | 97% | 98% |
| Single page's era right | 68% | 71% |
| Chance (always guessing the biggest era) | 23% | 23% |

Era by era, the share of each era's books it names rightly:

| Era | Letters only | Letters, paper and scan |
|---|---|---|
| before 1901 | 90% | 88% |
| 1901-1950 | 67% | 73% |
| 1951-1985 | 71% | 71% |
| 1986-2005 | 61% | 63% |
| 2006 on | 84% | 84% |

Nearly all mistakes are into the next era (the "within one era" row): 1901-1950 books taken for 19th-century ones,
1986-2005 books taken for 1951-1985 or 2006-on ones. The DTP years are the hardest: early desktop-published books
copied the look of hot-metal type, and many 2006-on books still used the same pre-Unicode fonts. Paper and scan
measures add only a little; the type alone carries almost all of it.

**How sure it says it is, and how often it is right** (books, letters only): when it gives the winning era a chance of
0.8 or more (59 books), it is right 95% of the time; between 0.5 and 0.8 (129 books), 71%; under 0.5 (53 books), 62%.
With paper and scan: 90% (100 books), 70% (111) and 53% (30). So a high "sure" can be trusted; a low one means "one of
these two eras".

**Which measures do the work** (book's era right): the OCR model's 512 numbers alone get 74%; the 9 letter-shape
measures alone 47%; the 9 paper and scan measures alone 46%. What the OCR model learned about letters is what tells
the type apart.

**A second check**, on 15 books from the [Internet Archive re-reads](https://github.com/sanchaya/kannada-line-ocr/releases/tag/ia-reread) that were not among the training
books, with grey JPEG pages (no paper colour) from a different download route: 12 of 15 eras right with every
measure, 10 of 15 with letters only, and all 15 within one era. With every measure the misses were a 1915 and a 1924 book taken for
19th-century printing and a 2006 magazine issue taken for 1986-2005; letters only also missed a 1973 book (taken for
1986-2005) and a 1986 one (taken for 1951-1985). Each is next to an era's edge.

### Year

| | Letters only | Letters, paper and scan |
|---|---|---|
| Half of the books within | 12 years | 12 years |
| Within 10 years | 41% | 40% |
| Within 20 years | 69% | 73% |
| Mean error | 17 years | 15 years |

By era, half the books are within (letters only) 25, 8, 11, 14 and 11 years; the 19th century is widest because
the era spans a hundred years and has the fewest books. Treat the year as the middle of a range of about plus or
minus 15 years, and the era as the firmer answer.

### Type groups (our fonts)

**This part does not work yet, and is kept only as a weak hint.** Trained on drawn lines, it calls most real pages
"Unicode font" whatever their age. On held-out pages:

| Era of the page | closest: Karnata mission-press | Pre-Unicode DTP | Unicode |
|---|---|---|---|
| before 1901 | 28% | 5% | 67% |
| 1901-1950 | 7% | 3% | 90% |
| 1951-1985 | 4% | 5% | 92% |
| 1986-2005 | 13% | 12% | 75% |
| 2006 on | 3% | 20% | 77% |

It leans the right way (mission-press most often before 1901, pre-Unicode most often after 1985) but is wrong on most
pages. Drawn lines are too clean and too alike, even roughened: the gap between a drawn line and a scanned one is
bigger than the gap between two typefaces. Matching each page to the font centroids after scaling real and drawn
measures separately did no better (8% mission-press before 1901). What would fix it is real pages with known typefaces:
for example a few hundred lines from books known to be printed at the Basel Mission or Wesleyan presses, and from books
known to be set in Nudi, Baraha or ShreeLipi. The era model already learns typefaces from real pages; it just names
them by era, not by font.

## Limits

- **The labels are the Archive's years, and some are wrong.** A record can carry the year of a reprint, the year a
  magazine volume was bound, the year it was scanned, or a guess. Each wrong year is a page taught to the wrong era
  and a test book marked wrong when the finder may be right. The scores are therefore a floor more than a ceiling.
- **A reprint looks like its type, not its date.** A 1990s offset reprint of an old book can keep its old type.
- **Eras blur at the edges.** Presses changed over years, not on 1 January of a boundary year, and small presses kept
  old type for decades. The "within one era" score is the fairer measure for such books.
- **Our fonts are revivals and digital fonts.** There are no fonts here for the hot-metal type of 1900-1985, so the
  type groups can't name it; and drawn lines, even roughened, are cleaner than real scans, which pulls real pages
  towards the clean digital fonts (see [Type groups](#type-groups-our-fonts)).
- **The collection is uneven.** There are far fewer books before 1900 (a few hundred) than after 1985 (many thousands),
  and some kinds of book (magazines, government reports, textbooks) cluster in some decades. The finder may partly learn
  the kind of book rather than the date.
- **It learns from one collection.** Pages from other scanners or libraries may score worse.

## Files

| File | What it is |
|---|---|
| `typeface.py` | the finder: `guess`, and `pages`, `fonts` and `fit` to rebuild it |
| `.github/workflows/typeface.yml` | measures the dated pages and the font lines, trains, scores, publishes |
| `docs/typeface.js`, `docs/model-typeface/` | the same finder on the test page: `cnn.onnx` gives each line's 512 convolution numbers, `typeface.json` holds the `shape` model (both from `export_typeface.py`) |
| `typeface_check.py`, `typeface_check.js` | runs `typeface.js` in Node on pages and compares it with `typeface.py` |
| release `typeface` | `typeface.pt` (the model), `typeface-score.json` (every score, with each held-out book and its guess), and the measures it was trained on (`pages-*.npz`, `fonts.npz`; numbers only, no page pictures or text) |

To rebuild: run the workflow (Actions, "Typeface and date finder"), or locally with archive.org reachable:

```sh
.venv/bin/python typeface.py pages books.csv out/pages.npz --per-era 160 --pages 4
bash fetch_fonts.sh && .venv/bin/python typeface.py fonts out/fonts.npz
.venv/bin/python typeface.py fit out/typeface out/pages.npz --fonts out/fonts.npz
```

After a rebuild, run `export_typeface.py out/typeface/typeface.pt` so the test page gets the new model.

The page measures depend on the OCR model they were made with (`seeds/lstm-r2r3.pt`); `guess` warns if another one is used.
