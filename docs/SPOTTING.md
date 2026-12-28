# Language and script spotting: which language is each page in?

Most of SOK's books are in Kannada, but Kannada script also carries Sanskrit (stotras, Upanishads, Gita verses set
in Kannada prose), Tulu and Konkani, and many books mix English, tables and pictures into their pages. This page
is about `langid.py`, a small spotter that tags each line and each page with its script and language, so that each
page can be read with the right letter model and checked against the right word list. It covers how it works, what
it learned from and under what licence, how it is scored, what the scores mean, what it found in the Internet
Archive re-read, and its limits.

| | |
|---|---|
| Tells apart | Kannada, Sanskrit, Tulu and Konkani in Kannada script; Latin script; pages we could not read |
| How | counts of letter runs (one to four letters) for each language, and a count of letters by Unicode block |
| Learned from | MILE-IISc's checked Sanskrit, Tulu and Konkani pages (Apache 2.0) and Sanchaya's classical Kannada texts and word lists (CC BY-SA 4.0) |
| Size | 4.2 MB of counts (1.3 MB zipped), plain Python, no GPU, under 10 ms a page |
| Scored on | 250 MILE-IISc Kannada pages and 160 Sanskrit, Tulu and Konkani pages, each book's pages tagged by a spotter built without that book |
| Score | 97.5% of the pages we read held out of training tagged right; 83% of a hand-checked sample of lines |
| Used for | `read_lang.py` (reads each page with its own language's letter model and word list) and `spot_books.py` (tags every page of the re-read) |

## Try it

```
./setup.sh && ./fetch_scans.sh                     # the classical Kannada texts and MILE-IISc's scans
.venv/bin/pip install onnxruntime                  # only for the scoring scripts (spot_read.py, spot_scripts.py)
.venv/bin/python langid.py build data/langid.json  # learn the letter patterns (a minute)
.venv/bin/python read_lang.py build                # letter models and word lists for Sanskrit, Tulu, Konkani
.venv/bin/python read_lang.py page.png --ckpt ckpt/last.pt --words
== page.png: kannada, Tulu (Tulu 55%, Kannada 45%)
ನಿಕುಲು ಓಡೆ ಪೊವೊಂದುಲ್ಲೊರು?
...
.venv/bin/python langid.py tag data/langid.json book.txt   # a text file, pages split by form feeds
```

## How it works

**Script first.** Every letter of the page is counted by its Unicode block: Kannada, Latin, Devanagari, or other.
Kannada digits are left out, since numbers say nothing of language.

**Pages we could not read.** Our reader has only ever learned Kannada script. Shown Devanagari or Malayalam, it
still writes Kannada letters, but with low confidence (about 0.55 and 0.62, against 0.98 for Kannada, and 0.93 or
more on every one of MILE-IISc's real Kannada pages but two). So a page whose lines have a mean confidence under
0.65 is tagged **unread**: another script, a picture, handwriting or a badly
damaged page. A page with fewer than 20 letters is tagged **none** (blank pages, plates, a lone page number).

**Latin script.** A page that is more than half Latin letters is tagged **latin**. We do not name its language,
because our reader reads Latin letters poorly and also reads Tamil as Latin letters (see [Other scripts](#other-scripts)).

**Language within Kannada script.** For each language we counted every run of one to four letters in its
training text, with the space before and after a word, so word beginnings and endings count too. A line goes to
the language whose counts make it likeliest (naive Bayes, add-k smoothing with k = 0.5, runs seen once dropped).
Each language has its own giveaways: Sanskrit has no short e or o (ಎ ಒ ೆ ೊ) and ends many words in ಃ;
Tulu has ಡ್, ಉಲ್ಲ, ಎಂಚ; Konkani has ಆಸಾ, ಜಾಲ್ಯಾರ್. Lines with fewer than eight Kannada letters
(headings, numbers) are left untagged.

**A page** adds up the scores of all its lines and goes to the likeliest language. It also reports the share of
its Kannada letters that each language took, because many books set Sanskrit verses inside Kannada prose and a
single page tag hides that. A page leaves Kannada only when the other language is clearly likelier (by 0.1 nats per
letter run), fits the page well (a mean of at least −9.5 per letter run), the page has at least 200 Kannada
letters, and our reader read it with a mean confidence of 0.85 or more. Without that lean, badly read Kannada pages in the re-read (old print, gazette tables, English mixed in)
drifted to Konkani, because a page that fits no language well fits the smallest table a little less badly. The
numbers behind these thresholds are in [The Internet Archive re-read](#the-internet-archive-re-read).

## What it learned from

| Language | Text | Lines | Licence |
|---|---|---|---|
| Kannada | [Sanchaya's classical Kannada texts](https://github.com/sanchaya/classical-kannada), and the headwords of Kittel's and the Alar dictionaries ten to a line, for modern spellings | 164,437, and the Kannada lines taken out of the other books | CC BY-SA 4.0 (texts); word lists as in [docs/words](https://github.com/sanchaya/kannada-line-ocr/tree/main/docs/words) |
| Sanskrit | [MILE-IISc SanskritPagesUsingKannadaScript](https://github.com/MILE-IISc/SanskritPagesUsingKannadaScript), 3 books, 100 pages | 686 kept | Apache 2.0 |
| Tulu | [MILE-IISc TuluDocuments](https://github.com/MILE-IISc/TuluDocuments), 6 books, 300 pages | 1,648 kept | Apache 2.0 |
| Konkani | [MILE-IISc KonkaniDocumentsInKannadaScript](https://github.com/MILE-IISc/KonkaniDocumentsInKannadaScript), 4 books, 200 pages | 884 kept | Apache 2.0 |

MILE-IISc's Kannada benchmark pages ([Kannada-OCR-test-images-with-ground-truth](https://github.com/MILE-IISc/Kannada-OCR-test-images-with-ground-truth))
come with no licence, so they are used only to score, never to learn from, and nothing from them is stored here.
The counts file (`data/langid.json`) is built on your computer by `langid.py build`; it is not in the repo.

**Cleaning the training text.** MILE's Sanskrit, Tulu and Konkani books are not all one language. The third Sanskrit
book is a Gita with a Kannada meaning under every verse, the first Tulu book is a phrasebook with Kannada beside the
Tulu, the first Konkani book prints Kannada vachanas beside their Konkani translation, and the classical Kannada texts
quote Sanskrit verses. Learned as they are, the Sanskrit counts would hold half Kannada. So, before counting:

- Sanskrit: any line with a short e or o is Kannada (Sanskrit has neither). 
- Tulu and Konkani: each line is moved, over four rounds, to whichever of two tables (Kannada, or the book's own
  language as it now stands) makes it likelier, with its own counts taken out first, and only when it is clearly
  likelier there (0.15 nats per letter run). Lines moved out are added to the Kannada table.
- Kannada: long lines of the classical texts with no short e or o are Sanskrit verses, and are dropped.

Of the source lines, this kept 686 of 787 Sanskrit, 1,648 of 1,847 Tulu and 884 of 950 Konkani as their own language.

## Scores

### Pages

Kannada was scored on MILE-IISc's 250 Kannada pages, whose text the spotter never saw. Sanskrit, Tulu and Konkani
were scored **leave one book out**: each book's pages were tagged by a spotter built without that book, so the
book's subject, author and typesetting were all new to it. Each page was tagged twice: from its checked text, and
from our own reading of it (round 4 of the line model; only the pages held out of the line model's training).

| Pages | From the checked text | From our reading |
|---|---|---|
| Kannada | 250 of 250 (100%) | 250 of 250 (100%) |
| Sanskrit | 37 of 60 (62%) | 8 of 12 (67%) |
| Tulu | 56 of 60 (93%) | 12 of 12 (100%) |
| Konkani | 25 of 40 (63%) | 5 of 8 (63%) |
| All | 368 of 410 (90%) | 275 of 282 (97.5%) |

The misses are almost all in three places, and two are pages that really are mixed:

- **The Gita with its Kannada meaning** (Sanskrit book 3): all 20 pages come out Kannada, because the Kannada
  meaning has more letters than the verse. The page's shares show it: Sanskrit takes 24% to 42% of the letters.
- **The vachanas beside their Konkani** (Konkani book 1, 5 pages) and **the Tulu phrasebook** (Tulu book 1, 4
  pages) come out Kannada for the same reason, with Konkani or Tulu at 29% to 48%.
- **Sanskritised Konkani verse** (Konkani book 2): 10 pages come out Sanskrit. This is a real error. The book is
  devotional verse in a high Sanskrit style, and with that book left out the spotter has seen no Konkani like it.

Leaving out the three mixed books, it tags 37 of 40 Sanskrit, 50 of 50 Tulu and 20 of 30 Konkani pages right from
the checked text.

### Lines

Lines are harder: a short line holds few letters, and a Sanskrit quotation inside Konkani is Sanskrit. Of our own
readings of held-out lines, these shares were tagged as their page's language: Kannada 94%, Tulu 91%,
Sanskrit 64%, Konkani 65%. That counts a Kannada meaning line on a Sanskrit page as wrong even when it is right,
so we also checked a random sample of 136 lines of 12 letters or more by hand (headers and lists of names left out):

| Lines | Right | What the misses were |
|---|---|---|
| Sanskrit | 32 of 39 | 4 taken for Konkani, 3 for Kannada |
| Tulu | 39 of 40 | 1 taken for Kannada |
| Konkani | 24 of 39 | 7 verse lines taken for Sanskrit, 5 for Kannada, 3 for Tulu |
| Kannada | 18 of 19 | 1 taken for Tulu |
| All | 113 of 136 (83%) | |

So a page tag is worth trusting; a single line's tag, less so, and least for Konkani.

### Other scripts

Our books also hold Devanagari, Telugu, Tamil and Malayalam. We have no checked pages of those, so `spot_scripts.py`
drew 200 MILE Kannada lines again in each script (the Indic Unicode blocks line up letter for letter, so this is a
transliteration; Tamil lacks many letters, which were left out), set them in Noto fonts, roughened them like old
print, read them with the model on the test page (rounds 4 and 5 averaged) and grouped them 25 lines to a page:

| Drawn in | Our reader's confidence | Pages tagged |
|---|---|---|
| Kannada | 0.98 | 8 of 8 Kannada |
| Devanagari | 0.55 | 8 of 8 unread |
| Malayalam | 0.62 | 8 of 8 unread |
| English (Latin) | 0.78 | Latin |
| Tamil | 0.85 | Latin: our reader takes Tamil letters for Latin ones |
| Telugu | 0.91 | **Kannada**: Telugu letters are close enough to Kannada that our reader reads them as Kannada words |

Devanagari and Malayalam pages are caught, Malayalam only just: its confidence sits 0.03 under the line. Tamil pages end up as Latin, which at least keeps them out of Kannada.
Telugu is not caught: its pages read as poor Kannada and are tagged Kannada. Their fit is a little worse (−9.0 to
−9.2 per letter run, against −8.7 to −8.8 for the same lines in Kannada), but real Kannada pages reach that too, so
fit alone cannot flag them. Telugu needs a check on the page image, not the text.

## Reading each page in its own language

`read_lang.py` reads a page greedily, tags it, and for a Sanskrit, Tulu or Konkani page searches the same letter
probabilities again with that language's letter model (a letter 5-gram like `lm.py`'s, built from the cleaned
MILE text, weight 0.1). With `--words`, words found in that language's word list (`docs/words/LANG/words.txt`,
from the same text) count as found, besides the Kannada lists. Kannada pages stay greedy, since round 4's model
reads Kannada better without a letter model.

Scored on the held-out pages, each with letter models and word lists built without that page's book:

| | Sanskrit | Tulu | Konkani |
|---|---|---|---|
| Letters | 4,777 | 18,152 | 9,061 |
| Characters wrong, greedy | 1.59% | 0.82% | 1.98% |
| with the Kannada letter model | 1.59% | 0.85% | 2.06% |
| with its own letter model | **1.57%** | **0.80%** | **1.94%** |
| Correct words found, Kannada lists | 85.6% | 76.5% | 72.8% |
| Correct words found, Kannada lists and its own list | **88.2%** | **90.3%** | **82.3%** |

The letter models help only a little (1% to 3% fewer errors), as on Kannada: the line model already reads these
pages well. The Kannada letter model makes them worse, which is the reason to pick by language. The word lists
help more: words that the proofreading page would wrongly flag as unknown fall by 18% (Sanskrit), 59% (Tulu) and
35% (Konkani). Built from all of MILE's text, the published lists hold 1,569 Sanskrit, 6,076 Tulu and 3,473
Konkani words.

## The Internet Archive re-read

`spot_books.py` tagged every page of the full re-read published so far (release `ia-full-results-0`, batches 0 to
39 except 19 and 38): 534 books and 101,464 pages. The per-book table is
[docs/languages/books.csv](https://github.com/sanchaya/kannada-line-ocr/blob/main/docs/languages/books.csv): pages
under each tag, the book's language (the language of most of its read pages), and the share of its Kannada-script
letters each language took.

| Pages tagged | Pages | Share |
|---|---|---|
| Kannada | 75,363 | 74.3% |
| Sanskrit | 52 | 0.05% |
| Tulu | 55 | 0.05% |
| Konkani | 187 | 0.2% |
| Latin script | 9,890 | 9.7% |
| Unread (confidence under 0.65: pictures, tables, damaged or other-script pages) | 11,687 | 11.5% |
| None (fewer than 20 letters: blank pages, plates) | 4,230 | 4.2% |

Every one of the 533 books with read pages comes out Kannada as a book; the 534th has no page we could read.
That matches what SOK scanned. The 294 pages tagged Sanskrit, Tulu or Konkani are leads to check, not facts. We read
a random 14 of them: 2 were Sanskrit as tagged (verses in the Ishavasya Upanishad and a Ramayana mangala in a bhajan
book), 2 were in a language the spotter does not know (Hindi bhajans in Kannada script, taken for Konkani, and
children's stories in a Kannada dialect, perhaps Arebhashe, taken for Tulu), and 10 were Kannada: gazette tables
and lists full of English words in Kannada letters, an index of English names, music notation (sa ri ga ma),
and a newspaper page with a run of broken letters.

The books with the most Sanskrit pages are worship and Upanishad books, as one would hope:
`ang.devapujapaddhati0000unse` (11 of 40 pages; 34% of its Kannada-script letters tagged Sanskrit),
`ang.bhaktibhajanamal0000unse` (11 of 96), `ang.haridasaruhadida0000prof` (8 of 536),
`ang.ishavasyaupanish0000srib` (7 of 62) and `ang.mandukyaupanisha0000sris` (6 of 424). A book's letter shares are
noisier than its page counts: badly read lines are still tagged one by one, so most Kannada books show a few per
cent of Konkani or Tulu letters. Read the shares as "how much of this book might not be Kannada", and look at the
pages before trusting them.

**Setting the lean toward Kannada.** On the first five batches (8,764 pages that our reader read as Kannada script),
the plain spotter sent 479 pages to Sanskrit, Tulu or Konkani. We read a random sample of 24 of them: every one was
Kannada read badly (dictionary pages mixing old Kannada and English, tables, indexes, address lists, pages of
broken letters), not another language. Their fit was poor (median −9.66, against −8.85 for pages tagged Kannada),
and their lead over Kannada small. On the held-out test pages, Sanskrit, Tulu and Konkani pages tagged right fit at
−9.5 or better and lead Kannada by 0.1 or more, all but 4 of 147. Requiring both left 85 of the 479. A sample of 20
of those was still all Kannada: short pages, such as a gazette page with only a date line, or lists of numbers.
Requiring 200 Kannada letters (the smallest Sanskrit test page has 223) took out the short ones.

Over all the batches that still left 2,139 pages tagged Konkani, 1,891 of them in the 100 issues of the Karnataka
Rajyapatra (the state gazette): tables read as runs of broken letters. These pages were read with low confidence
(median 0.65), while the pages of real Sanskrit books and the dialect book were read at 0.87 or more (5th
percentile), and MILE's test pages at 0.94 or more. So a page must also be read with a confidence of 0.85 to leave
Kannada. On the test pages the lean costs 4 pages of the Gita with its Kannada meaning, which go from Sanskrit to
Kannada; nothing else changes (97.5% of the pages we read, as before).

## Files

| File | What it does |
|---|---|
| `langid.py` | the spotter: `build`, `tag`, and a self-check |
| `read_lang.py` | reads a page with its language's letter model and word list; `build` makes them, `eval` scores them |
| `spot_read.py` | reads MILE's Kannada, Sanskrit, Tulu and Konkani test pages once, for the scores (`onnxruntime` only) |
| `spot_eval.py` | the page and line scores above, leave one book out |
| `spot_scripts.py` | the other-scripts check |
| `spot_books.py` | tags every page of the re-read's result batches and writes one row per book |
| `docs/words/sa`, `tcy`, `kok` | the Sanskrit, Tulu and Konkani word lists |
| `docs/languages/books.csv` | the re-read's books, tagged |

## Limits and next steps

- **Telugu reads as Kannada.** A check on the page image (Telugu's tick marks above the letters) would catch it.
- **Konkani in a Sanskrit style** is taken for Sanskrit, and single Konkani lines are often taken for something else.
  More Konkani text, above all verse, would help most. So would Havyaka, Arebhashe and other Kannada dialects: the
  spotter knows only standard Kannada, so dialect pages may drift to Tulu.
- **Mixed pages get one tag.** The letter shares say more than the tag; a page that is 40% Sanskrit is both.
- **Latin pages get no language.** English and other Latin-script languages would need a Latin reader first.
- **Sanskrit's training text is small** (686 lines from 3 books, one of them a list of names of God).
- **Page tags depend on reading.** A badly read page drifts. The lean toward Kannada keeps such pages Kannada, which
  is right for SOK's books but would hide a real Sanskrit page that our reader read badly.
- The thresholds (0.65 for unread; 0.1, −9.5, 200 letters and 0.85 for leaving Kannada) were set by looking at these
  same test pages and at the re-read, so the page scores above are a little kind to them.
