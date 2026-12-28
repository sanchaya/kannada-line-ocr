# Catalogue help

Many of Servants Of Knowledge's Kannada books on the Internet Archive have a thin record: no author, no publisher, no
year, or a title spelt only in Latin letters. The book itself usually says all of this on its title page and on the
page behind it (the imprint page). The full re-read of the collection ([ia_full.py](https://github.com/sanchaya/kannada-line-ocr/blob/main/ia_full.py))
gives us the text of those pages, line by line, with the size and place of each line. `catalogue.py` reads the title
and imprint pages from that text, compares what it finds with each item's current Archive record, and lists what
could be added or checked.

**Nothing is written to the Archive.** The output is a list of suggestions for a person to look at, each with the
page it came from. Changing a record on the Archive is a separate step that waits for a yes from whoever looks after
the collection.

- Review the suggestions: [catalogue.html](catalogue.html)
- The files behind it: release [catalogue](https://github.com/sanchaya/kannada-line-ocr/releases/tag/catalogue)
- The code: [catalogue.py](https://github.com/sanchaya/kannada-line-ocr/blob/main/catalogue.py) and
  [.github/workflows/catalogue.yml](https://github.com/sanchaya/kannada-line-ocr/blob/main/.github/workflows/catalogue.yml)

## What it reads

For each book it tries to read:

| Field | Where it usually is | Compared with the record's |
|---|---|---|
| title | the largest line on the title page | `title` |
| author | a labelled line (ಲೇಖಕರು, ರಚನೆ, ಇವರಿಂದ…) or the short line under the title | `creator` |
| editor | a labelled line (ಸಂಪಾದಕರು, ಸಂಪಾದನೆ, ಸಂಗ್ರಹಕಾರರು…) | `contributor`, then `creator` |
| translator | a labelled line (ಅನುವಾದಕರು, ಭಾಷಾಂತರ, ಕನ್ನಡಕ್ಕೆ…) | `contributor`, then `creator` |
| publisher | a labelled line (ಪ್ರಕಾಶಕರು…) or a line naming a ಪ್ರಕಾಶನ, ಗ್ರಂಥಮಾಲೆ, ವಿಶ್ವವಿದ್ಯಾಲಯ… | `publisher` |
| place | the town on the publisher's line or just under it | the town named in `publisher` |
| year | the printing lines on the imprint page | `year`, then `date` |
| first printing | the earliest year when several printings are listed | (shown, not compared) |
| edition | ಮೊದಲ ಮುದ್ರಣ, ಎರಡನೆಯ ಆವೃತ್ತಿ, 3ನೇ ಮುದ್ರಣ… | the Archive has no field for it |
| printer | ಮುದ್ರಕರು, ಮುದ್ರಣಾಲಯ, ಪ್ರೆಸ್… | used only to keep the printer out of the publisher |

## How it finds the pages

The full read stores, for every page, the lines it read, each line's box on the page and the model's confidence. The
reader uses only lines the model was fairly sure of (confidence 0.75 or more, at least two Kannada letters, and not
mostly marks such as a row of ornaments read as dots).

1. **Body text height.** The median height of the good lines on leaves 14 to 53 is taken as the book's ordinary type
   size. Everything else is measured against it.
2. **The title page.** Among the first 14 leaves, a title page has between 1 and 18 good lines and at least one line
   1.3 times the body height or more. Each such leaf is scored: the taller its largest line, the better; fewer lines
   are better; a publisher or place line on the same page helps; later leaves count a little less. The best leaf is
   the title page.
3. **The title.** The tallest line on that page that looks like a title: at least three Kannada letters, ten words
   or fewer, words of real length (so an alphabet chart is not taken), not a publisher, place or year line, not a
   front-matter heading (ಮುನ್ನುಡಿ, ಪೀಠಿಕೆ, ಅರ್ಪಣೆ, ಪರಿವಿಡಿ, ಪ್ರಮಾಣ ಪತ್ರ, ಪರಾಮರ್ಶೆಗೆ ಮಾತ್ರ and others) and not a
   sentence (ending in a verb such as …ಬಹುದು, …ತ್ತದೆ, …ಲಾಗಿದೆ). Lines just above or below it in type at least three
   quarters as tall are joined to it, since long titles wrap.
4. **Which pages to search for the rest.** The title page, the two leaves after it (where the imprint usually is),
   the other front leaves and the last four leaves (older books put the printer's note at the end). A leaf counts
   only if it looks like front matter: 40 good lines or fewer and a median of five words a line or fewer, which keeps
   out prefaces and the body text. Only lines of ten words or fewer are read.
5. **Labelled lines.** A role word counts only where a label stands: at the start of the line, before `:` or `-`, at
   the end of the line, or as a "by" word (ಇವರಿಂದ, ಅವರಿಂದ, ವಿರಚಿತ, ರಚಿಸಲ್ಪಟ್ಟ, ಪ್ರಣೀತ) in a line of six words or fewer.
   The name is what is left once the label words are taken out; when the label stands alone, the name is the next
   line.
6. **Publisher without a label.** If no line is labelled, a short line (eight words or fewer) on the title page or the
   two leaves after it that names a publishing body (ಪ್ರಕಾಶನ, ಗ್ರಂಥಮಾಲೆ, ಪರಿಷತ್, ಅಕಾಡೆಮಿ, ವಿಶ್ವವಿದ್ಯಾಲಯ, ಇಲಾಖೆ,
   ಸಂಸ್ಥೆ, ಬುಕ್ ಹೌಸ್ and others) is taken.
7. **Author without a label.** If no line is labelled, a short line (one to four words) under the title, in type at
   least 0.8 of the body height and above the publisher's line, is taken as the author. It is surer when it has
   initials (ಜಿ. ಟಿ. …).
8. **Place.** A town from a list of about 45 Karnataka and Indian towns, with the spellings printers and the OCR use
   (ಬೆಂಗಳೂರು, ಬೆಂಗಳೂರ, ಮೈಸೂರು, ಮಹಿಶೂರ, ಮದರಾಸು, ಬೊಂಬಾಯಿ…), looked for on the publisher's line and the two lines after
   it first, then on the title page, then elsewhere.
9. **Year.** Years from 1700 to 2029 in Kannada or Arabic digits. A year in brackets after a name is a life
   (1911-1993), not the book's year, so it is skipped, and so are lines about founding, birth, death, price, phone
   numbers and page counts. A printing line (ಮುದ್ರಣ, ಆವೃತ್ತಿ, ಪ್ರಕಟಣೆ) is surest; a line with ಇಸವಿ, ಕ್ರಿ.ಶ., ©
   (which the model reads as 9 or @) comes next; a year alone on a short line is least sure. When several printings
   are listed, the latest is this copy's year and the earliest is the first printing.
10. **Edition.** An ordinal (ಮೊದಲ, ಎರಡನೆಯ, ದ್ವಿತೀಯ… up to ಹತ್ತನೆ, or 3ನೇ, 12ನೆಯ) on a printing line.

Each value carries a confidence between 0 and 1. It combines how the value was found (a labelled line is surer than
a guess from position, a printing line surer than a bare year) with the model's own confidence on the lines used.
For the title, it also rises with how much taller the title is than the body text.

## Which items it leaves out

About 22,000 of the 37,361 Kannada items are newspapers, magazines, gazettes and legislature debates (titles with
News Paper, ಪತ್ರಿಕೆ, ಸಂಚಿಕೆ, ರಾಜ್ಯಪತ್ರ, ವಿಧಾನಮಂಡಲ, gazette, journal and similar words). An issue has a masthead,
not a title page, and its largest line is a headline, so the reader makes no suggestions for them. They are counted
and left out of the scores.

## How it compares with the record

Names are compared through a rough Latin key, so ಜಿ. ಟಿ. ನಾರಾಯಣರಾವ್ and "Narayana Rao, G. T." meet: Kannada is
spelt out in Latin letters, honorifics (ಶ್ರೀ, ಡಾ., Prof., Smt.) and initials are dropped, the words are sorted, and
spellings that vary between writers are folded (aa and a, ee and i, sh and s, th and t, w and v and so on). Two
values agree when one key holds the other, when the keys are 70% alike, or when most words of the shorter value have
a close word in the longer one, comparing consonants alone as well, since the model swaps vowel signs more often than
letters. A record can list several names separated by `;`; the best one counts.

- A year agrees when any year we read appears in the record's year or date.
- A place agrees when the record's publisher names the same town, in Kannada or English.
- An editor or translator that matches nobody in the record is an addition, since the record has no field of its own
  for them. `contributor` is used only when it is a person, not the scanning body (Servants of Knowledge and the
  like).

Each field then falls into one of three groups:

- **fill:** the record has nothing (empty, unknown, anonymous and the like) and we read something;
- **check:** both have a value and they differ;
- **agrees:** both have the same value, so there is nothing to suggest.

A value becomes a suggestion only when it passes these checks:

- its confidence is 0.55 or more; to question a title, author or publisher the record already has, 0.7 or more,
  because the record is right there far more often than our reading;
- for a title, author, editor, translator or publisher, at least half its words are in the Kannada word lists
  (docs/words, with endings taken off as on the proofreading page); a garbled line fails;
- a person's name is five words or fewer, is not a sentence or a piece of one (no case endings such as …ಗೆ, …ಕ್ಕೆ,
  …ನ್ನು, …ಗಾಗಿ, …ಲ್ಲಿ), is not a heading or a board (ಸಂಪಾದಕ ಮಂಡಳಿ, ಸಮಿತಿ, ನಿರ್ದೇಶಕರು, ಪ್ರಧಾನ, ಪ್ರಾಯೋಜಕರು), and is
  not a single ordinary dictionary word (ಮೂಲ, ಪ್ರಧಾನ);
- a publisher names a publishing body (ಪ್ರಕಾಶನ, ಪರಿಷತ್ತು, ಇಲಾಖೆ, ಸರ್ಕಾರ and the other words in step 6) and is
  more than a label such as ಪ್ರಕಾಶಕರು or ಮುದ್ರಕರು.

## Accuracy

There are two measures.

**Agreement with the record.** For every field where both we and the record have a value, the share that agree.
The record is not always right, so this is a floor for our accuracy, not the accuracy itself; but it is free and it
covers every book. It is given twice: for everything read, and for the readings that pass the checks above, which are
the ones that can become suggestions. The review page shows the current figures. On the first 232 books
(December 28, 2026, with 284 serial issues left out):

| Field | Read | Both have one | Agree | Pass the checks, both have one | Agree |
|---|---|---|---|---|---|
| title | 123 | 123 | 22% | 95 | 28% |
| author | 71 | 66 | 27% | 24 | 42% |
| editor | 84 | 15 | 100% | 13 | 100% |
| publisher | 165 | 160 | 53% | 91 | 69% |
| place | 169 | 26 | 77% | 24 | 75% |
| year | 67 | 49 | 88% | 38 | 89% |
| edition | 89 | none | | | (all are additions) |

What this says plainly: the year, the place, the edition and the publisher are the useful parts, and most
suggestions are fills of fields the record leaves empty (the place above all). A year that differs from the record
is often this copy's reprint year where the record gives the first edition (ಚಿರಸ್ಮರಣೆ, for example, is the 10th
printing of 2013 and the record says 1955), which is worth knowing. Titles and authors are read correctly only when
the title page is printed clearly in Kannada type; decorative type, wood-block titles and pages in English are read
badly by a model trained on Kannada body text. That is why a title or author has to be very sure before it questions
the record.

**A checked sample.** Twenty-five books picked at random (fixed seed, so the same books each time) are on the review
page's "Check a sample" tab and in `sample.csv`. Each field read from them has a link to the page; a person marks it
right, partly right or wrong. That count is the real accuracy for each field. Until someone has checked the sample,
only the agreement figures above are known.

## The files

In the release `catalogue`:

- `meta.csv`: every Kannada SOK item's current record (identifier, title, creator, publisher, date, year, language,
  contributor, volume, page count), fetched from the Archive's scrape API at each run.
- `found.jsonl.gz`: what was read from each book, one JSON line per book, with the leaf, line and method behind each
  value and the version of the reader that read it.
- `suggestions.csv`: one row per suggestion: identifier, field, fill or check, the record's value, the suggested
  value, confidence, leaf, how it was found and the link to the page.
- `score.json`: the counts and agreement for each field.
- `sample.csv`: the 25-book sample, with a column for a person's mark.

In the repo, `docs/catalogue/review.json` is the same list in the shape the review page reads.

## The review page

[catalogue.html](catalogue.html) lists the suggestions, surest first, 100 to a page. You can filter by field, by fill
or check, by confidence and by book, open the page each value came from, show a small picture of that page, edit a
suggestion and accept or reject it. Your decisions stay in your browser (local storage) until you download them as a
CSV; nothing is sent anywhere. The "Check a sample" tab is the sample above.

A downloaded CSV of accepted suggestions is what a later upload step would read, once someone with the right to change
the records says yes to it.

## How it runs

The workflow `catalogue.yml` runs every day at 02:30 UTC (8 AM in India) and can be started by hand. Each run:

1. fetches every Kannada item's record from the Archive (archive.org is reachable from GitHub's machines);
2. downloads the results of the full read batch by batch (releases `ia-full-results-*`), reads the title and imprint
   pages of every batch not read before, and deletes the batch again, so the runner never holds more than one batch;
3. keeps what it read in `found.jsonl.gz`, so the next run reads only new batches. When the reader changes,
   `READ_V` in catalogue.py goes up and every batch is read again;
4. compares, writes the files above to the release and commits `docs/catalogue/review.json` for the site.

As the full read goes through the collection (about 15 days for all 37,000 items), the list grows each day.

To run it yourself:

```
python3 catalogue.py test                                  # self-check on made-up pages
python3 catalogue.py meta catalogue/meta.csv               # needs archive.org
python3 catalogue.py read batch-0001.zip --name batch-0001.zip > catalogue/found.jsonl
python3 catalogue.py suggest catalogue/meta.csv catalogue/found.jsonl --out catalogue --review docs/catalogue/review.json
```

It needs only Python's standard library.

## Limits

- The model is trained on Kannada. English lines on an imprint page (common after 1970) come out garbled, so an
  English publisher's name or year is often missed.
- Large display type, wood-block titles and hand-lettered covers are read worse than body text.
- Books with no title page (pamphlets, school texts that start straight away, volumes of a set where only the first
  has a title page) give no title, or a section heading.
- Agreement with the record is only a floor: where we and the record differ, either side may be wrong.
- The place list holds about 45 towns; a publisher in a smaller town gets no place.
- Serial issues are left out entirely.
