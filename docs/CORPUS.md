# The Kannada corpus

A Kannada text collection made from Servants Of Knowledge's Kannada books on the Internet Archive, read again page by page with this project's model (the [full read](../ia_full.py)). Every book's text is cleaned, kept with its Archive identifier and page numbers, and counted into word lists. You can [search it here](https://sanchaya.github.io/kannada-line-ocr/corpus.html) and download its word lists; the cleaned book text itself is kept private for now.

The full read covers 37,302 books and about 3.15 million pages in 1,420 batches. It runs on GitHub Actions and takes about two weeks, so the corpus grows every day until it is done.

## What you get

| What | Where | What is in it |
|---|---|---|
| Cleaned text, one zip per batch of about 3,000 pages | releases `corpus-0`, `corpus-1`, `corpus-2`, file `corpus-NNNN.zip`, in the private repo `sanchaya/kannada-ocr-results`: the book text is not public for now | `texts/ID.txt`: each book's kept lines; each page opens with a line `## page N`, where N is the Archive's page (leaf) counted from 1. `lines/ID.tsv`: page, line, confidence, flag and text of every kept line. `stats.json`: each book's counts. `words.tsv.gz`: word, book, count |
| Word list | release `corpus`, `words.tsv` | words seen 5 or more times in 3 or more books, with their count and number of books, most used first. Words people confirmed on the word check page are in it however rare, and words they found to be misreadings are left out |
| Word list in spelling-check form | release `corpus`, `lex-corpus.txt` | the same words, one per line, in the spelling `lexicon.py` matches on. The spell check does not use it (see below) |
| Long word list | release `corpus`, `words-all.tsv.gz` | every word seen twice or more, misreadings included |
| Book list | release `corpus`, `books.json` | every book: identifier, title, year, licence, pages, kept lines, words, share of known words, batch |
| Running totals | release `corpus`, `state.pkl.gz` | what `corpus.py merge` adds each new batch to |
| Search files | branch `corpus-data` | what the [search page](https://sanchaya.github.io/kannada-line-ocr/corpus.html) reads: `stats.json`, `books.json` and `w/*.json`, one file per first letter and sign |

`ID` is the Archive identifier, so `https://archive.org/details/ID` is the book's page, and `## page N` is the same page as the Archive's page N.

## How it is made

`corpus.py` does all of it; [`.github/workflows/corpus.yml`](../.github/workflows/corpus.yml) runs it every night (2:10 AM in Bengaluru) and whenever it is started by hand.

1. **Read.** The full read (`ia_full.py`) gives every page's lines with the model's confidence. Only batches whose read is finished are used; a batch that stopped part way is used once it is read again in full.
2. **Leave out what isn't book text.** Each line is checked in turn:
   - *Low confidence*: lines read with under 50% confidence, mostly pictures, ornaments and stains read as letters.
   - *Page numbers*: lines of only digits (Kannada or Arabic) and punctuation.
   - *Noise*: lines with fewer than three letters, lines of scattered single letters with no word of three letters or more, and lines that are mostly dandas and bars (how rules and borders get read).
   - *Running heads and feet*: a first or last line that, digits aside, is the same on 3 or more pages and on at least 5% of the book.
3. **Flag what may be wrong.** Kept lines read with under 80% confidence are marked `low` in `lines/ID.tsv`. They stay in the text, but are not counted in the word lists.
4. **Leave out whole items.** Lists of people, such as voter rolls, are not put in the corpus, because they hold names, ages and addresses of private people. Items whose Archive rights say they are protected by copyright are left out too.
5. **Count.** A word is a run of Kannada letters and signs with at least one letter; digits, Latin letters and punctuation split words. Counts come from the kept lines that are not flagged low. Each book also gets the share of its words found in the [Kittel and Alar word lists](https://github.com/sanchaya/kannada-line-ocr/blob/main/docs/words/README.md) (`known`): a rough guide to how well it read, and low for books in Sanskrit, Tulu or Konkani in Kannada script.
6. **Fold in and publish.** Each new batch's counts are added to the running totals, and the word lists, book list and search files are written again.

`python3 corpus.py test` checks the rules; `python3 corpus.py book ID.json` prints one book's cleaned text, to try them on a book.

## Sizes

From the first 35 batches (490 books, 93,042 pages), built on 28 December 2026:

| | |
|---|---|
| Lines read | 6.17 million |
| Lines kept | 2.65 million (43%), of which 375,869 flagged low |
| Left out | noise 1.50 million (24%), page numbers 1.00 million (16%), low confidence 1.00 million (16%), running heads 19,897 (0.3%) |
| Words counted | 11.7 million, about 125 a page |
| Distinct words | 1.59 million, of which 142,016 seen 5+ times in 3+ books |
| Words found in the Kittel or Alar word lists | 93% |
| One batch's zip | 3 to 10 MB |

Many lines left out as noise are English: these batches hold government gazettes and reports in English, which the model reads as Kannada-looking noise. For the whole collection the corpus comes to roughly 400 million words and about 10 GB of zips. The search page shows the counts as they stand.

## The corpus words and the spell check

The Try and proofreading pages underline words that are in none of the word lists in `docs/words`. We tested whether adding the corpus's likely words as a third list would help, with `lexcheck.py`: it reads the 250 MILE-IISc Kannada test pages with the site's model (8,272 lines, 2.02% of characters wrong) and lines each word read up with the true text.

| | Right words flagged (false flags) | Misread words flagged |
|---|---|---|
| Kittel and Alar lists | 2,043 of 43,052 | 993 of 4,362 |
| with the corpus words added | 669 | 318 |

The corpus words clear 1,374 false flags, but 675 of the 993 misreads the lists catch stop being flagged too: about two thirds of each. A third of flagged words are real misreads either way, so the check would only flag fewer words, not better ones. On the 16 pages the model is scored on the result is the same (82 of 151 false flags cleared, 30 of 54 caught misreads hidden). The reason is that the corpus is read by the same model, so a misreading it makes often turns up often in the corpus. So the spell check leaves the corpus list out.

What does go in is what people check. Words confirmed on the word check page (`wordcheck.py`, `docs/words/checked.txt`) are used by the spell check on the Try and proofreading pages, by `read_page.py --words`, and by the corpus build, which keeps them in `words.tsv` however rare. Words found there to be misreadings (`docs/words/misreads.tsv`) are taken out of `words.tsv`. When people agree on the right word for a misread one (`docs/words/fixes.tsv`), the right word is kept in `words.tsv` however rare and the misread one is taken out. The corpus is rebuilt every night, so each night's word list carries the answers given so far. To test a list again, for example after a new model: `python lexcheck.py MILE_DIR LIST.txt`.

## Licences

- **Book text.** Each book's text comes from its Internet Archive item and carries that item's terms; `books.json` lists the licence or rights of each one. Of the 37,361 items, 5,402 carry a Creative Commons licence or public domain mark (most CC BY-NC 4.0 or CC BY-NC-SA 4.0); the rest state none. Servants Of Knowledge put these books on the Archive as government publications or as works cleared for public release.
- **Word counts, word lists and the book list** (`words.tsv`, `words-all.tsv.gz`, `lex-corpus.txt`, `books.json`, the search files): [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), the same as the Kittel word list. Credit them as “Kannada corpus word counts, Sanchaya (github.com/sanchaya/kannada-line-ocr)”, and share what you make from them under the same licence.
- **Code** (`corpus.py`, the workflow and the search page): as the rest of this repository.

## Limits

- **It is machine-read text.** The model reads about 2 to 3 letters in 100 wrongly on clean print (see [Results](RESULTS.md)), more on old, faded or decorated pages. Nobody has proofread it. Words split by a space that isn't there (ಮಾ ವನ) are a common error.
- **Old letter forms are read as modern ones.** Text in ಱ and ೞ, and old-style vowel signs, may come out in their modern spelling or misread.
- **Only Kannada script.** English and other Latin-script lines are read as noise and mostly left out. Pages in Sanskrit, Tulu or Konkani written in Kannada script are kept, and the full read now tags each page's language beside its text, but the corpus does not use those tags yet.
- **Tables, verse and two-column pages** may be read in the wrong order, or across both columns, where the column finder misses.
- **The rules leave some real lines out and keep some noise.** Very short lines of real words (two short words) can be taken as noise; noise with a long run of letters can stay.
- **Counts are rounded down for very rare words.** Once the totals hold 8 million distinct words, words seen only once are let go to keep within a runner's memory.
- **One reading per batch.** If a batch is read again with a newer model, the corpus keeps the first full reading until the totals are made again from scratch.
- **Search finds whole words and their starts**, only among words seen 5+ times in 3+ books, and shows the 10 books that use a word most (3 for words seen fewer than 50 times). Full-text search inside every book needs the downloads.
