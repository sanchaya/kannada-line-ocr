# The SOK test set

About 50 pages from Servants Of Knowledge (SOK) books on the Internet Archive, proofread by hand, that score our model and Tesseract on the kind of pages SOK actually scans. They are held out of training for good, so the score stays honest.

## The pages

`testset.py candidates` and `testset.py fetch` pick the pages from the full read of SOK's Kannada books (releases `ia-full` and `ia-full-results-*`); the **SOK test set** workflow (`testset.yml`, run with *pick* ticked) does both and commits the result. Run it again to fill groups that came out short: pages already picked, checked or not, stay as they are, and no two pages come from the same work (two scans of one book, or two issues of one magazine).

- **Only books whose pages may be shown in public:** an open licence on the Archive item, or printed in 1925 or before, since the images sit in this public repository.
- **Not from books already in training:** no book that has lines in `corrections/`.
- **Spread out:** before 1901 (5), 1901–1950 (7), 1951–1985 (8), 1986–2005 (8), 2006 on (6), each with up to 2 pages of verse; magazines and two-column pages (6); and Sanskrit (4), Tulu (3) and Konkani (3) in Kannada script, from the language spotter. One page per work.
- **Ordinary text pages:** from the middle 70% of books of 20 pages or more, with at least 10 lines, mostly Kannada letters and a mean confidence of 0.75, so not covers, pictures or tables. The choice among the pages that pass is a fixed hash of the book and page, so it can be redone.

`docs/testset/sok/manifest.csv` lists each page: file, Archive identifier, page file number (`leaf`, counted from 0 in the book's JP2 files), title, year, era, kind (prose, poetry or columns), language and licence. Kind and language are guesses from the line layout and the spotter; the proofreader corrects them. The full read of SOK's books is still running, and few SOK books with Tulu or Konkani text may be shown in public, so some groups come out short at first; the workflow summary says how many each group got, and a later run fills them.

## Proofreading

Open [proofread.html?test=sok](https://sanchaya.github.io/kannada-line-ocr/proofread.html?test=sok). It shows the next page still to check, read by the current model, with Tesseract's reading under each line. Check every line until it is exactly what is printed, set the language and kind if the guess is wrong, and tick **Every printed line is listed** only if the line finder missed nothing. **Save test page** works only once every line is checked, and gives `<file>-test.json`. Upload these to [docs/testset/sok/checked](https://github.com/sanchaya/kannada-line-ocr/tree/main/docs/testset/sok/checked).

A page takes about 15 minutes, so the whole set is about 12 hours of careful work, and it can be done a few pages at a time: the page keeps your progress in the browser.

## Kept out of training

- The saved files have their own format (`kannada-line-ocr test page 1`), which `corrections.py` refuses, and the normal proofreading page won't save a test page for training.
- `testset.py check` fails if a test page file or a test book is in `corrections/`, or if any training line in `corrections/`, `real/` or the real-scan lines shares 20 letters in a row with a checked test line. It runs in the corrections workflow before new lines are committed and in the test set workflow on every change to the checked pages or the training lines.
- `setup.sh` runs `testset.py holdout`, which removes from the training texts every paragraph that shares text with a checked test line, as `holdout.py` does for the other test pages.

## The score

On every change to the checked pages, the workflow scores the model in release `model` (read without the letter model, as the site reads) and Tesseract's best Kannada model:

- **line CER:** each checked line's saved image, read by both engines (Tesseract as one line, `--psm 7`), against its checked text; overall and by era, kind and language;
- **page CER:** pages marked complete, read whole by `read_page.py` and by Tesseract (`--psm 3`).

Until 40 pages are checked, `docs/testset/sok/score.json` holds only how many are done, and no score is reported: a handful of pages says little.
