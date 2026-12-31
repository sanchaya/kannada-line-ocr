# Kannada text check

A checker that reads Kannada text and suggests fixes for words that may be wrong. It never changes the text itself: it hands back the words, the suggestions, likeliest first, and how sure it is, and the page or program using it decides what to show.

The same checker runs in a browser or Node (`kntc.js`) and in Python (`kntc.py`), with the same data files and the same answers.

```js
// browser
<script src="kntc.js"></script>
KNTC.load('data/').then(c => c.check('ನಾನು ಶಾಲೆಗಂ ಹೋದೆನು'))
// [{start: 5, end: 11, word: 'ಶಾಲೆಗಂ', kind: 'form', suggestions: ['ಶಾಲೆಗೆ', 'ಶಾಲೆಗಳ', 'ಶಾಲೆಗೂ', ...], confidence: 0.994}]
```

```python
from kntc import Checker
Checker().check('ನಾನು ಶಾಲೆಗಂ ಹೋದೆನು')
```

Each flag has:

- `start`, `end`: where the word is in the text (string offsets, the same in Python and JavaScript for Kannada).
- `kind`: `form` when the word is not a known Kannada word, `context` when it is a real word but a word one letter away fits its neighbours much better (ಮನೆಗಂ where ಮನೆಗು or ಮನೆಗೆ fits).
- `suggestions`: up to five known words one edit away, best first. Edits that OCR makes often (a vowel sign swapped or dropped, ು read as ಂ) cost less than others.
- `confidence`: from 0 to 1, how much of the word's chances go to the suggestions rather than to the word as it stands. A word with no suggestion is only unknown, at 0.

Facts (names, dates, numbers) are left alone. OCR text should copy what the book prints, even where the book is wrong.

## How it works

`data/words.tsv` holds 244,599 words with their counts and `data/pairs.tsv` holds 162,895 word pairs, from 202 million words of Kannada books read by the OCR (the corpus). A word is kept when it is seen 50 or more times in two or more books, so one book's misreads stay out. Words people marked as misreads on the word check page are left out, and words they confirmed are kept. Every book of the SOK test set is left out of the counts.

For each word the checker tries every one-letter change, keeps the changes that are known words, and ranks them by how common they are, how well they fit the words before and after, and how likely the change is as an OCR mistake. `data/` is about 13 MB, or 2.8 MB as the browser downloads it compressed.

## How well it works

Measured on 125 checked pages, as the OCR read them: 23,519 words, of which 1,901 were misread. The settings (the chance given to an unseen word, and how much better a neighbour must fit for a context flag) were chosen on 125 other checked pages, so the numbers are not tuned on the pages they score.

| | Misreads caught | Right words flagged | First suggestion right | Right in top 3 |
|---|---|---|---|---|
| Proofreading page before | 470 | 1,051 | 44 | 54 |
| Proofreading page with the checker | 524 | 1,101 | 101 | 117 |
| Checker alone, every flag | 900 | 4,473 | 191 | 218 |
| Checker alone, confidence 0.8 or more | 65 | 55 | 40 | |
| Checker alone, confidence 0.95 or more | 37 | 22 | 24 | |

What this means:

- Its real gain is in the suggestions: the right word comes first more than twice as often as with the page's old list order.
- On its own it flags far too much, because a quarter of a million words cannot cover every Kannada word form. The page keeps its own, more forgiving word check to decide which words to mark, and the checker adds only the words it is at least 0.8 sure of.
- Context flags are right only about half the time, and catch few misreads. They are shown as suggestions, never as errors.
- Many "misreads" in the checked pages are mistakes in the checked text itself (ಕುಷ್ದರೋಗಿಗಳ for ಕುಷ್ಠರೋಗಿಗಳ), so some right suggestions are scored as wrong.

Tried and left out: learning word endings from the corpus (case endings and the like after a known base) caught fewer misreads, and adding the dictionaries' headwords changed almost nothing.

## Using it elsewhere

Anything that shows Kannada text for people to correct can use it the same way: load `kntc.js` and `data/`, call `check()` on a paragraph, and show the suggestions beside the flagged words, letting the person pick one. On the OCR proofreading page (`../proofread.html`) the chips under a line come from it. A publishing tool would underline flagged words in its editor and offer the suggestions on a click. A program working on many books would call `kntc.py` on each page and keep the flags for the person checking it.

## Files

- `kntc.js`, `kntc.py`: the checker. `node test.js` and `python3 kntc.py test` check them; `node test.js data LINES.tsv` checks that both give the same answers on real lines.
- `count.py`: counts words and pairs in the corpus. `build.py`: writes `data/` from those counts (`--min-word 50 --min-pair 50`).
- `eval.py`: the numbers above.

The code is © Sanchaya, under the GNU Affero General Public License 3.0 (`LICENSE` at the top of this repository). The files in `data/` are [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
