# Word lists

The test page and `read_page.py --words` underline words that are in none of these lists, as words to check. Each file has one word per line, in the spelling `lexicon.py` matches on (anusvara for a nasal before a stop, ಱ as ರ, ೞ as ಳ). `python lexicon.py build` makes them again.

| File | Words | From | Licence |
|---|---|---|---|
| `ck.txt` | 34,647 | the headwords of Kittel's Kannada-English dictionary (1894) as published on [classicalkannada.org](https://classicalkannada.org) ([sanchaya/classical-kannada](https://github.com/sanchaya/classical-kannada)), and the words seen three or more times in its classical Kannada texts, leaving out the paragraphs that are on the test pages | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `alar.txt` | 137,026 | the headwords of the [Alar](https://alar.ink) Kannada-English dictionary, © V. Krishna ([alar-dict/data](https://github.com/alar-dict/data)) | [ODC Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/): this list is a database made from Alar and is offered under the same licence |
| `sa/words.txt`, `tcy/words.txt`, `kok/words.txt` | 1,569, 6,076, 3,473 | the words of MILE-IISc's checked Sanskrit, Tulu and Konkani pages in Kannada script ([MILE-IISc](https://github.com/MILE-IISc)), with the Kannada lines of those books taken out (`read_lang.py build`, see [SPOTTING.md](../SPOTTING.md)). Used only for pages tagged with that language, besides the lists above | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), as MILE-IISc publishes them |
| `checked.txt` | grows | corpus words that three or more people agreed are Kannada words on the word check page (`wordcheck.html` and Moju Sanchaya, counted by `wordcheck.py tally`), and the right words two or more people agreed on for misread ones | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

Beside the lists, the word check also writes `misreads.tsv` (corpus words people agreed are misreadings or pieces of words, which spelling checks and the corpus's likely words should leave out), `word-tags.tsv` (word and kind: noun, name, pronoun, verb, adjective, adverb, other) and `fixes.tsv` (a misread word and the right word, kept once two or more people typed the same right word and it is more than half of the fixes given; pairs for teaching the OCR its mistakes), all CC BY-SA 4.0. They end in `.tsv` so `lexicon.py` does not read them as lists of words.

The lookup code, `lex.js`, is from classicalkannada.org (CC BY-SA 4.0); `lexicon.py` is a port of it.
