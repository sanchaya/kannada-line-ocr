"""Kannada text check: flags Kannada words that may be wrong and suggests fixes. It never changes the text.

Two kinds of flag:
  form     the word is in no list of attested Kannada words (corpus words and dictionary headwords); suggestions are
           attested words one edit away, likeliest first
  context  the word is a real word, but a word one edit away fits its neighbours much better (ಮನೆಗಂ for ಮನೆಗು)
Facts (dates, names, numbers) are left alone: OCR text should copy what the book prints.

    from kntc import Checker
    c = Checker()                     # loads data/ beside this file
    c.check('ಮನೆಗಂ ಬಂದನು')            # [{'start': 0, 'end': 5, 'word': 'ಮನೆಗಂ', 'kind': ..., 'suggestions': [...], 'confidence': 0.9}]

kntc.js does the same in a browser or in Node, with the same data files and the same answers.
python3 kntc.py test    self-check
Copyright Sanchaya. AGPL-3.0 (see LICENSE at the top of the repository); the data files are CC BY-SA 4.0.
"""
import math, os, re, sys

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
WORD = re.compile('[\u0C80-\u0CE3\u200C\u200D]+')
BASE = re.compile('[\u0C85-\u0CB9\u0CDE\u0CE0\u0CE1]')
VOWELS = 'ಅಆಇಈಉಊಋಎಏಐಒಓಔ'
CONS = 'ಕಖಗಘಙಚಛಜಝಞಟಠಡಢಣತಥದಧನಪಫಬಭಮಯರಱಲಳೞವಶಷಸಹ'
SIGNS = 'ಾಿೀುೂೃೆೇೈೊೋೌ್ಂಃ'
LETTERS = VOWELS + CONS + SIGNS
# what an edit costs, in natural-log units of the word model: OCR mostly swaps or drops a sign, less often a letter
COST = {'sign': 2.0, 'sign_insdel': 2.5, 'cons': 3.5, 'other': 4.5, 'swap': 4.0}
CHEAP = {frozenset('ುಂ'): 1.0}  # ು read as ಂ: small old faces draw ು as a ring
NOVEL = 1e-6         # chance of a word the data has never seen, being a real word (tuned in eval.py)
BACKOFF = 0.4        # stupid backoff from a word pair to a single word
CONTEXT_MARGIN = 10.0  # a real word is flagged only when a neighbour-fitting word beats it by this much (tuned in eval.py)
MAX_SUGGEST = 5


def kind(a, b):
    if a in SIGNS and b in SIGNS: return CHEAP.get(frozenset(a + b), COST['sign'])
    if a in CONS and b in CONS: return COST['cons']
    return COST['other']


def edits(w):
    """{candidate: cost} for every string one edit (substitute, insert, delete, swap) away from w."""
    out = {}
    def add(s, c):
        if s != w and (s not in out or c < out[s]): out[s] = c
    for i in range(len(w) + 1):
        if i < len(w):
            a = w[i]
            add(w[:i] + w[i + 1:], COST['sign_insdel'] if a in SIGNS else COST['other'])
            if i + 1 < len(w): add(w[:i] + w[i + 1] + a + w[i + 2:], COST['swap'])
            for b in LETTERS:
                if b != a: add(w[:i] + b + w[i + 1:], kind(a, b))
        for b in LETTERS: add(w[:i] + b + w[i:], COST['sign_insdel'] if b in SIGNS else COST['other'])
    return out


def norm(w):
    """Dictionary spelling, as docs/lex.js: anusvara for a nasal before a stop, ಱ as ರ, ೞ as ಳ."""
    w = re.sub('[\u0C99\u0C9E\u0CA3\u0CA8\u0CAE]\u0CCD(?=([\u0C95-\u0CAD]))',
               lambda m: m.group(0) if m.group(1) == m.group(0)[0] else '\u0C82', w)
    return w.replace('\u0CB1', '\u0CB0').replace('\u0CDE', '\u0CB3')


def tokens(text):
    """(start, end, word) for the Kannada words of text; ZWJ/ZWNJ are dropped from the word, not from the span."""
    return [(m.start(), m.end(), m.group().replace('\u200C', '').replace('\u200D', ''))
            for m in WORD.finditer(text) if BASE.search(m.group())]


class Checker:
    def __init__(self, folder=DATA, words=None, pairs=None, dictionary=None):
        if words is None:
            words, pairs, dictionary = {}, {}, set()
            for l in open(os.path.join(folder, 'words.tsv'), encoding='utf-8'):
                w, n = l.rstrip('\n').split('\t'); words[w] = int(n)
            for l in open(os.path.join(folder, 'pairs.tsv'), encoding='utf-8'):
                a, b, n = l.rstrip('\n').split('\t'); pairs[a + ' ' + b] = int(n)
            p = os.path.join(folder, 'dictionary.txt')
            if os.path.exists(p): dictionary = {l.strip() for l in open(p, encoding='utf-8') if l.strip()}
        self.words, self.pairs, self.dictionary = words, pairs or {}, dictionary or set()
        self.total = sum(words.values()) or 1

    def known(self, w):
        return w in self.words or norm(w) in self.dictionary

    def _uni(self, w):
        n = self.words.get(w)
        return math.log(n / self.total) if n else math.log(NOVEL)

    def _cond(self, a, b):
        """log P(b | a), backing off to P(b)."""
        n = self.pairs.get(a + ' ' + b, 0)
        if n: return math.log(n / self.words[a])
        return math.log(BACKOFF) + self._uni(b)

    def score(self, prev, w, nxt):
        """How well w fits between prev and nxt (either may be None): log P(w | prev) + log P(nxt | w)."""
        s = self._cond(prev, w) if prev in self.words else self._uni(w)
        if nxt in self.words: s += self._cond(w, nxt) - self._uni(nxt)  # only what w adds to nxt's chances
        return s

    def candidates(self, w):
        return {c: k for c, k in edits(w).items() if c in self.words}

    def check(self, text, context=True):
        toks = tokens(text)
        out = []
        for i, (s, e, w) in enumerate(toks):
            prev = toks[i - 1][2] if i else None
            nxt = toks[i + 1][2] if i + 1 < len(toks) else None
            if w.isdigit() or re.fullmatch('[\u0CE6-\u0CEF]+', w): continue
            known = self.known(w)
            if known and not context: continue
            cands = self.candidates(w)
            base = self.score(prev, w, nxt)
            ranked = sorted(((self.score(prev, c, nxt) - k, c) for c, k in cands.items()), reverse=True)
            if known:
                if not ranked or ranked[0][0] - base < CONTEXT_MARGIN: continue
                kind_ = 'context'
            else:
                kind_ = 'form'
            # how sure the flag is: the share of the word's chances that go to its suggestions rather than to itself.
            # A word with no suggestion is only unknown: 0.
            best = max([base] + [r[0] for r in ranked[:1]])
            z = math.exp(base - best) + sum(math.exp(r[0] - best) for r in ranked)
            conf = 1 - math.exp(base - best) / z if ranked else 0.0
            out.append({'start': s, 'end': e, 'word': w, 'kind': kind_,
                        'suggestions': [c for _, c in ranked[:MAX_SUGGEST]], 'confidence': round(conf, 3)})
        return out


if __name__ == '__main__':
    if sys.argv[1:] == ['test']:
        c = Checker(words={'ಮನೆಗೆ': 50, 'ಮನೆಗು': 30, 'ಮನೆಗಂ': 2, 'ಬಂದನು': 40, 'ಅವನು': 60, 'ಹೋದನು': 30},
                    pairs={'ಅವನು ಮನೆಗೆ': 20, 'ಮನೆಗೆ ಬಂದನು': 25, 'ಮನೆಗೆ ಹೋದನು': 10}, dictionary={'ಕನ್ನಡ'})
        assert norm('ಎಮ್ಬನ್ತೆ') == 'ಎಂಬಂತೆ'
        r = c.check('ಅವನು ಮನೆಗೇ ಬಂದನು. ೧೨ ಕನ್ನಡ')
        assert [x['word'] for x in r] == ['ಮನೆಗೇ'] and r[0]['kind'] == 'form' and r[0]['suggestions'][0] == 'ಮನೆಗೆ', r
        assert r[0]['start'] == 5 and r[0]['end'] == 10
        CONTEXT_MARGIN = 3.0  # toy counts are too small for the real margin
        r = c.check('ಅವನು ಮನೆಗಂ ಬಂದನು')
        assert r and r[0]['kind'] == 'context' and r[0]['suggestions'][0] == 'ಮನೆಗೆ', r
        assert c.check('ಅವನು ಮನೆಗೆ ಬಂದನು') == []
        print('ok')
