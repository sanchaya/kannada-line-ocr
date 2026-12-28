"""Look up words read by the model in Kannada word lists, to flag words that may be misread.

The lookup is a port of js/lex.js from classicalkannada.org (sanchaya/classical-kannada),
the same code the test page uses (docs/lex.js): a word is found if it, or the word with
up to five aksharas of ending taken off, is in a list.

Word lists, in docs/words/ (see docs/words/README.md for their licences):
  ck.txt    Kittel's Kannada-English dictionary headwords (classicalkannada.org)
            and words seen 3+ times in the classical Kannada texts (training text,
            with the test pages' paragraphs held out)
  alar.txt  headwords of the Alar Kannada-English dictionary by V. Krishna

  python lexicon.py                 self-check
  python lexicon.py build CK_DIR ALAR_YML CORPUS_DIR   rebuild docs/words/
"""
import os, re, sys, glob
from collections import Counter

VIR = '\u0CCD'
HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = os.path.join(HERE, 'docs', 'words')


def is_cons(c): return bool(c) and ('\u0C95' <= c <= '\u0CB9' or c == '\u0CDE')
def is_sign(c): return bool(c) and ('\u0CBE' <= c <= '\u0CCC' or c in '\u0CE2\u0CE3')


def anus(w):
    w = re.sub('[\u200C\u200D]', '', w)
    # a nasal with virama before a stop is written as anusvara, as the texts do
    return re.sub('[\u0C99\u0C9E\u0CA3\u0CA8\u0CAE]\u0CCD(?=([\u0C95-\u0CAD]))',
                  lambda m: m.group(0) if m.group(1) == m.group(0)[0] else '\u0C82', w)


def norm(w): return anus(w).replace('\u0CB1', '\u0CB0').replace('\u0CDE', '\u0CB3')
def clean(t): return re.sub('[^\u0C80-\u0CFF\u200C\u200D]', '', t)


def aksharas(w):
    out, i = [], 0
    while i < len(w):
        j = i + 1
        if is_cons(w[i]):
            while j + 1 < len(w) and w[j] == VIR and is_cons(w[j + 1]): j += 2
            if j < len(w) and w[j] == VIR: j += 1
            elif j < len(w) and is_sign(w[j]): j += 1
        while j < len(w) and w[j] in '\u0C82\u0C83': j += 1
        out.append(w[i:j]); i = j
    return out


def forms(r):
    out, last = [r], r[-1:]
    if last == '\u0C82': b = r[:-1]; out += [b, b + '\u0CAE' + VIR, b + '\u0CC1']
    elif is_sign(last): c = r[:-1]; out += [c, c + '\u0CC1', c + VIR, c + '\u0CC6']
    elif last == VIR: out += [r[:-1] + '\u0CC1', r[:-1]]
    elif is_cons(last): out += [r + '\u0CC1', r + VIR, r + '\u0CC6']
    return out


def candidates(word):
    A = aksharas(norm(word)); n = len(A); out = []
    for k in range(6):
        if n - k < min(2, n): break
        for f in forms(''.join(A[:n - k])):
            if f and f not in out: out.append(f)
    return out


def load(folder=WORDS):
    """All words of the lists in folder, or None if there are none."""
    s = set()
    for f in sorted(glob.glob(os.path.join(folder, '*.txt'))):
        s.update(l.strip() for l in open(f, encoding='utf-8') if l.strip())
    return s or None


def found(word, words):
    w = clean(word)
    return not w or re.fullmatch('[\u0CE6-\u0CEF]+', w) is not None or norm(w) in words or any(c in words for c in candidates(w))


def check(text, words):
    """[(word, found)] for the Kannada words of a line."""
    return [(w, found(w, words)) for w in re.findall('[\u0C80-\u0CFF\u200C\u200D]+', text)]


def build(ck_dir, alar_yml, corpus_dir, out=WORDS, min_count=3):
    import json
    kittel = set()
    for f in glob.glob(os.path.join(ck_dir, 'texts', 'lex', '*.json')):
        kittel.update(json.load(open(f, encoding='utf-8')))
    C = Counter()
    for f in glob.glob(os.path.join(corpus_dir, '*.txt')):
        C.update(re.findall('[\u0C80-\u0CFF]+', open(f, encoding='utf-8').read()))
    ck = kittel | {norm(clean(w)) for w, c in C.items() if c >= min_count}
    alar = {norm(clean(w)) for w in re.findall(r'^  entry: (\S+)\s*$', open(alar_yml, encoding='utf-8').read(), re.M)}
    os.makedirs(out, exist_ok=True)
    for name, s in (('ck', ck), ('alar', {w for w in alar if re.fullmatch('[\u0C80-\u0CFF]+', w)})):
        open(os.path.join(out, name + '.txt'), 'w', encoding='utf-8').write('\n'.join(sorted(x for x in s if x)) + '\n')
        print(name, len(s))


if __name__ == '__main__':
    if sys.argv[1:2] == ['build']:
        build(*sys.argv[2:5])
    else:
        assert aksharas('ಕನ್ನಡ') == ['ಕ', 'ನ್ನ', 'ಡ']
        assert norm('ಎಮ್ಬನ್ತೆ') == 'ಎಂಬಂತೆ' and norm('ಅಮ್ಮ') == 'ಅಮ್ಮ'
        assert 'ಮನೆ' in candidates('ಮನೆಯಲ್ಲಿ')
        w = {'ಮನೆ', 'ಕನ್ನಡ'}
        assert check('ಮನೆಯಲ್ಲಿ ಕನ್ನಡ ಝಫ಼ಠ, 12', w) == [('ಮನೆಯಲ್ಲಿ', True), ('ಕನ್ನಡ', True), ('ಝಫ಼ಠ', False)]
        print('ok')
