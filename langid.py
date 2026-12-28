"""Tell the script and language of each line and page: Kannada, Sanskrit, Tulu or Konkani in Kannada script,
Latin script (language not told), or a page we can't read (another script, pictures, handwriting).

python langid.py build data/langid.json          learn the letter patterns of each language (see SOURCES)
python langid.py tag data/langid.json FILE.txt   tag each page of a plain-text file (pages split by form feeds)
python langid.py                                 self-check

How: the script comes from counting letters by Unicode block. Within Kannada script, each language has its own
letter patterns (Sanskrit has no short e or o and ends words in visarga; Tulu has ಡ್ ಉಲ್ಲ ಎಂಚ; Konkani ಆಸಾ ಜಾಲ್ಯಾರ್).
For each language we count every run of one to four letters (and word edges) in its training text, and a line goes to
the language whose counts make it likeliest (naive Bayes, add-k smoothing with k = 0.5). A page adds up its lines' scores
and also reports what share of its letters each language took, since many books set Sanskrit verses in Kannada prose.
"""
import json, math, os, re, sys, unicodedata
from collections import Counter

LANGS = {'kn': 'Kannada', 'sa': 'Sanskrit', 'tcy': 'Tulu', 'kok': 'Konkani'}
N = 4
SHORT = 8  # lines with fewer Kannada letters are left untagged: a heading or a number says too little
K = 0.5  # add-k smoothing
MIN_COUNT = 2  # grams seen once in a language's text are dropped from its table (keeps the file small)


def kannada_text(s):
    """The Kannada letters, dandas and word gaps of s; everything else becomes a gap."""
    s = unicodedata.normalize('NFC', s).replace('\u200c', '').replace('\u200d', '').replace('|', '।')
    s = re.sub(r'[^\u0C80-\u0CE5\u0CF0-\u0CFF।॥]+', ' ', s)  # Kannada digits ೦-೯ (0CE6-0CEF) say nothing of language
    return re.sub(r' +', ' ', s).strip()


def grams(s):
    t = f' {s} '
    for n in range(1, N + 1):
        for i in range(len(t) - n + 1):
            g = t[i:i + n]
            if g != ' ' * n:
                yield g


def script_counts(s):
    """Letters per script: kn (Kannada), latin, deva (Devanagari, dandas aside), other."""
    c = Counter()
    for ch in s:
        o = ord(ch)
        if 0x0C80 <= o <= 0x0CFF and not 0x0CE6 <= o <= 0x0CEF:
            c['kn'] += 1
        elif ch.isascii() and ch.isalpha():
            c['latin'] += 1
        elif 0x0900 <= o <= 0x097F and ch not in '।॥':
            c['deva'] += 1
        elif unicodedata.category(ch).startswith('L'):
            c['other'] += 1
    return c


class Model:
    def __init__(self, tables):
        """tables: {lang: {gram: count}}"""
        self.tables = tables
        self.total = {l: sum(t.values()) for l, t in tables.items()}
        vocab = set().union(*tables.values())
        self.v = len(vocab) + 1

    @classmethod
    def build(cls, texts, min_count=MIN_COUNT):
        """texts: {lang: iterable of lines}"""
        tables = {}
        for lang, lines in texts.items():
            c = Counter()
            for line in lines:
                c.update(grams(kannada_text(line)))
            tables[lang] = {g: n for g, n in c.items() if n >= min_count}
        return cls(tables)

    def save(self, path):
        json.dump({'n': N, 'k': K, 'langs': self.tables}, open(path, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))

    @classmethod
    def load(cls, path):
        return cls(json.load(open(path, encoding='utf-8'))['langs'])

    def scores(self, s):
        """({lang: log likelihood}, number of grams) of the Kannada part of s."""
        gs = list(grams(kannada_text(s)))
        out = {}
        for l, t in self.tables.items():
            d = math.log(self.total[l] + K * self.v)
            out[l] = sum(math.log(t.get(g, 0) + K) for g in gs) - d * len(gs)
        return out, len(gs)

    def line(self, s):
        """(lang or None, margin per letter group): the likeliest language, and how far ahead of the next it is."""
        sc, n = self.scores(s)
        if len(kannada_text(s).replace(' ', '')) < SHORT:
            return None, 0.0
        best = sorted(sc, key=sc.get, reverse=True)
        return best[0], (sc[best[0]] - sc[best[1]]) / n

    def page(self, lines, conf=None):
        """Tag a page from its lines (and, if given, our reading's confidence for each line).
        Returns {'script', 'lang', 'margin', 'shares': {lang: share of Kannada letters}, 'lines': [lang per line]}."""
        text = '\n'.join(lines)
        sc = script_counts(text)
        letters = sum(sc.values())
        res = {'letters': letters, 'scripts': {k: round(v / letters, 3) for k, v in sc.items()} if letters else {}}
        if conf is not None and len(conf):
            res['conf'] = round(sum(conf) / len(conf), 3)
        if letters < 20:
            res.update(script='none', lang=None)
            return res
        if conf is not None and len(conf) and res['conf'] < UNREAD_CONF:
            res.update(script='unread', lang=None)  # another script, pictures or handwriting: our reading is not text
            return res
        if sc['latin'] > 0.5 * letters:
            res.update(script='latin', lang=None)  # our model reads Latin letters poorly and Tamil as Latin: no language
            return res
        tags, share = [], Counter()
        for l in lines:
            t, _ = self.line(l)
            tags.append(t)
            if t:
                share[t] += script_counts(l)['kn']
        tot, n = Counter(), 0
        for l in lines:
            s, k = self.scores(l)
            tot.update(s); n += k
        other = max((x for x in tot if x != 'kn'), key=tot.get)
        over = (tot[other] - tot['kn']) / max(n, 1)  # how much likelier, per letter group, the best other language is
        if (over < KN_PRIOR or tot[other] / max(n, 1) < FIT_MIN or sc['kn'] < OTHER_MIN_LETTERS
                or res.get('conf', 1) < OTHER_MIN_CONF):
            # a page stays Kannada unless another language is clearly likelier, fits the page well, and has enough
            # letters to go on, read with confidence: badly read Kannada (old print, tables, English mixed in) and
            # pages with a line or two would otherwise drift to Konkani
            tot['kn'] = max(tot.values()) + 1e-9
        best = sorted(tot, key=tot.get, reverse=True)
        k = sum(share.values()) or 1
        res.update(script='kannada' if sc['kn'] >= 0.5 * letters else 'mixed', lang=best[0], fit=round(tot[best[0]] / max(n, 1), 3),
                   margin=round((tot[best[0]] - tot[best[1]]) / max(n, 1), 3), over_kn=round(over, 3),
                   shares={l: round(v / k, 3) for l, v in share.most_common()}, lines=tags)
        return res


KN_PRIOR = 0.1  # both set from held-out test pages and the Internet Archive re-read: see docs/SPOTTING.md
FIT_MIN = -9.5
OTHER_MIN_LETTERS = 200  # the smallest Sanskrit test page has 223 Kannada letters
OTHER_MIN_CONF = 0.85  # pages read less surely than this stay Kannada (when the reading's confidence is known)
UNREAD_CONF = 0.65  # set from other scripts read by our model (spot_scripts.py, see docs/SPOTTING.md)


SCANS = {'sa': 'data/scans/SanskritPagesUsingKannadaScript', 'tcy': 'data/scans/TuluDocuments',
         'kok': 'data/scans/KonkaniDocumentsInKannadaScript'}


def scan_lines(lang, skip_book=None):
    """Checked text of MILE-IISc's pages in one language (Apache-2.0), leaving out one book (B01, B02 ...) if asked."""
    import glob, xml.etree.ElementTree as ET
    ns = '{http://mile.ee.iisc.ernet.in/schemas/ocr_output}'
    here = os.path.dirname(os.path.abspath(__file__))
    out = []
    for f in sorted(glob.glob(os.path.join(here, SCANS[lang], 'groundtruth/*.xml'))):
        if skip_book and os.path.basename(f).startswith(skip_book + '_'):
            continue
        out += [' '.join(w.get('unicode', '') for w in l.iter(ns + 'word')) for l in ET.parse(f).getroot().iter(ns + 'line')]
    return out


MOVE = 0.15  # a line changes side only when the other side is clearly likelier
SHORT_EO = re.compile('[ಎಒೆೊ]')


def clean(kn, lines, lang, rounds=4):
    """Split one set's lines into (its own language, Kannada). MILE-IISc's Sanskrit, Tulu and Konkani books also print
    Kannada: a Gita with its Kannada meaning, a Tulu phrasebook beside the Kannada, vachanas beside their Konkani.
    Each round, every line goes to whichever of the two tables (Kannada text, or the set's lines now kept as its own
    language) makes it likelier, with the line's own counts taken out of the table it sits in."""
    if lang == 'sa':  # Sanskrit has no short e or o: any line with one is Kannada
        return [l for l in lines if not SHORT_EO.search(l)], [l for l in lines if SHORT_EO.search(l)]
    gs = [Counter(grams(kannada_text(l))) for l in lines]
    own = [True] * len(lines)
    for _ in range(rounds):
        t = Counter()
        for g, o in zip(gs, own):
            if o:
                t.update(g)
        kt = Counter(kn)
        for g, o in zip(gs, own):
            if not o:
                kt.update(g)
        tn, kn_n = sum(t.values()), sum(kt.values())
        v = len(set(t) | set(kt)) + 1
        new = []
        for g, o in zip(gs, own):
            n = sum(g.values())
            if n < 12:  # too short to judge: stays where it is
                new.append(o); continue
            a, b = (t, kt) if o else (kt, t)  # a holds this line now: take its counts out
            an = (tn if o else kn_n) - n
            bn = kn_n if o else tn
            la = sum(c * math.log(max(a[x] - c, 0) + K) for x, c in g.items()) - n * math.log(an + K * v)
            lb = sum(c * math.log(b[x] + K) for x, c in g.items()) - n * math.log(bn + K * v)
            d = (la - lb) / n if o else (lb - la) / n  # per letter group: how much likelier its own language is
            new.append(d > -MOVE if o else d > MOVE)
        if new == own:
            break
        own = new
    return [l for l, o in zip(lines, own) if o], [l for l, o in zip(lines, own) if not o]


def kannada_lines():
    import glob
    here = os.path.dirname(os.path.abspath(__file__))
    out = []
    for f in sorted(glob.glob(os.path.join(here, 'data/corpus/texts/*.txt'))):  # classical Kannada (CC BY-SA 4.0)
        out += [l for l in open(f, encoding='utf-8').read().split('\n')
                if SHORT_EO.search(l) or len(kannada_text(l)) < 30]  # long lines with no short e or o: Sanskrit verses
    for w in ('ck.txt', 'alar.txt'):  # modern spellings: dictionary headwords, ten to a line
        ws = open(os.path.join(here, 'docs/words', w), encoding='utf-8').read().split()
        out += [' '.join(ws[i:i + 10]) for i in range(0, len(ws), 10)]
    return out


def sources(skip=None, kn=None):
    """{lang: lines} of the training text, as SPOTTING.md describes; skip=(lang, book) leaves one book out.
    Needs setup.sh (data/corpus) and fetch_scans.sh (data/scans). kn: the Kannada lines, if already loaded."""
    kn = kannada_lines() if kn is None else kn
    base = Counter()
    for l in kn:
        base.update(grams(kannada_text(l)))
    out = {'kn': list(kn)}
    for lang in SCANS:
        keep, moved = clean(base, scan_lines(lang, skip[1] if skip and skip[0] == lang else None), lang)
        out[lang] = keep
        out['kn'] += moved
    return out


if __name__ == '__main__':
    if sys.argv[1:2] == ['build']:
        m = Model.build(sources())
        m.save(sys.argv[2])
        print({l: len(t) for l, t in m.tables.items()}, 'grams kept')
    elif sys.argv[1:2] == ['tag']:
        m = Model.load(sys.argv[2])
        for i, page in enumerate(open(sys.argv[3], encoding='utf-8').read().split('\f')):
            r = m.page(page.split('\n'))
            print(i, r['script'], r.get('lang'), r.get('shares', ''))
    else:  # self-check on made-up text
        m = Model.build({'kn': ['ನಾನು ಮನೆಗೆ ಹೋಗುತ್ತೇನೆ ಅವನು ಬಂದನು'] * 3, 'sa': ['ರಾಮಃ ವನಂ ಗಚ್ಛತಿ । ನಮಃ ಶಿವಾಯ ।'] * 3})
        assert m.line('ಅವನು ಮನೆಗೆ ಬಂದನು')[0] == 'kn' and m.line('ಶಿವಾಯ ನಮಃ ।')[0] == 'sa'
        assert m.page(['Hello world, this is English text only.'])['script'] == 'latin'
        assert m.page(['ಅವನು ಮನೆಗೆ ಬಂದನು ಅವನು ಮನೆಗೆ'], [0.3])['script'] == 'unread'
        print('self-check ok')
