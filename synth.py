"""Synthetic Kannada text-line images: corpus text drawn in Kannada fonts, then roughened to look like old print."""
import glob, os, random, re, unicodedata
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

HEIGHT = 40


def norm(s):
    s = unicodedata.normalize('NFC', s).replace('|', '।').replace('\u200c', '').replace('\u200d', '')
    return re.sub(r'\s+', ' ', s).strip()


# The Kannada block as Unicode 15.1 has it, written out: each Python version knows a different set of characters,
# and the model's output rows must stay the same on every computer.
KANNADA = [(0x0C80, 0x0C8C), (0x0C8E, 0x0C90), (0x0C92, 0x0CA8), (0x0CAA, 0x0CB3), (0x0CB5, 0x0CB9), (0x0CBC, 0x0CC4), (0x0CC6, 0x0CC8), (0x0CCA, 0x0CCD), (0x0CD5, 0x0CD6), (0x0CDD, 0x0CDE), (0x0CE0, 0x0CE3), (0x0CE6, 0x0CEF), (0x0CF1, 0x0CF3)]


def charset():
    """Blank is index 0. Kannada block, ASCII printable, danda signs."""
    kn = [chr(c) for a, b in KANNADA for c in range(a, b + 1)]
    return [''] + kn + [chr(c) for c in range(0x20, 0x7F)] + ['।', '॥', '‘', '’', '“', '”', '–', '—']


class Corpus:
    """Lines of words from plain-text files; samples runs of 1-8 words."""

    def __init__(self, paths, keep):
        words = []
        for p in paths:
            for w in norm(open(p, encoding='utf-8', errors='ignore').read().replace('#', ' ')).split(' '):
                if w and all(ch in keep for ch in w):
                    words.append(w)
        assert len(words) > 1000, f'corpus too small: {len(words)} words'
        self.words = words

    def sample(self, rng, max_chars=40):
        if rng.random() < 0.1:  # numbers, dates and Latin words, which appear on real pages
            pool = ['%d' % rng.randint(0, 2000), '%d.' % rng.randint(1, 99), '(%d)' % rng.randint(1, 50),
                    ''.join(rng.choice('೦೧೨೩೪೫೬೭೮೯') for _ in range(rng.randint(1, 4))),
                    rng.choice(['Mysore', 'Bangalore', 'Vol.', 'Page', 'Govt.', 'and', 'the', 'No.', 'ed.', 'p.'])]
            extra = [rng.choice(pool)]
        else:
            extra = []
        i = rng.randrange(len(self.words) - 10)
        out = self.words[i:i + rng.randint(1, 8)]
        for e in extra:
            out.insert(rng.randint(0, len(out)), e)
        s = ' '.join(out)
        if len(s) > max_chars:
            s = s[:max_chars].rsplit(' ', 1)[0] or s[:max_chars]
        if rng.random() < 0.15:
            s += rng.choice([',', ',', '.', '.', ';', ':', ' ।', '?', '!', '-'])
        if rng.random() < 0.06:  # quotation marks: common in stories and speech, rare in the texts (( is 16 times as common)
            o, c = rng.choice([('“', '”'), ('“', '”'), ('‘', '’'), ('"', '"')])
            s = rng.choice([o + s, s + c, o + s + c])
        return norm(s)


CONJ = '[ಕ-ಹೞ]್[ಕ-ಹೞ]'
# Fonts that draw some conjuncts or vowel signs wrongly: lines with those are drawn in another font,
# so a label never disagrees with its picture
SKIP = {'Benne': re.compile(f'{CONJ}್[ಕ-ಹೞ]'),                       # three-consonant stacks such as ಸ್ತ್ರೀ
        'Kaveri': re.compile(f'{CONJ}್[ಕ-ಹೞ]|್ರ'),                    # stacks, and the ra sign
        'Nanni': re.compile(f'{CONJ}|ರ್[ಕ-ಹೞ]|ೌ'),                    # any conjunct, ra before a consonant, au sign
        'Devama': re.compile(f'{CONJ}|[ಱೞ೦-೯]')}                        # its conjuncts don't form; no rra, llla or digits


def to_devanagari(s):
    """Devama keeps its Kannada letters at Devanagari code points."""
    return ''.join(chr(ord(c) - 0x380) if 0x0C80 <= ord(c) < 0x0D00 else c for c in s)


def legacy_bytes(s):
    """Legacy-font ASCII: bytes 0x80-0x9F sit at their Windows-1252 code points in the font's cmap."""
    return ''.join(bytes([ord(c)]).decode('cp1252', 'ignore') or c if 0x80 <= ord(c) < 0xA0 else c for c in s)


class Fonts:
    """Font folders, each written as FOLDER or FOLDER:WEIGHT. A folder is picked by weight (default: its number of
    font files), then a font in it. A folder with pairs.tsv holds pre-Unicode fonts: its lines come from that file
    (Unicode label, legacy ASCII to draw), made by fetch_fonts.sh."""

    def __init__(self, folders):
        self.groups, self.items = [], []
        for spec in folders:
            f, _, w = spec.partition(':')
            items = [(p, set(TTFont(p, fontNumber=0).getBestCmap())) for p in sorted(glob.glob(os.path.join(f, '*.[oOtT][tT][fF]')))]
            pairs = os.path.join(f, 'pairs.tsv')
            pairs = [l.rstrip('\n').split('\t') for l in open(pairs, encoding='utf-8')] if os.path.exists(pairs) else None
            if items:
                self.groups.append((float(w) if w else len(items), items, pairs))
                self.items += items
        assert self.items, f'no fonts in {folders}'

    def pick(self, rng, text):
        """(font path, label, text to draw, layout language or None for plain layout), or None."""
        for _ in range(10):
            _, items, pairs = rng.choices(self.groups, weights=[g[0] for g in self.groups])[0]
            p, cmap = rng.choice(items)
            name, label, lang = os.path.basename(p), text, 'kn'
            if pairs:
                label, drawn = rng.choice(pairs)
                drawn, lang = legacy_bytes(drawn), None
            elif name.startswith('Devama'):
                drawn, lang = to_devanagari(text), 'hi'
            else:
                drawn = text
            if any(name.startswith(k) and r.search(label) for k, r in SKIP.items()):
                continue
            if all(ord(c) in cmap or c == ' ' for c in drawn):
                return p, label, drawn, lang
        return None


_font_cache = {}


CLUSTER = re.compile('[\u0C80-\u0CFF\u200C\u200D](?:\u0CCD[\u200C\u200D]?[\u0C95-\u0CB9\u0CDE]|[\u0CBC-\u0CCC\u0CD5\u0CD6\u0CE2\u0CE3\u0C81-\u0C83\u0CF3\u200C\u200D])*|.', re.S)


def clusters(text):
    """Kannada letters as printed units (a consonant with its conjuncts, vowel signs and marks), and other characters."""
    return CLUSTER.findall(text)


def render(text, path, size, lang='kn', track=0):
    """Draw one line in black on white. lang None means plain layout, for pre-Unicode fonts. track: extra space after
    each printed letter, in pixels, as in letter-spaced headings and stretched justified lines."""
    key = (path, size, lang is None)
    font = _font_cache.get(key) or _font_cache.setdefault(key, ImageFont.truetype(
        path, size, layout_engine=ImageFont.Layout.BASIC if lang is None else ImageFont.Layout.RAQM))
    kw = {'language': lang} if lang else {}
    l, t, r, b = font.getbbox(text, **kw)
    pad = size // 3
    if track and lang:
        parts = clusters(text)
        xs = np.cumsum([0] + [font.getlength(c, **kw) + track for c in parts[:-1]])
        img = Image.new('L', (int(xs[-1] + font.getlength(parts[-1], **kw)) + size + 2 * pad, b - t + 2 * pad + size // 2), 255)
        d = ImageDraw.Draw(img)
        for x, c in zip(xs, parts):
            d.text((pad + x, pad - t), c, font=font, fill=0, **kw)
        a = np.asarray(img)
        cols, rows = np.nonzero((a < 128).any(0))[0], np.nonzero((a < 128).any(1))[0]
        if len(cols):  # trim to the ink and pad again, as for an ordinary line
            a = np.pad(a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1], pad, constant_values=255)
        return a
    img = Image.new('L', (r - l + 2 * pad, b - t + 2 * pad), 255)
    ImageDraw.Draw(img).text((pad - l, pad - t), text, font=font, fill=0, **kw)
    return np.asarray(img)


def degrade(a, rng):
    """Old-print look: ink spread or thinning, skew, wavy baseline, broken type, blur, show-through, uneven paper,
    noise, low resolution, black-and-white scans, JPEG."""
    a = a.astype(np.uint8)
    k = rng.choice([0, 0, 0, 2, 2])
    if k:
        op = cv2.erode if rng.random() < 0.5 else cv2.dilate  # erode = thicker ink on white paper
        a = op(a, np.ones((k, k), np.uint8))
    if rng.random() < 0.5:
        ang = rng.uniform(-1.2, 1.2)
        h, w = a.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1)
        a = cv2.warpAffine(a, m, (w, h), borderValue=255)
    if rng.random() < 0.25:  # wavy baseline, as on a page that wasn't lying flat
        h, w = a.shape
        amp, per = rng.uniform(0.5, 2.5), rng.uniform(150, 600)
        ys = (np.arange(h, dtype=np.float32)[:, None] + amp * np.sin(np.arange(w, dtype=np.float32)[None, :] * 2 * np.pi / per + rng.uniform(0, 6.3))).astype(np.float32)
        a = cv2.remap(a, np.tile(np.arange(w, dtype=np.float32), (h, 1)), ys, cv2.INTER_LINEAR, borderValue=255)
    if rng.random() < 0.15:  # worn type: patches of broken ink
        holes = (np.random.default_rng(rng.randrange(1 << 30)).random((max(1, a.shape[0] // 6), max(1, a.shape[1] // 6))) < 0.08).astype(np.uint8) * 255
        a = np.maximum(a, cv2.resize(holes, a.shape[::-1], interpolation=cv2.INTER_NEAREST))
    if rng.random() < 0.6:
        s = rng.choice([1, 3, 5])
        a = cv2.GaussianBlur(a, (s, s), 0)
    f = a.astype(np.float32) / 255
    if rng.random() < 0.2:  # show-through: the other side of the leaf, mirrored and faint
        back = cv2.GaussianBlur(f[::-1, ::-1].copy(), (5, 5), 0)
        f = np.minimum(f, 1 - rng.uniform(0.08, 0.3) * (1 - back))
    ink, paper = rng.uniform(0, 0.25), rng.uniform(0.75, 1)
    f = ink + f * (paper - ink)
    if rng.random() < 0.5:  # uneven paper tone
        h, w = f.shape
        grad = np.linspace(rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), w)[None, :]
        f = f + grad
    f = f + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(0, 0.05), f.shape)
    if rng.random() < 0.2:  # speckle
        m = np.random.default_rng(rng.randrange(1 << 30)).random(f.shape) < rng.uniform(0, 0.01)
        f[m] = rng.choice([0.0, 1.0])
    a = (np.clip(f, 0, 1) * 255).astype(np.uint8)
    if rng.random() < 0.25:  # low-resolution scan: shrink and enlarge again
        h, w = a.shape
        k = rng.uniform(0.3, 0.7)
        a = cv2.resize(cv2.resize(a, (max(8, int(w * k)), max(8, int(h * k))), interpolation=cv2.INTER_AREA), (w, h), interpolation=rng.choice([cv2.INTER_LINEAR, cv2.INTER_NEAREST]))
    if rng.random() < 0.1:  # black-and-white scan, as many archive copies are
        a = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if rng.random() < 0.3:
        ok, enc = cv2.imencode('.jpg', a, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(20, 80)])
        a = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return a


def to_input(a, max_w=1200):
    """Grey uint8 line image -> float32 [HEIGHT, W] with ink high, paper zero."""
    h, w = a.shape
    w2 = max(8, min(max_w, round(w * HEIGHT / h)))
    a = cv2.resize(a, (w2, HEIGHT), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    f = (hi - a.astype(np.float32)) / max(hi - lo, 1)
    return np.clip(f, 0, 1).astype(np.float32)


def sample(corpus, fonts, rng):
    while True:
        text = corpus.sample(rng)
        got = text and fonts.pick(rng, text)
        if got:
            break
    path, text, drawn, lang = got
    # justified print has wide word gaps; the label keeps single spaces
    drawn = re.sub(' ', lambda _: ' ' * rng.choice([1, 1, 2, 3, 4]), drawn)
    size = rng.randint(28, 56)
    # letter-spaced words (headings, stretched lines in narrow columns): the label has no spaces inside the word
    track = round(size * rng.uniform(0.1, 0.5)) if lang == 'kn' and rng.random() < 0.12 else 0
    a = render(drawn, path, size, lang, track)
    if rng.random() < 0.5:  # extra margin so real crops with loose boxes look familiar
        p = rng.randint(2, 12)
        a = np.pad(a, ((p, p), (p, p)), constant_values=255)
    return to_input(degrade(a, rng)), text, os.path.basename(path)


if __name__ == '__main__':
    import sys
    rng = random.Random(1)
    cs = set(charset())
    corpus = Corpus(glob.glob(sys.argv[1] + '/*.txt'), cs)
    fonts = Fonts(sys.argv[2:])
    os.makedirs('out/samples', exist_ok=True)
    assert clusters('ಕನ್ನಡ ಸ್ತ್ರೀ') == ['ಕ', 'ನ್ನ', 'ಡ', ' ', 'ಸ್ತ್ರೀ'], clusters('ಕನ್ನಡ ಸ್ತ್ರೀ')
    for i in range(12):
        x, t, f = sample(corpus, fonts, rng)
        assert x.shape[0] == HEIGHT and all(c in cs for c in t)
        cv2.imwrite(f'out/samples/{i:02d}.png', ((1 - x) * 255).astype(np.uint8))
        print(i, f, x.shape, t)
