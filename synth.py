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


def charset():
    """Blank is index 0. Kannada block, ASCII printable, danda signs."""
    kn = [chr(c) for c in range(0x0C80, 0x0D00) if unicodedata.category(chr(c)) != 'Cn']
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
        return norm(s)


class Fonts:
    def __init__(self, folders):
        self.items = []
        for f in folders:
            for p in sorted(glob.glob(os.path.join(f, '*.[ot]tf'))):
                cmap = set(TTFont(p, fontNumber=0).getBestCmap())
                self.items.append((p, cmap))
        assert self.items, f'no fonts in {folders}'

    def pick(self, rng, text):
        for _ in range(10):
            p, cmap = rng.choice(self.items)
            if all(ord(c) in cmap or c == ' ' for c in text):
                return p
        return None


_font_cache = {}


def render(text, path, size):
    key = (path, size)
    font = _font_cache.get(key) or _font_cache.setdefault(key, ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM))
    l, t, r, b = font.getbbox(text, language='kn')
    pad = size // 3
    img = Image.new('L', (r - l + 2 * pad, b - t + 2 * pad), 255)
    ImageDraw.Draw(img).text((pad - l, pad - t), text, font=font, fill=0, language='kn')
    return np.asarray(img)


def degrade(a, rng):
    """Old-print look: ink spread or thinning, blur, uneven paper, noise, slight skew, JPEG."""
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
    if rng.random() < 0.6:
        s = rng.choice([1, 3, 5])
        a = cv2.GaussianBlur(a, (s, s), 0)
    f = a.astype(np.float32) / 255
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
        path = text and fonts.pick(rng, text)
        if path:
            break
    # justified print has wide word gaps; the label keeps single spaces
    drawn = re.sub(' ', lambda _: ' ' * rng.choice([1, 1, 2, 3, 4]), text)
    a = render(drawn, path, rng.randint(28, 56))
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
    for i in range(12):
        x, t, f = sample(corpus, fonts, rng)
        assert x.shape[0] == HEIGHT and all(c in cs for c in t)
        cv2.imwrite(f'out/samples/{i:02d}.png', ((1 - x) * 255).astype(np.uint8))
        print(i, f, x.shape, t)
