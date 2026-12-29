"""Stone inscriptions and palm leaves: a restore step that turns a photo into black letters on white, and synthetic
training lines drawn in old letterforms and made to look carved in stone or incised in palm leaf.

Kinds: 'stone' (carved letters, read by their shadows), 'leaf' (dark ink in incised strokes on a yellow leaf),
'rubbing' (an estampage: light letters on a dark inked sheet). docs/restore.js does the same steps in the browser.

Labels follow how epigraphists transcribe: modern Kannada Unicode letters, ಱ and ೞ kept as their own letters,
spaces only where the carver left a gap (most lines are written without word gaps).
"""
import random, re
import numpy as np
import cv2
import synth


# ---------- restore ----------
def to_grey(img, kind):
    """Leaf: the red channel, where the yellow leaf is bright and the ink dark. Otherwise luminance."""
    if img.ndim == 2:
        return img.astype(np.float32)
    if kind == 'leaf':
        return img[..., 0].astype(np.float32)  # RGB order
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)


def restore(img, kind='stone', size=None, invert=None, crop=True, soft=False):
    """RGB or grey uint8 photo -> grey uint8, black letters on white.
    soft: keep the strokes' shading instead of cutting them to black and white, so faint thin strokes stay whole.
    size: letter height in pixels; None measures it from a first rough pass. invert: None guesses from the result.
    crop: for a leaf or stone, look for it on a dark background (cloth) and restore only that part, as the dark
    background would otherwise swamp the ink threshold."""
    g = to_grey(img, kind)
    out = np.full(g.shape, 255, np.uint8)
    if kind != 'rubbing' and crop:  # photographed on a dark cloth: work on the leaf or stone alone
        m = leaf_region(g)
        if m is not None:
            ys, xs = np.nonzero(m)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            part = np.where(m, g, np.median(g[m]))[y0:y1, x0:x1]
            out[y0:y1, x0:x1] = np.where(m[y0:y1, x0:x1], restore(part, kind, size, invert, False, soft), 255)
            return out
    if kind == 'rubbing':
        g = 255 - g  # its letters are the light part
    if size is None:
        size = letter_size(ink_mask(g, kind, max(12, min(g.shape) / 10), invert))
    raw = ink_mask(g, kind, size, invert)
    if not soft:
        return np.where(clean(raw, size), 0, 255).astype(np.uint8)
    v = ink_mask(g, kind, size, invert, shade=True)
    gone = raw & ~clean(raw, size, tiny=False)  # cracks and holes
    n, lab, st, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
    small = st[:, 4] < (size / 8) ** 2
    small[0] = False
    r = max(1, round(size / 4))
    near = cv2.dilate((raw & ~small[lab]).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    hit = np.zeros(n, bool)
    hit[np.unique(lab[near])] = True
    gone |= (small & ~hit)[lab]  # grain away from any letter; small pieces next to one may be parts of a faint stroke
    v[cv2.dilate(gone.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    v[cv2.dilate((raw & ~gone).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) == 0] = 0  # faint grain
    return (255 - 255 * v).astype(np.uint8)


def leaf_region(g):
    """The leaf, if it lies on a much darker background, even a thin strip of it: a bool mask
    a little inside the leaf's edge, or None."""
    h, w = g.shape
    b = cv2.GaussianBlur(g, (0, 0), max(2, min(h, w) / 50)).astype(np.uint8)
    t = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    n, lab, st, _ = cv2.connectedComponentsWithStats((b > t).astype(np.uint8))
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    m = lab == i
    if m.mean() > 0.98 or m.mean() < 0.2 or np.median(g[~m]) > 0.6 * np.median(g[m]):
        return None  # no dark surround, or the bright part isn't one leaf
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))  # letters and holes inside
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = cv2.drawContours(np.zeros_like(m), cs, -1, 1, -1)
    k = max(3, int(min(h, w) / 60))
    return cv2.erode(m, np.ones((k, k), np.uint8)) > 0


def for_reading(restored):
    """Soften the restored black and white a little: the page reader's Otsu threshold needs some grey to split on."""
    return cv2.GaussianBlur(restored, (0, 0), 0.7)


def find_lines(restored):
    """[(left, top, right, bottom)] per line of a restored page, cut at the emptiest row between lines that sit one
    line spacing apart; None when no line spacing shows. Palm leaves have marks between their lines that hide the
    empty rows a print line finder looks for."""
    ink = restored < 128
    h, w = ink.shape
    p = line_pitch(ink)
    if not p:
        return None
    k = max(1, p // 3)
    prof = np.convolve(ink.sum(1).astype(np.float64), np.ones(k) / k, 'same')
    r = max(1, int(0.4 * p))
    peaks = [y for y in range(h) if prof[y] > 0.25 * prof.max() and prof[y] == prof[max(0, y - r):y + r + 1].max()]
    peaks = [y for i, y in enumerate(peaks) if i == 0 or y - peaks[i - 1] > r]  # one per plateau
    cuts = [max(0, peaks[0] - p // 2)] + [a + int(np.argmin(prof[a:b])) for a, b in zip(peaks, peaks[1:])] + [min(h, peaks[-1] + p // 2 + 1)]
    boxes = []
    for a, b in zip(cuts, cuts[1:]):
        cols = np.nonzero(ink[a:b].sum(0) > 0)[0]
        if len(cols) and ink[a:b].sum() > 0.002 * (b - a) * w:
            pad = p // 4
            boxes.append((max(0, cols[0] - pad), a, min(w, cols[-1] + pad + 1), b))
    return boxes


def ink_mask(g, kind, s, invert, shade=False):
    bg = cv2.GaussianBlur(g, (0, 0), 1.5 * s)  # the slab's or leaf's light and tone, without the letters
    d = np.maximum(bg - g, 0)  # dark ink, or the shadow in a groove
    if kind == 'stone':
        d += 0.5 * np.maximum(g - bg, 0)  # and the lit wall of the groove
    d = cv2.GaussianBlur(d / (bg + 8), (0, 0), max(0.5, s / 40))  # only grain finer than a stroke
    d = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    ink = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1] > 0
    flip = invert if invert is not None else ink.mean() > 0.5
    if shade:  # how dark each pixel's ink is, 0 to 1, the bare leaf or slab at 0
        v = d.astype(np.float32) / 255
        v = 1 - v if flip else v
        lo, hi = np.percentile(v, 50), np.percentile(v, 99.5)
        return np.clip((v - lo) / (hi - lo + 1e-6), 0, 1) ** 0.7
    return ~ink if flip else ink


def letter_size(ink):
    """The size the restore step works at, about 0.6 of a line's height, as in training: on a page, from the spacing
    of its lines; a single line, from its height; failing both, from the height of letter-like marks."""
    h, w = ink.shape
    p = line_pitch(ink)
    if p:
        return PITCH * p
    if w > 4 * h:
        return 0.6 * h
    n, _, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    hs = [st[i, 3] for i in range(1, n) if st[i, 4] > 20 and st[i, 3] < h / 3]
    return float(max(8, np.median(hs))) if hs else max(12, min(h, w) / 10)


PITCH = 0.45  # restore size per line spacing


def line_pitch(ink):
    """Line spacing in pixels, or None. A wide image is measured in upright strips and the median taken, so a
    slanting or curving leaf still shows its spacing."""
    h, w = ink.shape
    if w > 3 * h:
        n = w // (2 * h)
        ps = [p for p in (_pitch(ink[:, i * w // n:(i + 1) * w // n]) for i in range(n)) if p]
        return int(np.median(ps)) if len(ps) * 4 >= n else None
    return _pitch(ink)


def _pitch(ink):
    """The first clear peak in the autocorrelation of the ink per row, at least two and a half lines in."""
    p = ink.mean(1).astype(np.float64)
    p -= p.mean()
    ac = np.correlate(p, p, 'full')[len(p) - 1:]
    ac /= ac[0] + 1e-9
    for k in range(8, int(len(ac) / 2.5)):
        if ac[k] > 0.2 and ac[k] == ac[k - 8:k + 9].max():
            return k
    return None


def clean(ink, s, tiny=True):
    """Drop grain (blobs far smaller than a stroke), cracks (long thin marks much larger than a letter) and solid
    blobs much larger than a letter (a leaf's string hole, a chip out of the stone)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        small = tiny and area < (s / 8) ** 2
        crack = max(bw, bh) > 2.5 * s and area < 0.08 * bw * bh
        blob = min(bw, bh) > 1.5 * s and area > 0.5 * bw * bh
        keep[i] = not small and not crack and not blob
    return keep[lab]


# ---------- synthetic stone and leaf ----------
def noise(shape, rng, scales=(2, 8, 32), stretch=(1, 1)):
    """Smooth random texture in [-1, 1]; stretch (y, x) makes fibres."""
    h, w = shape
    nr = np.random.default_rng(rng.randrange(1 << 30))
    out = np.zeros(shape, np.float32)
    for k, sc in enumerate(scales):
        sy, sx = max(1, h // (sc * stretch[0])), max(1, w // (sc * stretch[1]))
        out += cv2.resize(nr.standard_normal((sy + 1, sx + 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) / (k + 1)
    return out / (np.abs(out).max() + 1e-6)


def weather(m, rng, s):
    """Lose parts of letters: erase soft blobs and wear the edges."""
    h, w = m.shape
    wear = noise((h, w), rng, scales=(max(1, int(w / s)), max(1, int(w / s / 3))))
    m = m * (wear > rng.uniform(-1, -0.2)).astype(np.float32)
    if rng.random() < 0.5:
        k = rng.choice([2, 3])
        m = cv2.erode(m, np.ones((k, k), np.uint8)) if rng.random() < 0.5 else cv2.dilate(m, np.ones((k, k), np.uint8))
    return m


def cracks(h, w, rng, n):
    c = np.zeros((h, w), np.uint8)
    for _ in range(n):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        a = rng.uniform(-0.6, 0.6) + (0 if rng.random() < 0.7 else np.pi / 2)
        pts = []
        for _ in range(rng.randint(4, 12)):
            pts.append((int(x), int(y)))
            step = rng.uniform(0.03, 0.15) * w
            a += rng.uniform(-0.5, 0.5)
            x, y = x + step * np.cos(a), y + step * np.sin(a)
        cv2.polylines(c, [np.array(pts)], False, 1, rng.randint(1, 2))
    return c.astype(np.float32)


def stone(a, rng, s=None):
    """Black-on-white line -> grey photo of the same letters carved in stone."""
    h, w = a.shape
    s = s or h * 0.6  # about the letter height; pass it for a whole page
    m = weather((a < 128).astype(np.float32), rng, s)
    # a V-cut groove: deepest along the stroke's middle; light from one side shades one wall and lights the other
    depth = cv2.GaussianBlur(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3), (0, 0), 0.8)
    depth /= depth.max() + 1e-6
    gy, gx = np.gradient(depth)
    ang = rng.uniform(0, 2 * np.pi)
    shade = (np.cos(ang) * gx + np.sin(ang) * gy) * rng.uniform(0.5, 2.5)
    tone = rng.uniform(0.35, 0.75)
    base = tone + rng.uniform(0.05, 0.15) * noise((h, w), rng, scales=(1, 4, 16)) \
        + rng.uniform(0.02, 0.08) * np.random.default_rng(rng.randrange(1 << 30)).standard_normal((h, w))
    f = base - rng.uniform(0.1, 0.35) * np.sqrt(depth) + shade
    f -= rng.uniform(0.1, 0.3) * cracks(h, w, rng, rng.randint(0, 3))
    if rng.random() < 0.4:  # lichen and stains
        f += rng.uniform(-0.15, 0.15) * (noise((h, w), rng, scales=(1, 2)) > 0.3)
    f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.3, 1.5))
    return np.clip(f * 255, 0, 255).astype(np.uint8)


def rubbing(a, rng, s=None):
    """Estampage: paper pressed on the stone and inked, so the grooves stay light and the face goes dark."""
    h, w = a.shape
    s = s or h * 0.6
    m = weather((a < 128).astype(np.float32), rng, s)
    m = cv2.GaussianBlur(m, (0, 0), rng.uniform(0.5, 1.5))
    ink = rng.uniform(0.05, 0.3) + 0.12 * noise((h, w), rng, scales=(2, 8, 32))
    paper = rng.uniform(0.7, 0.95)
    f = ink + m * (paper - ink) - 0.15 * cracks(h, w, rng, rng.randint(0, 2)) * (1 - m)
    return np.clip(f * 255, 0, 255).astype(np.uint8)


def leaf(a, rng, s=None):
    """Black-on-white line -> RGB photo of a palm leaf with the strokes incised and inked."""
    h, w = a.shape
    s = s or h * 0.6
    m = weather((a < 128).astype(np.float32), rng, s)
    if rng.random() < 0.3:  # thin stylus strokes
        m = cv2.erode(m, np.ones((2, 2), np.uint8))
    fib = noise((h, w), rng, scales=(1, 3, 8), stretch=(1, 12))  # fibres run along the leaf
    col = np.array([rng.uniform(0.72, 0.92), rng.uniform(0.55, 0.75), rng.uniform(0.28, 0.5)], np.float32)
    lum = 1 + 0.12 * fib + 0.1 * noise((h, w), rng, scales=(1, 2))
    if rng.random() < 0.5:  # darker edges and stains
        lum -= rng.uniform(0.1, 0.4) * np.clip(noise((h, w), rng, scales=(1, 2)), 0, 1)
    img = lum[..., None] * col[None, None]
    inked = rng.uniform(0.6, 1.0)  # how much soot is left in the grooves
    img = img * (1 - inked * cv2.GaussianBlur(m, (0, 0), 0.7)[..., None]) + 0.05 * inked
    cr = cracks(h, w, rng, rng.randint(0, 2))
    img *= (1 - 0.5 * cr)[..., None]
    if rng.random() < 0.15:  # the string hole
        cv2.circle(img, (rng.randint(0, w), rng.randint(0, h)), rng.randint(int(s / 0.6) // 6, int(s / 0.6) // 3), (0.05, 0.04, 0.03), -1)
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:  # lines on a leaf drift up and down
        amp, per = rng.uniform(0, 0.08) * s / 0.6, rng.uniform(1.5, 4) * w
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        img = cv2.remap(img, xs, ys + amp * np.sin(2 * np.pi * xs / per + rng.uniform(0, 6)), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT)
    return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.2))


MAKE = {'stone': stone, 'leaf': leaf, 'rubbing': rubbing}


def sample(corpus, fonts, rng, kind=None):
    """(model input, label, font name, kind, photo, restored) for one old-script line."""
    while True:
        text = corpus.sample(rng)
        text = synth.norm(re.sub(r'[!-~]', '', text))  # no Latin letters or digits on old stone and leaves
        if rng.random() < 0.7:
            text = text.replace(' ', '')  # most inscriptions and leaves run on without word gaps
        got = text and fonts.pick(rng, text)
        if got:
            break
    path, text, drawn, lang = got
    a = synth.render(drawn, path, rng.randint(30, 56), lang)
    p = rng.randint(2, 10)
    a = np.pad(a, ((p, p), (p, p)), constant_values=255)
    kind = kind or rng.choice(['stone', 'stone', 'leaf', 'leaf', 'rubbing'])
    photo = MAKE[kind](a, rng)
    restored = restore(photo, kind, size=a.shape[0] * 0.6, crop=False)
    return synth.to_input(restored), text, path.rsplit('/', 1)[-1], kind, photo, restored


def mixed(old_share=0.5, old_fonts=None):
    """A drop-in for synth.sample: old_share of lines are old-script stone/leaf lines, the rest the usual print lines."""
    state = {}

    def sample_any(corpus, fonts, rng):
        if rng.random() >= old_share:
            return synth.sample(corpus, fonts, rng)
        if 'fonts' not in state:
            state['fonts'] = synth.Fonts(old_fonts)
        x, t, f, *_ = sample(corpus, state['fonts'], rng)
        return x, t, f
    return sample_any


if __name__ == '__main__':  # self-check and a contact sheet of photos and their restored versions
    import glob, os, sys
    rng = random.Random(3)
    cs = set(synth.charset())
    corpus = synth.Corpus(sorted(glob.glob('data/corpus/texts/*.txt')), cs)
    fonts = synth.Fonts(sys.argv[1:] or ['fonts/dynasty', 'fonts/karnata'])
    rows = []
    for i in range(9):
        x, t, f, kind, photo, rest = sample(corpus, fonts, rng, ['stone', 'leaf', 'rubbing'][i % 3])
        assert x.shape[0] == synth.HEIGHT and all(c in cs for c in t), t
        ph = photo if photo.ndim == 3 else cv2.cvtColor(photo, cv2.COLOR_GRAY2RGB)
        rows += [ph, cv2.cvtColor(rest, cv2.COLOR_GRAY2RGB)]
        print(kind, f, t)
    w = max(r.shape[1] for r in rows)
    os.makedirs('out', exist_ok=True)
    sheet = np.vstack([np.pad(r, ((4, 4), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows])
    cv2.imwrite('out/heritage-samples.png', cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
