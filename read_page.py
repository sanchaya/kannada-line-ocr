"""Read whole pages: straighten the scan, find the text lines, read each, print the page text.

.venv/bin/python read_page.py page1.png page2.tif [--ckpt ckpt/last.pt] [--boxes] [--one-column]
Same layout and line finder as the browser test page (docs/app.js): removes frames, rules and pictures, splits
columns, finds the lines in each, and leaves out a page number on its own at the top or bottom.
"""
import argparse, re, sys
import numpy as np
import cv2
import torch
from PIL import Image
import synth
from train import load, device
import lm, lexicon


def skew_angle(grey, t):
    f = max(1, -(-grey.shape[1] // 1000))
    ys, xs = np.nonzero(grey[::f, ::f] < t)
    best, best_score = 0.0, -1.0
    for deg in np.arange(-5, 5.001, 0.25):
        r = np.deg2rad(deg)
        b = np.round(ys * np.cos(r) - xs * np.sin(r)).astype(int)
        hist = np.bincount(b - b.min()) if len(b) else np.zeros(1)
        score = float((np.diff(hist.astype(np.float64)) ** 2).sum())
        if score > best_score:
            best, best_score = float(deg), score
    return best


def rotate(grey, deg):
    h, w = grey.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1)  # positive deg turns the page back by its skew
    return cv2.warpAffine(grey, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)


def _find_lines(grey, t, med=None):
    """[(left, top, right, bottom)] for each text line, top to bottom. med: the page's line height, when this is one
    block of a page; otherwise measured here."""
    h, w = grey.shape
    ink = grey < t
    ink[:, ink.sum(0) > 0.5 * h] = False  # scanner borders
    row = ink.sum(1)
    on = (row > max(2, 0.003 * w)) & (row < 0.6 * w)
    runs, s = [], -1
    for y in range(h + 1):
        v = y < h and on[y]
        if v and s < 0:
            s = y
        if not v and s >= 0:
            runs.append([s, y]); s = -1
    i = 1
    while i < len(runs):
        if runs[i][0] - runs[i - 1][1] <= 2:
            runs[i - 1][1] = runs[i][1]; runs.pop(i)
        else:
            i += 1
    hs = sorted(b - a for a, b in runs if b - a >= 8)
    if not hs:
        return []
    if med == 'measure':
        return hs[len(hs) // 2]
    med = med or hs[len(hs) // 2]
    # fold thin bands (dots, vowel signs, subscript consonants) into the nearest line
    i = 0
    while i < len(runs):
        a, b = runs[i]
        if b - a >= 0.45 * med or len(runs) < 2:
            i += 1; continue
        up = a - runs[i - 1][1] if i > 0 else 1e9
        dn = runs[i + 1][0] - b if i < len(runs) - 1 else 1e9
        if min(up, dn) > 0.6 * med:
            i += 1; continue
        if up <= dn:
            runs[i - 1][1] = b
        else:
            runs[i + 1][0] = a
        runs.pop(i)
    # split bands that hold two or more touching lines at the lightest rows
    out = []
    for a, b in runs:
        k = round((b - a) / med)
        if k < 2 or b - a < 1.7 * med:
            # two tightly set lines (verse) joined only by the subscripts between them: cut at a deep, clear valley
            r = round(0.6 * med)
            if b - a >= 1.3 * med and b - a - 2 * r > 0:
                m = a + r + int(np.argmin(row[a + r:b - r])); top = row[a:b].max()
                if row[m] <= 0.1 * top and row[a:m].max() >= 0.5 * top and row[m:b].max() >= 0.5 * top:
                    out += [(a, m), (m, b)]; continue
            out.append((a, b)); continue
        _, _, st, _ = cv2.connectedComponentsWithStats(ink[a:b].astype(np.uint8), connectivity=8)
        hs = st[1:, 3][st[1:, 4] >= 0.1 * med * med]
        if len(hs) and np.median(hs) > 0.9 * med:  # letters as tall as a whole line: one line in bigger type
            out.append((a, b)); continue
        s, r, cut = a, round(med * 0.3), []
        for j in range(1, k):
            c = a + round(j * (b - a) / k)
            m = c - r + int(np.argmin(row[c - r:c + r + 1]))
            cut.append((s, m)); s = m
        cut.append((s, b))
        # a part far shorter than a line is the subscripts of the line above (or a line in bigger type): join it on
        keep = []
        for x0, y0 in cut:
            if keep and (y0 - x0 < 0.6 * med or keep[-1][1] - keep[-1][0] < 0.6 * med):
                keep[-1] = (keep[-1][0], y0)
            else:
                keep.append((x0, y0))
        out += keep
    boxes = []
    for a, b in out:
        if b - a < 0.3 * med:
            continue
        cols = np.nonzero(ink[a:b].any(0))[0]
        if not len(cols):
            continue
        cols = trim_ends(cols, ink[a:b], med)
        p = max(4, round(0.15 * (b - a)))
        boxes.append((max(0, cols[0] - p), max(0, a - p), min(w, cols[-1] + p + 1), min(h, b + p)))
    return boxes


def trim_ends(cols, band, med):
    """The ink columns of a line without a lone thin stroke far out at either end (a dash of a drawing, a stray mark):
    one narrower than a third of the line height, as tall as half of it, and further off than one and a half."""
    while len(cols) > 1:
        gap = np.diff(cols)
        cut = np.nonzero(gap > 0.5 * med)[0]
        if not len(cut):
            break
        done = True
        for g, keep in ((cols[:cut[0] + 1], cols[cut[0] + 1:]), (cols[cut[-1] + 1:], cols[:cut[-1] + 1])):
            far = g[0] - keep[-1] if g[0] > keep[-1] else keep[0] - g[-1]
            rows = np.nonzero(band[:, g[0]:g[-1] + 1].any(1))[0]
            if g[-1] - g[0] + 1 < 0.3 * med and rows[-1] - rows[0] + 1 > 0.5 * med and far > 1.5 * med:
                cols, done = keep, False
                break
        if done:
            break
    return cols


def clean(ink):
    """Remove frames, rules and pictures from the ink mask: anything far bigger than a letter.
    Returns the mask and the letter height x (median height of the ink pieces)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    hs = st[1:, cv2.CC_STAT_HEIGHT][(st[1:, cv2.CC_STAT_AREA] >= 15) & (st[1:, cv2.CC_STAT_HEIGHT] >= 5)]
    x = float(np.median(hs)) if len(hs) else 20.0
    w, h = st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]
    big = ((w > 6 * x) & (h > 6 * x)) | ((w > 30 * x) & (h < 0.6 * x)) | ((h > 15 * x) & (w < x))
    big[0] = False
    big |= picture(st, big, x, lab)
    return ink & ~big[lab], x


def grid(m):
    """True when most of a piece's ink lies on rows or columns it fills across: a table's rules, not a picture."""
    on = m & ((m.mean(1) >= 0.8)[:, None] | (m.mean(0) >= 0.8)[None, :])
    return on.sum() > 0.5 * m.sum()


def picture(st, big, x, lab):
    """The pieces of drawings that are not big themselves: a big piece that is mostly ink (a picture, not a frame or
    a rule) marks its box, and every piece centred in such a box goes, and so does every piece that is not
    letter-shaped, or smaller than a full stop, and touches one, which then marks its own box too (the separate strokes
    and dotted lines of a drawing)."""
    l, t, w, h, a = (st[:, i].astype(float) for i in range(5))
    p = 0.5 * x
    zones = [(l[i] - p, t[i] - p, l[i] + w[i] + p, t[i] + h[i] + p) for i in np.nonzero(big & (a >= 0.12 * w * h) & (w >= 2 * x) & (h >= 2 * x))[0]
             if not grid(lab[int(t[i]):int(t[i] + h[i]), int(l[i]):int(l[i] + w[i])] == i)]  # rules and tables keep their text
    out = np.zeros(len(st), bool)
    if not zones:
        return out
    letter = (h <= 4 * x) & (w <= 6 * x) & (a >= 0.08 * w * h) & (a >= 0.1 * x * x)
    cx, cy, r, b = l + w / 2, t + h / 2, l + w, t + h
    for _ in range(60):
        Z = np.array(zones)
        inside = ((Z[:, None, 0] <= cx) & (cx <= Z[:, None, 2]) & (Z[:, None, 1] <= cy) & (cy <= Z[:, None, 3])).any(0)
        touch = ((Z[:, None, 0] < r) & (l < Z[:, None, 2]) & (Z[:, None, 1] < b) & (t < Z[:, None, 3])).any(0)
        new = (inside | (touch & ~letter)) & ~big & ~out
        new[0] = False
        if not new.any():
            break
        out |= new
        zones += [(l[i] - p, t[i] - p, r[i] + p, b[i] + p) for i in np.nonzero(new & ~letter & (a >= 0.1 * x * x))[0]]  # specks go but don't spread: a full stop beside a picture must not lead into the text
    return out


# Columns: cut the page at gutters found on a mask that keeps only letter-sized ink, so that specks, a faint picture
# behind the text or a thin rule in a gutter don't join two columns into one long line.
def letters_only(ink, x):
    """The ink mask with pictures, rules and long strokes taken out: keep pieces about the size of letters."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    w, h, a = st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT], st[:, cv2.CC_STAT_AREA]
    keep = (h <= 4 * x) & (w <= 6 * x) & (a >= max(6, 0.02 * x * x)) & (a >= 0.08 * w * h)  # thin open strokes are drawings, not letters
    keep[0] = False
    return keep[lab]


LAST = {}  # what the last page's layout found, for checking runs (ia_reread.py saves it with each page)


def blocks(ink, x, box=None, depth=0):
    m = letters_only(ink, x)
    out = _blocks(m, x, box, depth)[0]
    LAST.update(x=x, blocks=[[int(v) for v in b] for b in out], pitch=[], med=[])
    return out


def _blocks(ink, x, box=None, depth=0):
    H, W = ink.shape
    l, t, r, b = box or (0, 0, W, H)
    sub = ink[t:b, l:r]
    cols, rows = sub.sum(0), sub.sum(1)
    xs, ys = np.nonzero(cols > 0)[0], np.nonzero(rows > 0)[0]
    if not len(xs) or depth > 8:
        return [], False
    l, r, t, b = l + xs[0], l + xs[-1] + 1, t + ys[0], t + ys[-1] + 1
    sub = ink[t:b, l:r]
    # for each column of pixels, the share of letter-high bands where it holds no ink: a gutter is blank in most bands
    # even where a picture or a rule crosses it
    k, bh = max(1, int(x / 3)), max(1, int(3 * x))
    wide = cv2.dilate(sub.astype(np.uint8), np.ones((1, 2 * k + 1), np.uint8)) > 0
    nb = max(1, (b - t) // bh)
    bands = np.array([wide[i * bh:(i + 1) * bh].any(0) for i in range(nb)])
    cols = bands.mean(0)
    rows = sub.sum(1)

    def gaps(prof, size, lo, hi, blank):
        best, s = None, -1
        for i in range(len(prof) + 1):
            v = i < len(prof) and prof[i] <= blank
            if v and s < 0:
                s = i
            if not v and s >= 0:
                if i - s >= size and s >= lo * len(prof) and len(prof) - i >= hi * len(prof) and (best is None or i - s > best[1] - best[0]):
                    best = (s, i)
                s = -1
        return best

    if b - t > 4 * x:
        g = gaps(cols, max(1.0 * x, 0.005 * W), 0.15, 0.15, 0.25) if nb >= 8 else None
        if g and (g[0] < 10 * x or (r - l) - g[1] < 10 * x):
            g = None  # a column holds at least ten letters a line; narrower splits are gaps between words
        if not g and nb >= 8:
            # a margin strip of stacked single letters (a running title set downwards) beside a wide column, set apart by
            # a clear gutter: left out, as its letters would only make one-letter lines
            blank = np.append(cols <= 0.25, False)
            for i in [i for i in range(1, len(cols)) if blank[i] and not blank[i - 1]]:
                j = i + int(np.argmin(blank[i:]))
                strip = bands[:, :i] if i < 3 * x else bands[:, j:]
                on = np.nonzero(strip.any(1))[0]  # a stack has a letter in nearly every band; verse numbers come seldom
                stack = len(on) and strip.any(1)[on[0]:on[-1] + 1].mean() >= 0.6
                if stack and j - i >= 1.5 * x and ((i < 3 * x and (r - l) - j >= 10 * x) or ((r - l) - j < 3 * x and i >= 10 * x)):
                    return _blocks(ink, x, (l + j, t, r, b) if i < 3 * x else (l, t, l + i, b), depth + 1)[0], True
        if g:
            a, c = _blocks(ink, x, (l, t, l + g[0], b), depth + 1), _blocks(ink, x, (l + g[1], t, r, b), depth + 1)
            return a[0] + c[0], True
    g = gaps(rows, 2 * x, 0, 0, 0)
    if g:
        a, c = _blocks(ink, x, (l, t, r, t + g[0]), depth + 1), _blocks(ink, x, (l, t + g[1], r, b), depth + 1)
        if a[1] or c[1]:
            return a[0] + c[0], True
    return [(l, t, r, b)], False


def letter_height(ink):
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    hs = st[1:, cv2.CC_STAT_HEIGHT][(st[1:, cv2.CC_STAT_AREA] >= 15) & (st[1:, cv2.CC_STAT_HEIGHT] >= 5)]
    return float(np.median(hs)) if len(hs) else 20.0


def pitch(grey, t):
    """The distance from one text line to the next in this block, from the repeat in its row profile, or None.
    On tightly set pages the line finder sees two lines as one band, so the page-wide line height comes out double."""
    row = (grey < t).sum(1).astype(float)
    if len(row) < 40 or row.max() <= 0:
        return None
    row -= row.mean()
    ac = np.correlate(row, row, 'full')[len(row) - 1:]
    ac /= ac[0] or 1
    # heads set apart from their letters (some faces draw the top stroke detached) are joined on before measuring
    # a line and its leading are at least 1.6 letters high; pictures and hatching repeat closer
    lo = max(12, int(1.6 * letter_height(cv2.dilate((grey < t).astype(np.uint8), np.ones((5, 1), np.uint8)))))
    if len(ac) < 3 * lo:
        return None
    i = lo + int(np.argmax(ac[lo:len(ac) // 2]))
    # the first strong peak, not a multiple of it
    for d in range(2, 5):
        j = round(i / d)
        if j >= lo and ac[max(lo, j - 3):j + 4].max() > 0.6 * ac[i]:
            i = max(lo, j - 3) + int(np.argmax(ac[max(lo, j - 3):j + 4]))
            break
    return i if ac[i] > 0.15 else None


def despeckle(grey, t):
    """The page with specks far smaller than a dot or vowel sign whited out: scan noise in every row hides the gaps
    between lines."""
    ink = grey < t
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    a = st[:, cv2.CC_STAT_AREA]
    x = letter_height(ink)
    tiny = a < max(4, 0.02 * x * x)
    tiny[0] = False
    return np.where(tiny[lab], 255, grey).astype(np.uint8)


def find_lines(grey, t, med=None):
    grey = despeckle(grey, t)
    if med == 'measure':
        m = _find_lines(grey, t, med)
        LAST.clear()
        LAST['measure'] = m if isinstance(m, (int, float)) else None
        LAST['t'] = float(t)
        return m
    p = pitch(grey, t)
    # use the pitch where the page's measure looks like two to four lines run together; pictures repeat far closer
    LAST.setdefault('pitch', []).append(p); LAST.setdefault('med', []).append(med)
    if p and med and 1.6 <= med / p <= 4.5:
        med = p
    return _find_lines(grey, t, med)


NUMBER = re.compile(r'^[\s0-9೦-೯.\-–—()\[\]|]+$')


def read_page(grey, model, chars, dev, letters=None, columns=True):
    t = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    deg = skew_angle(grey, t)
    if abs(deg) >= 0.25:
        grey = rotate(grey, deg)
        t2 = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
        if t2 - t <= 20:  # on grey paper (a phone photo) the white corners the turn leaves pull this up into the paper
            t = t2
    ink, x = clean(grey < t)
    gone = cv2.dilate(((grey < t) & ~ink).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    grey = np.where(gone, 255, grey).astype(np.uint8)  # frames, rules and pictures whited out
    bl = blocks(ink, x) if columns else []
    keep = grey
    if len(bl) > 1:  # the line height from the columns alone, not from margin strips left out
        keep = np.full(grey.shape, 255, np.uint8)
        for l, tp, r, b in bl:
            keep[tp:b, l:r] = grey[tp:b, l:r]
    boxes, med = [], find_lines(keep, t, 'measure')
    LAST.update(x=x, blocks=[[int(v) for v in b] for b in bl], pitch=[], med=[])  # as blocks() left it
    for l, tp, r, b in bl if len(bl) > 1 else [(0, 0, grey.shape[1], grey.shape[0])]:
        if b - tp >= 0.6 * x:  # a thin block is a broken rule, not text
            boxes += [(bl + l, bt + tp, br + l, bb + tp) for bl, bt, br, bb in find_lines(grey[tp:b, l:r], t, med)]
    # a box with fewer than two letter-high pieces centred in it (a dash, a row of dots) is no line; and each line is
    # read on its own: ink pieces centred in another line's box are whited out of its picture
    n, lab, st, _ = cv2.connectedComponentsWithStats((despeckle(grey, t) < t).astype(np.uint8), connectivity=8)
    cx, cy, tall = st[:, 0] + st[:, 2] / 2, st[:, 1] + st[:, 3] / 2, st[:, 3] >= 0.6 * x
    tall[0] = False
    within = lambda l, tp, r, b: (cx >= l) & (cx < r) & (cy >= tp) & (cy < b)
    # a line needs two letter-high pieces, or one letter-sized cluster (joined digits like a verse number): a lone । or a
    # speck goes, and so does the dark strip along a page edge
    boxes = [bx for bx in boxes if (tall & within(*bx)).sum() >= 2 or (st[tall & within(*bx) & (st[:, 2] >= 1.5 * x) & (st[:, 2] <= 4 * x), 4] >= 0.5 * x * x).any()]
    homed = np.zeros(n, bool)
    for bx in boxes:
        homed |= within(*bx)
    homed[0] = False
    lines = []
    with torch.no_grad():
        for l, tp, r, b in boxes:
            c, k = grey[tp:b, l:r].copy(), lab[tp:b, l:r]
            c[homed[k] & ~within(l, tp, r, b)[k]] = 255
            x = torch.from_numpy(synth.to_input(c))[None, None].to(dev)
            lines.append(lm.read(model, x, chars, letters))
    # a page number on its own line, first or last
    for i in ([len(lines) - 1, 0] if len(lines) > 2 else []):
        if NUMBER.match(lines[i]) and boxes[i][2] - boxes[i][0] < 0.25 * grey.shape[1]:
            boxes.pop(i); lines.pop(i)
    return boxes, lines, deg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pages', nargs='+')
    ap.add_argument('--ckpt', default='ckpt/last.pt')
    ap.add_argument('--boxes', action='store_true', help='print each line box before its text')
    ap.add_argument('--one-column', action='store_true', help="don't look for columns")
    ap.add_argument('--greedy', action='store_true', help="don't use the letter model (data/lm.json)")
    ap.add_argument('--words', action='store_true', help='mark words not in the word lists (docs/words) as ⟨word⟩ and say what share were found')
    a = ap.parse_args()
    words = lexicon.load() if a.words else None
    dev = device()
    model, ck = load(a.ckpt, dev)
    letters = lm.default()
    for path in a.pages:
        grey = np.array(Image.open(path).convert('L'))
        boxes, lines, deg = read_page(grey, model, ck['chars'], dev, None if a.greedy else letters, not a.one_column)
        if len(a.pages) > 1:
            print(f'== {path} ({len(lines)} lines)')
        n = f = 0
        for box, text in zip(boxes, lines):
            if words:
                ws = lexicon.check(text, words); n += len(ws); f += sum(ok for _, ok in ws)
                text = re.sub('[\u0C80-\u0CFF\u200C\u200D]+', lambda m: m.group(0) if lexicon.found(m.group(0), words) else f'⟨{m.group(0)}⟩', text)
            print(f'{box}\t{text}' if a.boxes else text)
        if words and n:
            print(f'# {path}: {100 * f / n:.0f}% of {n} words found in the word lists', file=sys.stderr)


if __name__ == '__main__':
    main()
