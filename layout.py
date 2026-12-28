"""Column finding for scanned magazine and dictionary pages, used by ia_reread.py.

read_page.blocks cuts the page only at gutters with no ink at all. On real scans a gutter often holds specks, a faint
picture behind the text or a thin rule, so two columns were read as one long line. This finds gutters on a mask
that keeps only letter-sized ink, and lets a gutter hold a little stray ink."""
import numpy as np
import cv2
import read_page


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
        g = gaps(cols, max(1.5 * x, 0.008 * W), 0.15, 0.15, 0.25) if nb >= 8 else None
        if g and (g[0] < 10 * x or (r - l) - g[1] < 10 * x):
            g = None  # a column holds at least ten letters a line; narrower splits are gaps between words
        if g:
            a, c = _blocks(ink, x, (l, t, l + g[0], b), depth + 1), _blocks(ink, x, (l + g[1], t, r, b), depth + 1)
            return a[0] + c[0], True
    g = gaps(rows, 2 * x, 0, 0, 0)
    if g:
        a, c = _blocks(ink, x, (l, t, r, t + g[0]), depth + 1), _blocks(ink, x, (l, t + g[1], r, b), depth + 1)
        if a[1] or c[1]:
            return a[0] + c[0], True
    return [(l, t, r, b)], False


_find_lines = read_page.find_lines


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
    lo = max(12, int(1.3 * letter_height(grey < t)))  # pictures and hatching repeat at much less than a line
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
    # use the pitch only where the page's measure looks like two lines run together; pictures repeat at other steps
    # shortcut: pages where three or more lines run together keep the page's measure
    LAST.setdefault('pitch', []).append(p); LAST.setdefault('med', []).append(med)
    if p and med and 1.6 <= med / p <= 2.6:
        med = p
    return _find_lines(grey, t, med)


def use():
    """Make read_page.read_page find columns and lines this way."""
    read_page.blocks = blocks
    read_page.find_lines = find_lines
