"""Guess when a Kannada page was printed, and which kind of type it was printed in, from the look of its letters.

  .venv/bin/python typeface.py guess page.jpg [page2.png ...]          # era, likely years, closest of our typefaces
  .venv/bin/python typeface.py pages books.csv OUT.npz --per-era 24 --shard 0/6   # features of dated SOK pages (Actions)
  .venv/bin/python typeface.py fonts OUT.npz                           # features of lines drawn in our fonts
  .venv/bin/python typeface.py fit OUT_DIR pages-*.npz --fonts fonts.npz   # train, score on held-out books, save

A page is described by (1) what the OCR model's convolution layers see in each line (512 numbers: the mean and spread
of its 256 feature channels along the line), (2) letter-shape measures (stroke thickness, roughness of letter edges,
pieces per letter, spacing) and (3) paper and scan measures (paper colour, contrast, bitonal scan, letter size).
A logistic regression on these, trained on pages of Servants Of Knowledge's dated books on the Internet Archive,
names the era; a ridge regression gives a year. A second logistic regression, trained only on lines drawn in our
fonts, names the closest of our typeface groups. See docs/TYPEFACE.md for how well each works.
"""
import argparse, csv, hashlib, io, json, os, random, re, sys, time, urllib.parse
import numpy as np
import cv2
import torch
from PIL import Image
import synth, read_page, lm
from train import load, device

# Eras by year of publication, with the printing most Kannada books of that era used.
ERAS = [(0, 1900, 'before 1901', 'Early letterpress: mission and early Indian presses'),
        (1901, 1950, '1901-1950', 'Letterpress, hand-set and hot-metal type'),
        (1951, 1985, '1951-1985', 'Hot-metal letterpress and early offset'),
        (1986, 2005, '1986-2005', 'Desktop publishing with pre-Unicode fonts (Nudi, Baraha, ShreeLipi era)'),
        (2006, 9999, '2006 on', 'Unicode-era desktop publishing and born-digital books')]
# Our fonts by the kind of type they stand for. Dynasty fonts are inscription scripts, not print, so are left out.
GROUPS = [('mission', 'Mission-press revival (Karnata fonts)', ['fonts/karnata']),
          ('legacy', 'Pre-Unicode DTP font (Praja, Kuvempu Praja)', ['fonts/extra/praja', 'fonts/extra/kuvempu-praja']),
          ('unicode', 'Unicode font (Nudi, Noto, Lohit, Tiro and others)', ['fonts/extra/nudi', 'fonts/modern', 'fonts/open'])]
SHAPE = 512 + 9      # convolution features + letter-shape measures; the rest are paper and scan measures
MAX_W = 2000         # pages are read at this width or less, as in the re-read release
LINES = 40           # most lines used per page


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def era_of(year):
    return next(i for i, (a, b, _, _) in enumerate(ERAS) if a <= year <= b)


def held_out(ident):
    """About three books in ten are kept for scoring, by a hash of the identifier, never by chance."""
    return int(hashlib.md5(ident.encode()).hexdigest(), 16) % 10 < 3


def conv_features(model, x):
    """x [1, 1, 40, W] -> 512: mean and spread along the line of each convolution channel."""
    f = model.cnn(x)[0, :, 0]  # [256, W/4]
    return torch.cat([f.mean(1), f.std(1) if f.shape[1] > 1 else torch.zeros_like(f[:, 0])]).cpu().numpy()


def shape_measures(crop):
    """Letter-shape measures of one grey line crop, each scaled by the letter height so the scan's resolution drops out."""
    t = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    ink = (crop < t).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = st[1:, cv2.CC_STAT_AREA] >= 4
    if keep.sum() < 3:
        return None
    x = read_page.letter_height(ink > 0)
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    stroke = 2 * np.percentile(dt[ink > 0], 90) / x
    cnts = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    rough = np.median([cv2.arcLength(c, True) ** 2 / max(cv2.contourArea(c), 1) for c in cnts if len(c) > 8] or [0])
    areas = st[1:, cv2.CC_STAT_AREA][keep]
    col = ink.sum(0) > 0
    gaps = np.diff(np.flatnonzero(np.diff(np.r_[0, col.astype(np.int8), 0]) != 0))[1::2] if col.any() else np.zeros(0)
    gaps = gaps[:-1] if len(gaps) > 1 else gaps  # the run after the last letter is margin
    w = crop.shape[1]
    return np.array([stroke, np.log1p(rough), keep.sum() * x / w, np.mean(areas < 0.05 * x * x),  # pieces, specks
                     ink.sum() / (x * w), crop.shape[0] / x,                                     # ink cover, line box height
                     np.median(gaps) / x if len(gaps) else 0, np.mean(gaps > 0.4 * x) if len(gaps) else 0,
                     np.std(st[1:, cv2.CC_STAT_HEIGHT][keep]) / x], np.float32)


def page_features(rgb, model, dev):
    """One page (RGB uint8) -> feature vector, or None when too few lines are found."""
    if rgb.shape[1] > MAX_W:
        rgb = cv2.resize(rgb, (MAX_W, round(rgb.shape[0] * MAX_W / rgb.shape[1])), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    seen = []
    real_read = lm.read
    lm.read = lambda m, x, chars, letters=None: seen.append(x) or ''  # keep the line pictures; reading is not needed
    try:
        boxes, _, deg = read_page.read_page(grey, model, [''], dev, None, True)
    finally:
        lm.read = real_read
    g = read_page.rotate(grey, deg) if abs(deg) >= 0.25 else grey
    conv, shape, heights = [], [], []
    order = sorted(range(len(boxes)), key=lambda i: -(boxes[i][2] - boxes[i][0]))[:LINES]  # the longest lines say most
    with torch.no_grad():
        for i in order:
            l, t, r, b = boxes[i]
            s = shape_measures(g[t:b, l:r])
            if s is None or r - l < 3 * (b - t):
                continue
            conv.append(conv_features(model, seen[i])); shape.append(s); heights.append(b - t)
    if len(conv) < 3:
        return None
    t = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    paper, inkpx = lab[grey.reshape(-1) >= t], lab[grey.reshape(-1) < t]
    x = read_page.letter_height(grey < t)
    scan = np.array([*np.median(paper, 0), paper[:, 0].std(), np.median(inkpx[:, 0]) if len(inkpx) else 0,
                     np.mean((grey < 8) | (grey > 247)),         # share of pure black and white: a bitonal scan
                     x / grey.shape[1] * 100, grey.shape[0] / grey.shape[1], len(boxes) / 40], np.float32)
    return np.concatenate([np.mean(conv, 0), np.mean(shape, 0), scan]).astype(np.float32)


# ---- dated pages from the Internet Archive (run where archive.org can be reached, as on GitHub Actions)

def pick_books(books_csv, per_era, skip=()):
    """per_era books with page images from each era, spread across its years, the same every run. Printing in Kannada
    began around 1817; items dated earlier are manuscripts."""
    rows = [r for r in csv.DictReader(open(books_csv, encoding='utf-8'))
            if r['jp2'] == 'yes' and r['year'] and 1800 <= int(r['year']) < 2030 and int(r['pages'] or 0) >= 16 and r['identifier'] not in skip]
    out = []
    for e in range(len(ERAS)):
        rs = sorted((r for r in rows if era_of(int(r['year'])) == e), key=lambda r: (int(r['year']), r['identifier']))
        step = max(1, len(rs) / per_era)
        out += [(rs[int(k * step)]['identifier'], int(rs[int(k * step)]['year'])) for k in range(min(per_era, len(rs)))]
    return out


def ia_pages(ident, n):
    """n page pictures (RGB arrays) from across the middle of an Archive book, from its JP2 zip."""
    from ia_books import fetch
    meta = json.loads(fetch(f'https://archive.org/metadata/{ident}'))
    files = [f['name'] for f in meta.get('files', [])]
    zipname = next((f for f in files if f.endswith(('_jp2.zip', '_jp2.tar'))), None)
    if not zipname:
        return []
    q = lambda s: urllib.parse.quote(s, safe='/')
    listing = fetch(f'https://archive.org/download/{ident}/{q(zipname)}/').decode('utf-8', 'replace')
    members = sorted(set(urllib.parse.unquote(m) for m in re.findall(r'[\w.\-]+_jp2(?:/|%2F)[\w.\-]+\.jp2', listing)))
    leaves = sorted(set(int(len(members) * (0.15 + 0.7 * (k + 0.5) / n)) for k in range(n))) if members else []
    out = []
    for leaf in leaves:
        img = Image.open(io.BytesIO(fetch(f'https://archive.org/download/{ident}/{q(zipname)}/{q(members[leaf])}')))
        img.thumbnail((MAX_W, 10 * MAX_W))
        out.append((leaf, np.array(img.convert('RGB'))))
    return out


def cmd_pages(a):
    skip = set(open(a.skip).read().split()) if a.skip else set()
    books = pick_books(a.books, a.per_era, skip)
    k, of = map(int, a.shard.split('/'))
    books = books[k::of]
    model, _ = load(a.ckpt, torch.device('cpu'))
    feats, meta = [], []
    t0 = time.time()
    for ident, year in books:
        try:
            for leaf, rgb in ia_pages(ident, a.pages):
                f = page_features(rgb, model, None)
                if f is not None:
                    feats.append(f); meta.append((ident, year, leaf))
        except Exception as e:  # one bad item should not stop the shard
            print(f'{ident}: {e!r}', flush=True)
        print(f'{ident} ({year}): {len(feats)} pages so far, {time.time() - t0:.0f} s', flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    np.savez_compressed(a.out, x=np.array(feats, np.float32), ckpt=np.array(md5(a.ckpt)), ids=np.array([m[0] for m in meta]),
                        years=np.array([m[1] for m in meta]), leaves=np.array([m[2] for m in meta]))


# ---- lines drawn in our fonts

def cmd_fonts(a):
    import glob
    model, _ = load(a.ckpt, torch.device('cpu'))
    corpus = synth.Corpus(sorted(glob.glob('data/corpus/texts/*.txt')), set(synth.charset()))
    rng = random.Random(5)
    feats, groups, names = [], [], []
    with torch.no_grad():
        for g, (key, _, folders) in enumerate(GROUPS):
            for folder in folders:
                if not os.path.isdir(folder):
                    print(f'{folder} is missing (run fetch_fonts.sh for fonts/extra)', file=sys.stderr); continue
                fonts = synth.Fonts([folder])
                for p, cmap in fonts.items:  # each font in turn, so every font gets the same number of lines
                    one = synth.Fonts([folder]); one.groups = [(1, [(p, cmap)], one.groups[0][2])]
                    for _ in range(a.lines):
                        x, _, name = synth.sample(corpus, one, rng)
                        feats.append(conv_features(model, torch.from_numpy(x)[None, None])); groups.append(g); names.append(name)
                    print(f'{key}: {os.path.basename(p)}', flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    np.savez_compressed(a.out, x=np.array(feats, np.float32), groups=np.array(groups), names=np.array(names))


# ---- training and scoring

def fit_logistic(x, y, k, lam, w=None, steps=300):
    """Multinomial logistic regression with an L2 penalty, by L-BFGS. x already standardised."""
    X, Y = torch.from_numpy(x).double(), torch.from_numpy(y).long()
    sw = torch.ones(len(y), dtype=torch.double) if w is None else torch.from_numpy(w).double()
    W = torch.zeros(x.shape[1], k, dtype=torch.double, requires_grad=True)
    b = torch.zeros(k, dtype=torch.double, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=steps, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.cross_entropy(X @ W + b, Y, reduction='none') * sw).sum() / sw.sum() + lam * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy()


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_ridge(x, y, lam):
    A = np.c_[x, np.ones(len(x))]
    reg = lam * len(x) * np.eye(A.shape[1]); reg[-1, -1] = 0
    return np.linalg.solve(A.T @ A + reg, A.T @ y)


def by_book(ids, p):
    """Mean of the page probabilities (or values) of each book."""
    books = sorted(set(ids))
    return books, np.array([p[ids == b].mean(0) for b in books])


def choose(x, y, ids, k, lams, folds=5):
    """The penalty with the best book accuracy in cross-validation over the training books."""
    books = sorted(set(ids))
    fold = {b: int(hashlib.md5(b.encode()).hexdigest()[:8], 16) % folds for b in books}
    f = np.array([fold[i] for i in ids])
    best = None
    for lam in lams:
        hit = n = 0
        for j in range(folds):
            tr, te = f != j, f == j
            W, b = fit_logistic(x[tr], y[tr], k, lam)
            bs, p = by_book(ids[te], softmax(x[te] @ W + b))
            truth = np.array([y[te][ids[te] == bk][0] for bk in bs])
            hit += (p.argmax(1) == truth).sum(); n += len(bs)
        print(f'  penalty {lam}: {hit / n:.3f} of training books right in cross-validation', flush=True)
        if best is None or hit / n > best[1]:
            best = (lam, hit / n)
    return best[0]


def cmd_fit(a):
    parts = [np.load(p) for p in a.pages]
    x = np.concatenate([p['x'] for p in parts]); ids = np.concatenate([p['ids'] for p in parts])
    years = np.concatenate([p['years'] for p in parts]).astype(np.float64)
    leaves = np.concatenate([p['leaves'] for p in parts])
    ok = np.isfinite(x).all(1)
    x, ids, years, leaves = x[ok], ids[ok], years[ok], leaves[ok]
    y = np.array([era_of(int(v)) for v in years])
    test = np.array([held_out(i) for i in ids])
    k = len(ERAS)
    report = {'pages': int(len(x)), 'books': len(set(ids)), 'train_books': len(set(ids[~test])), 'test_books': len(set(ids[test])),
              'books_per_era': {ERAS[e][2]: len(set(ids[y == e])) for e in range(k)}, 'sets': {}}
    model = {'eras': ERAS, 'groups': [g[:2] for g in GROUPS], 'ckpt_md5': str(parts[0]['ckpt']) if 'ckpt' in parts[0] else ''}
    lams = [1e-4, 1e-3, 1e-2, 1e-1]
    for name, cols in [('shape', slice(0, SHAPE)), ('all', slice(None))]:
        xs = x[:, cols]
        mu, sd = xs[~test].mean(0), xs[~test].std(0) + 1e-6
        z = ((xs - mu) / sd).astype(np.float64)
        print(f'{name}: choosing the penalty', flush=True)
        lam = choose(z[~test], y[~test], ids[~test], k, lams)
        W, b = fit_logistic(z[~test], y[~test], k, lam)
        ridge_lam = lam * 10
        beta = fit_ridge(z[~test], years[~test], ridge_lam)
        p = softmax(z[test] @ W + b)
        bs, pb = by_book(ids[test], p)
        _, yb = by_book(ids[test], np.c_[z[test], np.ones(test.sum())] @ beta)
        truth_y = np.array([years[test][ids[test] == bk][0] for bk in bs])
        truth = np.array([era_of(int(v)) for v in truth_y])
        conf = np.zeros((k, k), int)
        for t_, g_ in zip(truth, pb.argmax(1)):
            conf[t_, g_] += 1
        err = np.abs(np.clip(yb, 1800, 2026) - truth_y)
        report['sets'][name] = {
            'penalty': lam, 'page_accuracy': round(float((p.argmax(1) == y[test]).mean()), 4),
            'book_accuracy': round(float((pb.argmax(1) == truth).mean()), 4),
            'book_within_one_era': round(float((np.abs(pb.argmax(1) - truth) <= 1).mean()), 4),
            'chance': round(float(np.bincount(truth, minlength=k).max() / len(truth)), 4),
            'year_error_median': round(float(np.median(err)), 1), 'year_error_mean': round(float(err.mean()), 1),
            'year_within_10': round(float((err <= 10).mean()), 4), 'year_within_20': round(float((err <= 20).mean()), 4),
            'per_era_recall': {ERAS[e][2]: round(float(conf[e, e] / max(conf[e].sum(), 1)), 3) for e in range(k)},
            'confusion': conf.tolist(),
            'test_books_list': [{'id': bk, 'year': int(ty), 'era_guess': ERAS[int(g)][2], 'year_guess': int(round(float(yy)))}
                                for bk, ty, g, yy in zip(bs, truth_y, pb.argmax(1), yb)]}
        # the saved model is trained on every book, with the penalty chosen above
        mu, sd = xs.mean(0), xs.std(0) + 1e-6
        z = ((xs - mu) / sd).astype(np.float64)
        W, b = fit_logistic(z, y, k, lam)
        model[name] = {'mu': mu, 'sd': sd, 'W': W, 'b': b, 'beta': fit_ridge(z, years, ridge_lam)}
        print(name, {kk: v for kk, v in report['sets'][name].items() if kk not in ('test_books_list', 'confusion')}, flush=True)
    if a.fonts:
        fx = np.load(a.fonts)
        g, fz = fx['groups'], fx['x'].astype(np.float64)
        mu, sd = fz.mean(0), fz.std(0) + 1e-6
        cnt = np.bincount(g, minlength=len(GROUPS))
        W, b = fit_logistic((fz - mu) / sd, g, len(GROUPS), 1e-3, w=1.0 / cnt[g])  # each group counts the same, whatever its number of fonts
        model['fonts'] = {'mu': mu, 'sd': sd, 'W': W, 'b': b}
        # on real held-out pages: which group do pages of each era come out closest to?
        pg = softmax(((x[test, :512] - mu) / sd) @ W + b)
        report['font_groups_by_era'] = {ERAS[e][2]: {GROUPS[j][0]: round(float(pg[y[test] == e].argmax(1).__eq__(j).mean()), 3)
                                                      for j in range(len(GROUPS))} for e in range(k) if (y[test] == e).any()}
        report['font_lines'] = {GROUPS[j][0]: int((g == j).sum()) for j in range(len(GROUPS))}
    os.makedirs(a.out, exist_ok=True)
    torch.save(model, os.path.join(a.out, 'typeface.pt'))
    json.dump(report, open(os.path.join(a.out, 'typeface-score.json'), 'w'), indent=1, ensure_ascii=False)


# ---- guessing

def guess(rgb, tf, model, dev):
    f = page_features(rgb, model, dev)
    if f is None:
        return {'error': 'too few text lines found'}
    out = {}
    for name in ('all', 'shape'):
        m = tf[name]
        z = (f[:SHAPE] if name == 'shape' else f) - m['mu']
        z = (z / m['sd'])[None].astype(np.float64)
        p = softmax(z @ m['W'] + m['b'])[0]
        e = int(p.argmax())
        out[name] = {'era': ERAS[e][2], 'printing': ERAS[e][3], 'sure': round(float(p[e]), 2),
                     'year': int(np.clip(round(float(np.r_[z[0], 1] @ m['beta'])), 1800, 2026)),
                     'eras': {ERAS[i][2]: round(float(v), 3) for i, v in enumerate(p)}}
    if 'fonts' in tf:
        m = tf['fonts']
        p = softmax((((f[:512] - m['mu']) / m['sd'])[None]) @ m['W'] + m['b'])[0]
        # weak: learned from drawn lines, it calls most real pages Unicode-like (docs/TYPEFACE.md, Type groups)
        out['closest_of_our_fonts'] = {GROUPS[i][1]: round(float(v), 3) for i, v in sorted(enumerate(p), key=lambda kv: -kv[1])}
        out['closest_of_our_fonts_note'] = 'weak guess: right for about 1 in 4 pages printed before 1901; see docs/TYPEFACE.md'
    return out


def cmd_guess(a):
    tf = torch.load(a.model, weights_only=False)
    model, _ = load(a.ckpt, device())
    if tf.get('ckpt_md5') and tf['ckpt_md5'] != md5(a.ckpt):
        print(f'warning: {a.ckpt} is not the OCR model these guesses were trained with; they may be off', file=sys.stderr)
    for path in a.images:
        g = guess(np.array(Image.open(path).convert('RGB')), tf, model, device())
        print(json.dumps({'page': path, **g}, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('guess'); p.add_argument('images', nargs='+'); p.add_argument('--model', default='out/typeface/typeface.pt')
    p.add_argument('--ckpt', default='seeds/lstm-r2r3.pt')
    p = sub.add_parser('pages'); p.add_argument('books'); p.add_argument('out'); p.add_argument('--per-era', type=int, default=24)
    p.add_argument('--pages', type=int, default=4); p.add_argument('--shard', default='0/1'); p.add_argument('--skip', default='')
    p.add_argument('--ckpt', default='seeds/lstm-r2r3.pt')
    p = sub.add_parser('fonts'); p.add_argument('out'); p.add_argument('--lines', type=int, default=60); p.add_argument('--ckpt', default='seeds/lstm-r2r3.pt')
    p = sub.add_parser('fit'); p.add_argument('out'); p.add_argument('pages', nargs='+'); p.add_argument('--fonts', default='')
    a = ap.parse_args()
    {'guess': cmd_guess, 'pages': cmd_pages, 'fonts': cmd_fonts, 'fit': cmd_fit}[a.cmd](a)


if __name__ == '__main__':
    main()
