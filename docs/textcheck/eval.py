"""How well the checker finds misread words, on lines the OCR read that were also checked by hand.

python3 docs/textcheck/eval.py LINES.tsv [DATA_DIR] [--margin M ...]
  LINES.tsv  page, right text, OCR reading (lexcheck.py --lines writes this for held-out test pages)
Pages are split in two by name: margins are compared on the first half ("tune") and the chosen one is reported on the
second ("report"), so the reported numbers are not tuned on the lines they score.
Beside the checker it scores the proofreading page's present check (lexicon.py with ck.txt and alar.txt, letters one
edit away), so the two can be compared.
"""
import argparse, difflib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..'))
import kntc


def words(rows):
    """For each line: the OCR words [(start, end, word)] and, per word, (right?, right word or None)."""
    out = []
    for gt, hyp in rows:
        g, h = [t[2] for t in kntc.tokens(gt)], kntc.tokens(hyp)
        lab = [None] * len(h)
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, g, [t[2] for t in h], autojunk=False).get_opcodes():
            for k in range(j1, j2):
                lab[k] = (True, h[k][2]) if op == 'equal' else (False, g[i1 + k - j1] if op == 'replace' and i2 - i1 == j2 - j1 else None)
        out.append((hyp, h, lab))
    return out


def records(lines, flag):
    """(kind, confidence, misread?, right word if known, suggestions) for each flagged word."""
    out = []
    for hyp, h, lab in lines:
        f = flag(hyp)
        out += [(f[s][0], f[s][2], not ok, right, f[s][1]) for (s, e, w), (ok, right) in zip(h, lab) if s in f]
    return out


def brier(recs):
    """How far the confidences of flags with suggestions are from what they turned out to be (lower is better)."""
    r = [(c - m) ** 2 for k, c, m, _, sug in recs if sug]
    return sum(r) / max(len(r), 1)


def at(recs, t):
    """Flags shown at confidence t or more: misreads caught, right words flagged, and fixes right as first suggestion."""
    shown = [r for r in recs if r[1] >= t]
    return {'caught': sum(r[2] for r in shown), 'false flags': sum(not r[2] for r in shown),
            'first suggestion right': sum(r[2] and r[4][:1] == [r[3]] for r in shown)}


def score(lines, flag):
    """flag(text) -> {start: (kind, suggestions, confidence)}."""
    r = {'words': 0, 'misread': 0, 'right': 0, 'caught': 0, 'false flags': 0, 'caught form': 0, 'caught context': 0,
         'false form': 0, 'false context': 0, 'paired misreads flagged': 0, 'top1': 0, 'top3': 0, 'one edit away': 0, 'paired': 0}
    for hyp, h, lab in lines:
        f = flag(hyp)
        for (s, e, w), (ok, right) in zip(h, lab):
            r['words'] += 1; r['right' if ok else 'misread'] += 1
            if not ok and right:
                r['paired'] += 1; r['one edit away'] += right in kntc.edits(w)
            if s not in f: continue
            k, sug = f[s][:2]
            if ok: r['false flags'] += 1; r['false ' + k] += 1
            else:
                r['caught'] += 1; r['caught ' + k] += 1
                if right:
                    r['paired misreads flagged'] += 1; r['top1'] += sug[:1] == [right]; r['top3'] += right in sug[:3]
    return r


def baseline():
    import lexicon
    lists = set()
    for n in ('ck', 'alar', 'checked'):
        p = os.path.join(HERE, '..', 'words', n + '.txt')
        if os.path.exists(p): lists |= {l.strip() for l in open(p, encoding='utf-8') if l.strip()}
    def flag(text):
        out = {}
        for s, e, w in kntc.tokens(text):
            if lexicon.found(w, lists): continue
            sug = [c for c in kntc.edits(w) if lexicon.norm(c) in lists][:4]  # the page's order: by position, not likelihood
            out[s] = ('form', sug, 1.0)
        return out
    return flag


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('lines'); ap.add_argument('data', nargs='?', default=kntc.DATA)
    ap.add_argument('--margin', type=float, nargs='*', default=[4, 6, 8, 10])
    ap.add_argument('--novel', type=float, nargs='*', default=[1e-5, 1e-6, 1e-7, 1e-8])
    ap.add_argument('--no-baseline', action='store_true')
    ap.add_argument('--sure', type=float, default=0.8, help='confidence at which the checker adds a flag the page missed')
    a = ap.parse_args()
    rows = [l.rstrip('\n').split('\t') for l in open(a.lines, encoding='utf-8')]
    pages = sorted({r[0] for r in rows}); tune = set(pages[::2])
    split = {n: words([(r[1], r[2] if len(r) > 2 else '') for r in rows if (r[0] in tune) == (n == 'tune')]) for n in ('tune', 'report')}
    c = kntc.Checker(a.data)
    def flag(text, ctx=True):
        return {x['start']: (x['kind'], x['suggestions'], x['confidence']) for x in c.check(text, context=ctx)}
    res = {'tune novel': {}, 'tune': {}}
    for v in a.novel:
        kntc.NOVEL = v
        res['tune novel'][v] = round(brier(records(split['tune'], lambda t: flag(t, False))), 4)
    kntc.NOVEL = res['novel'] = min(res['tune novel'], key=res['tune novel'].get)
    for m in a.margin:
        kntc.CONTEXT_MARGIN = m
        t = score(split['tune'], flag)
        res['tune'][m] = {k: t[k] for k in ('caught context', 'false context')}
    good = [m for m, t in res['tune'].items() if t['caught context'] > t['false context']]
    m = min(good) if good else max(a.margin)
    kntc.CONTEXT_MARGIN = m
    res['margin'] = m
    res['checker'] = score(split['report'], flag)
    recs = records(split['report'], flag)
    res['shown at confidence'] = {t: at(recs, t) for t in (0, 0.5, 0.8, 0.95)}
    res['checker, words only'] = score(split['report'], lambda t: flag(t, False))
    if not a.no_baseline:
        page = baseline()
        res['page today'] = score(split['report'], page)
        def both(t, ctx=True):  # the page's own check finds words, the checker orders its suggestions and adds sure flags
            mine, f = flag(t, ctx), page(t)
            out = {s: mine.get(s, (k, sug, 1.0)) for s, (k, sug, _) in f.items()}
            out.update({s: v for s, v in mine.items() if s not in f and v[2] >= a.sure})
            return out
        res['page with checker'] = score(split['report'], both)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
