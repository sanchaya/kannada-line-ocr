"""Score the language spotter (langid.py) on pages it never learned from. Needs out/spot/reads.jsonl (spot_read.py).

.venv/bin/python spot_eval.py out/spot/reads.jsonl [--out spot-score.json]
Kannada: MILE-IISc's 250 Kannada pages (none of their text is in the training text). Sanskrit, Tulu, Konkani: each
book's pages are tagged by a spotter built without that book (leave one book out), so a test page's book, its subject
and its typesetting are new to the spotter. Tagged twice: from the checked text, and from our own reading of the
page (only pages held out of OCR training count for that).
"""
import argparse, json
from collections import Counter, defaultdict
from langid import Model, sources, kannada_lines, LANGS, script_counts, kannada_text, grams, MIN_COUNT


def table(lines):
    c = Counter()
    for l in lines:
        c.update(grams(kannada_text(l)))
    return {g: n for g, n in c.items() if n >= MIN_COUNT}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('reads')
    ap.add_argument('--out', default='spot-score.json')
    a = ap.parse_args()
    pages = [json.loads(l) for l in open(a.reads, encoding='utf-8')]
    kn = kannada_lines()
    src = sources(kn=kn)
    full = Model({l: table(src[l]) for l in LANGS})
    folds = {}  # (lang, book) -> model built without that book (its Kannada lines too)
    for p in pages:
        if p['set'] != 'kn' and (p['set'], p['book']) not in folds:
            s = sources(skip=(p['set'], p['book']), kn=kn)
            folds[(p['set'], p['book'])] = Model({l: table(s[l]) for l in LANGS})
    res = {}
    conf = {'gt': defaultdict(Counter), 'ocr': defaultdict(Counter)}
    lines = {'gt': defaultdict(Counter), 'ocr': defaultdict(Counter)}
    wrong, sample, overs = [], [], []
    for p in pages:
        m = full if p['set'] == 'kn' else folds[(p['set'], p['book'])]
        for kind in ('gt', 'ocr'):
            if kind == 'ocr' and not p['held_out']:
                continue
            r = m.page([l[kind] for l in p['lines']])
            if kind == 'ocr':
                for l, t in zip(p['lines'], r.get('lines', [])):
                    sample.append({'set': p['set'], 'page': p['page'], 'tag': t, 'ocr': l['ocr'], 'gt': l['gt']})
            got = r.get('lang') or r['script']
            overs.append({'kind': kind, 'set': p['set'], 'page': p['page'], 'over_kn': r.get('over_kn'), 'fit': r.get('fit'), 'got': r.get('lang') or r['script']})
            conf[kind][p['set']][got] += 1
            for t in r.get('lines', []):
                if t:
                    lines[kind][p['set']][t] += 1
            if got != p['set']:
                wrong.append({'kind': kind, 'set': p['set'], 'page': p['page'], 'got': got, 'shares': r.get('shares'), 'margin': r.get('margin')})
    for kind in ('gt', 'ocr'):
        res[kind] = {}
        for s, c in conf[kind].items():
            n = sum(c.values())
            res[kind][s] = {'pages': n, 'right': c[s], 'accuracy': round(100 * c[s] / n, 1), 'tagged': dict(c),
                            'lines_tagged_as_page_language': round(100 * lines[kind][s][s] / max(1, sum(lines[kind][s].values())), 1)}
        tot = sum(v['pages'] for v in res[kind].values())
        res[kind]['all'] = {'pages': tot, 'accuracy': round(100 * sum(v['right'] for v in res[kind].values()) / tot, 1)}
    res['wrong'] = wrong
    res['over_kn'] = overs
    with open(a.out.replace('.json', '-lines.jsonl'), 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + '\n' for x in sample)
    json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)
    for kind in ('gt', 'ocr'):
        print(kind, {s: (v['accuracy'], v.get('tagged'), v.get('lines_tagged_as_page_language')) for s, v in res[kind].items()})
    for w in wrong[:30]:
        print(w)


if __name__ == '__main__':
    main()
