"""The SOK test set: about 50 pages of Servants Of Knowledge's books on the Internet Archive, checked by hand and never
used for training. See docs/TESTSET.md.

  python3 testset.py candidates books.csv RESULTS_DIR cands.jsonl   # pages that could serve, from the full read (Actions)
  python3 testset.py fetch cands.jsonl                               # pick 50 across eras, kinds and languages, save the images
  python3 testset.py check                                           # fails if a test page could reach training
  python3 testset.py holdout data/corpus/texts                       # take checked test text out of the training text
  .venv/bin/python testset.py score --ckpt ckpt/last.pt --tesseract kan --tessdata data/tessdata   # once enough are checked

Pages and their images live in docs/testset/sok (manifest.csv, images/), so the proofreading page can open them.
Checked pages are saved by the proofreading page's test mode (proofread.html?test=sok) as ID_LEAF-test.json in
docs/testset/sok/checked/. That format is not a corrections file, so corrections.py refuses it.
"""
import argparse, base64, csv, glob, hashlib, io, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SET = os.path.join(HERE, 'docs', 'testset', 'sok')
MANIFEST = os.path.join(SET, 'manifest.csv')
FORMAT = 'kannada-line-ocr test page 1'
MIN_PAGES = 40       # no score is published before this many pages are checked
OPEN = re.compile(r'creativecommons\.org|publicdomain', re.I)
OLD = 1925           # as in ia_books.py: images go in a public repo, so only open-licence or old books
MAGAZINE = re.compile(r'patrike|patrika|ಪತ್ರಿಕೆ|magazine|ಮಾಸಿಕ|masika|newspaper|weekly|ವಾರಪತ್ರಿಕೆ|ಸಂಚಿಕೆ|samachara|ಸಮಾಚಾರ|'
                      r'gazette|ಗೆಜೆಟ್|rajyapatra|ರಾಜ್ಯಪತ್ರ|aparanji|ಅಪರಂಜಿ|prabuddha|ಪ್ರಬುದ್ಧ', re.I)
ERAS = [(0, 1900, 'before 1901'), (1901, 1950, '1901-1950'), (1951, 1985, '1951-1985'), (1986, 2005, '1986-2005'), (2006, 9999, '2006 on')]
# pages per group: (group, how many, of which poetry). Languages are Sanskrit, Tulu and Konkani in Kannada script.
QUOTA = [('before 1901', 5, 2), ('1901-1950', 7, 2), ('1951-1985', 8, 2), ('1986-2005', 8, 2), ('2006 on', 6, 2),
         ('magazine', 6, 0), ('sa', 4, 0), ('tcy', 3, 0), ('kok', 3, 0)]
FIELDS = ['file', 'identifier', 'leaf', 'title', 'year', 'era', 'kind', 'language', 'group', 'licence']
KN = re.compile(r'[\u0C80-\u0CFF]')
LETTER = re.compile(r'[^\W\d_]')


def era(y):
    return next((n for a, b, n in ERAS if y is not None and a <= y <= b), '')


def year(s):
    m = re.search(r'1[5-9]\d\d|20\d\d', s or '')
    return int(m[0]) if m else None


def showable(b):
    y = year(b.get('year'))
    return bool(OPEN.search(b.get('licence', ''))) or (y is not None and y <= OLD)


def stable(*parts):
    return hashlib.sha1('|'.join(map(str, parts)).encode()).hexdigest()


def kind_of(boxes):
    """columns, poetry or prose, from the line boxes alone (a guess; the proofreader can change it)."""
    left, right = min(b[0] for b in boxes), max(b[2] for b in boxes)
    mid, slack = (left + right) / 2, 0.05 * (right - left)
    across = sum(b[0] < mid - slack and b[2] > mid + slack for b in boxes)
    if across < 0.3 * len(boxes) and min(sum(b[2] <= mid + slack for b in boxes), sum(b[0] >= mid - slack for b in boxes)) >= 8:
        return 'columns'
    w = sorted(b[2] - b[0] for b in boxes)
    return 'poetry' if w[len(w) // 2] < 0.65 * (right - left) else 'prose'


# ---------- picking ----------
def candidates(books_csv, results, out):
    """Up to 3 pages per showable book (one of each kind found) from the full read's ID.json files."""
    sys.path.insert(0, HERE)
    import langid
    model = langid.Model.load(os.path.join(HERE, 'data', 'langid.json'))
    books = {r['identifier']: r for r in csv.DictReader(open(books_csv, encoding='utf-8'))}
    used = training_books()
    n = 0
    with open(out, 'w', encoding='utf-8') as f:
        for path in sorted(glob.glob(os.path.join(results, '**', '*.json'), recursive=True)):
            try:
                d = json.load(open(path, encoding='utf-8'))
            except ValueError:
                continue
            b = books.get(d.get('identifier') if isinstance(d, dict) else None)
            if not b or b.get('jp2') != 'yes' or not showable(b) or b['identifier'] in used or not isinstance(d.get('pages'), list):
                continue
            pages, kinds = d['pages'], {}
            total = len(pages)
            if total < 20:  # leaflets: mostly covers and title pages
                continue
            for p in pages[int(total * 0.15):int(total * 0.85)]:  # past the covers, front matter and index
                lines, conf = p.get('lines') or [], p.get('conf') or []
                text = ''.join(lines)
                letters = LETTER.findall(text)
                if len(lines) < 10 or sum(len(LETTER.findall(l)) >= 10 for l in lines) < 0.7 * len(lines) or len(letters) < 300 or len(KN.findall(text)) < 0.75 * len(letters):
                    continue
                if sum(conf) / max(1, len(conf)) < 0.75:  # pictures, tables and torn pages read as noise
                    continue
                good = [bx for bx, c in zip(p['boxes'], conf) if c >= 0.7]  # stray marks and figure labels skew the layout guess
                k = kind_of(good if len(good) >= 8 else p['boxes'])
                tag = model.page(lines, conf)
                row = {'identifier': b['identifier'], 'leaf': p['leaf'], 'name': p.get('name', ''), 'kind': k,
                       'language': tag.get('lang') or 'kn', 'margin': round(float(tag.get('margin') or 0), 3),
                       'title': b['title'][:200], 'year': b.get('year', ''), 'licence': b.get('licence', ''),
                       'lines': len(lines), 'rank': stable(b['identifier'], p['leaf'])}
                if k not in kinds or row['rank'] < kinds[k]['rank']:
                    kinds[k] = row
            for row in kinds.values():
                f.write(json.dumps(row, ensure_ascii=False) + '\n'); n += 1
    print(f'{n} candidate pages')


def group_of(c):
    if c['language'] in ('sa', 'tcy', 'kok') and c['margin'] >= 0.15:
        return c['language']
    if c['language'] != 'kn':
        return None
    if MAGAZINE.search(c['title'] + ' ' + c['identifier']) or c['kind'] == 'columns':
        return 'magazine'
    return era(year(c['year'])) or None


def allocate(cands):
    """[(group, candidate)] in the order to try: one page per book, quotas from QUOTA, poetry first where wanted."""
    by = {}
    for c in sorted(cands, key=lambda c: c['rank']):
        g = group_of(c)
        if g:
            by.setdefault(g, []).append(c)
    plan = []
    for g, n, poems in QUOTA:
        cs = by.get(g, [])
        order = [c for c in cs if c['kind'] == 'poetry'][:poems] if poems else []
        order += [c for c in cs if c not in order]
        plan.append((g, n, order))
    return plan


def jp2_member(ident, leaf, fetch, name=''):
    import urllib.parse
    q = lambda s: urllib.parse.quote(s, safe='/')
    meta = json.loads(fetch(f'https://archive.org/metadata/{ident}'))
    files = [x['name'] for x in meta.get('files', [])]
    z = next((x for x in files if x.endswith(('_jp2.zip', '_jp2.tar'))), None)
    if not z:
        raise ValueError('no JP2 zip')
    listing = fetch(f'https://archive.org/download/{ident}/{q(z)}/').decode('utf-8', 'replace')
    members = sorted(set(urllib.parse.unquote(m) for m in re.findall(r'[\w.\-]+_jp2(?:/|%2F)[\w.\-]+\.jp2', listing)))
    m = next((x for x in members if x.rsplit('/', 1)[-1] == name), None) or members[leaf]  # the full read's own file name first
    return fetch(f'https://archive.org/download/{ident}/{q(z)}/{q(m)}')


def work(title):
    """One key per work: scans of the same book, and issues of one magazine, share it (digits and marks dropped)."""
    return re.sub(r'[^\w\u0C80-\u0CEF]|[\d_]', '', title.lower())[:40]  # keeps vowel signs, drops digits


def fetch_pages(cands_path):
    """Fill each group up to its quota, keeping the pages already in the manifest (they may be checked)."""
    from PIL import Image
    from ia_books import fetch
    cands = [json.loads(l) for l in open(cands_path, encoding='utf-8')]
    os.makedirs(os.path.join(SET, 'images'), exist_ok=True)
    rows = manifest()
    seen = {r['identifier'] for r in rows} | {work(r['title']) for r in rows}
    for g, n, order in allocate(cands):
        got = sum(r['group'] == g for r in rows)
        for c in order:
            if got >= n:
                break
            if c['identifier'] in seen or work(c['title']) in seen:
                continue
            try:
                img = Image.open(io.BytesIO(jp2_member(c['identifier'], c['leaf'], fetch, c.get('name', '')))).convert('L')
            except Exception as e:  # a missing or broken page: the next candidate takes its place
                print(f"skipped {c['identifier']} leaf {c['leaf']}: {e}"); continue
            if img.width > 2000:
                img = img.resize((2000, round(img.height * 2000 / img.width)), Image.LANCZOS)
            name = f"{c['identifier']}_{c['leaf']:04d}.jpg"
            img.save(os.path.join(SET, 'images', name), quality=85)
            seen |= {c['identifier'], work(c['title'])}; got += 1
            rows.append({'file': name, 'identifier': c['identifier'], 'leaf': c['leaf'], 'title': c['title'], 'year': c['year'],
                         'era': era(year(c['year'])), 'kind': c['kind'], 'language': c['language'], 'group': g, 'licence': c['licence']})
            print(f"{g}: {name} ({c['kind']}, {c['language']})", flush=True)
        if got < n:
            print(f'{g}: only {got} of {n} pages found')
    with open(MANIFEST, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(rows)
    print(f'{len(rows)} test pages in {os.path.relpath(MANIFEST, HERE)}')
    short = [f'{g} {sum(r["group"] == g for r in rows)} of {n}' for g, n, _ in QUOTA if sum(r['group'] == g for r in rows) < n]
    if short:
        print('short: ' + ', '.join(short) + ' (run pick again as the full read reaches more books)')


# ---------- keeping them out of training ----------
def manifest():
    return list(csv.DictReader(open(MANIFEST, encoding='utf-8'))) if os.path.exists(MANIFEST) else []


def checked():
    """{file: saved test page} for every checked page."""
    out = {}
    for p in sorted(glob.glob(os.path.join(SET, 'checked', '*.json'))):
        d = json.load(open(p, encoding='utf-8'))
        assert d.get('format') == FORMAT, f'{p} is not a test page file'
        out[d['file']] = d
    return out


def norm(t):
    import synth
    return synth.norm(re.sub(r'\s+', ' ', t)).strip()


def pieces(lines, n=20, step=8):
    return {g[i:i + n] for g in lines for i in range(0, max(1, len(g) - n + 1), step) if len(g) >= n}


def shares(text, test, n=20):
    return any(text[i:i + n] in test for i in range(len(text) - n + 1))


def training_books():
    """Archive IDs named by training data: corrections files' page names."""
    ids = set()
    for p in glob.glob(os.path.join(HERE, 'corrections', '*.json')):
        try:
            ids.add(re.sub(r'(_\d{4})?(-p\d+)?(\.\w+)?$', '', json.load(open(p, encoding='utf-8')).get('page', '')))
        except ValueError:
            pass
    return ids - {''}


def check():
    rows, done = manifest(), checked()
    ids = {r['identifier'] for r in rows}
    stems = {r['file'].rsplit('.', 1)[0] for r in rows}
    test = pieces([norm(l['text']) for d in done.values() for l in d['lines'] if l.get('text')])
    bad = []
    for p in sorted(glob.glob(os.path.join(HERE, 'corrections', '*.json'))):
        d = json.load(open(p, encoding='utf-8'))
        if d.get('format') == FORMAT:
            bad.append(f'{p}: a test page file in corrections/')
        page = d.get('page', '')
        if any(s in page for s in stems | ids):
            bad.append(f'{p}: lines from test page {page}')
        bad += [f'{p}: a line shares text with a checked test page: {l["text"][:40]}' for l in d.get('lines', []) if shares(norm(l.get('text', '')), test)]
    for tsv in [os.path.join(HERE, d, 'lines.tsv') for d in ('real', 'data/real-scans', 'data/sok-lines')]:
        if not os.path.exists(tsv):
            continue
        for l in open(tsv, encoding='utf-8'):
            f, t = (l.rstrip('\n').split('\t', 1) + [''])[:2]
            if any(f.startswith(i + '_') for i in ids):
                bad.append(f'{tsv}: a line from test book {f}')
            if shares(norm(t), test):
                bad.append(f'{tsv}: a line shares text with a checked test page: {t[:40]}')
    for b in ids & training_books():
        bad.append(f'book {b} is in both the test set and the training corrections')
    for line in bad:
        print('NOT ALLOWED:', line)
    print(f'{len(rows)} test pages, {len(done)} checked; {len(bad)} problems')
    return not bad


def holdout(texts):
    test = pieces([norm(l['text']) for d in checked().values() for l in d['lines'] if l.get('text')])
    if not test:
        print('no checked SOK test pages yet: nothing to hold out'); return
    cut = 0
    for f in sorted(glob.glob(texts + '/*.txt')):
        paras = re.split(r'\n\s*\n', open(f, encoding='utf-8').read())
        keep = [p for p in paras if not shares(norm(p), test)]
        if len(keep) < len(paras):
            cut += len(paras) - len(keep)
            open(f, 'w', encoding='utf-8').write('\n\n'.join(keep))
    print(f'held out {cut} paragraphs that share text with the SOK test pages')


# ---------- scoring ----------
def score(a):
    rows = {r['file']: r for r in manifest()}
    done = {f: d for f, d in checked().items() if f in rows}
    status = {'pages': len(rows), 'checked': len(done), 'needed': MIN_PAGES,
              'lines_checked': sum(1 for d in done.values() for l in d['lines'] if l.get('text'))}
    if len(done) < MIN_PAGES:
        print(json.dumps(status)); json.dump(status, open(a.out, 'w'), indent=1); return
    import subprocess, tempfile
    import numpy as np
    import torch
    from PIL import Image
    from rapidfuzz.distance import Levenshtein
    import synth, lm, read_page
    from train import load, device
    dev = device()
    model, ck = load(a.ckpt, dev)
    letters = None  # greedy, as the site reads: the letter model has made the model worse since round 4

    def tess(img, psm):
        with tempfile.NamedTemporaryFile(suffix='.png') as f:
            img.save(f.name)
            cmd = ['tesseract', f.name, 'stdout', '-l', a.tesseract, '--psm', str(psm), '--oem', '1'] + (['--tessdata-dir', a.tessdata] if a.tessdata else [])
            return subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, 'OMP_THREAD_LIMIT': '1'}).stdout

    err, tot = {}, {}

    def add(keys, eng, hyp, truth):
        for k in keys:
            e = err.setdefault(k, {}); e[eng] = e.get(eng, 0) + Levenshtein.distance(hyp, truth)
            if eng == 'model':
                tot[k] = tot.get(k, 0) + len(truth)

    page_err = {'model': 0, 'tesseract': 0}; page_n = 0
    for f, d in done.items():
        r = rows[f]
        keys = ['all', 'era ' + (r['era'] or 'unknown'), 'kind ' + d.get('kind', r['kind']), 'language ' + d.get('language', r['language'])]
        truths = []
        for l in d['lines']:
            t = norm(l.get('text', ''))
            if not t:
                continue  # emptied by the proofreader: not a text line
            truths.append(t)
            img = Image.open(io.BytesIO(base64.b64decode(l['image'].split(',', 1)[1]))).convert('L')
            with torch.no_grad():
                ours = norm(lm.read(model, torch.from_numpy(synth.to_input(np.asarray(img)))[None, None].to(dev), ck['chars'], letters))
            theirs = norm(tess(img, 7)) if a.tesseract else None
            add(keys, 'model', ours, t)
            if theirs is not None:
                add(keys, 'tesseract', theirs, t)
        if d.get('complete'):  # the whole page, found and read by each engine
            page = Image.open(os.path.join(SET, 'images', f)).convert('L')
            truth = ' '.join(truths)
            _, lines, _ = read_page.read_page(np.array(page), model, ck['chars'], dev, letters)
            page_err['model'] += Levenshtein.distance(norm(' '.join(lines)), truth)
            if a.tesseract:
                page_err['tesseract'] += Levenshtein.distance(norm(tess(page, 3)), truth)
            page_n += len(truth)
    res = {**status, 'model_step': ck['step'], 'line_cer': {}, 'chars': tot}
    for k in sorted(err):
        res['line_cer'][k] = {e: round(100 * v / tot[k], 2) for e, v in err[k].items()}
    if page_n:
        res['page_cer'] = {e: round(100 * v / page_n, 2) for e, v in page_err.items() if a.tesseract or e == 'model'}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)


def selfcheck():
    assert kind_of([[0, 0, 100, 10], [0, 20, 100, 30]]) == 'prose'
    assert kind_of([[0, 0, 100, 10]] + [[0, y, 40 + y % 7, y + 10] for y in range(20, 200, 20)]) == 'poetry'
    cols = [[0, y, 45, y + 10] for y in range(0, 150, 15)] + [[55, y, 100, y + 10] for y in range(0, 150, 15)]
    assert kind_of(cols) == 'columns'
    assert era(1890) == 'before 1901' and era(2006) == '2006 on' and era(None) == ''
    assert showable({'licence': 'https://creativecommons.org/licenses/by/4.0/', 'year': '2020'}) and not showable({'licence': '', 'year': '1960'})
    test = pieces(['ಕನ್ನಡ ನಾಡಿನ ಸಿರಿವಂತ ಸಾಹಿತ್ಯ ಪರಂಪರೆ'])
    assert shares('ಇದು ಕನ್ನಡ ನಾಡಿನ ಸಿರಿವಂತ ಸಾಹಿತ್ಯ', test) and not shares('ಬೇರೆ ಮಾತು', test)
    c = lambda i, g, k='prose', lang='kn', y='1960': {'identifier': i, 'kind': k, 'language': lang, 'margin': 0.5, 'title': g, 'year': y, 'rank': i}
    plan = dict((g, o) for g, _, o in allocate([c('a', 'x'), c('b', 'x', 'poetry'), c('m', 'ಮಾಸಿಕ ಪತ್ರಿಕೆ'), c('s', 'x', lang='sa')]))
    assert [x['identifier'] for x in plan['1951-1985']] == ['b', 'a'] and plan['magazine'][0]['identifier'] == 'm' and plan['sa'][0]['identifier'] == 's'
    assert work('ಅಪರಂಜಿ ಸಂಚಿಕೆ 10-2005') == work('ಅಪರಂಜಿ ಸಂಚಿಕೆ 11-1997') != work('ಭಾರತೀಯ ಮೂರ್ತಿ ಶಿಲ್ಪ')
    print('self-check ok')


if __name__ == '__main__':
    sys.path.insert(0, HERE)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd')
    p = sub.add_parser('candidates'); p.add_argument('books'); p.add_argument('results'); p.add_argument('out')
    p = sub.add_parser('fetch'); p.add_argument('cands')
    sub.add_parser('check')
    p = sub.add_parser('holdout'); p.add_argument('texts')
    p = sub.add_parser('score'); p.add_argument('--ckpt', default='ckpt/last.pt'); p.add_argument('--tesseract'); p.add_argument('--tessdata')
    p.add_argument('--out', default=os.path.join(SET, 'score.json'))
    a = ap.parse_args()
    if a.cmd == 'candidates':
        candidates(a.books, a.results, a.out)
    elif a.cmd == 'fetch':
        fetch_pages(a.cands)
    elif a.cmd == 'check':
        sys.exit(0 if check() else 1)
    elif a.cmd == 'holdout':
        holdout(a.texts)
    elif a.cmd == 'score':
        score(a)
    else:
        selfcheck()
