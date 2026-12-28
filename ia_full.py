"""Read whole Internet Archive books with our model, in batches that GitHub Actions can run side by side.

python3 ia_full.py plan out/ia/books.csv plan.json      split the books with page images into batches of ~3,000 pages
.venv/bin/python ia_full.py run plan.json 7 --ckpt model.pt --out out/full
    read every page of batch 7: for each book, out/full/ID.txt (pages split by a form feed) and out/full/ID.json
    (each page's line boxes, text and confidence). Nothing is sent to the Archive.
"""
import argparse, csv, io, json, os, shutil, sys, tarfile, tempfile, time, urllib.parse, urllib.request, zipfile
from ia_books import UA, fetch

PER_BATCH = 3000


def plan(books_csv, out):
    rows = sorted((r for r in csv.DictReader(open(books_csv, encoding='utf-8')) if r['jp2'] == 'yes'), key=lambda r: r['identifier'])
    batches, cur, n = [], [], 0
    for r in rows:
        p = int(r['pages'] or 0) or 200  # shortcut: items without an image count are taken as 200 pages
        if cur and n + p > PER_BATCH:
            batches.append(cur); cur, n = [], 0
        cur.append(r['identifier']); n += p
    if cur:
        batches.append(cur)
    json.dump({'per_batch': PER_BATCH, 'books': len(rows), 'batches': batches}, open(out, 'w'), indent=0)
    print(f'{len(rows)} books in {len(batches)} batches')


def download(url, path, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(path, 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 20)
            return
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(20 * (k + 1))


def pages(path):
    """(name, bytes) of each JP2 page in the archive, in page order: the order of the Archive's hOCR pages."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for n in sorted(n for n in z.namelist() if n.lower().endswith('.jp2')):
                yield n, z.read(n)
    else:
        with tarfile.open(path) as t:
            for m in sorted((m for m in t.getmembers() if m.isfile() and m.name.lower().endswith('.jp2')), key=lambda m: m.name):
                yield m.name, t.extractfile(m).read()


def read_book(ident, model, chars, dev, letters, out, tmp):
    import numpy as np, torch
    from PIL import Image
    import read_page, ia_reread
    meta = json.loads(fetch(f'https://archive.org/metadata/{ident}'))
    files = [f['name'] for f in meta.get('files', [])]
    arc = next((f for f in files if f.endswith(('_jp2.zip', '_jp2.tar'))), None)
    if not arc:
        return {'identifier': ident, 'skipped': 'no JP2 zip or tar'}
    path = os.path.join(tmp, 'book')
    download(f'https://archive.org/download/{ident}/{urllib.parse.quote(arc)}', path)
    res, texts, t0 = {'identifier': ident, 'pages': []}, [], time.time()
    for leaf, (name, raw) in enumerate(pages(path)):
        try:
            img = Image.open(io.BytesIO(raw)).convert('L')
        except Exception as e:  # one broken page image should not lose the book
            res['pages'].append({'leaf': leaf, 'name': os.path.basename(name), 'error': repr(e)[:200]}); texts.append(''); continue
        k = -(-img.width // 3500) if img.width > 4500 else 1  # same scaling as ia_reread.py
        grey = np.array(img if k == 1 else img.resize((img.width // k, img.height // k), Image.LANCZOS))
        ia_reread.CONF.clear(); ia_reread.READ.clear()
        with torch.no_grad():
            boxes, lines, deg = read_page.read_page(grey, model, chars, dev, letters, True)
        conf = ia_reread.conf_of(lines)
        res['pages'].append({'leaf': leaf, 'name': os.path.basename(name), 'size': [img.width, img.height], 'skew': deg,
                             'boxes': [[int(v * k) for v in b] for b in boxes], 'lines': lines,
                             'conf': [round(c, 3) for c in conf]})
        # shortcut: lines read with under half confidence (mostly pictures and ornaments read as letters) stay out of
        # the plain text but are kept, with their confidence, in the JSON
        texts.append('\n'.join(l for l, c in zip(lines, conf) if c >= 0.5))
    os.remove(path)
    res['seconds'] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, f'{ident}.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    open(os.path.join(out, f'{ident}.txt'), 'w', encoding='utf-8').write('\n\f\n'.join(texts) + '\n')
    return {'identifier': ident, 'pages': len(texts), 'seconds': res['seconds']}


def run(plan_json, n, ckpt, out, stop_after, greedy=False):
    import lm, ia_reread
    from train import load, device
    ids = json.load(open(plan_json))['batches'][n]
    import hashlib
    dev = device(); model, ck = load(ckpt, dev); letters = None if greedy else lm.default()
    # which model read this batch: the plan's model.pt can be swapped for a better one between runs
    who = {'sha256': hashlib.sha256(open(ckpt, 'rb').read()).hexdigest(), 'step': ck.get('step'), 'note': ck.get('note', '')}
    assert greedy or letters is not None, 'run setup.sh first (data/lm.json)'
    lm.read = ia_reread.read_with_conf
    os.makedirs(out, exist_ok=True)
    done, t0 = [], time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for ident in ids:
            if time.time() - t0 > stop_after:
                break
            try:
                r = read_book(ident, model, ck['chars'], dev, letters, out, tmp)
            except Exception as e:  # one bad item should not stop the batch
                r = {'identifier': ident, 'skipped': repr(e)[:300]}
            done.append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
    left = ids[len(done):]
    json.dump({'batch': n, 'ckpt': ckpt, 'model': who, 'books': done, 'not_reached': left}, open(os.path.join(out, 'batch.json'), 'w'), ensure_ascii=False, indent=0)
    pg = sum(r.get('pages', 0) for r in done)
    print(f'batch {n}: {len(done)} books, {pg} pages in {time.time() - t0:.0f}s; {len(left)} books not reached')
    return not left


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan'); p.add_argument('books'); p.add_argument('out')
    r = sub.add_parser('run'); r.add_argument('plan'); r.add_argument('batch', type=int)
    r.add_argument('--ckpt', required=True); r.add_argument('--out', default='out/full')
    r.add_argument('--greedy', action='store_true', help="don't use the letter model (round 4 reads MILE pages better without it)")
    r.add_argument('--stop-after', type=float, default=5 * 3600, help='start no new book after this many seconds')
    a = ap.parse_args()
    if a.cmd == 'plan':
        plan(a.books, a.out)
    else:
        sys.exit(0 if run(a.plan, a.batch, a.ckpt, a.out, a.stop_after, a.greedy) else 3)


if __name__ == '__main__':
    main()
