"""Real training lines from SOK's re-read books (ia_full.py's results releases), for train.py --sok.

Two kinds of line are kept:
  clean  read with high confidence, every word in the word lists (docs/words) or common in the corpus counts
  swap   from books where ು is often read as ಂ (old letterpress faces draw ು short): lines whose only unknown words
         become common words when that ಂ is read as ು; the label has ು
python sok_lines.py pick ZIPDIR WORDS-ALL.tsv.gz picks.json     choose pages from the results (no network)
python sok_lines.py read picks.json WORDS-ALL.tsv.gz CKPT OUT   fetch the pages from archive.org, read them again, keep lines
Books in the SOK test set (docs/testset/sok/manifest.csv) are never picked; each line's file name starts with its book.
"""
import argparse, collections, glob, gzip, io, json, os, random, re, sys, time, zipfile

U, M = '\u0cc1', '\u0c82'
KN = re.compile('[\u0C80-\u0CFF\u200C\u200D]+')
# modern verb endings: a book with them is not Old Kannada, whose words can end in ಂ where modern ones end in ು
MODERN = re.compile('(ತ್ತದೆ|ತ್ತಾರೆ|ತ್ತಾನೆ|ತ್ತಾಳೆ|ತ್ತೇನೆ|ದ್ದಾರೆ|ದ್ದಾನೆ|ಲಾಗಿದೆ|ಇದೆ|ಆಗಿದೆ)$')
CLEAN_CONF, SWAP_CONF, MIN_COUNT, RATIO = 0.97, 0.8, 20, 20


class Words:
    def __init__(self, counts_gz):
        import lexicon
        self.norm, self.lists, self.c = lexicon.norm, lexicon.load() or set(), {}
        for l in gzip.open(counts_gz, 'rt', encoding='utf-8'):
            w, c, _ = l.rstrip('\n').split('\t')
            if w != 'word':
                self.c[w] = int(c)

    def swapped(self, w):
        """w with one ಂ read as ು where that form is RATIO times commoner in the corpus, else None"""
        for i, ch in enumerate(w):
            if ch == M and i > 0:
                v = w[:i] + U + w[i + 1:]
                if self.c.get(v, 0) >= RATIO * max(1, self.c.get(w, 0)) and self.known(v):
                    return v
        return None

    def known(self, w):
        return self.norm(w) in self.lists or self.c.get(w, 0) >= MIN_COUNT

    def label(self, text, conf, swap):
        """(kind, text to train on) or None"""
        words = [m.group(0) for m in KN.finditer(text)]
        if len(words) < 3 or sum(map(len, words)) < 0.6 * len(text.replace(' ', '')):
            return None
        fixed = 0
        for w in words:
            v = self.swapped(w)
            if v and swap:
                text = re.sub(f'(?<![\u0C80-\u0CFF]){re.escape(w)}(?![\u0C80-\u0CFF])', v, text); fixed += 1
            elif v or not (self.known(w) or re.fullmatch('[\u0CE6-\u0CEF]+', w)):
                return None
        if fixed:
            return ('swap', text) if conf >= SWAP_CONF else None
        return ('clean', text) if conf >= CLEAN_CONF else None


def test_ids():
    import csv
    return {r['identifier'] for r in csv.DictReader(open(os.path.join(os.path.dirname(__file__) or '.', 'docs/testset/sok/manifest.csv'), encoding='utf-8'))}


def pick(zipdir, counts, out, swap_books=60, swap_pages=8, clean_books=400, seed=1):
    W, skip, books = Words(counts), test_ids(), []
    for z in sorted(glob.glob(os.path.join(zipdir, '*.zip'))):
        zf = zipfile.ZipFile(z)
        for n in zf.namelist():
            ident = n[:-5]
            if not n.endswith('.json') or ident in skip or n == 'batch.json':
                continue
            d = json.loads(zf.read(n))
            pages = []
            for p in d.get('pages', []):
                ls = [l for l, c in zip(p.get('lines', []), p.get('conf', [])) if c >= 0.5]
                ws = [w for l in ls for w in KN.findall(l)]
                sw = sum(W.swapped(w) is not None for w in ws)
                good = sum(c >= CLEAN_CONF for c in p.get('conf', []))
                pages.append({'leaf': p['leaf'], 'name': p.get('name', ''), 'u': sum(w.count(U) for w in ws), 'sw': sw,
                              'good': good, 'n': len(ws), 'modern': sum(bool(MODERN.search(w)) for w in ws)})
            n_w = sum(p['n'] for p in pages)
            if n_w:
                books.append({'identifier': ident, 'pages': pages, 'sw': sum(p['sw'] for p in pages),
                              'u': sum(p['u'] for p in pages), 'modern': sum(p['modern'] for p in pages) / n_w})
    rng, picks = random.Random(seed), []
    rate = lambda b: b['sw'] / max(1, b['sw'] + b['u'])
    swap = sorted((b for b in books if b['sw'] + b['u'] >= 300 and rate(b) >= 0.05 and b['modern'] >= 0.003), key=rate, reverse=True)[:swap_books]
    for b in swap:
        for p in sorted(b['pages'], key=lambda p: -p['sw'])[:swap_pages]:
            if p['sw']:
                picks.append({'identifier': b['identifier'], 'leaf': p['leaf'], 'name': p['name'], 'swap': True})
    taken = {b['identifier'] for b in swap}
    rest = [b for b in books if b['identifier'] not in taken]
    for b in rng.sample(rest, min(clean_books, len(rest))):
        p = max(b['pages'], key=lambda p: p['good'])
        if p['good'] >= 12:
            picks.append({'identifier': b['identifier'], 'leaf': p['leaf'], 'name': p['name'], 'swap': False})
    log = {'books_seen': len(books), 'swap_books': [(b['identifier'], round(rate(b), 3)) for b in swap],
           'swap_pages': sum(p['swap'] for p in picks), 'clean_pages': sum(not p['swap'] for p in picks),
           'swap_rate_all': round(sum(b['sw'] for b in books) / max(1, sum(b['sw'] + b['u'] for b in books)), 4)}
    json.dump({'log': log, 'picks': picks}, open(out, 'w'), ensure_ascii=False, indent=0)
    print(json.dumps(log, ensure_ascii=False)[:3000])


def read(picks_json, counts, ckpt, out, stop_after=4.5 * 3600):
    import numpy as np, torch
    from PIL import Image
    import lm, read_page, synth, ia_reread, testset, corrections
    from ia_books import fetch
    from train import load, device
    plan, W = json.load(open(picks_json)), Words(counts)
    dev = device(); model, ck = load(ckpt, dev)
    lm.read = ia_reread.read_with_conf
    crops, to_input = [], synth.to_input
    synth.to_input = lambda c: (crops.append(c), to_input(c))[1]  # keep the picture read_page gives the model
    cache = {}
    def cached(url):  # metadata and file listings are fetched once per book; page images are not kept
        if url.endswith('.jp2'):
            return fetch(url)
        if url not in cache:
            cache[url] = fetch(url)
        return cache[url]
    skip, kinds, t0, done = test_ids(), collections.Counter(), time.time(), 0
    items = []
    for p in plan['picks']:
        assert p['identifier'] not in skip
        if time.time() - t0 > stop_after:
            break
        try:
            img = Image.open(io.BytesIO(testset.jp2_member(p['identifier'], p['leaf'], cached, p['name']))).convert('L')
        except Exception as e:  # a missing page: the next one
            print('skipped', p['identifier'], p['leaf'], repr(e)[:200]); continue
        k = -(-img.width // 3500) if img.width > 4500 else 1  # same scaling as ia_full.py
        grey = np.array(img if k == 1 else img.resize((img.width // k, img.height // k), Image.LANCZOS))
        crops.clear(); ia_reread.CONF.clear(); ia_reread.READ.clear()
        with torch.no_grad():
            read_page.read_page(grey, model, ck['chars'], dev, None, True)
        for i, (c, t, conf) in enumerate(zip(crops, ia_reread.READ, ia_reread.CONF)):
            r = W.label(synth.norm(t).strip(), conf, p['swap'])
            if r:
                buf = io.BytesIO(); Image.fromarray(c).save(buf, 'PNG')
                items.append((f"{p['identifier']}_{p['leaf']:04d}_{i:02d}_{r[0]}.png", buf.getvalue(), r[1])); kinds[r[0]] += 1
        done += 1
        print(done, p['identifier'], p['leaf'], dict(kinds), flush=True)
    os.makedirs(out, exist_ok=True)
    cs = set(synth.charset())
    # shortcut: swap lines are few, so each is listed up to 5 times to make about a third of the folder; a kind
    # column in lines.tsv would be cleaner if more kinds come
    rep = max(1, min(5, round(kinds['clean'] / max(1, 2 * kinds['swap']))))
    with open(os.path.join(out, 'lines.tsv'), 'w', encoding='utf-8') as f:
        for name, png, text in items:
            if all(ch in cs for ch in text):
                open(os.path.join(out, name), 'wb').write(png)
                f.write(f'{name}\t{text}\n' * (rep if '_swap' in name else 1))
    log = {'pages_read': done, 'lines': dict(kinds), 'swap_repeat': rep, 'kept': len(corrections.load(out)), 'log': plan['log']}
    json.dump(log, open(os.path.join(out, 'log.json'), 'w'), ensure_ascii=False, indent=0)
    print(json.dumps(log, ensure_ascii=False)[:2000])


def selftest():
    W = Words.__new__(Words)
    W.norm, W.lists = (lambda w: w), {'ಮಾತು', 'ಎಂದು', 'ಹೇಳಿದನು'}
    W.c = {'ಮಾತು': 5000, 'ಎಂದು': 9000, 'ಎಂದಂ': 10, 'ಹೇಳಿದನು': 900}
    assert W.label('ಮಾತು ಎಂದಂ ಹೇಳಿದನು', 0.9, True) == ('swap', 'ಮಾತು ಎಂದು ಹೇಳಿದನು')
    assert W.label('ಮಾತು ಎಂದಂ ಹೇಳಿದನು', 0.99, False) is None
    assert W.label('ಮಾತು ಎಂದು ಹೇಳಿದನು', 0.99, False) == ('clean', 'ಮಾತು ಎಂದು ಹೇಳಿದನು')
    assert W.label('ಮಾತು ಎಂದು ಹೇಳಿದನು', 0.9, False) is None
    assert W.label('ಮಾತು ಎಂದು ಹೇಳದನು', 0.99, False) is None
    print('ok')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pick'); p.add_argument('zips'); p.add_argument('counts'); p.add_argument('out')
    r = sub.add_parser('read'); r.add_argument('picks'); r.add_argument('counts'); r.add_argument('ckpt'); r.add_argument('out')
    sub.add_parser('selftest')
    a = ap.parse_args()
    if a.cmd == 'pick':
        pick(a.zips, a.counts, a.out)
    elif a.cmd == 'read':
        read(a.picks, a.counts, a.ckpt, a.out)
    else:
        selftest()
