"""Count words and word pairs in the Kannada corpus (corpus.py's batches, releases corpus-0 and corpus-1), leaving out
every book of the SOK test set, so the checker never learns from a test page.

python3 docs/textcheck/count.py OUT.pkl.gz [--batches N]   download each batch, count, delete it; N = only the first N
Needs gh (logged in) to read the release assets.
"""
import argparse, csv, gzip, io, os, pickle, queue, re, subprocess, sys, threading, zipfile
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, '..', 'testset', 'sok', 'manifest.csv')
REPO = 'sanchaya/kannada-line-ocr'
WORD = re.compile('[\u0C80-\u0CE3\u200C\u200D]+')
BASE = re.compile('[\u0C85-\u0CB9\u0CDE\u0CE0\u0CE1]')
PRUNE = 30_000_000  # shortcut: pairs seen once are let go when this many are held; counts of rare pairs come out low


def words(line):
    return [w for w in (x.replace('\u200C', '').replace('\u200D', '') for x in WORD.findall(line)) if BASE.search(w)]


def assets():
    out = []
    for tag in ('corpus-0', 'corpus-1'):
        r = subprocess.run(['gh', 'api', f'repos/{REPO}/releases/tags/{tag}', '--jq',
                            r'.assets[] | select(.name|test("^corpus-[0-9]+\\.zip$")) | "\(.url) \(.name)"'],
                           capture_output=True, text=True, check=True)
        out += [l.split() for l in r.stdout.split('\n') if l]
    return sorted(out, key=lambda a: a[1])


def fetch(url):
    for _ in range(3):
        r = subprocess.run(['gh', 'api', '-H', 'Accept: application/octet-stream', url], capture_output=True)
        if r.returncode == 0: return r.stdout
    raise RuntimeError(r.stderr.decode()[-300:])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--batches', type=int)
    a = ap.parse_args()
    skip = {r['identifier'] for r in csv.DictReader(open(MANIFEST, encoding='utf-8'))}
    todo = assets()[:a.batches]
    ids, uni, books, bi = {}, Counter(), Counter(), Counter()
    q = queue.Queue(maxsize=6)

    def get():
        for url, name in todo: q.put((name, fetch(url)))
        q.put(None)
    for _ in range(1): threading.Thread(target=get, daemon=True).start()
    n = left = 0
    while (item := q.get()) is not None:
        name, data = item
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for f in z.namelist():
                if not f.startswith('texts/') or not f.endswith('.txt'): continue
                if f[6:-4] in skip: left += 1; continue
                seen = set()
                for line in z.read(f).decode('utf-8').split('\n'):
                    if line.startswith('## page'): continue
                    ws = [ids.setdefault(w, len(ids)) for w in words(line)]
                    uni.update(ws); seen.update(ws)
                    bi.update((x << 24) | y for x, y in zip(ws, ws[1:]))
                books.update(seen)
        n += 1
        if len(bi) > PRUNE: bi = Counter({k: c for k, c in bi.items() if c > 1})
        print(f'{n}/{len(todo)} {name} words {sum(uni.values()):,} distinct {len(ids):,} pairs {len(bi):,}', flush=True)
    words_ = [None] * len(ids)
    for w, i in ids.items(): words_[i] = w
    with gzip.open(a.out, 'wb') as fo:
        pickle.dump({'words': words_, 'uni': uni, 'books': books, 'bi': bi, 'batches': n, 'test_books_left_out': left}, fo)
    print('test books left out:', left)


if __name__ == '__main__':
    main()
