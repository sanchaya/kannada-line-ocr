"""Write the checker's data files from count.py's totals.

python3 docs/textcheck/build.py COUNTS.pkl.gz [OUT_DIR] [--min-word N] [--min-books N] [--min-pair N] [--dictionary]
  words.tsv       word, count: corpus words seen MIN_WORD+ times in MIN_BOOKS+ books (one book's misreads stay out)
  pairs.tsv       word, next word, count: pairs seen MIN_PAIR+ times, both words in words.tsv
  dictionary.txt  (with --dictionary) the headwords of ../words/ck.txt and alar.txt, in their matching spelling
Words people marked as misreads on the word check page (docs/words/misreads.tsv) are left out; words they confirmed
(checked.txt) are kept even when rare.
"""
import argparse, gzip, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = os.path.join(HERE, '..', 'words')


def lines(name):
    p = os.path.join(WORDS, name)
    return [l.rstrip('\n') for l in open(p, encoding='utf-8')] if os.path.exists(p) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('counts'); ap.add_argument('out', nargs='?', default=os.path.join(HERE, 'data'))
    ap.add_argument('--min-word', type=int, default=50); ap.add_argument('--min-books', type=int, default=2)
    ap.add_argument('--min-pair', type=int, default=50); ap.add_argument('--dictionary', action='store_true')
    a = ap.parse_args()
    d = pickle.load(gzip.open(a.counts))
    W, uni, books, bi = d['words'], d['uni'], d['books'], d['bi']
    bad = {l.split('\t')[0] for l in lines('misreads.tsv')} | {l.split('\t')[0] for l in lines('fixes.tsv')[1:]}
    good = set(lines('checked.txt'))
    keep = {i for i, n in uni.items() if (n >= a.min_word and books[i] >= a.min_books or W[i] in good) and W[i] not in bad}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'words.tsv'), 'w', encoding='utf-8') as f:
        for i in sorted(keep, key=lambda i: (-uni[i], W[i])): f.write(f'{W[i]}\t{uni[i]}\n')
    m = (1 << 24) - 1
    pairs = sorted(((n, k >> 24, k & m) for k, n in bi.items() if n >= a.min_pair and k >> 24 in keep and k & m in keep),
                   key=lambda t: (-t[0], W[t[1]], W[t[2]]))
    with open(os.path.join(a.out, 'pairs.tsv'), 'w', encoding='utf-8') as f:
        for n, x, y in pairs: f.write(f'{W[x]}\t{W[y]}\t{n}\n')
    if a.dictionary:
        dic = sorted(set(lines('ck.txt')) | set(lines('alar.txt')))
        open(os.path.join(a.out, 'dictionary.txt'), 'w', encoding='utf-8').write('\n'.join(x for x in dic if x) + '\n')
    print(f'words {len(keep):,} pairs {len(pairs):,} (from {d["batches"]} batches, {d["test_books_left_out"]} test books left out)')


if __name__ == '__main__':
    main()
