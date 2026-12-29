"""Make a clean Kannada text corpus from the full re-read of SOK's books (ia_full.py, releases ia-full-results-K).

python3 corpus.py book ID.json                       print one book's cleaned text (to try the rules)
python3 corpus.py batch batch-0007.zip books.csv out    clean every book of one re-read batch into out/:
    texts/ID.txt   kept lines; each page opens with a line "## page N" (N = the Archive's page, counted from 1)
    lines/ID.tsv   page, line, confidence, flag, text for every kept line (flag "low": confidence under 0.8)
    stats.json     per book: pages, kept and dropped lines by reason, words, share of words in the word lists
    words.tsv.gz   word, book, count (Kannada words of the kept lines that are not flagged low)
python3 corpus.py merge state.pkl.gz out/ [out2/ ...]  fold batch outputs (folders named batch-NNNN) into the running
    totals; state-batches.txt beside it lists the batches folded in
python3 corpus.py site state.pkl.gz books.csv dest/ [WORDS_DIR]   write the word lists and the search files for the
    site. Words in WORDS_DIR (docs/words) checked.txt, and the right words of fixes.tsv, count as likely words; those
    in misreads.tsv, and the misread words of fixes.tsv, never do: these are the word check page's answers (wordcheck.py). lex-corpus.txt: the likely words in lexicon.py's spelling
python3 corpus.py test                               self-check of the cleaning rules
"""
import csv, gzip, json, os, pickle, re, sys, zipfile
from collections import Counter, defaultdict

LOW = 0.8          # lines under this confidence are kept but flagged "low"
DROP = 0.5         # lines under this are dropped (ia_full.py's plain text drops them too)
TOP_BOOKS = 10     # books kept per word for the search
PRUNE = 8_000_000  # distinct words held before words seen only once are let go
BASE = re.compile('[\u0C85-\u0CB9\u0CDE\u0CE0\u0CE1]')               # letters that start an akshara
WORD = re.compile('[\u0C80-\u0CE3\u200C\u200D]+')                    # a run of Kannada letters and signs
NUMBERS = re.compile(r'^[\s0-9\u0CE6-\u0CEF\-\u2013\u2014.,:;()\[\]{}|/\\*"\'\u0964\u0965!?=+_~•·°]*$')
PUNCT = re.compile('[\u0964\u0965|]')  # dandas and bars: what ornaments and rules are misread as
# items that are lists of people (voter rolls) stay out of the corpus
PEOPLE = re.compile(r'eroll|electoral|voter|ಮತದಾರರ', re.I)


def words(text):
    return [w for w in WORD.findall(text) if BASE.search(w)]


def why_drop(line, conf):
    """The reason a line stays out of the corpus, or '' to keep it."""
    t = ' '.join(line.split())
    if conf < DROP:
        return 'low'
    if not t or NUMBERS.match(t):
        return 'number'
    letters = len(BASE.findall(t))
    if letters < 3:
        return 'junk'
    sizes = [len(BASE.findall(w)) for w in t.split()]
    sizes = [n for n in sizes if n]
    if (max(sizes) < 3 and sum(n >= 2 for n in sizes) * 2 < len(sizes)) or len(PUNCT.findall(t)) * 2 > letters:
        return 'junk'  # scattered single letters and dandas: ornaments, pictures and noise read as letters
    return ''


def header_key(line):
    return re.sub(r'[\s0-9\u0CE6-\u0CEF.,:\-]+', '', line)


def clean_book(book):
    """book: ia_full.py's ID.json. Returns (pages, stats); pages = [(page number, [(line, conf, flag)])]."""
    pages, why = [], Counter()
    # running heads and feet: the same first or last line (digits aside) on 3 or more pages and 5% of the book
    ends = Counter()
    for p in book['pages']:
        ls = [l for l, c in zip(p.get('lines', []), p.get('conf', [])) if c >= DROP and not why_drop(l, c)]
        for l in {ls[0], ls[-1]} if ls else ():
            k = header_key(l)
            if k:
                ends[k] += 1
    n = len(book['pages'])
    heads = {k for k, c in ends.items() if c >= 3 and c >= 0.05 * n}
    for p in book['pages']:
        kept = []
        lines = p.get('lines', [])
        for i, (l, c) in enumerate(zip(lines, p.get('conf', []))):
            r = why_drop(l, c)
            if not r and (not kept or i >= len(lines) - 2) and header_key(l) in heads:
                r = 'heading'
            if r:
                why[r] += 1
            else:
                kept.append((' '.join(l.split()), c, 'low' if c < LOW else ''))
        if kept:
            pages.append((p['leaf'] + 1, kept))
    kept = sum(len(k) for _, k in pages)
    return pages, {'pages': n, 'pages_with_text': len(pages), 'lines': kept, 'low': sum(f == 'low' for _, k in pages for _, _, f in k),
                   'dropped': dict(why)}


def text_of(pages):
    return ''.join(f'## page {n}\n' + ''.join(l + '\n' for l, _, _ in ls) for n, ls in pages)


def batch(zpath, books_csv, out):
    import lexicon
    lex = lexicon.load()
    meta = {r['identifier']: r for r in csv.DictReader(open(books_csv, encoding='utf-8'))}
    os.makedirs(os.path.join(out, 'texts'), exist_ok=True); os.makedirs(os.path.join(out, 'lines'), exist_ok=True)
    stats, rows = {}, []
    num = int(re.search(r'(\d+)', os.path.basename(zpath)).group(1))
    with zipfile.ZipFile(zpath) as z:
        for name in sorted(n for n in z.namelist() if n.endswith('.json') and n != 'batch.json'):
            ident = os.path.basename(name)[:-5]
            m = meta.get(ident, {})
            if PEOPLE.search(ident) or PEOPLE.search(m.get('title', '')):
                stats[ident] = {'batch': num, 'skipped': 'list of people'}; continue
            if 'protected by copyright' in m.get('rights', '').lower():
                stats[ident] = {'batch': num, 'skipped': 'rights say in copyright'}; continue
            pages, st = clean_book(json.loads(z.read(name)))
            open(os.path.join(out, 'texts', ident + '.txt'), 'w', encoding='utf-8').write(text_of(pages))
            with open(os.path.join(out, 'lines', ident + '.tsv'), 'w', encoding='utf-8') as f:
                for n, ls in pages:
                    for i, (l, c, fl) in enumerate(ls, 1):
                        f.write(f'{n}\t{i}\t{c:.3f}\t{fl}\t{l}\n')
            cnt = Counter(w for _, ls in pages for l, _, fl in ls if not fl for w in words(l))
            st['words'] = sum(cnt.values()); st['distinct'] = len(cnt)
            st['known'] = round(sum(c for w, c in cnt.items() if lexicon.found(w, lex)) / st['words'], 3) if st['words'] else 0
            st['batch'] = num
            stats[ident] = st
            rows += [(w, ident, c) for w, c in cnt.items()]
    json.dump(stats, open(os.path.join(out, 'stats.json'), 'w'), ensure_ascii=False, indent=0)
    with gzip.open(os.path.join(out, 'words.tsv.gz'), 'wt', encoding='utf-8') as f:
        f.writelines(f'{w}\t{b}\t{c}\n' for w, b, c in rows)
    print(f'{zpath}: {len(stats)} books, {sum(s.get("lines", 0) for s in stats.values())} lines, {len(rows)} word-book pairs')


def load_state(path):
    if os.path.exists(path):
        with gzip.open(path, 'rb') as f:
            return pickle.load(f)
    # words: word -> [count, books, [(count, book index) for the top books]]
    return {'batches': [], 'books': [], 'stats': {}, 'words': {}}


def merge(path, outs):
    import heapq
    s = load_state(path)
    index = {b: i for i, b in enumerate(s['books'])}
    W = s['words']
    for out in outs:
        name = os.path.basename(os.path.normpath(out))
        if name in s['batches']:
            continue
        s['stats'].update(json.load(open(os.path.join(out, 'stats.json'))))
        for line in gzip.open(os.path.join(out, 'words.tsv.gz'), 'rt', encoding='utf-8'):
            w, b, c = line.rstrip('\n').split('\t'); c = int(c)
            if b not in index:
                index[b] = len(s['books']); s['books'].append(b)
            e = W.get(w)
            if e is None:
                W[w] = [c, 1, [(c, index[b])]]; continue
            e[0] += c; e[1] += 1
            if len(e[2]) < TOP_BOOKS:
                heapq.heappush(e[2], (c, index[b]))
            elif c > e[2][0][0]:
                heapq.heapreplace(e[2], (c, index[b]))
        s['batches'].append(name)
    if len(W) > PRUNE:
        # shortcut: past PRUNE distinct words, words seen once in one book (mostly misreadings) are let go to keep the
        # totals in a runner's memory; a real word seen once per batch can lose a count. Use a database if that matters.
        for w in [w for w, e in W.items() if e[0] == 1]:
            del W[w]
    with gzip.open(path + '.tmp', 'wb') as f:
        pickle.dump(s, f, protocol=5)
    os.replace(path + '.tmp', path)
    open(path.replace('.pkl.gz', '') + '-batches.txt', 'w').writelines(b + '\n' for b in s['batches'])
    print(f'{len(s["batches"])} batches, {len(s["books"])} books, {len(W)} distinct words')


def shard(w):
    """Search files are split by a word's first letter and the sign after it (ಕ, ಕಾ, ಕ್ ...), as hex code points."""
    m = BASE.search(w)
    k = w[m.start():m.start() + 2]
    if len(k) < 2 or not ('\u0CBE' <= k[1] <= '\u0CCD' or k[1] in '\u0C82\u0C83'):
        k = k[:1]
    return '-'.join(f'{ord(c):04x}' for c in k)


def word_file(path):
    """The words of a docs/words file (one per line, anything after a tab ignored), in lexicon.py's spelling."""
    import lexicon
    if not os.path.exists(path): return set()
    return {lexicon.norm(lexicon.clean(l.split('\t')[0])) for l in open(path, encoding='utf-8') if not l.startswith('#')} - {''}


def site(path, books_csv, dest, words_dir=None):
    import lexicon
    s = load_state(path)
    # the word check page's answers (wordcheck.py tally): words people confirmed, and words they called misreadings
    words_dir = words_dir or lexicon.WORDS
    sure, wrong = word_file(os.path.join(words_dir, 'checked.txt')), word_file(os.path.join(words_dir, 'misreads.tsv'))
    # fixes.tsv: misread word, right word (with a header line): the right word counts as confirmed, the misread one as wrong
    fx = os.path.join(words_dir, 'fixes.tsv')
    for r in (l.rstrip('\n').split('\t') for l in (open(fx, encoding='utf-8') if os.path.exists(fx) else []) if '\t' in l):
        if r[0] != 'misread':
            wrong.add(lexicon.norm(lexicon.clean(r[0]))); sure.add(lexicon.norm(lexicon.clean(r[1])))
    sure.discard(''); wrong.discard('')
    meta = {r['identifier']: r for r in csv.DictReader(open(books_csv, encoding='utf-8'))}
    W, books = s['words'], s['books']
    os.makedirs(os.path.join(dest, 'w'), exist_ok=True)
    ranked = sorted(W.items(), key=lambda kv: -kv[1][0])
    # every word seen twice or more, for anyone who wants the long tail (OCR misreadings included)
    with gzip.open(os.path.join(dest, 'words-all.tsv.gz'), 'wt', encoding='utf-8') as f:
        f.write('word\tcount\tbooks\n')
        f.writelines(f'{w}\t{e[0]}\t{e[1]}\n' for w, e in ranked if e[0] >= 2)
    # likely real words: seen 5+ times in 3+ books; the list for spelling checks and Pada Sanchaya
    # a bare consonant (ಕ ಪ ರ ...) is nearly always a piece of a split word, so it is left out; ಈ, ನೀ, ಕೈ stay
    # a word people confirmed is kept however rare; one they called a misreading is left out
    likely = [(w, e) for w, e in ranked if lexicon.norm(w) not in wrong and (lexicon.norm(w) in sure or
              (e[0] >= 5 and e[1] >= 3 and not re.fullmatch('[\u0C95-\u0CB9\u0CDE]', w)))]
    with open(os.path.join(dest, 'words.tsv'), 'w', encoding='utf-8') as f:
        f.write('word\tcount\tbooks\n')
        f.writelines(f'{w}\t{e[0]}\t{e[1]}\n' for w, e in likely)
    # the likely words in lexicon.py's spelling, to try as a spelling list with lexicon.py; the spell check does not
    # use it, since it hides real misreads as often as it clears false flags (lexcheck.py, docs/words/README.md)
    open(os.path.join(dest, 'lex-corpus.txt'), 'w', encoding='utf-8').write(
        ''.join(w + '\n' for w in sorted({lexicon.norm(lexicon.clean(w)) for w, _ in likely} - {''})))
    shards = defaultdict(dict)
    for w, e in likely:
        top = sorted(e[2], reverse=True)[:TOP_BOOKS if e[0] >= 50 else 3]  # fewer books for rarer words keeps files small
        shards[shard(w)][w] = [e[0], e[1]] + [x for c, i in top for x in (i, c)]
    for k, d in shards.items():
        json.dump(d, open(os.path.join(dest, 'w', k + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    st = s['stats']
    rows = []
    # rows in the order of the totals' book numbers, which the search files use; books with no words come last
    for b in books + sorted(set(st) - set(books)):
        x = st[b]
        m = meta.get(b, {})
        rows.append([b, m.get('title', ''), m.get('year', ''), m.get('licence', '') or m.get('rights', ''),
                     x.get('pages', 0), x.get('lines', 0), x.get('words', 0), x.get('known', 0), x.get('batch', -1), x.get('skipped', '')])
    json.dump({'fields': ['id', 'title', 'year', 'licence', 'pages', 'lines', 'words', 'known', 'batch', 'skipped'], 'rows': rows},
              open(os.path.join(dest, 'books.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    ok = [x for x in st.values() if 'skipped' not in x]
    drop = Counter()
    for x in ok:
        drop.update(x['dropped'])
    total = sum(e[0] for e in W.values())
    summary = {'batches': len(s['batches']), 'books': len(ok), 'skipped': len(st) - len(ok),
               'pages': sum(x['pages'] for x in ok), 'lines': sum(x['lines'] for x in ok), 'low': sum(x['low'] for x in ok),
               'dropped': dict(drop), 'words': total, 'distinct': len(W), 'likely': len(likely), 'confirmed': len(sure),
               'known': round(sum(x['known'] * x['words'] for x in ok) / max(1, sum(x['words'] for x in ok)), 3),
               'shards': sorted(shards)}
    json.dump(summary, open(os.path.join(dest, 'stats.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != 'shards'}))


def test():
    assert why_drop('೧೨', 0.9) == 'number' and why_drop('- 23 -', 0.9) == 'number'
    assert why_drop('॥ ಮ ಮ', 0.9) == 'junk' and why_drop('ಕ । ಕ', 0.9) == 'junk'
    assert why_drop('ಗ್ರಹಿಸಬೇಕಾಗಿದೆ. ಚಲನವಿಲ್ಲದುದರಿಂದ ಇವರುಗಳನ್ನೂ', 0.94) == ''
    assert why_drop('ಗ್ರಹಿಸಬೇಕಾಗಿದೆ', 0.3) == 'low' and why_drop('ನ  ।, ।।।।। ।।।।।।', 0.9) == 'junk'
    for ok in ('22 ಸಂವಾಹನಮ್ - ಮೈ ತಿಕ್ಕುವುದು ।', 'ಡಾ॥ ಸಿ. ವೀರಣ್ಣ', '(ಆಕೃತಿ 16-17).', '1 ನಾಟ್ಯ 12'):
        assert why_drop(ok, 0.9) == '', ok
    assert words('೧೮೫೭ರ ಸಿಪಾಯಿ ದಂಗೆ, abc') == ['ರ', 'ಸಿಪಾಯಿ', 'ದಂಗೆ']
    book = {'pages': [{'leaf': i, 'lines': ['ಓಷಧಿ ಶಾಸ್ತ್ರ', 'ಸಸ್ಯಗಳನ್ನೂ ಜೀವವುಳ್ಳವುಗಳೆಂದೇ ' + 'ಅಆಇಈಉಊಎಏಐಒ'[i] + 'ಗ್ರಹಿಸಬೇಕು', str(i + 1)],
                       'conf': [0.9, 0.7, 0.95]} for i in range(10)]}
    pages, st = clean_book(book)
    assert st['dropped'] == {'heading': 10, 'number': 10}, st
    assert pages[0] == (1, [('ಸಸ್ಯಗಳನ್ನೂ ಜೀವವುಳ್ಳವುಗಳೆಂದೇ ಅಗ್ರಹಿಸಬೇಕು', 0.7, 'low')]), pages[0]
    assert shard('ಸಿಪಾಯಿ') == '0cb8-0cbf' and shard('ಸಂಚಯ') == '0cb8-0c82' and shard('ಕನ್ನಡ') == '0c95'
    import tempfile
    with tempfile.TemporaryDirectory() as t:  # merge and site end to end on a made-up batch
        d = os.path.join(t, 'batch-0003'); os.makedirs(d)
        json.dump({'a': {**st, 'words': 3, 'known': 1.0, 'batch': 3}, 'b': {'batch': 3, 'skipped': 'list of people'}}, open(os.path.join(d, 'stats.json'), 'w'))
        with gzip.open(os.path.join(d, 'words.tsv.gz'), 'wt', encoding='utf-8') as f:
            f.write('ಕನ್ನಡ\ta\t7\n')
        for b in 'ced':
            with gzip.open(os.path.join(d, 'words.tsv.gz'), 'at', encoding='utf-8') as f:
                f.write(f'ಕನ್ನಡ\t{b}\t1\n')
        json.dump({**json.load(open(os.path.join(d, 'stats.json'))), **{b: {**st, 'words': 1, 'known': 1, 'batch': 3} for b in 'ced'}}, open(os.path.join(d, 'stats.json'), 'w'))
        merge(os.path.join(t, 'state.pkl.gz'), [d, d])
        open(os.path.join(t, 'books.csv'), 'w').write('identifier,title,year,licence,rights\na,A,1900,,\n')
        site(os.path.join(t, 'state.pkl.gz'), os.path.join(t, 'books.csv'), os.path.join(t, 'site'), t)
        assert open(os.path.join(t, 'site', 'lex-corpus.txt'), encoding='utf-8').read() == 'ಕನ್ನಡ\n'
        open(os.path.join(t, 'fixes.tsv'), 'w', encoding='utf-8').write('misread\tright\nಕನ್ನಡ\tಕನ್ನಢ\n')
        site(os.path.join(t, 'state.pkl.gz'), os.path.join(t, 'books.csv'), os.path.join(t, 'site2'), t)
        assert open(os.path.join(t, 'site2', 'words.tsv'), encoding='utf-8').read() == 'word\tcount\tbooks\n'
        w = json.load(open(os.path.join(t, 'site', 'w', '0c95.json')))
        rows = json.load(open(os.path.join(t, 'site', 'books.json')))['rows']
        assert w['ಕನ್ನಡ'][:4] == [10, 4, 0, 7] and rows[0][0] == 'a' and rows[-1][-1] == 'list of people', (w, rows)
        assert open(os.path.join(t, 'state-batches.txt')).read() == 'batch-0003\n'
    print('ok')


if __name__ == '__main__':
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == 'book':
        print(text_of(clean_book(json.load(open(args[0])))[0]), end='')
    elif cmd == 'batch':
        batch(*args)
    elif cmd == 'merge':
        merge(args[0], args[1:])
    elif cmd == 'site':
        site(*args)
    else:
        test()
