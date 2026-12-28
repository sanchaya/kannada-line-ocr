"""Tag the language and script of every page of the Internet Archive re-read (ia_full.py's result batches).

.venv/bin/python spot_books.py OUT.csv batch-0000.zip batch-0001.zip ...
Each batch zip holds IDENTIFIER.json per book (pages with their lines and each line's confidence). For every page
langid.py gives its script and language; for every book this writes one CSV row: how many pages fell under each tag,
the book's language (the language most of its read pages are in), and the share of the book's Kannada-script letters
that each language took (Sanskrit verses in Kannada prose show up here). out/spot/pages.jsonl keeps each page's tag.
"""
import csv, io, json, os, sys, zipfile
from collections import Counter
import langid

TAGS = ['kn', 'sa', 'tcy', 'kok', 'latin', 'unread', 'none']


def page_tag(model, p):
    t = model.page(p['lines'], p.get('conf'))
    return t, (t['lang'] or t['script'])


def book_row(model, ident, pages):
    tags, letters, out = Counter(), Counter(), []
    for p in pages:
        t, k = page_tag(model, p)
        tags[k] += 1
        for l, s in t.get('shares', {}).items():
            letters[l] += s * t['scripts'].get('kn', 0) * t['letters']
        out.append({'leaf': p['leaf'], 'tag': k, 'shares': t.get('shares'), 'conf': t.get('conf'), 'fit': t.get('fit'), 'over_kn': t.get('over_kn')})
    read = {l: tags[l] for l in langid.LANGS if tags[l]}
    tot = sum(letters.values()) or 1
    row = {'identifier': ident, 'pages': len(pages), **{f'pages_{k}': tags[k] for k in TAGS},
           'language': max(read, key=read.get) if read else ('latin' if tags['latin'] else ''),
           **{f'letters_{l}': round(letters[l] / tot, 3) for l in langid.LANGS}}
    return row, out


def main():
    out_csv, zips = sys.argv[1], sys.argv[2:]
    model = langid.Model.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'langid.json'))
    os.makedirs('out/spot', exist_ok=True)
    rows = []
    with open('out/spot/pages.jsonl', 'w', encoding='utf-8') as pj:
        for z in zips:
            with zipfile.ZipFile(z) as zf:
                for name in sorted(n for n in zf.namelist() if n.endswith('.json') and n != 'batch.json'):
                    d = json.load(io.TextIOWrapper(zf.open(name), encoding='utf-8'))
                    row, pages = book_row(model, d['identifier'], d['pages'])
                    row['batch'] = os.path.basename(z).rsplit('.', 1)[0]
                    rows.append(row)
                    pj.write(json.dumps({'identifier': d['identifier'], 'pages': pages}, ensure_ascii=False) + '\n')
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    n = Counter(r['language'] for r in rows)
    pages = Counter()
    for r in rows:
        for k in TAGS:
            pages[k] += r[f'pages_{k}']
    print(len(rows), 'books;', dict(n), '\npages:', dict(pages))


if __name__ == '__main__':
    main()
