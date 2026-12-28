"""List the Kannada books of the Servants Of Knowledge collection on the Internet Archive, and pick a batch to re-read.

python3 ia_books.py list ia/books.csv                 # every Kannada text item, with whether it has the Archive's own OCR
python3 ia_books.py pick ia/books.csv 8 > ids.txt     # a batch spread across the years, open or old enough to show
Needs only the standard library. Run where archive.org can be reached (GitHub Actions can).
"""
import csv, json, re, sys, time, urllib.parse, urllib.request

UA = {'User-Agent': 'sanchaya-kannada-line-ocr/1.0 (+https://github.com/sanchaya/kannada-line-ocr)'}
QUERY = 'collection:ServantsOfKnowledge AND mediatype:texts AND (language:kan OR language:Kannada OR language:kannada)'
FIELDS = ['identifier', 'title', 'year', 'date', 'imagecount', 'language', 'licenseurl', 'rights', 'format']
OPEN = re.compile(r'creativecommons\.org|publicdomain', re.I)
OLD = 1925  # shortcut: a year this old is taken as out of copyright in India; check licences before showing newer books


def fetch(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(10 * (k + 1))


def one(v):
    return (v[0] if isinstance(v, list) and v else v or '')


def year(r):
    m = re.search(r'1[5-9]\d\d|20\d\d', str(one(r.get('year')) or one(r.get('date'))))
    return int(m[0]) if m else None


def listing(out):
    rows, cursor = [], None
    while True:  # the scrape API pages with a cursor and has no depth limit (advancedsearch answers 507 past ~10,000)
        q = {'q': QUERY, 'fields': ','.join(FIELDS), 'count': '5000', **({'cursor': cursor} if cursor else {})}
        r = json.loads(fetch('https://archive.org/services/search/v1/scrape?' + urllib.parse.urlencode(q)))
        docs, cursor = r.get('items', []), r.get('cursor')
        print(f'listed {len(rows) + len(docs)} of {r.get("total")}', file=sys.stderr, flush=True)
        for d in docs:
            fmt = d.get('format') or []
            fmt = fmt if isinstance(fmt, list) else [fmt]
            rows.append({'identifier': d['identifier'], 'title': one(d.get('title'))[:200], 'year': year(d) or '',
                         'pages': one(d.get('imagecount')) or '', 'licence': one(d.get('licenseurl')), 'rights': one(d.get('rights'))[:200],
                         'hocr': 'yes' if 'hOCR' in fmt else 'no', 'text': 'yes' if 'DjVuTXT' in fmt else 'no',
                         'jp2': 'yes' if any('JP2' in f for f in fmt) else 'no'})
        if not cursor or not docs:
            break
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, rows[0].keys() if rows else ['identifier'])
        w.writeheader(); w.writerows(rows)
    n = len(rows)
    pages = sum(int(r['pages'] or 0) for r in rows)
    print(f'{n} Kannada books, {pages} pages; {sum(r["hocr"] == "yes" for r in rows)} with the Archive\'s hOCR, '
          f'{sum(r["text"] == "yes" for r in rows)} with its plain text, {sum(r["jp2"] == "yes" for r in rows)} with page images; '
          f'{sum(bool(OPEN.search(r["licence"])) for r in rows)} with an open licence, {sum(bool(r["year"]) and int(r["year"]) <= OLD for r in rows)} from {OLD} or before')


def showable(r):
    return bool(OPEN.search(r['licence'])) or (r['year'] != '' and int(r['year']) <= OLD)


def pick(books, n):
    """n books with page images, open or old, spread across the years, about half with the Archive's hOCR."""
    rows = [r for r in csv.DictReader(open(books, encoding='utf-8')) if r['jp2'] == 'yes' and showable(r) and r['year'] and int(r['pages'] or 0) >= 20]
    rows.sort(key=lambda r: int(r['year']))
    if len(rows) <= n:
        return [r['identifier'] for r in rows]
    picked = []
    for i in range(n):  # one book from each of n equal slices of the year order, alternating with/without hOCR when possible
        part = rows[i * len(rows) // n:(i + 1) * len(rows) // n]
        want = 'yes' if i % 2 == 0 else 'no'
        picked.append(next((r for r in part if r['hocr'] == want), part[len(part) // 2])['identifier'])
    return picked


if __name__ == '__main__':
    if sys.argv[1] == 'list':
        listing(sys.argv[2])
    else:
        print('\n'.join(pick(sys.argv[2], int(sys.argv[3]))))
