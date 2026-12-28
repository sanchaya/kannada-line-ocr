"""Suggest catalogue details (title, author, editor, translator, publisher, place, year, edition) for SOK's Kannada books on
the Internet Archive, from the title page and imprint page of our full re-read, and compare them with each item's record.

python3 catalogue.py meta catalogue/meta.csv                    every Kannada item's current Archive record (needs archive.org)
python3 catalogue.py read batch-NNNN.zip --name TAG/batch-NNNN.zip >> catalogue/found.jsonl
    read title and imprint pages from one zip (or folder of ID.json) of the full-read results, one JSON line per book
python3 catalogue.py suggest catalogue/meta.csv FOUND_JSONL_OR_ZIP... --out catalogue --review docs/catalogue/review.json
    compare what was read with the records and write catalogue/suggestions.csv (fields to fill or check, with confidence and
    the page it came from), catalogue/score.json (agreement with fields the Archive already has) and
    docs/catalogue/review.json (the review page's list).
python3 catalogue.py test                                      self-check of the readers on made-up lines
Standard library only. Nothing is ever written to the Archive: the files are suggestions for a person to review.
"""
import csv, difflib, glob, io, json, os, random, re, sys, unicodedata, urllib.parse, zipfile

FIELDS = ['identifier', 'title', 'creator', 'publisher', 'date', 'year', 'language', 'contributor', 'volume', 'imagecount']
KN = 'collection:ServantsOfKnowledge AND mediatype:texts AND (language:kan OR language:Kannada OR language:kannada)'


# ---------------------------------------------------------------- the Archive's records
def meta(out):
    from ia_books import fetch
    rows, cursor = [], None
    while True:  # same scrape API as ia_books.py: pages with a cursor, no depth limit
        q = {'q': KN, 'fields': ','.join(FIELDS), 'count': '5000', **({'cursor': cursor} if cursor else {})}
        r = json.loads(fetch('https://archive.org/services/search/v1/scrape?' + urllib.parse.urlencode(q)))
        docs, cursor = r.get('items', []), r.get('cursor')
        for d in docs:
            rows.append({k: ' ; '.join(map(str, v)) if isinstance(v, list) else str(v or '') for k, v in
                         ((f, d.get(f)) for f in FIELDS)})
        print(f'listed {len(rows)} of {r.get("total")}', file=sys.stderr, flush=True)
        if not cursor or not docs:
            break
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(rows)
    for k in ('creator', 'publisher', 'date', 'year'):
        print(f'{k}: {sum(bool(r[k].strip()) for r in rows)} of {len(rows)} items have one')

# ---------------------------------------------------------------- reading the pages
DIGITS = str.maketrans('೦೧೨೩೪೫೬೭೮೯', '0123456789')
KANNADA = re.compile(r'[\u0C80-\u0CE5\u0CF0-\u0CFF]')  # letters and signs, not digits
NOISE = set('।॥|!?,.:;-—–_\'"“”‘’()[]{}/\\*•·~ ')
READ_V = 5  # bump when read_book changes, so the workflow reads every batch again
FRONT, BACK = 14, 4  # title and imprint pages sit in the first leaves; old books put the printer's note on the last ones

AUTH = r'ಲೇಖಕ(?:ರು|ಿ)?|ರಚನೆ|ರಚಿಸಿದವರು|ರಚಿಸಲ್ಪಟ್ಟ\S*|ಬರೆದವರು|ಗ್ರಂಥಕರ್ತ\S*|ಕರ್ತೃ\s*[:-]|ವಿರಚಿತ\S*|ಪ್ರಣೀತ\S*|ಇವರಿಂದ|ಅವರಿಂದ|ಕವಿ\s*[:-]'
EDIT = r'ಸಂಪಾದಕ(?:ರು|ಿ)?|ಸಂಪಾದನೆ|ಸಂಪಾದಿಸಿದವರು|ಸಂಪಾದಿತ\S*|ಸಂಗ್ರಹಕಾರ\S*|ಸಂಗ್ರಾಹಕ\S*|ಸಂಕಲನಕಾರ\S*|ಸಂಕಲನ\s*[:-]'
TRAN = r'ಅನುವಾದಕ\S*|ಅನುವಾದಿಸಿದವರು|ಅನುವಾದ\s*[:-]|ಭಾಷಾಂತರಕಾರ\S*|ಭಾಷಾಂತರ\s*[:-]|ಕನ್ನಡಕ್ಕೆ|ರೂಪಾಂತರ\s*[:-]'
PUBL = r'ಪ್ರಕಾಶಕರು|ಪ್ರಕಾಶಕ\s*[:-]|ಪ್ರಕಟಿಸಿದವರು|ಪ್ರಕಾಶಕರ ವಿಳಾಸ'  # labels; 'X ಪ್ರಕಾಶನ' is a name, in PUBW
PUBW = (r'ಪ್ರಕಾಶನ|ಪ್ರಕಾಶಕ|ಗ್ರಂಥಮಾಲೆ|ಗ್ರಂಥಮಾಲಾ|ಗ್ರಂಥಾಲಯ|ಮಂಡಳಿ|ಮಂಡಲಿ|ಪರಿಷತ್|ಸಂಸ್ಥೆ|ಅಕಾಡೆಮಿ|ಅಕಾದೆಮಿ|ಪ್ರಾಧಿಕಾರ|'
        r'ವಿಶ್ವವಿದ್ಯಾ|ಇಲಾಖೆ|ಸರ್ಕಾರ|ಸರಕಾರ|ಬುಕ್|ಪಬ್ಲಿಕೇಶ|ಪಬ್ಲಿಕೇಷ|ಪಬ್ಲಿಷ|ಪಬ್ಲಿಶ|ಸಂಘ|ಕಾರ್ಯಾಲಯ|ಸೆಂಟರ್|ಕೇಂದ್ರ|ಟ್ರಸ್ಟ್|'
        r'ಪ್ರತಿಷ್ಠಾನ|ಫೌಂಡೇ|ಕಾವ್ಯಾಲಯ|ಸಾಹಿತ್ಯ ಭಂಡಾರ|ಭಂಡಾರ|ಮಠ|ಸಮಿತಿ|ಪೀಠ|ನಿಲಯ|ವಿದ್ಯಾಲಯ')
PRINT = r'ಮುದ್ರಕರು|ಮುದ್ರಿಸಿದವರು|ಮುದ್ರಣಾಲಯ|ಪ್ರಿಂಟರ್ಸ್|ಪ್ರಿಂಟಿಂಗ್|ಪ್ರೆಸ್|ಮುದ್ರಣ\s*[:-]'
EDNW = r'ಮುದ್ರಣ|ಆವೃತ್ತಿ|ಆವೃತಿ|ಪ್ರಕಟಣೆ|ಮರುಮುದ್ರಣ|ಪುನರ್ಮುದ್ರಣ'
YEARW = r'ಇಸವಿ|ಕ್ರಿ\s*\.?\s*ಶ|ಸನ್|©|ಹಕ್ಕು|^\s*[9@]\s+(?=[\d೦-೯]{4})'  # the OCR reads © as 9 or @
NOTYEAR = r'ಸ್ಥಾಪನೆ|ಸ್ಥಾಪಿತ|ಸ್ಥಾಪಿಸ|ಜನನ|ಜನ್ಮ|ಹುಟ್ಟ|ಮರಣ|ನಿಧನ|ಪಿನ್|ದೂರವಾಣಿ|ಫೋನ್|ರೂ\s*\.|ಬೆಲೆ|ಪುಟ'
# headings of front-matter pages, and sentence endings: a notice or a preface's first line is not the title
HEADING = (r'^\s*(?:ಮುನ್ನುಡಿ|ಮುನ್ನುಡಿಯ|ಪೀಠಿಕೆ|ಅರ್ಪಣೆ|ಪರಿವಿಡಿ|ವಿಷಯ\s*ಸೂಚಿ|ವಿಷಯಾನುಕ್ರಮಣಿಕೆ|ಅನುಕ್ರಮಣಿಕೆ|ಕೃತಜ್ಞತೆ|ಪ್ರಸ್ತಾವನೆ|'
           r'ಮೊದಲ\s*ಮಾತು|ಲೇಖಕರ\s*ಮಾತು|ಪ್ರಕಾಶಕರ\s*ಮಾತು|ಅರಿಕೆ|ಬೆನ್ನುಡಿ|ಆಶಯ|ಹಿನ್ನುಡಿ|ಶುಭಾಶಯ|ಸಂದೇಶ|ಶುದ್ಧಿಪತ್ರ|ತಪ್ಪೊಪ್ಪು|'
           r'ಪ್ರಮಾಣ\s*ಪತ್ರ|ಘೋಷಣಾ\s*ಪತ್ರ|ಘೋಷಣೆ|ಪರಾಮರ್ಶೆಗೆ|ಎಲ್ಲ\s*ಹಕ್ಕು|ಹಕ್ಕುಗಳು|ಮಾರ್ಗದರ್ಶಕರ|ಅಭ್ಯರ್ಥಿಯ)')
SENTENCE = r'(?:ಬಹುದು|ಬೇಕು|ಲಾಗಿದೆ|ಲಾಗಿತ್ತು|ತ್ತದೆ|ತ್ತಾರೆ|ಸಿದೆ|ಸಿವೆ|ದ್ದಾರೆ|ದ್ದೇವೆ|ಗಳನ್ನು|ವನ್ನು|ಸಿ|ರಿ|ಇದೆ|ಇಲ್ಲ)$'
ORD = [(1, 'ಮೊದಲ|ಪ್ರಥಮ'), (2, 'ಎರಡನೆ|ಎರಡನೇ|ದ್ವಿತೀಯ'), (3, 'ಮೂರನೆ|ಮೂರನೇ|ತೃತೀಯ'), (4, 'ನಾಲ್ಕನೆ|ನಾಲ್ಕನೇ|ಚತುರ್ಥ'),
       (5, 'ಐದನೆ|ಐದನೇ|ಪಂಚಮ'), (6, 'ಆರನೆ|ಆರನೇ'), (7, 'ಏಳನೆ|ಏಳನೇ'), (8, 'ಎಂಟನೆ|ಎಂಟನೇ'), (9, 'ಒಂಬತ್ತನೆ|ಒಂಭತ್ತನೆ'),
       (10, 'ಹತ್ತನೆ|ಹತ್ತನೇ')]
# Kannada name of each place, the spellings the OCR or printers use for it, and the English names the Archive uses
PLACES = {'ಬೆಂಗಳೂರು': ('ಬೆಂಗಳೂರ ಬೆಂಗಳೊರ ಬೆಂಗಳುರ ಬೆಂಗಳೂರಿ', 'bengaluru bangalore'), 'ಮೈಸೂರು': ('ಮೈಸೂರ ಮೈಸೊರ ಮಹಿಶೂರ', 'mysuru mysore'),
          'ಧಾರವಾಡ': ('ಧಾರವಾಡ ಧಾರವಾಡ', 'dharwad dharwar'), 'ಮಂಗಳೂರು': ('ಮಂಗಳೂರ ಮಂಗಳೊರ ಕೊಡಿಯಾಲ', 'mangaluru mangalore'),
          'ಹುಬ್ಬಳ್ಳಿ': ('ಹುಬ್ಬಳ್ಳಿ ಹುಬ್ಬಳಿ', 'hubballi hubli'), 'ಬೆಳಗಾವಿ': ('ಬೆಳಗಾವಿ ಬೆಳಗಾಂವ ಬೆಳಗಾವ', 'belagavi belgaum'),
          'ಗದಗ': ('ಗದಗ', 'gadag'), 'ಉಡುಪಿ': ('ಉಡುಪಿ', 'udupi'), 'ಶಿವಮೊಗ್ಗ': ('ಶಿವಮೊಗ್ಗ ಶಿವಮೊಗ', 'shivamogga shimoga'),
          'ತುಮಕೂರು': ('ತುಮಕೂರ ತುಮಕೊರ', 'tumakuru tumkur'), 'ಹಾಸನ': ('ಹಾಸನ', 'hassan'), 'ಮಡಿಕೇರಿ': ('ಮಡಿಕೇರಿ', 'madikeri mercara'),
          'ಚಿತ್ರದುರ್ಗ': ('ಚಿತ್ರದುರ್ಗ', 'chitradurga'), 'ದಾವಣಗೆರೆ': ('ದಾವಣಗೆರೆ ದಾವಣಗೆರಿ', 'davanagere davangere'),
          'ಬಳ್ಳಾರಿ': ('ಬಳ್ಳಾರಿ', 'ballari bellary'), 'ವಿಜಯಪುರ': ('ವಿಜಯಪುರ ಬಿಜಾಪುರ ವಿಜಾಪುರ', 'vijayapura bijapur'),
          'ಕಲಬುರಗಿ': ('ಕಲಬುರಗಿ ಕಲಬುರ್ಗಿ ಗುಲ್ಬರ್ಗ ಗುಲಬರ್ಗ', 'kalaburagi gulbarga'), 'ರಾಯಚೂರು': ('ರಾಯಚೂರ', 'raichur'),
          'ಬೀದರ್': ('ಬೀದರ', 'bidar'), 'ಕಾರವಾರ': ('ಕಾರವಾರ', 'karwar'), 'ಸಿರಸಿ': ('ಸಿರಸಿ ಶಿರಸಿ ಸಿರ್ಸಿ', 'sirsi'),
          'ಚೆನ್ನೈ': ('ಚೆನ್ನೈ ಮದರಾಸ ಮದ್ರಾಸ ಮದರಾಸು', 'chennai madras'), 'ಮುಂಬಯಿ': ('ಮುಂಬಯಿ ಮುಂಬೈ ಮುಂಬಯಿ ಬೊಂಬಾಯಿ', 'mumbai bombay'),
          'ಪುಣೆ': ('ಪುಣೆ ಪೂನಾ', 'pune poona'), 'ದೆಹಲಿ': ('ದೆಹಲಿ ದಿಲ್ಲಿ', 'delhi'), 'ಮಣಿಪಾಲ': ('ಮಣಿಪಾಲ', 'manipal'),
          'ಪುತ್ತೂರು': ('ಪುತ್ತೂರ', 'puttur'), 'ಕುಂದಾಪುರ': ('ಕುಂದಾಪುರ', 'kundapura kundapur'),
          'ಚಿಕ್ಕಮಗಳೂರು': ('ಚಿಕ್ಕಮಗಳೂರ', 'chikkamagaluru chikmagalur'), 'ಮಂಡ್ಯ': ('ಮಂಡ್ಯ', 'mandya'), 'ಕೋಲಾರ': ('ಕೋಲಾರ', 'kolar'),
          'ಹೊಸಪೇಟೆ': ('ಹೊಸಪೇಟೆ', 'hosapete hospet'), 'ಬಾಗಲಕೋಟೆ': ('ಬಾಗಲಕೋಟೆ', 'bagalkot'), 'ಹಾವೇರಿ': ('ಹಾವೇರಿ', 'haveri'),
          'ಕೊಪ್ಪಳ': ('ಕೊಪ್ಪಳ', 'koppal'), 'ಹೈದರಾಬಾದ್': ('ಹೈದರಾಬಾದ', 'hyderabad'), 'ಮೂಡುಬಿದಿರೆ': ('ಮೂಡುಬಿದಿರೆ ಮೂಡಬಿದ್ರೆ', 'moodbidri'),
          'ಹಂಪಿ': ('ಹಂಪಿ', 'hampi'), 'ಶೃಂಗೇರಿ': ('ಶೃಂಗೇರಿ', 'sringeri'), 'ಸಾಗರ': ('ಸಾಗರ', 'sagar')}
PLACE_RE = [(k, re.compile('(?:' + '|'.join(map(re.escape, v[0].split())) + ')')) for k, v in PLACES.items()]


def kn_letters(s):
    return len(KANNADA.findall(s))


def good(line, conf, min_conf=0.75):
    """A line worth reading: confident, with Kannada letters, not a row of ornaments read as marks."""
    s = line.strip()
    return conf >= min_conf and kn_letters(s) >= 2 and sum(ch in NOISE for ch in s) <= 0.5 * len(s)


def clean(s):
    s = re.sub(r'\s+', ' ', s).strip(' .,:;-—–|।॥\'"“”‘’()[]')
    return s


def page_lines(p):
    out = []
    for i, (l, c) in enumerate(zip(p.get('lines', []), p.get('conf', []))):
        b = p['boxes'][i] if i < len(p.get('boxes', [])) else [0, 0, 0, 0]
        out.append({'i': i, 'text': l.strip(), 'conf': c, 'h': max(1, b[3] - b[1]), 'good': good(l, c)})
    return out


def years_in(s):
    t = re.sub(r'\([^)]*\)', ' ', s) if kn_letters(s) > 3 else s  # (1911-93) after a name is a life, not the book's year
    t = t.translate(DIGITS)
    return [int(y) for y in re.findall(r'(?<!\d)(1[78]\d\d|19\d\d|20[0-2]\d)(?!\d)', t)]


def place_in(s):
    for k, r in PLACE_RE:
        if r.search(s):
            return k
    return None


def edition_in(s):
    if not re.search(EDNW, s):
        return None
    m = re.search(r'(\d{1,2})\s*(?:ನೆಯ|ನೇ|ನೆ)', s.translate(DIGITS))
    if m and 0 < int(m[1]) < 60:
        return int(m[1])
    for n, w in ORD:
        if re.search(w, s):
            return n
    return None


def after_label(s, words):
    """The text after a label such as 'ಲೇಖಕರು :', or before one such as '... ಇವರಿಂದ ರಚಿಸಲ್ಪಟ್ಟಿತು'."""
    m = re.search(f'(?:{words})', s)
    if not m:
        return None
    a, b = clean(s[m.end():]), clean(s[:m.start()])
    a = clean(re.sub(f'(?:{AUTH}|{EDIT}|{TRAN}|{PUBL}|ಮುದ್ರಕರು|ಮತ್ತು)', ' ', a))
    if kn_letters(a) >= 3:
        return clean(a)
    if kn_letters(b) >= 3:
        return clean(re.sub(f'(?:{AUTH}|{EDIT}|{TRAN})', '', b))
    return ''  # the label stands alone: the name is on the next line


def labelled(t, words):
    """A role or publisher label used as a label: opening the line, before a colon, closing the line ('ಚಿತ್ರಾ ರವಿ, ಸಂಪಾದಕಿ'),
    or, for 'by' words such as ಇವರಿಂದ, anywhere in a short line. A word inside a sentence is not a label."""
    t = t.strip()
    for m in re.finditer(f'(?:{words})', t):
        if m.start() == 0 or re.match(r'\s*[:\-–]', t[m.end():]) or not clean(t[m.end():]):
            return True
        if re.match(r'ಇವರಿಂದ|ಅವರಿಂದ|ವಿರಚಿತ|ರಚಿಸಲ್ಪಟ್ಟ|ಪ್ರಣೀತ', m[0]) and len(t.split()) <= 6:
            return True
    return False


def field(value, conf, leaf, line, how):
    return {'value': value, 'conf': round(conf, 2), 'leaf': leaf, 'line': line, 'how': how}


def read_book(d):
    """What a book's title and imprint pages say. d: one ID.json of the full read."""
    pages = d.get('pages', [])
    n = len(pages)
    lines = {p['leaf']: page_lines(p) for p in pages if 'lines' in p}
    body = sorted(l['h'] for leaf, ls in lines.items() if FRONT <= leaf < FRONT + 40 for l in ls if l['good'])
    if len(body) < 10:
        body = sorted(l['h'] for ls in lines.values() for l in ls if l['good'])
    if not body:
        return {'identifier': d.get('identifier'), 'pages': n, 'fields': {}, 'note': 'no readable lines'}
    bh = body[len(body) // 2]
    front = [leaf for leaf in sorted(lines) if leaf < FRONT]
    back = [leaf for leaf in sorted(lines) if leaf >= max(FRONT, n - BACK)]
    kw = f'{PUBW}|{PRINT}|{AUTH}|{EDIT}|{TRAN}|{EDNW}|{YEARW}'

    def is_meta(t):
        return re.search(kw, t) or place_in(t) or years_in(t)

    def titlelike(t):  # words, not a row of single letters (an alphabet chart) or a whole sentence
        w = t.split()
        return (not is_meta(t) and kn_letters(t) >= 3 and len(w) <= 10 and kn_letters(t) / len(w) >= 2.5
                and not re.search(HEADING, t) and not re.search(SENTENCE, t.strip(' .?!')))

    # the title page: few lines, one of them much taller than the body text, and that line not a publisher or a place
    best, tp = 0, None
    for leaf in front:
        g = [l for l in lines[leaf] if l['good']]
        if not 1 <= len(g) <= 18:
            continue
        cand = [l for l in g if titlelike(l['text'])]
        if not cand:
            continue
        r = max(l['h'] for l in cand) / bh
        hint = any(is_meta(l['text']) for l in g)
        s = r - 0.03 * len(g) + (0.3 if hint else 0) - 0.02 * leaf
        if r >= 1.3 and s > best:
            best, tp = s, leaf
    f, years = {}, []
    if tp is not None:
        g = [l for l in lines[tp] if l['good']]
        top = max((l for l in g if titlelike(l['text'])), key=lambda l: l['h'])
        k = g.index(top)
        parts = [top]
        for j in (k - 1, k + 1, k + 2):  # a title set over two or three lines of the same large type
            if 0 <= j < len(g) and g[j]['h'] >= 0.75 * top['h'] and not is_meta(g[j]['text']) and abs(j - k) <= len(parts):
                parts.append(g[j])
        parts.sort(key=lambda l: l['i'])
        title = clean(' '.join(l['text'] for l in parts))
        conf = min(0.95, 0.55 + 0.15 * min(3, top['h'] / bh - 1)) * sum(l['conf'] for l in parts) / len(parts)
        f['title'] = field(title, conf, tp, top['i'], f'tallest line on the title page ({top["h"] / bh:.1f}x body text)')

    # pages to read for the rest, nearest first: the title page, the pages after it (imprint), the other front pages, the last pages
    order = ([tp] if tp is not None else []) + [x for x in front if tp is not None and tp < x <= tp + 2] + \
            [x for x in front if x != tp and not (tp is not None and tp < x <= tp + 2)] + back
    title_i = f['title']['line'] if 'title' in f else -1
    def front_matter(leaf):  # title, imprint and contents pages: few, short lines; prefaces and text pages are skipped
        g = [l for l in lines[leaf] if l['good']]
        w = sorted(len(l['text'].split()) for l in g)
        return bool(g) and len(g) <= 40 and w[len(w) // 2] <= 5

    order = [x for x in order if x == tp or front_matter(x)]
    for leaf in order:
        g = [l for l in lines[leaf] if l['good'] and len(l['text'].split()) <= 10]
        near = 1.0 if leaf == tp else 0.9 if tp is not None and tp < leaf <= tp + 2 else 0.7
        for j, l in enumerate(g):
            t = l['text']
            for name, words in (('editor', EDIT), ('translator', TRAN), ('author', AUTH)):
                if name in f or not labelled(t, words):
                    continue
                v = after_label(t, words)
                if v == '' and j + 1 < len(g) and not is_meta(g[j + 1]['text']):
                    v, l2 = clean(g[j + 1]['text']), g[j + 1]
                else:
                    l2 = l
                if v and kn_letters(v) >= 3 and len(v.split()) <= 8:
                    f[name] = field(v, 0.9 * near * l2['conf'], leaf, l2['i'], f'line labelled "{re.search(words, t)[0]}"')
                break
            if 'publisher' not in f and labelled(t, PUBL):
                v = after_label(t, PUBL)
                v = v if v else (clean(g[j + 1]['text']) if v == '' and j + 1 < len(g) else None)
                if v and kn_letters(v) >= 3:
                    f['publisher'] = field(v, 0.9 * near * l['conf'], leaf, l['i'], 'line labelled publisher')
            if 'printer' not in f and re.search(PRINT, t) and not years_in(t):
                v = clean(re.sub(r'^.*?(?:ಮುದ್ರಕರು|ಮುದ್ರಿಸಿದವರು|ಮುದ್ರಣ)\s*[:-]?', '', t))
                if kn_letters(v) >= 3:
                    f['printer'] = field(v, 0.8 * near * l['conf'], leaf, l['i'], 'printer line')
            ed = edition_in(t)
            for y in years_in(t):
                if re.search(NOTYEAR, t):
                    continue
                how = 'edition' if re.search(EDNW, t) else 'year word' if re.search(YEARW, t) else 'bare' if len(t.split()) <= 6 and near >= 0.9 else None
                if how:
                    years.append({'year': y, 'how': how, 'edition': ed, 'leaf': leaf, 'line': l['i'], 'conf': l['conf'], 'near': near})
            if ed and 'edition' not in f:
                f['edition'] = field(ed, 0.8 * near * l['conf'], leaf, l['i'], 'edition line')
            elif ed and ed > f['edition']['value'] and leaf == f['edition']['leaf']:
                f['edition'] = field(ed, 0.8 * near * l['conf'], leaf, l['i'], 'latest edition listed')

    # publisher from the title page when no line is labelled: a line with a publisher's word, as printed at its foot
    if 'publisher' not in f:
        for leaf in order[:3]:
            for l in lines[leaf]:
                t = l['text']
                if l['good'] and re.search(PUBW, t) and not re.search(PRINT + '|' + EDNW, t) and l['i'] != title_i and kn_letters(t) >= 4 \
                        and len(t.split()) <= 8:
                    near = 1.0 if leaf == tp else 0.8
                    f['publisher'] = field(clean(t), 0.75 * near * l['conf'], leaf, l['i'], "line with a publisher's word")
                    break
            if 'publisher' in f:
                break
    # author when no line is labelled: a short line under the title on the title page (or the next two pages), above the publisher
    if not ({'author', 'editor'} & set(f)) and tp is not None:
        for leaf in [x for x in order if tp <= x <= tp + 2]:
            for l in lines[leaf]:
                t = l['text']
                if leaf == tp and l['i'] <= title_i:
                    continue
                if 'publisher' in f and leaf == f['publisher']['leaf'] and l['i'] >= f['publisher']['line']:
                    break
                words = t.split()
                if l['good'] and 1 <= len(words) <= 4 and not is_meta(t) and kn_letters(t) >= 3 and l['h'] >= 0.8 * bh \
                        and ('title' not in f or t not in f['title']['value']):
                    initials = bool(re.search(r'(?<!\S)[\u0C95-\u0CB9][\u0CBE-\u0CCC]?\s*\.', t))
                    f['author'] = field(clean(t), (0.7 if initials else 0.55) * l['conf'], leaf, l['i'],
                                        'short line under the title' + (' with initials' if initials else ''))
                    break
            if 'author' in f:
                break
    # place: in the publisher's line or the two after it, else anywhere on the title page, else the imprint page
    spots = []
    if 'publisher' in f:
        pl = lines[f['publisher']['leaf']]
        i = next(k for k, l in enumerate(pl) if l['i'] == f['publisher']['line'])
        spots += [(f['publisher']['leaf'], l, 0.9) for l in pl[i:i + 3]]
    spots += [(leaf, l, 0.75 if leaf == tp else 0.6) for leaf in order[:3] for l in lines[leaf]]
    for leaf, l, w in spots:
        p = place_in(l['text'])
        if p and l['good']:
            f['place'] = field(p, w * l['conf'], leaf, l['i'], 'place name in the imprint'); break
    # year: the latest printing listed in an edition line, else a line with a year word, else a bare year on the title or imprint page
    for how, w in (('edition', 0.9), ('year word', 0.75), ('bare', 0.6)):
        ys = [y for y in years if y['how'] == how]
        if ys:
            y = max(ys, key=lambda y: (y['year'], y['conf']))
            f['year'] = field(y['year'], w * y['near'] * y['conf'], y['leaf'], y['line'], f'year in {how} line' if how != 'bare' else 'year standing alone')
            if how == 'edition' and len({y['year'] for y in ys}) > 1:
                first = min(ys, key=lambda y: y['year'])
                f['first_year'] = field(first['year'], w * first['near'] * first['conf'], first['leaf'], first['line'], 'earliest printing listed')
            break
    return {'identifier': d.get('identifier'), 'pages': n, 'title_leaf': tp, 'body_h': bh, 'fields': f,
            'years': sorted({y['year'] for y in years})}


def read_zip(path, name):
    """One found row per book in a batch zip (or folder) of the full read, as JSON lines."""
    if os.path.isdir(path):
        items = [(p, open(p, encoding='utf-8').read()) for p in sorted(glob.glob(os.path.join(path, '*.json'))) if not p.endswith('batch.json')]
    else:
        z = zipfile.ZipFile(path)
        items = [(n, z.read(n).decode('utf-8')) for n in sorted(z.namelist()) if n.endswith('.json') and not n.endswith('batch.json')]
    for n, raw in items:
        try:
            r = read_book(json.loads(raw))
        except Exception as e:  # one odd book should not lose the batch
            r = {'identifier': os.path.basename(n)[:-5], 'error': repr(e)[:200], 'fields': {}}
        r['zip'], r['v'] = name, READ_V
        yield r


# ---------------------------------------------------------------- comparing with the Archive's record
V = dict(zip('ಅಆಇಈಉಊಋಎಏಐಒಓಔ', 'a a i i u u ru e e ai o o au'.split()))
SIGN = dict(zip('ಾಿೀುೂೃೆೇೈೊೋೌ', 'a i i u u ru e e ai o o au'.split()))
C = dict(zip('ಕಖಗಘಙಚಛಜಝಞಟಠಡಢಣತಥದಧನಪಫಬಭಮಯರಱಲವಶಷಸಹಳೞ',
             'k k g g n ch ch j j n t t d d n t t d d n p p b b m y r r l v s s s h l l'.split()))
HONOUR = r'\b(?:sri|shri|sree|smt|srimati|dr|prof|pro|mr|mrs|ms|pandit|vidwan|vidvan|rao bahadur)\b'
KHONOUR = r'(?<!\S)(?:ಶ್ರೀಮತಿ|ಶ್ರೀಮಾನ್|ಶ್ರೀ|ಡಾ|ಪ್ರೊ|ವಿದ್ವಾನ್|ಪಂಡಿತ)(?=[\s.।]|$)\.?'  # whole words: ಶ್ರೀರಂಗ keeps its ಶ್ರೀ
# Kannada spellings of Latin initials (ಎಚ್. ವಿ.), dropped like Latin initials
KINITIAL = r'(?<!\S)(?:[\u0C80-\u0CFF]{1,3}\s*\.|ಎಚ್|ಎಂ|ಎಸ್|ಎಲ್|ಎನ್|ಎಫ್|ಆರ್|ಡಿ|ಟಿ|ಕೆ|ವಿ|ಬಿ|ಸಿ|ಜಿ|ಪಿ|ಎ|ಇ|ಐ|ಒ|ಯು|ಜೆ|ಡಬ್ಲ್ಯು|ಕ್ಯೂ|ವೈ|ಝಡ್|ಎಕ್ಸ್)(?=[\s.]|$)'
# names the Archive keeps in contributor for whoever scanned or gave the book, not an editor or translator
SCANNERS = r'servants\s*of\s*knowledge|servantsofknowledge|sanchaya|national law school|jaigyan|digital library|internet archive|university|library|ಸಂಚಯ'
MISSING = {'', 'unknown', 'na', 'n/a', 'not available', 'none', 'nil', '-', 'unk', 'notavailable', 'anonymous', 'various'}


def roman(s):
    """A rough Latin key for a Kannada string, so 'ನಾರಾಯಣರಾವ್' and 'Narayana Rao' can be compared."""
    out, i = [], 0
    s = unicodedata.normalize('NFC', s)
    while i < len(s):
        ch = s[i]
        if ch in C:
            out.append(C[ch])
            nx = s[i + 1] if i + 1 < len(s) else ''
            if nx == '್':
                i += 1
            elif nx in SIGN:
                out.append(SIGN[nx]); i += 1
            else:
                out.append('a')
        elif ch in V:
            out.append(V[ch])
        elif ch in SIGN:
            out.append(SIGN[ch])
        elif ch in 'ಂ':
            out.append('n')
        elif ch in 'ಃ':
            out.append('h')
        else:
            out.append(ch)
        i += 1
    return ''.join(out)


def key(s):
    """Compare key: Latin letters, honorifics and initials dropped, spellings that vary between writers folded."""
    s = re.sub(KINITIAL, ' ', re.sub(KHONOUR, ' ', str(s)))
    s = roman(s).lower().translate(DIGITS)
    s = re.sub(HONOUR, ' ', s)
    s = re.sub(r'[^a-z0-9 ]+', ' ', s)
    words = [w for w in s.split() if len(w) > 2 or w.isdigit()]  # initials are spelt too many ways to compare
    s = ''.join(sorted(words))
    for a, b in (('aa', 'a'), ('ee', 'i'), ('oo', 'u'), ('w', 'v'), ('sh', 's'), ('th', 't'), ('dh', 'd'), ('ph', 'p'),
                 ('bh', 'b'), ('kh', 'k'), ('gh', 'g'), ('ch', 'c'), ('z', 'j'), ('y', 'i')):
        s = s.replace(a, b)
    s = re.sub(r'(.)\1+', r'\1', s)
    return re.sub(r'a(?=[^aeiou]|$)', '', s)  # final and short inner a's come and go between spellings


def words(s):
    return [key(w) for w in re.split(r'[\s,.;:()\-—–]+', str(s)) if len(key(w)) >= 3]


def skeleton(k):
    return re.sub(r'[aeiou]', '', k)  # the OCR swaps vowel signs far more often than letters


def wsim(a, b):
    return max(difflib.SequenceMatcher(None, a, b).ratio(), difflib.SequenceMatcher(None, skeleton(a), skeleton(b)).ratio())


def similar(a, b):
    ka, kb = key(a), key(b)
    if not ka or not kb:
        return 0.0
    if ka in kb or kb in ka:
        return max(0.8, min(len(ka), len(kb)) / max(len(ka), len(kb)))
    whole = difflib.SequenceMatcher(None, ka, kb).ratio()
    # a garbled or partial reading of the same name: most of the shorter side's words have a close word on the other side
    wa, wb = words(a), words(b)
    if len(wa) > len(wb):
        wa, wb = wb, wa
    if not wa or not wb:
        return whole
    hit = sum(max(wsim(x, y) for y in wb) >= 0.75 for x in wa)
    part = hit / len(wa) if hit >= min(2, len(wa)) and sum(map(len, wa)) >= 6 else 0.0
    return max(whole, 0.85 * part)


def archive_value(m, fld):
    if fld == 'title':
        return m['title']
    if fld in ('author', 'editor', 'translator'):
        contrib = '' if re.search(SCANNERS, m['contributor'].lower()) else m['contributor']
        return m['creator'] if fld == 'author' else ' ; '.join(x for x in (contrib, m['creator']) if x.strip())
    if fld == 'year':
        return m['year'] or m['date']
    if fld in ('publisher', 'place', 'printer'):
        return m['publisher']
    return ''


def compare(fld, ours, m, found):
    """'missing' (the record has nothing), 'agrees' or 'differs'."""
    theirs = archive_value(m, fld).strip()
    if theirs.lower().strip(' .') in MISSING or fld == 'edition':
        return 'missing', theirs
    if fld == 'year':
        ys = set(years_in(theirs))
        if not ys:
            return 'missing', theirs
        return ('agrees' if ys & (set(found.get('years', [])) | {ours}) else 'differs'), theirs
    if fld == 'place':
        p = place_in(theirs) or next((k for k, v in PLACES.items() if re.search(r'\b(?:' + v[1].replace(' ', '|') + r')\b', theirs.lower())), None)
        return ('missing' if not p else 'agrees' if p == ours else 'differs'), theirs
    parts = [t for t in re.split(r'\s*;\s*', theirs) if t]
    s = max(similar(ours, t) for t in parts)
    if fld in ('editor', 'translator') and s < 0.7:
        return 'missing', theirs  # the record has no place for an editor or translator but contributor, so it is an addition
    return ('agrees' if s >= 0.7 else 'differs'), theirs


# newspapers, magazines, gazettes and debates: issues with a masthead, not a title page, so the reader is not run on them
SERIAL = (r'news\s*paper|patri(?:k|c)e|sanchike|samchike|rajyapat|gazette|magazine|journal|bulletin|weekly|monthly|'
          r'vidhana\s*mandala|proceedings|debates|ಪತ್ರಿಕೆ|ಸಂಚಿಕೆ|ರಾಜ್ಯಪತ್ರ|ವಿಧಾನಮಂಡಲ|ವಿಧಾನ ಮಂಡಲ|ವಿಧಾನಸಭೆ|ವಿಧಾನ ಪರಿಷತ್|ಮಾಸಿಕ|'
          r'ವಾರಪತ್ರಿಕೆ|ದಿನಪತ್ರಿಕೆ|ನಡಾವಳಿ')


def is_serial(m):
    return bool(re.search(SERIAL, ' '.join((m['title'], m['identifier'], m['creator'], m.get('volume', ''))).lower()))


def load_meta(path):
    return {r['identifier']: r for r in csv.DictReader(open(path, encoding='utf-8'))}


CHECK_CONF = {'title': 0.7, 'author': 0.7, 'publisher': 0.7}  # the record is mostly right there: question it only when sure


def readable(v, words):
    """Share of the Kannada words that are in the word lists (or a list word with an ending): garbled readings score low."""
    ws = [w for w in v.split() if kn_letters(w) >= 2]
    if not ws or words is None:
        return 1.0
    import lexicon
    return sum(lexicon.found(w, words) for w in ws) / len(ws)


BOARD = r'ಮಂಡಳಿ|ಮಂಡಲಿ|ಸಮಿತಿ|ಸದಸ್ಯ|ಸದಸ್ಕ|ಕಾರ್ಯನಿರ್ವಾಹಕ|ನಿರ್ದೇಶಕರು|ಕೃತಿಗಳು|ಮಾತು'
CASE = r'(?:ಗೆ|ಕ್ಕೆ|ಗಾಗಿ|ಗಳಿಗೆ|ಗಳನ್ನು|ನ್ನು|ವುದು|ಸಿದ|ಸಿದ್ದ|ಸುವ|ಲ್ಲಿ|ಯಿಂದ|ದಿಂದ)$'


def namelike(fld, v):
    """A name, not a heading ('ಸಂಪಾದಕ ಮಂಡಳಿ'), a sentence or a piece of one ('ಗಳ ಸಮೀಕ್ಷೆ')."""
    if fld not in ('author', 'editor', 'translator', 'publisher'):
        return True
    w = v.split()
    if not w or len(w) > (8 if fld == 'publisher' else 5) or re.search(SENTENCE, v.strip(' .')):
        return False
    if any(re.search(CASE, x.strip(' .,')) for x in w) or re.match(r'[\u0CBE-\u0CCD\u0C82\u0C83]', v) or w[0] in ('ಗಳ', 'ಗಳು', 'ಯ', 'ದ', 'ನ', 'ರ', 'ಳ'):
        return False
    if fld == 'publisher':
        rest = re.sub(PUBL + '|' + PRINT + '|' + EDNW + r'|ಪ್ರಕಾಶಕ\S*|ಪ್ರಕಟನೆ\S*|ಹಕ್ಕು\S*|ಎಲ್ಲ|ಮತ್ತು', ' ', v)
        return bool(re.search(PUBW + '|ಸರ್ಕಾರ', v)) and kn_letters(rest) >= 4  # names a publishing body, not just a label
    return not re.search(BOARD + r'|ಪ್ರಧಾನ|ಪ್ರಾಯೋಜಕ|ಪ್ರಕಾಶಕ|ಪ್ರಕೌಶಕ|ಮುದ್ರಣ|ಶೂನ್ಯ|ಮತ್ತು$', v)


def one_word_dictionary(v, words):
    """A one-word 'name' that is an ordinary dictionary word (ಪ್ರಧಾನ, ಮೂಲ) is a stray label, not a person."""
    w = v.split()
    if len(w) != 1 or words is None:
        return False
    import lexicon
    return lexicon.norm(lexicon.clean(w[0])) in words


def suggest(meta_csv, found_paths, out, review, min_conf=0.55):
    import lexicon
    lex = lexicon.load()
    metas = load_meta(meta_csv)
    found = {}
    for p in found_paths:
        rows = read_zip(p, os.path.basename(p)) if p.endswith('.zip') or os.path.isdir(p) else map(json.loads, open(p, encoding='utf-8'))
        for r in rows:
            found[r['identifier']] = r  # a later read of a book (a whole batch after a part batch) replaces the earlier one
    os.makedirs(out, exist_ok=True)
    flds = ['title', 'author', 'editor', 'translator', 'publisher', 'place', 'year', 'edition', 'printer']
    stats = {k: {'read': 0, 'archive_has': 0, 'both': 0, 'agrees': 0, 'can_fill': 0, 'kept_both': 0, 'kept_agrees': 0} for k in flds}
    sugg, books, serials = [], 0, 0
    for ident, r in sorted(found.items()):
        m = metas.get(ident)
        if not m:
            continue
        if is_serial(m):
            serials += 1
            continue
        books += 1
        for k in flds:
            v = r['fields'].get(k)
            theirs = archive_value(m, k).strip()
            has = theirs.lower().strip(' .') not in MISSING and k != 'edition' and (k != 'year' or years_in(theirs))
            stats[k]['archive_has'] += bool(has)
            if not v:
                continue
            stats[k]['read'] += 1
            status, theirs = compare(k, v['value'], m, r)
            if status != 'missing':
                stats[k]['both'] += 1; stats[k]['agrees'] += status == 'agrees'
            elif v['conf'] >= min_conf:
                stats[k]['can_fill'] += 1
            passes = v['conf'] >= min_conf
            if k in ('title', 'author', 'editor', 'translator', 'publisher') and readable(v['value'], lex) < 0.5:
                passes = False  # most of its words are in no word list: a misread line, not a name
            if not namelike(k, v['value']) or (k in ('author', 'editor', 'translator') and one_word_dictionary(v['value'], lex)):
                passes = False
            if passes and status != 'missing':  # agreement of the readings that pass the checks: the reader's useful accuracy
                stats[k]['kept_both'] += 1; stats[k]['kept_agrees'] += status == 'agrees'
            sure = passes and v['conf'] >= (CHECK_CONF.get(k, min_conf) if status == 'differs' else min_conf)
            if status != 'agrees' and sure and k != 'printer':
                sugg.append({'identifier': ident, 'field': k, 'archive': theirs, 'suggested': v['value'], 'conf': v['conf'],
                             'kind': 'fill' if status == 'missing' else 'check', 'leaf': v['leaf'], 'how': v['how'],
                             'page': f'https://archive.org/details/{ident}/page/n{v["leaf"]}'})
    for s in stats.values():
        s['agreement'] = round(s['agrees'] / s['both'], 3) if s['both'] else None
        s['kept_agreement'] = round(s['kept_agrees'] / s['kept_both'], 3) if s['kept_both'] else None
    rnd = random.Random(20261228)
    with_title = sorted(i for i, r in found.items() if 'title' in r['fields'] and i in metas and not is_serial(metas[i]))
    sample = rnd.sample(with_title, min(25, len(with_title)))
    score = {'books': books, 'serials': serials, 'suggestions': len(sugg), 'fill': sum(s['kind'] == 'fill' for s in sugg),
             'check': sum(s['kind'] == 'check' for s in sugg), 'fields': stats, 'sample': sample}
    json.dump(score, open(os.path.join(out, 'score.json'), 'w'), indent=1, ensure_ascii=False)
    with open(os.path.join(out, 'suggestions.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, ['identifier', 'field', 'kind', 'archive', 'suggested', 'conf', 'leaf', 'how', 'page'])
        w.writeheader(); w.writerows(sugg)
    with open(os.path.join(out, 'sample.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['identifier', 'field', 'archive', 'read from the title page', 'conf', 'page', 'right? (yes/no/partly)'])
        for i in sample:
            for k in flds:
                v = found[i]['fields'].get(k)
                if v:
                    w.writerow([i, k, archive_value(metas[i], k), v['value'], v['conf'], f'https://archive.org/details/{i}/page/n{v["leaf"]}', ''])
    if review:
        os.makedirs(os.path.dirname(review), exist_ok=True)
        keys = ['identifier', 'field', 'kind', 'archive', 'suggested', 'conf', 'leaf']
        json.dump({'score': score, 'titles': {i: metas[i]['title'] for i in {s['identifier'] for s in sugg} | set(sample)},
                   'sample': {i: {k: [v['value'], v['conf'], v['leaf']] for k, v in found[i]['fields'].items()} for i in sample},
                   'sample_archive': {i: {k: archive_value(metas[i], k) for k in found[i]['fields']} for i in sample},
                   'keys': keys, 'rows': [[s[k] for k in keys] for s in sugg]},
                  open(review, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print(f'{books} books read ({serials} newspaper, magazine, gazette or debate issues left out); {len(sugg)} suggestions ({score["fill"]} to fill an empty field, {score["check"]} that differ from the record)')
    print('field | we read | Archive has | both | agree | both, after checks | agree, after checks')
    for k, s in stats.items():
        print(f'{k} | {s["read"]} | {s["archive_has"]} | {s["both"]} | {s["agreement"]} | {s["kept_both"]} | {s["kept_agreement"]}')


# ---------------------------------------------------------------- self-check
def test():
    def page(leaf, rows):  # rows: (text, height)
        y, boxes = 0, []
        for _, h in rows:
            boxes.append([100, y, 1000, y + h]); y += h + 20
        return {'leaf': leaf, 'lines': [t for t, _ in rows], 'conf': [0.95] * len(rows), 'boxes': boxes}
    body = [('ಇದು ಪುಸ್ತಕದ ಒಳಗಿನ ಒಂದು ಸಾಲು ಮಾತ್ರ', 100)] * 20
    d = {'identifier': 't', 'pages': [page(0, [('॥ । ॥', 40)]),
                                      page(3, [('ಕಾವ್ಯಾಕ್ಷಿ', 220), ('ಚೆನ್ನವೀರ ಕಣವಿ', 130), ('ತಳುಕಿನ ವೆಂಕಣ್ಣಯ್ಯ ಸ್ಮಾರಕ ಗ್ರಂಥಮಾಲೆ', 150),
                                               ('ಗೋಕುಲಂ ಮೂರನೆಯ ಹಂತ, ಮೈಸೂರು - ೨', 100)]),
                                      page(4, [('ಮೊದಲನೇ ಮುದ್ರಣ : ೧೯೪೯', 90), ('ಎರಡನೆಯ ಮುದ್ರಣ : 2009', 90),
                                               ('ಮುದ್ರಣ : ಗುಡ್ಟಚ್ ಪ್ರಿಂಟರ್ಸ್, ಮೈಸೂರು', 80), ('ಸ್ಥಾಪನೆ ೧೯೭೫', 80)])] +
                                     [page(k, body) for k in range(14, 40)]}
    f = read_book(d)['fields']
    v = {k: x['value'] for k, x in f.items()}
    assert v['title'] == 'ಕಾವ್ಯಾಕ್ಷಿ', v
    assert v['author'] == 'ಚೆನ್ನವೀರ ಕಣವಿ', v
    assert v['publisher'] == 'ತಳುಕಿನ ವೆಂಕಣ್ಣಯ್ಯ ಸ್ಮಾರಕ ಗ್ರಂಥಮಾಲೆ', v
    assert v['place'] == 'ಮೈಸೂರು' and v['year'] == 2009 and v['first_year'] == 1949 and v['edition'] == 2, v
    assert 'ಗುಡ್ಟಚ್' in v['printer'], v
    assert labelled('ಚಿತ್ರಾ ರವಿ, ಸಂಪಾದಕಿ', EDIT) and labelled('ಲೇಖಕರು: ಕುವೆಂಪು', AUTH)
    assert not labelled('ಈ ಲೇಖಕರು ಬರೆದ ಪುಸ್ತಕಗಳು ಹಲವು ಇವೆ', AUTH)
    assert after_label('ಲೇಖಕರು : ಜಿ. ಟಿ. ನಾರಾಯಣರಾವ್', AUTH) == 'ಜಿ. ಟಿ. ನಾರಾಯಣರಾವ್'
    assert after_label('ಚ. ವಾಸುದೇವಯ್ಯ ಇವರಿಂದ ರಚಿಸಲ್ಪಟ್ಟಿತು', AUTH).startswith('ಚ. ವಾಸುದೇವಯ್ಯ')
    assert similar('ಜಿ. ಟಿ. ನಾರಾಯಣರಾವ್', 'Narayana Rao, G. T.') >= 0.7
    assert similar('ಚೆನ್ನವೀರ ಕಣವಿ', 'Kanavi, Chennaveera') >= 0.7
    assert similar('ಚೆನ್ನವೀರ ಕಣವಿ', 'Kuvempu') < 0.7
    m = {'title': 'Kavyakshi', 'creator': 'Unknown', 'contributor': '', 'publisher': 'Mysore', 'year': '', 'date': '2009'}
    assert compare('author', 'ಚೆನ್ನವೀರ ಕಣವಿ', m, {})[0] == 'missing'
    assert compare('year', 2009, m, {'years': [1949, 2009]})[0] == 'agrees'
    assert compare('place', 'ಮೈಸೂರು', m, {})[0] == 'agrees'
    assert compare('title', 'ಕಾವ್ಯಾಕ್ಷಿ', m, {})[0] == 'agrees'
    print('catalogue self-check passed')


def main():
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('meta'); p.add_argument('out')
    p = sub.add_parser('read'); p.add_argument('zip'); p.add_argument('--name')
    p = sub.add_parser('suggest'); p.add_argument('meta'); p.add_argument('found', nargs='+')
    p.add_argument('--out', default='catalogue'); p.add_argument('--review'); p.add_argument('--min-conf', type=float, default=0.55)
    sub.add_parser('test')
    a = ap.parse_args()
    if a.cmd == 'meta':
        meta(a.out)
    elif a.cmd == 'read':
        for r in read_zip(a.zip, a.name or os.path.basename(a.zip)):
            print(json.dumps(r, ensure_ascii=False))
    elif a.cmd == 'suggest':
        suggest(a.meta, a.found, a.out, a.review, a.min_conf)
    else:
        test()


if __name__ == '__main__':
    main()
