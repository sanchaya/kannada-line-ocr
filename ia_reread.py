"""Re-read sample pages of Internet Archive books with our model and Tesseract, beside the Archive's own OCR.

.venv/bin/python ia_reread.py --ckpt seeds/lstm-r2r3.pt --pages 8 --out out/ia ID [ID ...]
For each book: page images from its JP2 zip, the Archive's text for the same pages from its hOCR (if it has one),
our reading (line boxes, text, confidence) and Tesseract's (best kan). Writes out/ia/ID.json, a JPEG of each page read,
and out/ia/summary.json. Nothing is sent to the Archive. Measures need no ground truth: how far apart the readings
are, our confidence, and the share of Kannada words found in the word lists (docs/words).
"""
import argparse, html.parser, io, json, os, re, subprocess, tempfile, time, urllib.parse
import numpy as np
import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein
import lm, lexicon, read_page, synth
from train import load, device, decode
from ia_books import fetch
import layout

layout.use()  # columns and tightly set lines (layout.py)


class Hocr(html.parser.HTMLParser):
    """pages: for each ocr_page, its lines as text."""
    def __init__(self):
        super().__init__(); self.pages, self.stack, self.word = [], [], None

    def handle_starttag(self, tag, attrs):
        cls = dict(attrs).get('class', ''); self.stack.append(cls)
        if cls == 'ocr_page': self.pages.append([])
        elif cls == 'ocr_line' and self.pages: self.pages[-1].append([])
        elif cls == 'ocrx_word': self.word = ''

    def handle_endtag(self, tag):
        cls = self.stack.pop() if self.stack else ''
        if cls == 'ocrx_word' and self.word is not None:
            if self.pages and self.pages[-1] and self.word.strip(): self.pages[-1][-1].append(self.word.strip())
            self.word = None

    def handle_data(self, data):
        if self.word is not None: self.word += data


def flat(lines):
    return re.sub(r'\s+', ' ', ' '.join(lines)).strip()


def apart(a, b):
    """Character distance between two readings, as a share of the longer one (0 same, 1 nothing alike)."""
    a, b = flat(a), flat(b)
    return round(Levenshtein.distance(a, b) / max(len(a), len(b), 1), 4)


def words_found(lines, words):
    ws = [ok for l in lines for _, ok in lexicon.check(l, words)]
    return (round(sum(ws) / len(ws), 4) if ws else None), len(ws)


CONF = []


def read_with_conf(model, x, chars, letters=None):
    """lm.read, also keeping the line's confidence: the mean probability of the letters it chose."""
    out = model(x).float().cpu()
    p = out[0].softmax(-1)
    best = p.max(-1)
    keep = best.indices != 0
    CONF.append(float(best.values[keep].mean()) if keep.any() else 0.0)
    text = decode(out, chars)[0] if letters is None else lm.beam(p.numpy(), chars, letters)
    READ.append(text)
    return text


READ = []  # the text of each line read, beside CONF


def conf_of(lines):
    """The confidence of each of read_page's lines: it drops a page number line first or last, so match by text."""
    out, j = [], 0
    for line in lines:
        while j < len(READ) and READ[j] != line:
            j += 1
        out.append(CONF[j] if j < len(READ) else 0.0); j += 1
    return out


def tesseract(img_path):
    """Tesseract's lines: [(text, (left, top, right, bottom))] in its reading order."""
    # TSV by setting: the "tsv" config file isn't in our tessdata dir
    r = subprocess.run(['tesseract', img_path, '-', '-l', 'kan', '--tessdata-dir', 'data/tessdata',
                        '-c', 'tessedit_create_txt=0', '-c', 'tessedit_create_tsv=1'], capture_output=True, text=True,
                       env={**os.environ, 'OMP_THREAD_LIMIT': '1'})
    lines, words = {}, {}
    for row in r.stdout.splitlines()[1:]:
        c = row.split('\t')
        if len(c) < 11 or not c[0].isdigit():
            continue
        c += [''] * (12 - len(c))
        key, (l, t, w, h) = tuple(c[2:5]), map(int, c[6:10])
        if c[0] == '4':
            lines[key] = (l, t, l + w, t + h)
        elif c[0] == '5' and c[11].strip():
            words.setdefault(key, []).append(c[11].strip())
    return [(' '.join(words[k]), lines[k]) for k in lines if k in words]


def read_boxes(grey, boxes, model, chars, dev, letters):
    """Our reading of the given line boxes (Tesseract's layout), with confidences."""
    out = []
    CONF.clear()
    with torch.no_grad():
        for l, t, r, b in boxes:
            pad = max(2, (b - t) // 8)
            crop = grey[max(0, t - pad):b + pad, max(0, l - pad):r + pad]
            if crop.size == 0 or crop.shape[0] < 8:
                out.append(''); CONF.append(0.0); continue
            x = torch.from_numpy(synth.to_input(crop))[None, None].to(dev)
            out.append(lm.read(model, x, chars, letters))
    return out, list(CONF)


def book(ident, n_pages, model, chars, dev, letters, words, out):
    meta = json.loads(fetch(f'https://archive.org/metadata/{ident}'))
    files = [f['name'] for f in meta.get('files', [])]
    md = meta.get('metadata', {})
    zipname = next((f for f in files if f.endswith(('_jp2.zip', '_jp2.tar'))), None)
    if not zipname:
        return {'identifier': ident, 'skipped': 'no JP2 zip or tar; files: ' + ', '.join(f for f in files if 'jp2' in f.lower() or f.lower().endswith(('.pdf', '.tif', '.zip', '.tar')))[:300]}
    q = lambda s: urllib.parse.quote(s, safe='/')
    listing = fetch(f'https://archive.org/download/{ident}/{q(zipname)}/').decode('utf-8', 'replace')
    # members are linked as ..._jp2.zip/NAME_jp2%2FNAME_0001.jp2 (and again by a viewer link); keep each once
    members = sorted(set(urllib.parse.unquote(m) for m in re.findall(r'[\w.\-]+_jp2(?:/|%2F)[\w.\-]+\.jp2', listing)))
    hocr_name = next((f for f in files if f.endswith('_hocr.html')), None)
    old = None
    if hocr_name:
        p = Hocr(); p.feed(fetch(f'https://archive.org/download/{ident}/{q(hocr_name)}').decode('utf-8', 'replace'))
        old = [[' '.join(l) for l in pg if l] for pg in p.pages]
    total = len(members)
    # pages spread across the middle of the book, past the covers and front matter
    leaves = sorted(set(int(total * (0.1 + 0.8 * (k + 0.5) / n_pages)) for k in range(n_pages))) if total else []
    res = {'identifier': ident, 'title': str(md.get('title', ''))[:200], 'year': md.get('year') or md.get('date'),
           'licence': md.get('licenseurl', ''), 'rights': str(md.get('rights', ''))[:300], 'leaves': total,
           'old_ocr': 'hOCR' if old is not None else 'none', 'old_pages_match': old is not None and len(old) == total, 'pages': []}
    os.makedirs(out, exist_ok=True)
    for leaf in leaves:
        raw = fetch(f'https://archive.org/download/{ident}/{q(zipname)}/{q(members[leaf])}')
        img = Image.open(io.BytesIO(raw)).convert('L')
        # shortcut: the line finder is tuned to ~300 dpi pages (MILE pages are ~1,300 px wide); a 6,600 px scan
        # breaks its skew search, so very wide scans are read at half size or less. Revisit with real 600 dpi tests.
        k = -(-img.width // 3500) if img.width > 4500 else 1
        grey = np.array(img if k == 1 else img.resize((img.width // k, img.height // k), Image.LANCZOS))
        CONF.clear(); READ.clear()
        t0 = time.time()
        with torch.no_grad():
            boxes, lines, deg = read_page.read_page(grey, model, chars, dev, letters, True)
        t_ours = time.time() - t0
        conf = conf_of(lines)
        jpg = os.path.join(out, f'{ident}_{leaf:04d}.jpg')
        small = img if img.width <= 2000 else img.resize((2000, round(img.height * 2000 / img.width)))
        small.save(jpg, quality=80)
        with tempfile.NamedTemporaryFile(suffix='.png') as tf:
            img.save(tf.name)
            t0 = time.time(); tl = tesseract(tf.name); t_tess = time.time() - t0
        tess, tboxes = [t for t, _ in tl], [b for _, b in tl]
        # our letters on Tesseract's lines: its layout splits columns that ours can miss
        t0 = time.time(); on_tess, conf_t = read_boxes(np.array(img), tboxes, model, chars, dev, letters); t_on = time.time() - t0
        page = {'leaf': leaf, 'size': [img.width, img.height], 'jpg_scale': small.width / img.width, 'skew': deg,
                'ours': lines, 'boxes': [[int(v * k) for v in b] for b in boxes], 'conf': [round(c, 4) for c in conf[:len(lines)]],
                'tesseract': tess, 'tesseract_boxes': [list(b) for b in tboxes],
                'ours_on_tesseract_lines': on_tess, 'conf_on_tesseract_lines': [round(c, 4) for c in conf_t],
                'layout': json.loads(json.dumps(layout.LAST, default=lambda v: v.item() if hasattr(v, 'item') else str(v))),
                'seconds': {'ours': round(t_ours, 2), 'tesseract': round(t_tess, 2), 'ours_on_tesseract_lines': round(t_on, 2)}}
        if old is not None and len(old) == total:
            page['old'] = old[leaf]
        page['apart'] = {'ours_tesseract': apart(lines, tess), 'mixed_tesseract': apart(on_tess, tess)}
        page['words_found'] = {'ours': words_found(lines, words), 'mixed': words_found(on_tess, words), 'tesseract': words_found(tess, words)}
        if 'old' in page:
            page['apart'].update(ours_old=apart(lines, page['old']), mixed_old=apart(on_tess, page['old']), tesseract_old=apart(tess, page['old']))
            page['words_found']['old'] = words_found(page['old'], words)
        res['pages'].append(page)
        print(f"{ident} leaf {leaf}: {len(lines)} lines ({len(tess)} Tesseract's), ours {t_ours:.1f}s, tesseract {t_tess:.1f}s, ours on its lines {t_on:.1f}s, words found "
              + ', '.join(f'{k} {v[0]}' for k, v in page['words_found'].items()), flush=True)
    json.dump(res, open(os.path.join(out, f'{ident}.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    return res


def summarise(books):
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 4) if xs else None
    rows = []
    for b in books:
        ps = b.get('pages', [])
        if not ps:
            rows.append({'identifier': b['identifier'], 'skipped': b.get('skipped', 'no pages')}); continue
        wf = lambda k: mean([p['words_found'][k][0] for p in ps if k in p['words_found']])
        rows.append({'identifier': b['identifier'], 'year': b.get('year'), 'title': b.get('title'), 'old_ocr': b['old_ocr'], 'pages': len(ps),
                     'words_found': {k: wf(k) for k in ('ours', 'mixed', 'tesseract', 'old')},
                     'apart': {k: mean([p['apart'].get(k) for p in ps]) for k in ('ours_tesseract', 'mixed_tesseract', 'ours_old', 'mixed_old', 'tesseract_old')},
                     'confidence': mean([c for p in ps for c in p['conf']]), 'confidence_mixed': mean([c for p in ps for c in p['conf_on_tesseract_lines']]),
                     'seconds_per_page': {k: mean([p['seconds'][k] for p in ps]) for k in ('ours', 'tesseract', 'ours_on_tesseract_lines')}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ids', nargs='+')
    ap.add_argument('--ckpt', default='seeds/lstm-r2r3.pt')
    ap.add_argument('--pages', type=int, default=8)
    ap.add_argument('--out', default='out/ia')
    a = ap.parse_args()
    dev = device()
    model, ck = load(a.ckpt, dev)
    letters, words = lm.default(), lexicon.load()
    assert letters is not None and words, 'run setup.sh first (data/lm.json) and keep docs/words'
    lm.read = read_with_conf  # read_page calls lm.read for each line
    books = []
    for ident in a.ids:
        try:
            books.append(book(ident, a.pages, model, ck['chars'], dev, letters, words, a.out))
        except Exception as e:  # one bad item should not stop the batch
            print(f'{ident}: {e!r}', flush=True)
            books.append({'identifier': ident, 'skipped': repr(e)[:300]})
    json.dump({'ckpt': a.ckpt, 'books': summarise(books)}, open(os.path.join(a.out, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
