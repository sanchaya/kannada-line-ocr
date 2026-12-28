"""Turn corrections downloaded from the test page into training lines: a folder of PNG line images and lines.tsv
(file<TAB>text). train.py mixes these real lines in with --real (train.sh does it when real/lines.tsv exists).

python corrections.py page1-corrections.json page2-corrections.json --out real
python corrections.py --pages DATA PAGES.txt --out real   lines of scanned pages with line boxes (MILE-IISc XML)
A line already in the folder (same image) is replaced by the newer text; lines with characters outside the model's
character set are skipped and counted.
"""
import argparse, base64, hashlib, json, os
import synth


def corrected(paths):
    """(PNG bytes or None, text) per line of corrections files from the test page."""
    for p in paths:
        d = json.load(open(p, encoding='utf-8'))
        assert d.get('format', '').startswith('kannada-line-ocr corrections'), f'{p} is not a corrections file'
        for line in d['lines']:
            head, b64 = line['image'].split(',', 1)
            yield (base64.b64decode(b64) if head == 'data:image/png;base64' else None), line['text']


def scanned(data, pages):
    """(PNG bytes, text) per ground-truth line of scanned pages in MILE-IISc's format (images/*.tif, groundtruth/*.xml)."""
    import io
    from evaluate import crops
    for _, text, img in crops(data, pages):
        buf = io.BytesIO(); img.save(buf, 'PNG')
        yield buf.getvalue(), text


def add(items, out):
    os.makedirs(out, exist_ok=True)
    tsv = os.path.join(out, 'lines.tsv')
    rows = dict(l.rstrip('\n').split('\t', 1) for l in open(tsv, encoding='utf-8')) if os.path.exists(tsv) else {}
    cs, added, skipped = set(synth.charset()), 0, 0
    for png, text in items:
        text = synth.norm(text).strip()
        if not text or png is None or any(c not in cs for c in text):
            skipped += 1; continue
        name = hashlib.sha1(png).hexdigest()[:16] + '.png'
        open(os.path.join(out, name), 'wb').write(png)
        added += name not in rows
        rows[name] = text
    with open(tsv, 'w', encoding='utf-8') as f:
        f.writelines(f'{k}\t{v}\n' for k, v in sorted(rows.items()))
    return added, skipped, len(rows)


def load(folder):
    """[(grey image array, text)] from a corrections folder."""
    import numpy as np
    from PIL import Image
    return [(np.array(Image.open(os.path.join(folder, k)).convert('L')), v)
            for k, v in (l.rstrip('\n').split('\t', 1) for l in open(os.path.join(folder, 'lines.tsv'), encoding='utf-8'))]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='*')
    ap.add_argument('--out', default='real')
    ap.add_argument('--pages', nargs=2, metavar=('DATA', 'PAGES'), help='scanned pages with line boxes: their folder and a file listing the pages')
    a = ap.parse_args()
    if a.pages:
        added, skipped, total = add(scanned(a.pages[0], open(a.pages[1]).read().split()), a.out)
        print(f'{added} new lines, {skipped} skipped, {total} in {a.out}/lines.tsv')
    elif not a.files:  # self-check on a made-up file
        import io, tempfile
        from PIL import Image
        buf = io.BytesIO(); Image.new('L', (60, 20), 255).save(buf, 'PNG')
        img = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
        with tempfile.TemporaryDirectory() as t:
            j = os.path.join(t, 'c.json')
            json.dump({'format': 'kannada-line-ocr corrections 1', 'lines': [{'text': 'ಕನ್ನಡ', 'image': img}, {'text': '中', 'image': img}]}, open(j, 'w'))
            assert add(corrected([j]), os.path.join(t, 'r')) == (1, 1, 1) and load(os.path.join(t, 'r'))[0][1] == 'ಕನ್ನಡ'
        print('self-check ok')
    else:
        added, skipped, total = add(corrected(a.files), a.out)
        print(f'{added} new lines, {skipped} skipped, {total} in {a.out}/lines.tsv')
