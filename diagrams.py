"""Draw the diagrams in docs/how/*.svg, used by docs/how.html and WRITEUP.md. python diagrams.py"""
import os
from html import escape

A, B, INK, MUTED, LINE, BG = '#ac317d', '#453493', '#222', '#666', '#e4e0ec', '#faf9fc'
FONT = 'font-family="Noto Sans, Noto Sans Kannada, system-ui, sans-serif"'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', 'how')


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" {FONT} role="img">'
            f'<title>{escape(title)}</title><defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{A}"/></marker></defs>'
            f'<rect width="{w}" height="{h}" fill="#fff"/>{body}</svg>')


def box(x, y, w, h, title, sub='', fill=BG, edge=A):
    lines = sub.split('\n') if sub else []
    t = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{LINE}"/>'
    t += f'<rect x="{x}" y="{y}" width="5" height="{h}" rx="2" fill="{edge}"/>'
    t += f'<text x="{x + 14}" y="{y + 22}" font-size="14" font-weight="600" fill="{INK}">{escape(title)}</text>'
    for i, l in enumerate(lines):
        t += f'<text x="{x + 14}" y="{y + 40 + 15 * i}" font-size="12" fill="{MUTED}">{escape(l)}</text>'
    return t


def arrow(x1, y1, x2, y2, label='', dash=False):
    t = f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{A}" stroke-width="2" fill="none" marker-end="url(#ar)"{" stroke-dasharray=\"5 4\"" if dash else ""}/>'
    if label:
        vert = abs(x2 - x1) < abs(y2 - y1)
        t += (f'<text x="{(x1 + x2) / 2 + (8 if vert else 0)}" y="{(y1 + y2) / 2 + (4 if vert else -6)}" font-size="12" '
              f'text-anchor="{"start" if vert else "middle"}" fill="{B}">{escape(label)}</text>')
    return t


def flow(steps, title, cols=3, bw=200, bh=72, gx=40, gy=34):
    """steps: (title, sub) in order, laid out left to right in rows of cols, snaking back."""
    rows = (len(steps) + cols - 1) // cols
    W, H = cols * bw + (cols - 1) * gx + 20, rows * bh + (rows - 1) * gy + 20
    pos, body = [], ''
    for i, (t, s) in enumerate(steps):
        r, c = divmod(i, cols)
        if r % 2: c = cols - 1 - c
        x, y = 10 + c * (bw + gx), 10 + r * (bh + gy)
        pos.append((x, y)); body += box(x, y, bw, bh, t, s)
    for (x1, y1), (x2, y2) in zip(pos, pos[1:]):
        if y1 == y2:
            body += arrow(x1 + bw if x2 > x1 else x1, y1 + bh / 2, x2 if x2 > x1 else x2 + bw, y2 + bh / 2)
        else:
            body += arrow(x1 + bw / 2, y1 + bh, x2 + bw / 2, y2)
    return svg(W, H, body, title)


def page_reading(cols=3):
    return flow([
        ('1. A scanned page', 'PNG, JPEG, WebP or TIFF'),
        ('2. Straighten', 'turn by up to 5°, the angle\nwith the sharpest rows'),
        ('3. Remove non-text', 'frames, rules, pictures:\nshapes far bigger than letters'),
        ('4. Split columns', 'blank gutters at least\n2.5 letters wide'),
        ('5. Find the lines', 'row profile of the ink;\nlone page numbers dropped'),
        ('6. Read each line', 'the network: a probability\nfor 195 characters per column'),
        ('7. Letter model', 'keep the 12 likeliest readings,\nprefer real Kannada spelling'),
        ('8. Check the words', 'underline words in none of\nthe word lists'),
        ('9. Text', 'with confidence per line,\nand corrections to train on'),
    ], 'How a page is read', cols=cols, bw=240 if cols == 1 else 200)


def model():
    layers = [('A text line', '1 × 40 pixels × width W'),
              ('6 convolution layers', '32, 64, 128, 128, 192, 256 channels; batch norm; ReLU'),
              ('Pooling between them', 'height 40 → 20 → 10 → 5 → 2 → 1, width ÷ 4'),
              ('A column of 256 numbers', 'for every 4 pixels of width (about 0.6M parameters so far)'),
              ('Two-layer bidirectional LSTM', '192 each way: each column sees the whole line (1.6M parameters)'),
              ('Linear layer → 195 outputs', '194 characters + blank, per column'),
              ('CTC', 'training: sums over all alignments; reading: merge repeats, drop blanks')]
    bw, bh, g = 520, 50, 14
    body = ''
    for i, (t, s) in enumerate(layers):
        y = 10 + i * (bh + g)
        body += box(10, y, bw, bh, t, s, edge=A if i % 2 == 0 else B)
        if i: body += arrow(10 + bw / 2, y - g, 10 + bw / 2, y)
    return svg(bw + 20, len(layers) * (bh + g) + 6, body, 'The network, 2.2 million parameters')


def training():
    bw, bh = 230, 86
    body = box(10, 10, bw, bh, 'GitHub Actions (free)', 'CPU, 4 cores, up to 320 minutes;\ndraws new lines every step;\nscores on the 16 test pages')
    body += box(330, 10, bw, bh, 'Release "model"', 'last.pt (the checkpoint)\nscore.json and history.csv;\nthe next run resumes from it', edge=B)
    body += box(10, 150, bw, bh, 'A Mac (Apple GPU, MPS)', 'mac_train.sh trains a copy\nwith its own random seed;\nmac.pt is uploaded')
    body += box(330, 150, bw, bh, 'merge.py', 'averages the checkpoints that\ngrew from the same step;\nkeeps the best on the test lines', edge=B)
    body += box(170, 290, bw, bh, 'export_onnx.py', 'model.onnx and an 8-bit copy\n(2.3 MB) for the test page,\nplus the letter model', edge=A)
    body += arrow(10 + bw, 36, 330, 36, 'save')
    body += arrow(330, 76, 10 + bw, 76, 'resume', dash=True)
    body += arrow(10 + bw, 199, 330, 199, 'mac.pt')
    body += arrow(330 + bw / 2, 150, 330 + bw / 2, 10 + bh, 'next run')
    body += arrow(445, 10 + bh, 120, 150, '', dash=True)
    body += arrow(330 + bw / 2, 150 + bh, 170 + bw - 30, 290)
    return svg(580, 390, body, 'Training on GitHub Actions and a Mac')


def data():
    groups = [('Karnata revival', '6 fonts: 19th-century\nmission-press type'), ('Modern', '7 Unicode fonts'),
              ('Open fonts', '16, from Sanchaya\'s collection\n(SIL OFL and others)'), ('Nudi and Praja', '33 legacy fonts, text sent\nthrough the font converter'),
              ('Dynasty fonts', '4, a small share,\nscored on their own')]
    bw, bh = 206, 66
    body = ''
    for i, (t, s) in enumerate(groups):
        x, y = 10 + (i % 3) * (bw + 14), 10 + (i // 3) * (bh + 12)
        body += box(x, y, bw, bh, t, s, edge=B)
    body += box(10 + 2 * (bw + 14), 10 + bh + 12, bw, bh, 'Classical texts', 'classicalkannada.org,\ntest pages held out', edge=B)
    y2 = 10 + 2 * (bh + 12) + 30
    body += box(10, y2, bw, bh, 'Draw a line', 'a few words, random size,\nspacing and font')
    body += box(10 + bw + 14, y2, bw, bh, 'Roughen it', 'blur, ink, noise, skew, waves,\nbroken type, show-through')
    body += box(10 + 2 * (bw + 14), y2, bw, bh, 'Train', 'about 32 new lines a step;\na fifth real lines if any', edge=A)
    W = 3 * bw + 2 * 14 + 20
    body += arrow(10 + bw / 2, y2 - 30, 10 + bw / 2, y2)
    body += arrow(10 + bw, y2 + bh / 2, 10 + bw + 14, y2 + bh / 2)
    body += arrow(10 + 2 * bw + 14, y2 + bh / 2, 10 + 2 * (bw + 14), y2 + bh / 2)
    y3 = y2 + bh + 30
    body += box(10 + 2 * (bw + 14), y3, bw, bh, 'Real lines', 'corrected on the test page,\nor scans with checked text', edge=A)
    body += arrow(10 + 2 * (bw + 14) + bw / 2, y3, 10 + 2 * (bw + 14) + bw / 2, y2 + bh, dash=True)
    return svg(W, y3 + bh + 10, body, 'What it learns from')


def glyph(cols=3):
    return flow([('1. Cut the line into ink blobs', 'connected components'),
                 ('2. Group 1 to 3 blobs', 'a letter can be several\nblobs, or touch its neighbour'),
                 ('3. Match against fonts', 'glyphs drawn from\nKannada fonts, best fit wins'),
                 ('4. Rebuild the text', 'Unicode from the matched\nglyphs; the font is a by-product'),
                 ('Result: 19.1% wrong', 'Tesseract 8.2% on the same\n8 pages; dropped for a network')],
                'The first experiment: glyph matching', cols=cols, bw=240 if cols == 1 else 200)


def scores(rounds):
    """Characters wrong on the 16 test pages, lower is better."""
    bw, bh, x0, W = 330, 26, 280, 680
    top = max(v for _, v, _ in rounds)
    body = f'<text x="10" y="22" font-size="13" fill="{MUTED}">Characters wrong on the 16 MILE-IISc test pages (lower is better)</text>'
    for i, (name, v, kind) in enumerate(rounds):
        y = 40 + i * (bh + 10)
        col = {'ours': A, 'tess': B, 'other': '#b9b3c7'}[kind]
        body += f'<text x="{x0 - 10}" y="{y + 18}" font-size="13" text-anchor="end" fill="{INK}">{escape(name)}</text>'
        body += f'<rect x="{x0}" y="{y}" width="{bw}" height="{bh}" rx="4" fill="{BG}"/>'
        body += f'<rect x="{x0}" y="{y}" width="{max(2, bw * v / top):.1f}" height="{bh}" rx="4" fill="{col}"/>'
        body += f'<text x="{x0 + bw + 8}" y="{y + 18}" font-size="13" font-weight="600" fill="{INK}">{v}%</text>'
    return svg(W, 40 + len(rounds) * (bh + 10) + 6, body, 'Scores so far')


ROUNDS = [  # add each new round here as it is scored
    ('IndicPhotoOCR', 41, 'other'), ('Glyph matching (8 pages)', 19.1, 'other'), ('Our model, round 1', 11.1, 'ours'),
          ('EasyOCR', 7.0, 'other'), ('Tesseract 5, best Kannada model', 4.75, 'tess'), ('Our model, round 2', 4.27, 'ours'),
          ('Round 2 with the letter model', 3.5, 'ours'), ('Rounds 2 and 3 averaged', 3.61, 'ours'),
          ('Averaged, with the letter model', 3.08, 'ours'),
          ('Round 4, real scanned lines mixed in', 2.29, 'ours'), ('Rounds 4 and 5 averaged', 2.11, 'ours'), ('Round 6 averaged with its start', 2.08, 'ours'), ('Round 7 averaged with its start', 1.93, 'ours'), ('Round 8 averaged with its start', 1.91, 'ours')]

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for name, s in (('page', page_reading()), ('model', model()), ('training', training()), ('data', data()),
                    ('glyph', glyph()),
                    ('page-tall', page_reading(1)), ('glyph-tall', glyph(1)), ('scores', scores(ROUNDS))):  # the -tall ones are for phones
        assert s.count('<rect') >= 2 and s.endswith('</svg>')
        open(os.path.join(OUT, name + '.svg'), 'w', encoding='utf-8').write(s)
        print(name)
