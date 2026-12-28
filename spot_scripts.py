"""How our reading looks on scripts the model never learned, to set langid.UNREAD_CONF.

.venv/bin/python spot_scripts.py FONTS_DIR [--out out/spot/scripts.json]
Draws checked Kannada lines of MILE-IISc's pages again in Devanagari, Telugu, Tamil and Malayalam (the Indic blocks
line up letter for letter, so this is a transliteration), English lines in Noto Serif, and the Kannada lines
themselves, roughens them like old print (synth.degrade), reads them with docs/model/model.onnx and groups every 25
lines into a page for langid. FONTS_DIR holds the Noto fonts from github.com/google/fonts (ofl/notoserif,
ofl/notosansdevanagari, ofl/notosanstelugu, ofl/notosanstamil, ofl/notosansmalayalam).
"""
import argparse, glob, json, os, random, re
import numpy as np
import onnxruntime as ort
from fontTools.ttLib import TTFont
import synth, langid, lexicon

HERE = os.path.dirname(os.path.abspath(__file__))
SHIFT = {'deva': -0x380, 'telu': -0x80, 'taml': -0x180, 'mlym': 0x80}
FONT = {'deva': 'notosansdevanagari', 'telu': 'notosanstelugu', 'taml': 'notosanstamil', 'mlym': 'notosansmalayalam',
        'latin': 'notoserif', 'kn': None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('fonts')
    ap.add_argument('--out', default='out/spot/scripts.json')
    ap.add_argument('--lines', type=int, default=200)
    a = ap.parse_args()
    rng = random.Random(5)
    reads = [json.loads(l) for l in open(os.path.join(HERE, 'out/spot/reads.jsonl'), encoding='utf-8')]
    kn = [l['gt'] for p in reads if p['set'] == 'kn' for l in p['lines'] if len(l['gt']) > 25]
    rng.shuffle(kn)
    en = [s.strip() for s in re.split(r'(?<=[.!?])\s+', open(os.path.join(HERE, 'WRITEUP.md'), encoding='utf-8').read())
          if 30 < len(s.strip()) < 90 and re.fullmatch(r"[A-Za-z0-9 ,.;:'()%-]+", s.strip())]
    meta = json.load(open(os.path.join(HERE, 'docs/model/model.json')))
    sess = ort.InferenceSession(os.path.join(HERE, 'docs/model/model.onnx'))
    model = langid.Model.load(os.path.join(HERE, 'data/langid.json'))
    words = lexicon.load()
    out = {}
    tamil = dict(zip('ಖಗಘಛಜಝಠಡಢಥದಧಫಬಭಶಷಹಂ', 'ಕಕಕಚಚಚಟಟಟತತತಪಪಪಸಸಸಮ'))  # Tamil has no letters for these
    for sc, d in FONT.items():
        path = os.path.join(HERE, 'fonts/modern/NotoSerifKannada-Regular.ttf') if d is None else \
            sorted(f for f in glob.glob(os.path.join(a.fonts, 'ofl', d, '*.ttf')) if 'Italic' not in f)[0]
        cmap = TTFont(path).getBestCmap()
        src = en if sc == 'latin' else kn
        texts = []
        for t in src:
            if sc == 'taml':
                t = ''.join(tamil.get(c, c) for c in t)
            if sc in SHIFT:
                t = ''.join(chr(ord(c) + SHIFT[sc]) if 0x0C80 <= ord(c) <= 0x0CFF else c for c in t)
            t = ''.join(c for c in t if ord(c) in cmap or c == ' ')  # letters the script lacks are left out
            if len(t) > 20:
                texts.append(t)
            if len(texts) == a.lines:
                break
        rows = []
        for t in texts:
            img = synth.degrade(synth.render(t, path, 44, {'deva': 'hi', 'telu': 'te', 'taml': 'ta', 'mlym': 'ml', 'latin': 'en'}.get(sc, 'kn')), rng)
            p = sess.run(None, {'image': synth.to_input(img)[None, None]})[0][0]
            p = np.exp(p - p.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
            k = p.argmax(-1); keep = (k != 0) & np.r_[True, k[1:] != k[:-1]]
            rows.append((''.join(meta['chars'][i] for i in k[keep]), float(p.max(-1)[keep].mean()) if keep.any() else 0.0))
        pages = [rows[i:i + 25] for i in range(0, len(rows), 25)]
        tags = [model.page([r[0] for r in pg], [r[1] for r in pg]) for pg in pages]
        ws = [[ok for r in pg for _, ok in lexicon.check(r[0], words)] for pg in pages]
        out[sc] = {'lines': len(rows), 'mean_conf': round(float(np.mean([r[1] for r in rows])), 3),
                   'conf_p10_p90': [round(float(np.percentile([r[1] for r in rows], q)), 3) for q in (10, 90)],
                   'page_conf': [t.get('conf') for t in tags], 'page_fit': [t.get('fit') for t in tags], 'words_found': [round(sum(w) / len(w), 3) if w else None for w in ws], 'pages_tagged': [t.get('lang') or t['script'] for t in tags],
                   'example': rows[0][0][:80]}
        print(sc, out[sc])
    json.dump(out, open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
