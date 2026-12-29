"""Score reading of stone inscriptions and palm leaves, plain and after the restore step, for our model and Tesseract.

Drawn test set (default): the 12 lines of the Halmidi inscription (data/heritage/halmidi.txt, never trained on),
drawn in the old-script fonts and made to look like carved stone, an inked palm leaf and a rubbing.
Real set (--real DIR): photos with a same-name .txt holding the checked reading, line by line; whole-page CER.

Usage: python score_heritage.py --ckpt ckpt/last.pt [--ckpt ckpt/heritage.pt] [--tesseract] [--real DIR --kind stone]
CER = edit distance / truth length. Spaces are dropped from both sides, since carvers rarely left word gaps.
"""
import argparse, glob, json, os, random, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein
import synth, heritage, read_heritage
from train import load, decode, device
from evaluate import tesseract

TESSDATA = 'data/tessdata'


def drawn_set(fonts, seed=7, reps=3):
    """[(kind, font, truth, photo)]: every Halmidi line in each kind, reps times in fonts picked for it (fixed seed)."""
    rng, out = random.Random(seed), []
    lines = [l.strip() for l in open('data/heritage/halmidi.txt', encoding='utf-8') if l.strip() and l[0] != '#']
    for kind in heritage.MAKE:
        for t in lines * reps:
            t = synth.norm(t)
            path, label, drawn, lang = fonts.pick(rng, t)
            a = synth.render(drawn, path, rng.randint(32, 52), lang)
            a = np.pad(a, 6, constant_values=255)
            out.append((kind, os.path.basename(path), label, heritage.MAKE[kind](a, rng)))
    return out


def grey(photo):
    return photo if photo.ndim == 2 else cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)


def read_line(model, chars, dev, img):
    with torch.no_grad():
        x = torch.from_numpy(synth.to_input(img))[None, None].to(dev)
        return decode(model(x).cpu(), chars)[0]


def tesseract_page(img):
    with tempfile.NamedTemporaryFile(suffix='.png') as f:
        Image.fromarray(img).save(f.name)
        r = subprocess.run(['tesseract', f.name, 'stdout', '-l', 'kan', '--psm', '6', '--oem', '1', '--tessdata-dir', TESSDATA],
                           capture_output=True, text=True, env={**os.environ, 'OMP_THREAD_LIMIT': '1'})
    return r.stdout


def cer(pairs):
    sq = lambda s: synth.norm(s).replace(' ', '')
    n = sum(len(sq(g)) for _, g in pairs)
    return round(100 * sum(Levenshtein.distance(sq(h), sq(g)) for h, g in pairs) / max(n, 1), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', action='append', default=[])
    ap.add_argument('--tesseract', action='store_true')
    ap.add_argument('--fonts', default='fonts/dynasty,fonts/karnata')
    ap.add_argument('--real', help='folder of photos, each with a same-name .txt reading')
    ap.add_argument('--kind', default='stone', choices=list(heritage.MAKE), help='for --real')
    ap.add_argument('--lines', action='store_true', help='for --real: each photo is one line, read whole')
    ap.add_argument('--out', default='heritage-score.json')
    ap.add_argument('--soft', action='store_true', help='restore keeping the strokes\' shading')
    ap.add_argument('--show', type=int, default=2)
    a = ap.parse_args()
    dev, res = device(), {}

    if a.real:
        items = [(a.kind, os.path.basename(p), open(os.path.splitext(p)[0] + '.txt', encoding='utf-8').read(),
                  np.array(Image.open(p).convert('RGB')))
                 for p in sorted(glob.glob(a.real + '/*.*')) if not p.endswith('.txt') and os.path.exists(os.path.splitext(p)[0] + '.txt')]
        restored = [heritage.restore(ph, k, soft=a.soft) for k, _, _, ph in items]  # letter size measured on the page
        engines = {}
        for c in a.ckpt:
            model, ck = load(c, dev)
            page = lambda im, model=model, ck=ck: ' '.join(read_heritage.read(im, model, ck['chars'], dev))
            line = lambda im, model=model, ck=ck: read_line(model, ck['chars'], dev, im)
            engines[c] = line if a.lines else page
        if a.tesseract:
            engines['tesseract'] = (lambda im: tesseract(Image.fromarray(im), 'kan', TESSDATA)) if a.lines else tesseract_page
    else:
        items = drawn_set(synth.Fonts(a.fonts.split(',')))
        restored = [heritage.restore(ph, k, soft=a.soft) for k, _, _, ph in items]
        engines = {}
        for c in a.ckpt:
            model, ck = load(c, dev)
            f = lambda im, model=model, ck=ck: read_line(model, ck['chars'], dev, im)
            engines[c] = f
        if a.tesseract:
            t = lambda im: tesseract(Image.fromarray(im), 'kan', TESSDATA)
            engines['tesseract'] = t
    res['items'] = len(items)
    for name, f in engines.items():
        with ThreadPoolExecutor(os.cpu_count() if name == 'tesseract' else 1) as ex:
            plain = list(ex.map(f, [grey(ph) for *_, ph in items]))
            rest = list(ex.map(f, restored))
        row = {}
        for kind in heritage.MAKE:
            idx = [i for i, it in enumerate(items) if it[0] == kind]
            if idx:
                row[kind] = {'plain': cer([(plain[i], items[i][2]) for i in idx]),
                             'restored': cer([(rest[i], items[i][2]) for i in idx])}
        row['all'] = {'plain': cer(list(zip(plain, [it[2] for it in items]))), 'restored': cer(list(zip(rest, [it[2] for it in items])))}
        res[name] = row
        for i in range(min(a.show, len(items))):
            print(f'{name} {items[i][0]} {items[i][1]}\n  truth:    {items[i][2]}\n  plain:    {plain[i]}\n  restored: {rest[i]}')
    print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    assert cer([('ಅ ಬ', 'ಅಬ')]) == 0 and cer([('ಅ', 'ಅಬ')]) == 50
    main()
