"""Handwritten Kannada for the line model: the IIIT-INDIC-HW-WORDS-Kannada word set (IIIT Hyderabad, CC BY 4.0).

The data is downloaded at training time by fetch_handwriting.sh and never stored in this repo.

python handwriting.py prepare DIR          write DIR/lines.tsv (image path, text) from the set's *_gt.txt
python handwriting.py score --ckpt CKPT --split DIR [--n 3000] [--tesseract kan --tessdata data/tessdata] [--out FILE]
"""
import argparse, glob, json, os, random
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageOps
from rapidfuzz.distance import Levenshtein
import synth

PAD, H = 8, 64  # handwritten word crops are tight: add paper round them; keep them small in memory


def prepare(d):
    """Find the split's label file, keep words whose letters the model knows, write lines.tsv next to it."""
    gt = sorted(glob.glob(os.path.join(d, '**', '*_gt.txt'), recursive=True))
    assert gt, f'no *_gt.txt under {d}'
    root, keep, out, skipped = os.path.dirname(gt[0]), set(synth.charset()), [], 0
    for line in open(gt[0], encoding='utf-8'):
        parts = line.rstrip('\n').split('\t', 1) if '\t' in line else line.rstrip('\n').split(None, 1)
        if len(parts) != 2:
            skipped += 1; continue
        name, text = parts[0], synth.norm(parts[1])
        path = next((p for p in (name, os.path.join('images', name)) if os.path.exists(os.path.join(root, p))), None)
        if not path or not text or not set(text) <= keep:
            skipped += 1; continue
        out.append(f'{os.path.relpath(os.path.join(root, path), d)}\t{text}\n')
    open(os.path.join(d, 'lines.tsv'), 'w', encoding='utf-8').writelines(out)  # in DIR, whatever folder the zip made
    print(f'{d}: {len(out)} words, {skipped} skipped')
    return d


def crop(im):
    im = ImageOps.grayscale(im)
    im = ImageOps.expand(im, PAD, fill=int(np.percentile(np.asarray(im), 95)))  # pad with the paper's own shade
    w = max(8, round(im.width * H / im.height))
    return im.resize((w, H), Image.Resampling.LANCZOS)


def load(folder):
    """Like corrections.load, but padded and shrunk: 73,000 words fit in memory."""
    rows = [l.rstrip('\n').split('\t', 1) for l in open(os.path.join(folder, 'lines.tsv'), encoding='utf-8')]
    return [(np.asarray(crop(Image.open(os.path.join(folder, k)))), v) for k, v in rows]


def score(a):
    import torch, lm, evaluate
    from train import load as load_ckpt, device
    rows = [l.rstrip('\n').split('\t', 1) for l in open(os.path.join(a.split, 'lines.tsv'), encoding='utf-8')]
    rows = sorted(random.Random(1).sample(rows, min(a.n, len(rows))))  # the same words every time
    lines = [(k, v, crop(Image.open(os.path.join(a.split, k)))) for k, v in rows]
    gts = [v for _, v, _ in lines]
    n = sum(map(len, gts))

    def rates(hyps):
        return {'cer': round(100 * sum(Levenshtein.distance(h, g) for h, g in zip(hyps, gts)) / n, 2),
                'word_accuracy': round(100 * sum(h == g for h, g in zip(hyps, gts)) / len(gts), 2)}

    res = {'set': 'IIIT-INDIC-HW-WORDS-Kannada', 'split': os.path.basename(os.path.normpath(a.split)), 'words': len(lines), 'chars': n}
    if a.ckpt:
        dev = device()
        model, ck = load_ckpt(a.ckpt, dev)
        hyps = evaluate.read_all(model, ck['chars'], lines, dev)
        res['model'] = {**rates(hyps), 'step': ck['step'], 'arch': ck.get('arch', 'lstm')}
        letters = lm.default()
        if letters:
            res['model']['letter_model'] = rates(evaluate.read_all(model, ck['chars'], lines, dev, letters))
        for (k, g, _), h in list(zip(lines, hyps))[:a.show]:
            print(f'{k}\n  truth: {g}\n  model: {h}')
    if a.tesseract:
        with ThreadPoolExecutor(os.cpu_count()) as ex:
            res['tesseract'] = rates(list(ex.map(lambda l: evaluate.tesseract(l[2], a.tesseract, a.tessdata), lines)))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd')
    p = sub.add_parser('prepare'); p.add_argument('dirs', nargs='+')
    s = sub.add_parser('score')
    s.add_argument('--ckpt'); s.add_argument('--split', required=True); s.add_argument('--n', type=int, default=3000)
    s.add_argument('--tesseract'); s.add_argument('--tessdata'); s.add_argument('--out', default='score-handwriting.json')
    s.add_argument('--show', type=int, default=8)
    a = ap.parse_args()
    if a.cmd == 'prepare':
        for d in a.dirs:
            prepare(d)
    elif a.cmd == 'score':
        score(a)
    else:  # self-check on a made-up split
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            os.makedirs(f'{t}/x/images')
            Image.new('L', (90, 30), 230).save(f'{t}/x/images/1.jpg')
            open(f'{t}/x/test_gt.txt', 'w', encoding='utf-8').write('1.jpg\tಕನ್ನಡ\n2.jpg\tಇಲ್ಲ\n1.jpg\t中\n')
            root = prepare(t)
            (im, txt), = load(root)
            assert txt == 'ಕನ್ನಡ' and im.shape[0] == H and im.shape[1] == round((90 + 2 * PAD) * H / (30 + 2 * PAD))
        print('self-check ok')
