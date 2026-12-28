"""Score a checkpoint (and optionally Tesseract) on MILE-IISc Kannada test pages, on ground-truth line crops.
Usage: python evaluate.py --data MILE_DIR --ckpt ckpt/last.pt [--tesseract kan] [--pages pages.txt] [--out score.json]
Character error rate (CER) = edit distance / ground-truth length, over all lines.
"""
import argparse, glob, json, os, random, subprocess, tempfile, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein
import synth, lm
from train import load, decode, device

NS = '{http://mile.ee.iisc.ernet.in/schemas/ocr_output}'


def gt_lines(xml_path):
    """(text, (left, top, right, bottom)) per ground-truth text line."""
    for block in ET.parse(xml_path).getroot().iter(NS + 'block'):
        if block.get('type') != 'Text':
            continue
        bl, br = int(block.get('colStart')), int(block.get('colEnd'))
        for line in block.iter(NS + 'line'):
            words = list(line.iter(NS + 'word'))
            text = ' '.join(w.get('unicode', '') for w in words)
            l = int(words[0].get('colStart') or 0) or bl
            r = int(words[-1].get('colEnd') or 0) or br
            yield text, (min(l, r), int(line.get('rowStart')), max(l, r), int(line.get('rowEnd')))


def crops(data, pages):
    for p in pages:
        img = Image.open(f'{data}/images/{p}.tif').convert('L')
        for t, (l, tp, r, b) in gt_lines(f'{data}/groundtruth/{p}.xml'):
            yield p, synth.norm(t), img.crop((max(l - 6, 0), max(tp - 6, 0), r + 6, b + 6))


def tesseract(img, lang, tessdata):
    with tempfile.NamedTemporaryFile(suffix='.png') as f:
        img.save(f.name)
        cmd = ['tesseract', f.name, 'stdout', '-l', lang, '--psm', '7', '--oem', '1'] + (['--tessdata-dir', tessdata] if tessdata else [])
        r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, 'OMP_THREAD_LIMIT': '1'})
    return synth.norm(r.stdout)


def read_all(model, chars, lines, dev, letters=None):
    hyps = []
    with torch.no_grad():
        for _, _, im in lines:
            x = torch.from_numpy(synth.to_input(np.asarray(im)))[None, None].to(dev)
            hyps.append(synth.norm(lm.read(model, x, chars, letters)))
    return hyps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt')
    ap.add_argument('--pages', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pages.txt'))
    ap.add_argument('--tesseract', help='Tesseract language, e.g. kan')
    ap.add_argument('--tessdata', help='folder holding kan.traineddata (tessdata_best)')
    ap.add_argument('--out', default='score.json')
    ap.add_argument('--show', type=int, default=5, help='print this many sample lines')
    ap.add_argument('--groups', help='also score drawn lines per font folder, e.g. fonts/karnata,fonts/dynasty (needs --corpus)')
    ap.add_argument('--corpus', help='text folder for --groups')
    a = ap.parse_args()
    pages = open(a.pages).read().split()
    lines = list(crops(a.data, pages))
    gts = [g for _, g, _ in lines]
    res = {'pages': len(pages), 'lines': len(lines), 'chars': sum(map(len, gts))}

    def cer(hyps):
        return round(100 * sum(Levenshtein.distance(h, g) for h, g in zip(hyps, gts)) / res['chars'], 2)

    if a.ckpt:
        dev = device()
        model, ck = load(a.ckpt, dev)
        hyps = read_all(model, ck['chars'], lines, dev)
        res['model'] = {'cer': cer(hyps), 'step': ck['step'], 'lines_seen': ck['seen'], 'fonts': ck['fonts'], 'arch': ck.get('arch', 'lstm')}
        letters = lm.default()
        if letters:  # the same network, read with the letter model (beam search)
            res['model']['cer_letter_model'] = cer(read_all(model, ck['chars'], lines, dev, letters))
        for (p, g, _), h in list(zip(lines, hyps))[:a.show]:
            print(f'{p}\n  truth: {g}\n  model: {h}')
        if a.groups:  # drawn lines, not scans: how well each font group is learned, not a real-page score
            corpus = synth.Corpus(sorted(glob.glob(a.corpus + '/*.txt')), set(synth.charset()))
            res['groups'] = {}
            for spec in a.groups.split(','):
                folder = spec.split(':')[0]
                if not glob.glob(folder + '/*.*'):
                    continue
                rng, fonts, err, n = random.Random(12345), synth.Fonts([folder]), 0, 0
                with torch.no_grad():
                    for _ in range(200):
                        x, t, _ = synth.sample(corpus, fonts, rng)
                        h = synth.norm(decode(model(torch.from_numpy(x)[None, None].to(dev)).cpu(), ck['chars'])[0])
                        err, n = err + Levenshtein.distance(h, t), n + len(t)
                res['groups'][folder] = round(100 * err / n, 2)
    if a.tesseract:
        with ThreadPoolExecutor(os.cpu_count()) as ex:
            th = list(ex.map(lambda l: tesseract(l[2], a.tesseract, a.tessdata), lines))
        res['tesseract'] = {'cer': cer(th), 'lang': a.tesseract}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    assert synth.norm(' ಅ|\u200dಬ  ') == 'ಅ।ಬ'
    main()
