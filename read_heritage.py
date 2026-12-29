"""Read a photo of a stone inscription, a rubbing or a palm leaf: restore it to black letters on white, then read it
with the line finder and model of read_page.py.

python read_heritage.py photo.jpg [more.jpg] --kind stone|leaf|rubbing [--ckpt ckpt/heritage.pt] [--save-restored]
"""
import argparse, os
import numpy as np
from PIL import Image
import torch
import heritage, synth
from read_page import read_page
from train import load, decode, device


def read(restored, model, chars, dev):
    """Lines of text from a restored page: cut by its line spacing where that shows, else by read_page's finder."""
    g = heritage.for_reading(restored)
    boxes = heritage.find_lines(restored)
    if not boxes:
        return read_page(g, model, chars, dev)[1]
    out = []
    with torch.no_grad():
        for l, t, r, b in boxes:
            parts = [decode(model(torch.from_numpy(synth.to_input(c))[None, None].to(dev)).cpu(), chars)[0]
                     for c in pieces(g[t:b, l:r])]
            out.append(' '.join(parts))
    return out


def pieces(line, ratio=25):
    """Split a long line (a palm leaf's run the whole leaf) into pieces no wider than ratio x its height, at the
    emptiest column near each cut, since the model squeezes anything wider than 30 x 40 pixels."""
    h, w = line.shape
    n = int(np.ceil(w / (ratio * h)))
    if n < 2:
        return [line]
    ink = (line < 128).sum(0)
    cuts, r = [0], h
    for i in range(1, n):
        c = i * w // n
        cuts.append(c - r + int(np.argmin(ink[c - r:c + r + 1])))
    cuts.append(w)
    return [line[:, a:b] for a, b in zip(cuts, cuts[1:]) if b - a > h // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('photos', nargs='+')
    ap.add_argument('--kind', default='stone', choices=list(heritage.MAKE))
    ap.add_argument('--ckpt', default='ckpt/heritage.pt')
    ap.add_argument('--size', type=float, help='letter height in pixels; measured from the photo if not given')
    ap.add_argument('--save-restored', action='store_true', help='write NAME.restored.png beside each photo')
    a = ap.parse_args()
    dev = device()
    model, ck = load(a.ckpt, dev)
    for path in a.photos:
        g = heritage.restore(np.array(Image.open(path).convert('RGB')), a.kind, a.size, soft=True)
        if a.save_restored:
            Image.fromarray(g).save(os.path.splitext(path)[0] + '.restored.png')
        lines = read(g, model, ck['chars'], dev)
        if len(a.photos) > 1:
            print(f'== {path} ({len(lines)} lines)')
        print('\n'.join(lines))


if __name__ == '__main__':
    main()
