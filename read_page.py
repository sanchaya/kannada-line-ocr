"""Read whole pages: straighten the scan, find the text lines, read each, print the page text.

.venv/bin/python read_page.py page1.png page2.tif [--ckpt ckpt/last.pt] [--boxes]
Same line finder as the browser test page (docs/app.js). Handles one column of text.
"""
import argparse
import numpy as np
import cv2
import torch
from PIL import Image
import synth
from train import load, device
import lm


def skew_angle(grey, t):
    f = max(1, -(-grey.shape[1] // 1000))
    ys, xs = np.nonzero(grey[::f, ::f] < t)
    best, best_score = 0.0, -1.0
    for deg in np.arange(-5, 5.001, 0.25):
        r = np.deg2rad(deg)
        b = np.round(ys * np.cos(r) - xs * np.sin(r)).astype(int)
        hist = np.bincount(b - b.min()) if len(b) else np.zeros(1)
        score = float((np.diff(hist.astype(np.float64)) ** 2).sum())
        if score > best_score:
            best, best_score = float(deg), score
    return best


def rotate(grey, deg):
    h, w = grey.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1)  # positive deg turns the page back by its skew
    return cv2.warpAffine(grey, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)


def find_lines(grey, t):
    """[(left, top, right, bottom)] for each text line, top to bottom."""
    h, w = grey.shape
    ink = grey < t
    ink[:, ink.sum(0) > 0.5 * h] = False  # scanner borders
    row = ink.sum(1)
    on = (row > max(2, 0.003 * w)) & (row < 0.6 * w)
    runs, s = [], -1
    for y in range(h + 1):
        v = y < h and on[y]
        if v and s < 0:
            s = y
        if not v and s >= 0:
            runs.append([s, y]); s = -1
    i = 1
    while i < len(runs):
        if runs[i][0] - runs[i - 1][1] <= 2:
            runs[i - 1][1] = runs[i][1]; runs.pop(i)
        else:
            i += 1
    hs = sorted(b - a for a, b in runs if b - a >= 8)
    if not hs:
        return []
    med = hs[len(hs) // 2]
    # fold thin bands (dots, vowel signs, subscript consonants) into the nearest line
    i = 0
    while i < len(runs):
        a, b = runs[i]
        if b - a >= 0.45 * med or len(runs) < 2:
            i += 1; continue
        up = a - runs[i - 1][1] if i > 0 else 1e9
        dn = runs[i + 1][0] - b if i < len(runs) - 1 else 1e9
        if min(up, dn) > 0.6 * med:
            i += 1; continue
        if up <= dn:
            runs[i - 1][1] = b
        else:
            runs[i + 1][0] = a
        runs.pop(i)
    # split bands that hold two or more touching lines at the lightest rows
    out = []
    for a, b in runs:
        k = round((b - a) / med)
        if k < 2 or b - a < 1.7 * med:
            out.append((a, b)); continue
        s, r = a, round(med * 0.3)
        for j in range(1, k):
            c = a + round(j * (b - a) / k)
            m = c - r + int(np.argmin(row[c - r:c + r + 1]))
            out.append((s, m)); s = m
        out.append((s, b))
    boxes = []
    for a, b in out:
        if b - a < 0.3 * med:
            continue
        cols = np.nonzero(ink[a:b].any(0))[0]
        if not len(cols):
            continue
        p = max(4, round(0.15 * (b - a)))
        boxes.append((max(0, cols[0] - p), max(0, a - p), min(w, cols[-1] + p + 1), min(h, b + p)))
    return boxes


def read_page(grey, model, chars, dev, letters=None):
    t = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    deg = skew_angle(grey, t)
    if abs(deg) >= 0.25:
        grey = rotate(grey, deg)
        t = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    boxes, lines = find_lines(grey, t), []
    with torch.no_grad():
        for l, tp, r, b in boxes:
            x = torch.from_numpy(synth.to_input(grey[tp:b, l:r]))[None, None].to(dev)
            lines.append(lm.read(model, x, chars, letters))
    return boxes, lines, deg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pages', nargs='+')
    ap.add_argument('--ckpt', default='ckpt/last.pt')
    ap.add_argument('--boxes', action='store_true', help='print each line box before its text')
    ap.add_argument('--greedy', action='store_true', help="don't use the letter model (data/lm.json)")
    a = ap.parse_args()
    dev = device()
    model, ck = load(a.ckpt, dev)
    letters = lm.default()
    for path in a.pages:
        grey = np.array(Image.open(path).convert('L'))
        boxes, lines, deg = read_page(grey, model, ck['chars'], dev, None if a.greedy else letters)
        if len(a.pages) > 1:
            print(f'== {path} ({len(lines)} lines)')
        for box, text in zip(boxes, lines):
            print(f'{box}\t{text}' if a.boxes else text)


if __name__ == '__main__':
    main()
