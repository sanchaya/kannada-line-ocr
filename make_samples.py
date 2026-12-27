"""Pictures for the test page and the How it works page: one synthetic training line per font, a font list,
a sample page drawn from our fonts, and the pictures that explain the steps.

Usage: python make_samples.py data/corpus/texts    (writes docs/train/, docs/sample/ and docs/how/)
"""
import glob, json, os, random, sys
import numpy as np
import cv2
from fontTools.ttLib import TTFont
import synth
from read_page import skew_angle, rotate, find_lines

GROUPS = {'karnata': 'Karnata revival', 'modern': 'Modern', 'open': 'Open', 'dynasty': 'Dynasty',
          'extra/nudi': 'Nudi (fetched)', 'extra/praja': 'Praja, pre-Unicode (fetched)', 'extra/kuvempu-praja': 'Kuvempu Praja, pre-Unicode (fetched)'}
TRAINED = {'karnata', 'modern', 'open'}  # what the model on the test page saw; the rest join in round 4
NEW = {'Benne-Regular.ttf', 'Kaveri-Regular.ttf', 'Kaveri-Bold.ttf', 'Nanni-Regular.ttf', 'Sampige.ttf', 'Devama.ttf'}


def licence(path):
    if '/extra/' in path:  # fetched at training time, not kept in this repo
        return "OFL in Sanchaya's font list; the font file doesn't say"
    n = TTFont(path, fontNumber=0)['name']
    s = ' '.join((n.getDebugName(i) or '') for i in (0, 13))
    if 'Open Font License' in s:
        return 'SIL OFL 1.1'
    if 'General Public License' in s:
        return 'GNU GPL'
    return 'not stated in the font'


def family(path):
    n = TTFont(path, fontNumber=0)['name']
    fam, sub = (n.getDebugName(16) or n.getDebugName(1) or '').strip(), (n.getDebugName(17) or n.getDebugName(2) or '').strip()
    return f'{fam} {sub}'.replace(' Regular', '').replace(' Normal', '').strip()


def page(corpus, font_path, rng, width=1100, size=30):
    """A one-column page: corpus text wrapped into lines, drawn in one font, lightly roughened."""
    lines, cur = [], ''
    words = corpus.words[rng.randrange(len(corpus.words) - 400):]
    for w in words:
        if len(lines) == 22:
            break
        if len(cur) + len(w) + 1 > 52:
            lines.append(cur); cur = w
        else:
            cur = f'{cur} {w}'.strip()
    rows = [synth.render(t, font_path, size) for t in lines]
    gap, margin = size // 2, 60
    h = sum(r.shape[0] for r in rows) + gap * len(rows) + 2 * margin
    a = np.full((h, width), 255, np.uint8)
    y = margin
    for r in rows:
        r = r[:, :width - 2 * margin]
        a[y:y + r.shape[0], margin:margin + r.shape[1]] = np.minimum(a[y:y + r.shape[0], margin:margin + r.shape[1]], r)
        y += r.shape[0] + gap
    m = cv2.getRotationMatrix2D((width / 2, h / 2), 0.8, 1)  # a slightly crooked scan, as the line finder expects
    a = cv2.warpAffine(a, m, (width, h), borderValue=255)
    a = cv2.GaussianBlur(a, (3, 3), 0).astype(np.float32)
    a = 0.12 * 255 + a * 0.8 + np.random.default_rng(1).normal(0, 3, a.shape)
    return np.clip(a, 0, 255).astype(np.uint8), lines


if __name__ == '__main__':
    rng = random.Random(7)
    corpus = synth.Corpus(glob.glob(sys.argv[1] + '/*.txt'), set(synth.charset()))
    os.makedirs('docs/train', exist_ok=True); os.makedirs('docs/sample', exist_ok=True)
    fonts = []
    for g in GROUPS:
        for p in sorted(glob.glob(f'fonts/{g}/*.[oOtT][tT][fF]')):
            f = synth.Fonts([os.path.dirname(p)]); f.groups = [(1, [it], pr) for _, its, pr in f.groups for it in its if it[0] == p]
            x, text, _ = synth.sample(corpus, f, rng)
            img = f'train/{len(fonts):02d}.png'
            cv2.imwrite('docs/' + img, ((1 - x) * 255).astype(np.uint8))
            fonts.append({'file': os.path.basename(p), 'name': family(p), 'group': GROUPS[g], 'licence': licence(p),
                          'trained': g in TRAINED and os.path.basename(p) not in NEW, 'image': img, 'text': text})
            print(fonts[-1]['name'], '|', fonts[-1]['licence'], '|', text)
    json.dump(fonts, open('docs/train/fonts.json', 'w'), ensure_ascii=False, indent=1)
    a, lines = page(corpus, 'fonts/modern/NotoSerifKannada-Regular.ttf', rng)
    cv2.imwrite('docs/sample/page.jpg', a, [cv2.IMWRITE_JPEG_QUALITY, 80])
    open('docs/sample/page.txt', 'w').write('\n'.join(lines) + '\n')
    print('sample page', a.shape, len(lines), 'lines')

    # How it works: one line drawn clean, then roughened as in training; and the line finder's boxes on the sample page
    os.makedirs('docs/how', exist_ok=True)
    text = 'ಕನ್ನಡ ನಾಡಿನ ಹಳೆಯ ಪುಸ್ತಕಗಳು'
    clean = synth.render(text, 'fonts/karnata/KarnataGermanMissionPressTypeface.ttf', 44)
    cv2.imwrite('docs/how/clean.png', clean)
    cv2.imwrite('docs/how/rough.png', ((1 - synth.to_input(synth.degrade(clean, random.Random(2)))) * 255).astype(np.uint8))
    t = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    deg = skew_angle(a, t)
    g = rotate(a, deg)
    boxes = find_lines(g, cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    c = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    for l, tp, r, b in boxes:
        cv2.rectangle(c, (l, tp), (r, b), (125, 49, 172), 2)  # Sanchaya magenta, in BGR
    cv2.imwrite('docs/how/lines.jpg', cv2.resize(c, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 75])
    print('line finder: straightened by', deg, 'degrees,', len(boxes), 'lines')
