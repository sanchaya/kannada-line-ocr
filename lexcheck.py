"""Does a word list help the spell check? Reads the MILE-IISc test pages with the site's model and counts, for the
words it reads, how many real misreads and how many right words the lists flag, with and without the extra list.

python lexcheck.py MILE_DIR EXTRA.txt [--pages pages.txt] [--lines lines.tsv]
  MILE_DIR   github.com/MILE-IISc/kannada-ocr-test-images-with-ground-truth (images/, groundtruth/)
  EXTRA.txt  the list to try, one word per line (corpus.py site writes lex/corpus.txt and lex/confirmed.txt)
  --lines    keep the model's reading here and read it back on the next run
  needs onnxruntime, opencv-python-headless, pillow, rapidfuzz
python lexcheck.py test   self-check
"""
import argparse, difflib, glob, json, os, re, sys, xml.etree.ElementTree as ET
import lexicon

HERE = os.path.dirname(os.path.abspath(__file__))
NS = '{http://mile.ee.iisc.ernet.in/schemas/ocr_output}'
W = re.compile('[\u0C80-\u0CFF\u200C\u200D]+')


def read(data, out):
    import numpy as np, onnxruntime as ort, synth
    from PIL import Image
    chars = json.load(open(os.path.join(HERE, 'docs', 'model', 'model.json')))['chars']
    sess = ort.InferenceSession(os.path.join(HERE, 'docs', 'model', 'model.onnx'))
    with open(out, 'w', encoding='utf-8') as fo:
        for x in sorted(glob.glob(f'{data}/groundtruth/*.xml')):
            p = os.path.basename(x)[:-4]
            img = Image.open(f'{data}/images/{p}.tif').convert('L')
            for block in ET.parse(x).getroot().iter(NS + 'block'):
                if block.get('type') != 'Text': continue
                bl, br = int(block.get('colStart')), int(block.get('colEnd'))
                for line in block.iter(NS + 'line'):
                    ws = list(line.iter(NS + 'word'))
                    if not ws: continue
                    l = int(ws[0].get('colStart') or 0) or bl; r = int(ws[-1].get('colEnd') or 0) or br
                    crop = img.crop((max(min(l, r) - 6, 0), max(int(line.get('rowStart')) - 6, 0), max(l, r) + 6, int(line.get('rowEnd')) + 6))
                    k = sess.run(None, {'image': synth.to_input(np.asarray(crop))[None, None]})[0][0].argmax(-1)
                    hyp = ''.join(chars[j] for i, j in enumerate(k) if j and (i == 0 or j != k[i - 1]))
                    fo.write(f"{p}\t{synth.norm(' '.join(w.get('unicode', '') for w in ws))}\t{hyp}\n")


def read_words(rows):
    """(word read, right?) for each word the model read: right when it lines up with the same word in the truth."""
    out = []
    for gt, hyp in rows:
        g, h = W.findall(gt), W.findall(hyp)
        for op, _, _, j1, j2 in difflib.SequenceMatcher(None, g, h, autojunk=False).get_opcodes():
            out += [(w, op == 'equal') for w in h[j1:j2]]
    return out


def compare(words, base, extra):
    f0 = {w: not lexicon.found(w, base) for w, _ in words}
    both = base | extra
    f1 = {w: not lexicon.found(w, both) for w, _ in words}
    n = lambda f, right: sum(f[w] for w, ok in words if ok == right)
    return {'misread': sum(not ok for _, ok in words), 'right': sum(ok for _, ok in words),
            'flagged misreads': [n(f0, False), n(f1, False)], 'false flags': [n(f0, True), n(f1, True)]}


if __name__ == '__main__':
    if sys.argv[1:] == ['test']:
        ws = read_words([('ಮನೆ ಕನ್ನಡ ನಾಡು', 'ಮನೆ ಕನ್ನಢ ನಾಡು')])
        assert ws == [('ಮನೆ', True), ('ಕನ್ನಢ', False), ('ನಾಡು', True)], ws
        r = compare(ws, {'ಮನೆ'}, {'ಕನ್ನಢ', 'ನಾಡು'})
        assert r['flagged misreads'] == [1, 0] and r['false flags'] == [1, 0], r
        print('ok'); sys.exit()
    ap = argparse.ArgumentParser()
    ap.add_argument('data'); ap.add_argument('extra')
    ap.add_argument('--pages'); ap.add_argument('--lines', default='lexcheck-lines.tsv')
    a = ap.parse_args()
    if not os.path.exists(a.lines): read(a.data, a.lines)
    keep = set(open(a.pages).read().split()) if a.pages else None
    rows = [(r[1], r[2] if len(r) > 2 else '') for r in (l.rstrip('\n').split('\t') for l in open(a.lines, encoding='utf-8')) if not keep or r[0] in keep]
    extra = {w.strip() for w in open(a.extra, encoding='utf-8') if w.strip()}
    r = compare(read_words(rows), lexicon.load(), extra)
    print(json.dumps({'lines': len(rows), 'extra words': len(extra), **r}))
    (m0, m1), (f0, f1) = r['flagged misreads'], r['false flags']
    print(f'With the extra list, {f0 - f1} of {f0} false flags go away and {m0 - m1} of {m0} flagged misreads stop being flagged.')
