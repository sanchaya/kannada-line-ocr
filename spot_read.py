"""Read the language test pages once with the browser model (docs/model/model.onnx), for spot_eval.py.

.venv/bin/python spot_read.py out/spot/reads.jsonl
Each ground-truth line of MILE-IISc's Kannada pages (data/mile, 250 pages) and of its Sanskrit, Tulu and Konkani pages
(data/scans, from fetch_scans.sh) is cut out by its box and read greedily. One JSON line per page: set, page, book,
whether the page was held out of OCR training, and for each line the true text, our reading and its confidence.
The letter probabilities of held-out pages are saved too (out/spot/probs/PAGE.npz) so letter models can be tried
on them without reading again. Only needs onnxruntime, not PyTorch.
"""
import json, os, sys
import numpy as np
import onnxruntime as ort
import synth
from evaluate import crops

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = {'kn': 'data/mile', 'sa': 'data/scans/SanskritPagesUsingKannadaScript', 'tcy': 'data/scans/TuluDocuments',
        'kok': 'data/scans/KonkaniDocumentsInKannadaScript'}


def pages_of(lang):
    d = os.path.join(HERE, SETS[lang])
    names = sorted(f.rsplit('.', 1)[0] for f in os.listdir(os.path.join(d, 'images')))
    if lang == 'kn':  # every MILE Kannada page is held out of training
        return d, [(p, True) for p in names]
    test = set(open(os.path.join(d, 'test.txt')).read().split()) if os.path.exists(os.path.join(d, 'test.txt')) else set(names[4::5])
    return d, [(p, p in test) for p in names]


def softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def main(out):
    meta = json.load(open(os.path.join(HERE, 'docs/model/model.json')))
    chars = meta['chars']
    sess = ort.InferenceSession(os.path.join(HERE, 'docs/model/model.onnx'))
    os.makedirs(os.path.join(os.path.dirname(out), 'probs'), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        for lang in SETS:
            d, pages = pages_of(lang)
            for page, held in pages:
                rows, probs = [], []
                for _, gt, img in crops(d, [page]):
                    x = synth.to_input(np.asarray(img))[None, None]
                    p = softmax(sess.run(None, {'image': x})[0][0])
                    k = p.argmax(-1)
                    keep = (k != 0) & np.r_[True, k[1:] != k[:-1]]
                    text = ''.join(chars[i] for i in k[keep])
                    conf = float(p.max(-1)[keep].mean()) if keep.any() else 0.0
                    rows.append({'gt': gt, 'ocr': synth.norm(text), 'conf': round(conf, 3)})
                    if held:
                        probs.append(p.astype(np.float16))
                if held and probs:
                    np.savez_compressed(os.path.join(os.path.dirname(out), 'probs', f'{lang}-{page}.npz'), *probs)
                book = page.split('_')[0] if lang != 'kn' else page.split('_')[1]
                f.write(json.dumps({'set': lang, 'page': page, 'book': book, 'held_out': held, 'lines': rows}, ensure_ascii=False) + '\n')
                f.flush()
            print(lang, len(pages), 'pages', file=sys.stderr)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'out/spot/reads.jsonl')
