"""Check that the test page's typeface finder (docs/typeface.js) gives typeface.py's answer on the same pages.

  .venv/bin/python typeface_check.py out/typeface/typeface.pt page1.jpg page2.jpg ...   (needs node and onnxruntime-node)
"""
import json, os, subprocess, sys, tempfile
import cv2, numpy as np, torch
from PIL import Image
import typeface
from train import load

tf = torch.load(sys.argv[1], weights_only=False)
model, _ = load('seeds/lstm-r2r3.pt', 'cpu')
d = tempfile.mkdtemp()
py = {}
for k, p in enumerate(sys.argv[2:]):
    rgb = np.array(Image.open(p).convert('RGB'))
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)  # the browser greys the page first, then shrinks it
    grey.tofile(os.path.join(d, f'{k}.raw'))
    json.dump({'page': p, 'raw': f'{k}.raw', 'w': grey.shape[1], 'h': grey.shape[0]}, open(os.path.join(d, f'{k}.json'), 'w'))
    f = typeface.page_features(rgb, model, None)
    py[p] = None if f is None else (f[:typeface.SHAPE], typeface.guess(rgb, tf, model, None)['shape'])
subprocess.run(['node', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'typeface_check.js'), d], check=True)
js = json.load(open(os.path.join(d, 'js.json')))
m, same = tf['shape'], 0
for p, v in py.items():
    j = js.get(p)
    if v is None or j is None:
        print(f'{p}: python {"none" if v is None else "ok"}, browser {"none" if j is None else "ok"}'); same += (v is None) == (j is None); continue
    dz = np.abs((np.array(j['f']) - v[0]) / m['sd'])
    g, jg = v[1], j['guess']
    same += g['era'] == jg['era']
    print(f"{os.path.basename(p)}: python {g['era']} {g['year']} {g['sure']:.2f} | browser {jg['era']} {jg['year']} {jg['sure']:.2f}"
          f" | feature gap (in spreads) median {np.median(dz):.3f}, max {dz.max():.2f} at {int(dz.argmax())}")
print(f'{same} of {len(py)} pages get the same era')
assert same >= 0.9 * len(py), 'the browser and typeface.py disagree on too many pages'
