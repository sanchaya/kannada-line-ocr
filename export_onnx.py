"""Export a checkpoint to ONNX for the browser test page.

python export_onnx.py ckpt/last.pt [score.json] -> docs/model/model.onnx, model-int8.onnx, model.json (+ lm.json from data/)
OUT=docs/model-handwriting python export_onnx.py ckpt/handwriting.pt score-print.json score-handwriting.json  (the handwriting model; no lm.json)
"""
import json, os, sys, datetime
import numpy as np
import torch
from train import load

ckpt = sys.argv[1] if len(sys.argv) > 1 else 'ckpt/last.pt'
score = sys.argv[2] if len(sys.argv) > 2 else 'score.json'
hw = sys.argv[3] if len(sys.argv) > 3 else None
out = os.environ.get('OUT') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', 'model')
os.makedirs(out, exist_ok=True)

model, ck = load(ckpt, 'cpu')
x = torch.rand(1, 1, 40, 320)
if ck.get('arch') == 'transformer':  # the old exporter fixes attention to one line width
    torch.onnx.export(model, (x,), os.path.join(out, 'model.onnx'), input_names=['image'], output_names=['logits'],
                      dynamic_shapes={'x': {3: torch.export.Dim('width', min=40, max=8000)}}, opset_version=18, dynamo=True)
    import onnx  # the new exporter puts weights in a side file; the browser wants one file
    f = os.path.join(out, 'model.onnx'); onnx.save(onnx.load(f), f)
    if os.path.exists(f + '.data'): os.remove(f + '.data')
else:
    torch.onnx.export(model, x, os.path.join(out, 'model.onnx'), input_names=['image'], output_names=['logits'],
                      dynamic_axes={'image': {3: 'width'}, 'logits': {1: 'steps'}}, opset_version=17, dynamo=False)

meta = {'chars': ck['chars'], 'step': ck.get('step'), 'lines_seen': ck.get('seen'), 'fonts': ck.get('fonts'),
        'exported': str(datetime.date.today())}
if os.path.exists(score):
    s = json.load(open(score))
    meta.update(cer=s.get('model', {}).get('cer'), cer_letter_model=s.get('model', {}).get('cer_letter_model'), tesseract_cer=s.get('tesseract', {}).get('cer'),
                pages=s.get('pages'), lines=s.get('lines'))
if hw:  # the handwriting model: its name and held-out handwriting score show on the test page
    meta.update(name='Handwriting model', handwriting=json.load(open(hw, encoding='utf-8')))
json.dump(meta, open(os.path.join(out, 'model.json'), 'w'), ensure_ascii=False)
from quantize import quantize
quantize(os.path.join(out, 'model.onnx'), os.path.join(out, 'model-int8.onnx'))  # the copy the test page downloads
lm = os.path.join(os.path.dirname(out), '..', 'data', 'lm.json')
if os.path.exists(lm) and not hw:  # the letter model (it does not help handwriting) the test page reads with
    import shutil; shutil.copy(lm, os.path.join(out, 'lm.json'))

# self-check: ONNX Runtime gives the same logits as PyTorch at another width
import onnxruntime as ort
x = torch.rand(1, 1, 40, 512)
ref = model(x).detach().numpy()
got = ort.InferenceSession(os.path.join(out, 'model.onnx')).run(None, {'image': x.numpy()})[0]
assert np.abs(ref - got).max() < 1e-3, np.abs(ref - got).max()
print('wrote', out, 'max diff', float(np.abs(ref - got).max()))
