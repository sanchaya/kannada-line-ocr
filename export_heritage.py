"""Export the inscription checkpoint for docs/inscriptions.html.

python export_heritage.py ckpt/heritage.pt [score.json] [heritage-score.json] -> docs/model-heritage/model.onnx + model.json
(export_onnx.py writes the print model to docs/model; this one leaves that alone.)
"""
import json, os, sys, datetime
import numpy as np
import torch
import onnxruntime as ort
from train import load

ckpt, score, hscore = (sys.argv[1:] + ['ckpt/heritage.pt', 'score.json', 'heritage-score.json'][len(sys.argv) - 1:])[:3]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', 'model-heritage')
os.makedirs(out, exist_ok=True)
model, ck = load(ckpt, 'cpu')
torch.onnx.export(model, torch.rand(1, 1, 40, 320), os.path.join(out, 'model.onnx'), input_names=['image'], output_names=['logits'],
                  dynamic_axes={'image': {3: 'width'}, 'logits': {1: 'steps'}}, opset_version=17, dynamo=False)
meta = {'name': 'Inscription model', 'chars': ck['chars'], 'step': ck.get('step'), 'lines_seen': ck.get('seen'),
        'fonts': ck.get('fonts'), 'exported': str(datetime.date.today())}
if os.path.exists(score):  # its print score on the MILE pages, as the print model's page shows
    s = json.load(open(score))
    meta.update(cer=s.get('model', {}).get('cer'), tesseract_cer=s.get('tesseract', {}).get('cer'), pages=s.get('pages'), lines=s.get('lines'))
if os.path.exists(hscore):
    meta['heritage'] = json.load(open(hscore, encoding='utf-8'))
json.dump(meta, open(os.path.join(out, 'model.json'), 'w'), ensure_ascii=False)

x = torch.rand(1, 1, 40, 512)  # self-check: ONNX Runtime matches PyTorch at another width
diff = np.abs(model(x).detach().numpy() - ort.InferenceSession(os.path.join(out, 'model.onnx')).run(None, {'image': x.numpy()})[0]).max()
assert diff < 1e-3, diff
print('wrote', out, 'max diff', float(diff))
