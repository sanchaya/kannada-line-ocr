"""Export the typeface and date finder for the browser test page.

python export_typeface.py out/typeface/typeface.pt [typeface-score.json] -> docs/model-typeface/cnn.onnx, typeface.json
cnn.onnx turns one line [1, 1, 40, W] into the 512 numbers typeface.py's conv_features gives; typeface.json holds the
letter-shape model (the browser cannot match the 'all' model's paper colours, which depend on how the image is decoded).
"""
import json, os, sys
import numpy as np
import torch
from train import load
from typeface import ERAS, GROUPS, SHAPE, md5, conv_features

tf_path = sys.argv[1] if len(sys.argv) > 1 else 'out/typeface/typeface.pt'
score = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(tf_path), 'typeface-score.json')
ckpt = 'seeds/lstm-r2r3.pt'
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', 'model-typeface')
os.makedirs(out, exist_ok=True)
tf = torch.load(tf_path, weights_only=False)
assert tf['ckpt_md5'] == md5(ckpt), f'{tf_path} was trained on another OCR model than {ckpt}'
model, _ = load(ckpt, 'cpu')


class Conv(torch.nn.Module):
    def __init__(self, cnn):
        super().__init__(); self.cnn = cnn

    def forward(self, x):
        f = self.cnn(x)[0, :, 0]  # [256, W/4]
        m = f.mean(1, keepdim=True)
        sd = (((f - m) ** 2).sum(1) / (f.shape[1] - 1)).sqrt()  # torch.std, written out so it exports
        return torch.cat([m[:, 0], sd])


net = Conv(model.cnn).eval()
torch.onnx.export(net, torch.rand(1, 1, 40, 320), os.path.join(out, 'cnn.onnx'), input_names=['image'], output_names=['features'],
                  dynamic_axes={'image': {3: 'width'}}, opset_version=17, dynamo=False)
r = lambda a, n=6: np.round(np.asarray(a, np.float64), n).tolist()
meta = {'eras': [e[2] for e in ERAS], 'printing': [e[3] for e in ERAS], 'groups': [g[1] for g in GROUPS], 'shape_features': SHAPE,
        'shape': {k: r(tf['shape'][k]) for k in ('mu', 'sd', 'W', 'b', 'beta')},
        'fonts': {k: r(tf['fonts'][k]) for k in ('mu', 'sd', 'W', 'b')} if 'fonts' in tf else None}
if os.path.exists(score):
    s = json.load(open(score))['sets']['shape']
    meta['score'] = {k: s[k] for k in ('book_accuracy', 'book_within_one_era', 'page_accuracy', 'year_error_median')}
json.dump(meta, open(os.path.join(out, 'typeface.json'), 'w'), separators=(',', ':'))

# self-check: ONNX Runtime gives typeface.py's conv_features at another width
import onnxruntime as ort
x = torch.rand(1, 1, 40, 700)
with torch.no_grad():
    ref = conv_features(model, x)
got = ort.InferenceSession(os.path.join(out, 'cnn.onnx')).run(None, {'image': x.numpy()})[0]
assert np.abs(ref - got).max() < 1e-3, np.abs(ref - got).max()
print('wrote', out, 'max diff', float(np.abs(ref - got).max()))
