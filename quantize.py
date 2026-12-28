"""Shrink the browser model to a quarter: store each big weight as 8-bit integers with one scale per output channel,
turned back into floats by a standard DequantizeLinear node when the model loads. Only the file gets smaller; the
arithmetic stays in floats, so it runs wherever the full model runs.

python quantize.py docs/model/model.onnx docs/model/model-int8.onnx
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper


def quantize(src, dst, min_size=4096):
    m = onnx.load(src)
    g = m.graph
    users = {}
    for n in g.node:
        for k, i in enumerate(n.input):
            users.setdefault(i, []).append((n, k))
    keep, nodes = [], []
    for init in g.initializer:
        a = numpy_helper.to_array(init)
        use = users.get(init.name, [])
        if a.dtype != np.float32 or a.size < min_size or not use:
            keep.append(init); continue
        n0, k0 = use[0]
        # the output channel: rows of a Conv or LSTM weight, columns of a MatMul weight
        axis = 1 if n0.op_type == 'MatMul' else (1 if n0.op_type == 'LSTM' else 0)
        red = tuple(d for d in range(a.ndim) if d != axis)
        scale = np.maximum(np.abs(a).max(axis=red), 1e-12).astype(np.float32) / 127
        shape = [1] * a.ndim; shape[axis] = -1
        q = np.clip(np.round(a / scale.reshape(shape)), -127, 127).astype(np.int8)
        keep += [numpy_helper.from_array(q, init.name + '_q'), numpy_helper.from_array(scale, init.name + '_s'),
                 numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), init.name + '_z')]
        nodes.append(helper.make_node('DequantizeLinear', [init.name + '_q', init.name + '_s', init.name + '_z'], [init.name], axis=axis))
    del g.initializer[:]
    g.initializer.extend(keep)
    old = list(g.node)
    del g.node[:]
    g.node.extend(nodes + old)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    quantize(src, dst)
    # self-check: same letters chosen on random input, and the file is under a third of the size
    import os, onnxruntime as ort
    x = np.random.rand(1, 1, 40, 400).astype(np.float32)
    a = ort.InferenceSession(src).run(None, {'image': x})[0]
    b = ort.InferenceSession(dst).run(None, {'image': x})[0]
    agree = float((a.argmax(-1) == b.argmax(-1)).mean())
    print(f'{os.path.getsize(src)} -> {os.path.getsize(dst)} bytes, same best symbol in {agree:.1%} of columns')
    assert agree > 0.97 and os.path.getsize(dst) < os.path.getsize(src) / 3
