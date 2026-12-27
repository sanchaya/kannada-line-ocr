"""Read cropped Kannada line images with a trained checkpoint. Usage: python read_line.py [--ckpt ckpt/last.pt] IMAGE..."""
import argparse
import numpy as np
import torch
from PIL import Image
import synth
from train import load, decode, device

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='ckpt/last.pt')
ap.add_argument('images', nargs='+')
a = ap.parse_args()
dev = device()
model, ck = load(a.ckpt, dev)
with torch.no_grad():
    for p in a.images:
        x = torch.from_numpy(synth.to_input(np.asarray(Image.open(p).convert('L'))))[None, None].to(dev)
        print(p, decode(model(x).cpu(), ck['chars'])[0], sep='\t')
