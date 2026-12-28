"""Combine checkpoints trained apart from the same starting model (GitHub Actions and a Mac, say).

It averages their weights (a "model soup"), scores the average and each input on the test pages,
and saves the best of them. Checkpoints that grew from a different base are left out, since averaging
unrelated weights gives nonsense.

Usage: python merge.py --data data/mile --out ckpt/last.pt ckpt/last.pt mac/mac.pt
"""
import argparse, json, os
import torch
from rapidfuzz.distance import Levenshtein
from train import CRNN, device, fit_chars
from evaluate import crops, read_all


def soup(cks):
    out = {}
    for k, v in cks[0]['model'].items():
        vs = [c['model'][k] for c in cks]
        out[k] = torch.stack([x.float() for x in vs]).mean(0).to(v.dtype) if v.is_floating_point() else max(vs, key=int)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--pages', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pages.txt'))
    ap.add_argument('--out', required=True)
    ap.add_argument('ckpts', nargs='+')
    a = ap.parse_args()
    cks = [torch.load(p, map_location='cpu', weights_only=False) for p in a.ckpts]
    first = cks[0]
    keep, names = [first], [a.ckpts[0]]
    for p, c in zip(a.ckpts[1:], cks[1:]):
        if c.get('arch', 'lstm') != first.get('arch', 'lstm'):
            print(f"skip {p}: a different network ({c.get('arch', 'lstm')})"); continue
        if c['chars'] != first['chars']:  # line its output rows up with the first one's, by character
            fresh = CRNN(len(first['chars']), arch=first.get('arch', 'lstm')).state_dict()
            c = dict(c, model=fit_chars(c['model'], c['chars'], first['chars'], fresh), chars=first['chars'])
            print(f'{p}: output rows matched to {a.ckpts[0]} by character')
        # the same base, or one is the very checkpoint the other started from (a run's start and end)
        related = c.get('base') == first.get('base') or c.get('step') == first.get('base') or c.get('base') == first.get('step')
        if 'base' in c and 'base' in first and not related:
            print(f"skip {p}: it grew from step {c['base']}, {a.ckpts[0]} from step {first['base']}"); continue
        keep.append(c); names.append(p)

    pages = open(a.pages).read().split()
    lines = list(crops(a.data, pages))
    gts = [g for _, g, _ in lines]
    n = sum(map(len, gts))
    dev = device()

    def cer(state):
        m = CRNN(len(first['chars']), arch=first.get('arch', 'lstm')); m.load_state_dict(state); m.to(dev).eval()
        hyps = read_all(m, first['chars'], lines, dev)
        return round(100 * sum(Levenshtein.distance(h, g) for h, g in zip(hyps, gts)) / n, 2)

    cands = [(cer(c['model']), name, c['model']) for name, c in zip(names, keep)]
    if len(keep) > 1:
        cands.append((cer(soup(keep)), 'average of ' + ' + '.join(names), soup(keep)))
    for c, name, _ in cands:
        print(f'{c:6.2f}%  {name}')
    best_cer, best_name, best = min(cands, key=lambda t: t[0])

    # the result counts every line each input saw beyond their shared start
    known = all('base_seen' in c for c in keep)
    base_seen = keep[0].get('base_seen', 0)
    seen = base_seen + sum(c['seen'] - base_seen for c in keep) if known else max(c['seen'] for c in keep)
    lead = max(keep, key=lambda c: c['step'])  # its optimizer state carries on
    out = dict(lead, model=best, seen=seen, step=max(c['step'] for c in keep),
               merged={'inputs': names, 'chosen': best_name, 'cer': {name: c for c, name, _ in cands}})
    torch.save(out, a.out + '.tmp'); os.replace(a.out + '.tmp', a.out)
    print(json.dumps({'chosen': best_name, 'cer': best_cer, 'step': out['step'], 'lines_seen': seen}, ensure_ascii=False))


if __name__ == '__main__':
    t = {'w': torch.tensor([1., 3.]), 'n': torch.tensor(2)}
    assert soup([{'model': t}, {'model': {'w': torch.tensor([3., 5.]), 'n': torch.tensor(4)}}])['w'].tolist() == [2., 4.]  # self-check
    main()
