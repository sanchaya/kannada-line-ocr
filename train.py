"""Train a small CRNN + CTC Kannada line recognizer on synthetic lines. Runs on CPU, Apple silicon (MPS) or CUDA.
Resumes from --ckpt if it exists, stops after --minutes and saves.
Usage: python train.py --corpus DIR --fonts fonts/karnata,fonts/modern --minutes 60 --ckpt ckpt/last.pt
"""
import argparse, glob, os, random, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
import synth, corrections


class Attention(nn.Module):
    """A small transformer encoder in place of the LSTM: a depthwise convolution gives each column its position."""
    def __init__(self, d=256, layers=3, heads=4):
        super().__init__()
        self.pos = nn.Conv1d(d, d, 7, padding=3, groups=d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, 0.1, batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
        self.out_dim = d

    def forward(self, f):
        return (self.enc(f + self.pos(f.transpose(1, 2)).transpose(1, 2)),)


class CRNN(nn.Module):
    def __init__(self, nclass, hidden=192, arch='lstm'):
        super().__init__()

        def block(i, o, pool):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True)] + ([nn.MaxPool2d(pool)] if pool else [])

        # height 40 -> 20 -> 10 -> 5 -> 2 -> 1; width / 4
        self.cnn = nn.Sequential(*block(1, 32, 2), *block(32, 64, 2), *block(64, 128, None), *block(128, 128, (2, 1)),
                                 *block(128, 192, (2, 1)), nn.Conv2d(192, 256, (2, 1)), nn.ReLU(True))
        if arch == 'transformer':
            self.rnn = Attention(256); self.fc = nn.Linear(256, nclass)
        else:
            self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
            self.fc = nn.Linear(2 * hidden, nclass)

    def forward(self, x):  # x [B, 1, 40, W] -> [B, W/4, nclass]
        f = self.cnn(x).squeeze(2).transpose(1, 2)
        return self.fc(self.rnn(f)[0])


class Lines(IterableDataset):
    def __init__(self, corpus_dir, font_dirs, seed, real=None, real_share=0.0, sok=None, sok_share=0.0):
        self.corpus_dir, self.font_dirs, self.seed, self.real, self.share = corpus_dir, font_dirs, seed, real, real_share
        self.sok, self.sok_share = sok, sok_share

    def __iter__(self):
        wi = get_worker_info()
        rng = random.Random(self.seed * 1000 + (wi.id if wi else 0))
        corpus = synth.Corpus(sorted(glob.glob(self.corpus_dir + '/*.txt')), set(synth.charset()))
        fonts = synth.Fonts(self.font_dirs)
        real = [x for d in self.real.split(',') for x in corrections.load(d)] if self.real else []
        sok = corrections.load(self.sok) if self.sok else []
        while True:
            r = rng.random()
            if (real and r < self.share) or (sok and self.share <= r < self.share + self.sok_share):
                # a real scanned line with checked text, or a SOK book's line that passed the word lists (sok_lines.py)
                img, t = rng.choice(real if real and r < self.share else sok)
                yield synth.to_input(synth.degrade(img, rng) if rng.random() < 0.3 else img), t
                continue
            x, t, _ = synth.sample(corpus, fonts, rng)
            yield x, t


def collate(batch):
    w = -(-max(x.shape[1] for x, _ in batch) // 64) * 64  # round up so the Mac GPU sees few distinct shapes
    xs = torch.zeros(len(batch), 1, synth.HEIGHT, w)
    for i, (x, _) in enumerate(batch):
        xs[i, 0, :, :x.shape[1]] = torch.from_numpy(x)
    return xs, [t for _, t in batch]


def device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def decode(logits, chars):
    out = []
    for seq in logits.argmax(-1).tolist():
        prev, s = 0, []
        for k in seq:
            if k != prev and k != 0:
                s.append(chars[k])
            prev = k
        out.append(''.join(s))
    return out


def load(path, dev):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = CRNN(len(ck['chars']), arch=ck.get('arch', 'lstm'))
    model.load_state_dict(ck['model'])
    return model.to(dev).eval(), ck


def fit_chars(state, old, new, fresh):
    """Move a checkpoint's output rows to another character list, by character; characters it never had keep
    their fresh rows. The rest of the network is kept as it is."""
    at = {c: i for i, c in enumerate(old)}
    out = dict(state)
    for k in ('fc.weight', 'fc.bias'):
        t = fresh[k].clone()
        for i, c in enumerate(new):
            if c in at:
                t[i] = state[k][at[c]]
        out[k] = t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--fonts', default='fonts/karnata,fonts/modern,fonts/open,fonts/dynasty:1,fonts/extra/nudi:4,fonts/extra/praja:3,fonts/extra/kuvempu-praja:1')
    ap.add_argument('--minutes', type=float, default=60)
    ap.add_argument('--ckpt', default='ckpt/last.pt')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--seed', type=int, help='seed for drawing lines (default: the step); give each machine its own')
    ap.add_argument('--real', help='folders of real lines with checked text (corrections.py), comma-separated; mixed in with the drawn lines')
    ap.add_argument('--real-share', type=float, default=0.2, help='share of each batch taken from --real')
    ap.add_argument('--sok', help='folder of SOK book lines from sok_lines.py, kept to their own smaller share')
    ap.add_argument('--sok-share', type=float, default=0.1, help='share of each batch taken from --sok')
    ap.add_argument('--arch', choices=['lstm', 'transformer'], default='lstm', help='for a new checkpoint; a resumed one keeps its own')
    ap.add_argument('--branch', action='store_true', help='keep the base of a checkpoint that is still being trained apart (Mac kit)')
    a = ap.parse_args()
    dev = device()
    chars = synth.charset()
    idx = {c: i for i, c in enumerate(chars)}
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False) if os.path.exists(a.ckpt) else None
    arch = ck.get('arch', 'lstm') if ck else a.arch
    model = CRNN(len(chars), arch=arch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    step, seen, base, base_seen = 0, 0, 0, 0
    if ck:
        if ck['chars'] == chars:
            model.load_state_dict(ck['model'])
            if 'opt' in ck:  # a seed file in the repo keeps only the weights
                opt.load_state_dict(ck['opt'])
        else:  # the optimizer state has the old shapes, so it starts afresh
            gone, new = set(ck['chars']) - set(chars), set(chars) - set(ck['chars'])
            print(f'character list changed ({len(ck["chars"])} -> {len(chars)}; new {sorted(new)}, dropped {sorted(gone)}); '
                  'keeping the rest of the model', flush=True)
            model.load_state_dict(fit_chars(ck['model'], ck['chars'], chars, model.state_dict()))
        step, seen = ck['step'], ck['seen']
        # base: the shared checkpoint this one grew from; merge.py averages only checkpoints with the same base
        base, base_seen = (ck.get('base', step), ck.get('base_seen', seen)) if a.branch else (step, seen)
        print(f'resumed at step {step} ({seen} lines seen)', flush=True)
    print(f'device {dev}, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters', flush=True)

    def save():
        os.makedirs(os.path.dirname(a.ckpt) or '.', exist_ok=True)
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'step': step, 'seen': seen, 'chars': chars,
                    'fonts': a.fonts, 'arch': arch, 'base': base, 'base_seen': base_seen}, a.ckpt + '.tmp')
        os.replace(a.ckpt + '.tmp', a.ckpt)  # never leave a half-written checkpoint

    dl = DataLoader(Lines(a.corpus, a.fonts.split(','), seed=a.seed if a.seed is not None else step + 1, real=a.real, real_share=a.real_share, sok=a.sok, sok_share=a.sok_share), batch_size=a.batch, collate_fn=collate,
                    num_workers=a.workers, persistent_workers=a.workers > 0)
    ctc = nn.CTCLoss(zero_infinity=True)
    t0 = last_save = time.time()
    run_loss = None
    model.train()
    for xs, texts in dl:
        logits = model(xs.to(dev))
        # CTC on CPU: MPS has no CTC kernel, and it is cheap next to the network
        lp = logits.float().log_softmax(-1).transpose(0, 1).cpu()
        targets = torch.tensor([idx[c] for t in texts for c in t])
        loss = ctc(lp, targets, torch.full((len(texts),), lp.shape[0], dtype=torch.long),
                   torch.tensor([len(t) for t in texts]))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
        step += 1; seen += len(texts)
        run_loss = loss.item() if run_loss is None else 0.98 * run_loss + 0.02 * loss.item()
        if step % 100 == 0:
            el = time.time() - t0
            print(f'step {step} loss {run_loss:.3f} {seen} lines {el / 60:.1f} min  e.g. {texts[0]!r} -> '
                  f'{decode(logits[:1].detach(), chars)[0]!r}', flush=True)
        if time.time() - last_save > 600:
            save(); last_save = time.time()
        if time.time() - t0 > a.minutes * 60:
            break
    save()
    print(f'saved {a.ckpt} at step {step}', flush=True)


if __name__ == '__main__':
    for arch in ('lstm', 'transformer'):
        m = CRNN(len(synth.charset()), arch=arch)
        assert m(torch.zeros(2, 1, synth.HEIGHT, 120)).shape == (2, 30, len(synth.charset()))  # shape self-check
    # fit_chars self-check: rows follow their character, a new one gets the fresh row
    f = fit_chars({'fc.weight': torch.tensor([[0.], [1.], [2.]]), 'fc.bias': torch.tensor([0., 1., 2.])}, ['', 'a', 'b'], ['', 'b', 'x'],
                  {'fc.weight': torch.full((3, 1), 9.), 'fc.bias': torch.full((3,), 9.)})
    assert f['fc.bias'].tolist() == [0., 2., 9.] and f['fc.weight'][:, 0].tolist() == [0., 2., 9.]
    main()
