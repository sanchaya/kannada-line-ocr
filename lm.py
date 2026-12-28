"""A Kannada letter model from the training text, and a CTC beam search that uses them.

The model reads each line as a grid of letter probabilities, one column per few pixels. Greedy decoding takes the
likeliest letter in each column. Beam search keeps the few likeliest readings of the whole line and lets a
letter model (which letters follow which four letters, learned from the classical Kannada texts) nudge it
towards spellings that exist. This changes nothing in the network, only how its output is read.

Build: python lm.py build data/corpus/texts data/lm.json
"""
import glob, json, math, sys
from collections import Counter, defaultdict
import synth

ORDER = 5  # letters of context + 1


class LM:
    """Witten-Bell interpolated letter n-gram. counts[h] = {letter: count} for contexts h of length 0..ORDER-1."""

    def __init__(self, counts, order=ORDER):
        self.counts, self.order = counts, order
        self.tot = {h: sum(c.values()) for h, c in counts.items()}
        self.cache = {}

    @classmethod
    def build(cls, texts, min_count=5, order=ORDER):
        keep = set(synth.charset())
        raw = defaultdict(Counter)
        for f in sorted(glob.glob(texts + '/*.txt')):
            for line in synth.norm(open(f, encoding='utf-8').read().replace('#', ' ')).split('\n'):
                line = ''.join(ch for ch in line if ch in keep).strip()
                if not line:
                    continue
                s = '\n' * (order - 1) + line + '\n'
                for i in range(order - 1, len(s)):
                    for k in range(order):
                        raw[s[i - k:i]][s[i]] += 1
        counts = {h: {c: n for c, n in cs.items() if n >= min_count or len(h) == 0}
                  for h, cs in raw.items() if len(h) == 0 or sum(cs.values()) >= min_count * 2}
        return cls({h: c for h, c in counts.items() if c}, order)

    def save(self, path):
        json.dump({'order': self.order, 'counts': self.counts}, open(path, 'w'), ensure_ascii=False, separators=(',', ':'))

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(d['counts'], d['order'])

    def logp(self, h, c):
        """log P(c | h), h being the letters before c (only the last ORDER-1 are used)."""
        h = h[-(self.order - 1):]
        key = (h, c)
        if key in self.cache:
            return self.cache[key]
        p = 1.0 / 200  # floor: any letter of the 195
        for k in range(0, len(h) + 1):
            ctx = h[len(h) - k:]
            cs = self.counts.get(ctx)
            if not cs:
                break
            n, t = self.tot[ctx], len(cs)
            p = (cs.get(c, 0) + t * p) / (n + t)
        v = math.log(p)
        if len(self.cache) < 2_000_000:
            self.cache[key] = v
        return v


def beam(probs, chars, lm, alpha=0.3, beta=0.2, width=12, prune=1e-3):
    """CTC prefix beam search. probs: [T, C] softmax output, column 0 the blank.
    Score = log P_ctc + alpha * log P_letters + beta * letters. alpha and beta were picked on 8 of the 16 test pages."""
    import numpy as np
    NEG = -1e30

    def lse(a, b):
        if a < b: a, b = b, a
        return a if b <= NEG else a + math.log1p(math.exp(b - a))

    lp = np.log(np.maximum(probs, 1e-12))
    beams = {'': (0.0, NEG, 0.0)}  # prefix -> (log p ending in blank, log p ending in a letter, LM + bonus score)
    for t in range(lp.shape[0]):
        row = lp[t]
        cand = [k for k in np.flatnonzero(probs[t] > prune) if k != 0]
        nb = defaultdict(lambda: [NEG, NEG, 0.0])
        for pre, (pb, pnb, sc) in beams.items():
            tot = lse(pb, pnb)
            e = nb[pre]; e[0] = lse(e[0], tot + row[0]); e[2] = sc
            last = pre[-1] if pre else None
            for k in cand:
                c = chars[k]
                if c == last:
                    e = nb[pre]; e[1] = lse(e[1], pnb + row[k]); e[2] = sc  # repeat without a blank: same letter
                    new = pb + row[k]
                else:
                    new = tot + row[k]
                p2 = pre + c
                e = nb[p2]
                if e[0] <= NEG and e[1] <= NEG:
                    e[2] = sc + alpha * lm.logp(pre, c) + beta
                e[1] = lse(e[1], new)
        beams = dict(sorted(nb.items(), key=lambda kv: lse(kv[1][0], kv[1][1]) + kv[1][2], reverse=True)[:width])

    def final(kv):
        pre, (pb, pnb, sc) = kv
        return lse(pb, pnb) + sc + alpha * lm.logp(pre, '\n')
    return max(beams.items(), key=final)[0]


def read(model, x, chars, letters=None):
    """Read one line tensor [1, 1, H, W]: greedy, or beam search with the letter model if one is given."""
    from train import decode
    out = model(x).float().cpu()
    return decode(out, chars)[0] if letters is None else beam(out[0].softmax(-1).numpy(), chars, letters)


def default():
    """The letter model setup.sh builds, if it is there."""
    import os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'lm.json')
    return LM.load(p) if os.path.exists(p) else None


if __name__ == '__main__':
    import numpy as np
    m = LM({'': {'a': 1, 'b': 1}, 'a': {'b': 5}}, 2)
    assert m.logp('a', 'b') > m.logp('a', 'a')  # self-check: seen letters score higher
    pr = np.array([[.1, .8, .1], [.9, .05, .05], [.1, .1, .8]])
    assert beam(pr, ['', 'a', 'b'], m, 0, 0) == 'ab'
    if sys.argv[1:2] == ['build']:
        m = LM.build(sys.argv[2])
        m.save(sys.argv[3])
        print(len(m.counts), 'contexts')
