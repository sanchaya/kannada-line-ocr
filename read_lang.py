"""Read a page with the letter model and word list of its own language.

.venv/bin/python read_lang.py build                      letter models and word lists for Sanskrit, Tulu, Konkani
.venv/bin/python read_lang.py PAGE.png ... [--ckpt ckpt/last.pt] [--words]
.venv/bin/python read_lang.py eval                       score them on the held-out pages (needs spot_read.py's output)

Each page is first read greedily, as read_page.py does. langid.py then says which language it is in. For a Sanskrit,
Tulu or Konkani page the same letter probabilities are searched again with that language's letter model
(data/lm-LANG.json), and --words also takes words in that language's list (docs/words/LANG/words.txt) as found,
besides the Kannada lists. Kannada pages stay greedy: round 4's model reads Kannada better without the letter model.
The letter models and word lists come from MILE-IISc's checked Sanskrit, Tulu and Konkani pages (Apache-2.0,
fetch_scans.sh), with the Kannada lines of those books taken out as langid.py does.
"""
import json, os, re, sys
from collections import Counter
import numpy as np
import langid, lexicon, lm, synth

HERE = os.path.dirname(os.path.abspath(__file__))
OWN = ('sa', 'tcy', 'kok')
ALPHA, BETA = 0.1, 0.1  # a light touch: see docs/SPOTTING.md for the numbers behind it


def lm_path(lang): return os.path.join(HERE, 'data', f'lm-{lang}.json')
def words_path(lang): return os.path.join(HERE, 'docs', 'words', lang, 'words.txt')


def own_lines(lang, kn=None, skip_book=None):
    """Lines of one set in its own language, Kannada lines taken out."""
    return langid.sources((lang, skip_book) if skip_book else None, kn)[lang]


def letter_model(lines):
    import tempfile
    d = tempfile.mkdtemp()
    open(os.path.join(d, 'a.txt'), 'w', encoding='utf-8').write('\n'.join(lines))
    return lm.LM.build(d, min_count=2)


def word_list(lines):
    c = Counter(lexicon.norm(w) for l in lines for w in re.findall('[\u0C80-\u0CFF\u200C\u200D]+', synth.norm(l)))
    return sorted(w for w in c if len(lexicon.aksharas(w)) > 1)


def build():
    kn = langid.kannada_lines()
    for lang in OWN:
        lines = own_lines(lang, kn)
        letter_model(lines).save(lm_path(lang))
        os.makedirs(os.path.dirname(words_path(lang)), exist_ok=True)
        ws = word_list(lines)
        open(words_path(lang), 'w', encoding='utf-8').write('\n'.join(ws) + '\n')
        print(lang, len(lines), 'lines,', len(ws), 'words')


class Recorder:
    """Wraps the model so the letter probabilities of each line can be searched again without reading twice."""
    def __init__(self, model): self.model, self.outs = model, []
    def __call__(self, x):
        out = self.model(x)
        self.outs.append(out.float().softmax(-1)[0].cpu().numpy())
        return out


def confidence(p):
    k = p.argmax(-1)
    keep = (k != 0) & np.r_[True, k[1:] != k[:-1]]
    return float(p.max(-1)[keep].mean()) if keep.any() else 0.0


def read(grey, model, chars, dev, spotter, letters, columns=True):
    """(boxes, lines, tag): tag is langid's page result, lines re-searched with the page language's letter model."""
    from read_page import read_page
    rec = Recorder(model)
    boxes, lines, _ = read_page(grey, rec, chars, dev, None, columns)
    outs = rec.outs[1:] if len(rec.outs) > len(lines) and greedy(rec.outs[0], chars) != lines[0] else rec.outs
    outs = outs[:len(lines)]  # read_page drops a lone page number first or last
    tag = spotter.page(lines, [confidence(p) for p in outs])
    if tag.get('lang') in letters:
        lines = [synth.norm(lm.beam(p, chars, letters[tag['lang']], ALPHA, BETA)) for p in outs]
    return boxes, lines, tag


def greedy(p, chars):
    k = p.argmax(-1)
    return ''.join(chars[c] for i, c in enumerate(k) if c and (i == 0 or c != k[i - 1]))


def evaluate():
    """Held-out pages: greedy, Kannada letter model, own letter model built leaving the page's book out;
    words found with the Kannada lists and with the own list (same book left out)."""
    from rapidfuzz.distance import Levenshtein
    chars = json.load(open(os.path.join(HERE, 'docs', 'model', 'model.json')))['chars']
    reads = [json.loads(l) for l in open(os.path.join(HERE, 'out', 'spot', 'reads.jsonl'))]
    knlm, knwords = lm.LM.load(os.path.join(HERE, 'data', 'lm.json')), lexicon.load()
    kn = langid.kannada_lines()
    cache, res = {}, {}
    for p in reads:
        f = os.path.join(HERE, 'out', 'spot', 'probs', f"{p['set']}-{p['page']}.npz")
        if p['set'] not in OWN or not os.path.exists(f):
            continue
        key = (p['set'], p['book'])
        if key not in cache:
            lines = own_lines(p['set'], kn, p['book'])
            cache[key] = (letter_model(lines), set(word_list(lines)))
        own, ownwords = cache[key]
        z = np.load(f)
        r = res.setdefault(p['set'], Counter())
        for l, k in zip(p['lines'], z.files):
            pr, gt = z[k].astype(np.float32), l['gt']
            r['letters'] += len(gt)
            r['greedy'] += Levenshtein.distance(l['ocr'], gt)
            r['kannada letter model'] += Levenshtein.distance(synth.norm(lm.beam(pr, chars, knlm, ALPHA, BETA)), gt)
            r['own letter model'] += Levenshtein.distance(synth.norm(lm.beam(pr, chars, own, ALPHA, BETA)), gt)
            for w, ok in lexicon.check(gt, knwords):
                r['words'] += 1; r['found, Kannada lists'] += ok; r['found, own list'] += lexicon.found(w, ownwords); r['found, both'] += ok or lexicon.found(w, ownwords)
    out = {s: {'letters': r['letters'], 'words': r['words'],
               **{k: round(100 * r[k] / r['letters'], 2) for k in ('greedy', 'kannada letter model', 'own letter model')},
               **{k: round(100 * r[k] / r['words'], 1) for k in ('found, Kannada lists', 'found, own list', 'found, both')}}
           for s, r in sorted(res.items())}
    print(json.dumps(out, indent=1, ensure_ascii=False))
    json.dump(out, open(os.path.join(HERE, 'out', 'spot', 'read-lang.json'), 'w'), indent=1, ensure_ascii=False)


def main():
    import argparse
    from PIL import Image
    if sys.argv[1:2] == ['build']:
        return build()
    if sys.argv[1:2] == ['eval']:
        return evaluate()
    ap = argparse.ArgumentParser()
    ap.add_argument('pages', nargs='+')
    ap.add_argument('--ckpt', default='ckpt/last.pt')
    ap.add_argument('--langid', default='data/langid.json')
    ap.add_argument('--words', action='store_true', help="mark words not in the page language's word list as ⟨word⟩")
    ap.add_argument('--one-column', action='store_true')
    a = ap.parse_args()
    from read_page import device, load
    dev = device()
    model, ck = load(a.ckpt, dev)
    spotter = langid.Model.load(a.langid)
    letters = {l: lm.LM.load(lm_path(l)) for l in OWN if os.path.exists(lm_path(l))}
    for path in a.pages:
        boxes, lines, tag = read(np.array(Image.open(path).convert('L')), model, ck['chars'], dev, spotter, letters, not a.one_column)
        words = (lexicon.load() or set()) | (lexicon.load(os.path.dirname(words_path(tag['lang']))) or set() if tag.get('lang') in OWN else set()) if a.words else None
        shares = ', '.join(f'{langid.LANGS[k]} {v:.0%}' for k, v in tag.get('shares', {}).items() if v >= 0.05)
        print(f"== {path}: {tag['script']}, {langid.LANGS.get(tag.get('lang'), tag.get('lang'))}" + (f' ({shares})' if shares else ''))
        for text in lines:
            if words:
                text = re.sub('[\u0C80-\u0CFF\u200C\u200D]+', lambda m: m.group(0) if lexicon.found(m.group(0), words) else f'⟨{m.group(0)}⟩', text)
            print(text)


if __name__ == '__main__':
    main()
