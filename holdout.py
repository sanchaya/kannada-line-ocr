"""Take the test pages' text out of the training text.

Two of the 16 test pages (Vaddaradhane, Sahasabhimavijaya) are classical works that are also in the training
corpus. This removes every paragraph of the corpus that shares a 20-letter piece with a test-page line, so the
model, the letter model and the lexicon never learn the test text. Safe to run again.

Usage: python holdout.py data/corpus/texts data/mile
"""
import glob, os, re, sys
import synth
from evaluate import crops


def pieces(lines, n=20, step=8):
    return {g[i:i + n] for g in lines for i in range(0, max(1, len(g) - n + 1), step) if len(g) >= n}


def shares(text, test, n=20):
    return any(text[i:i + n] in test for i in range(len(text) - n + 1))


if __name__ == '__main__':
    texts, mile = sys.argv[1], sys.argv[2]
    pages = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pages.txt')).read().split()
    test = pieces([g for _, g, _ in crops(mile, pages)])
    cut = 0
    for f in sorted(glob.glob(texts + '/*.txt')):
        paras = re.split(r'\n\s*\n', open(f, encoding='utf-8').read())
        keep = [p for p in paras if not shares(synth.norm(re.sub(r'\s+', ' ', p)), test)]
        if len(keep) < len(paras):
            cut += len(paras) - len(keep)
            print(f'{os.path.basename(f)}: held out {len(paras) - len(keep)} of {len(paras)} paragraphs')
            open(f, 'w', encoding='utf-8').write('\n\n'.join(keep))
    print(f'held out {cut} paragraphs that share text with the test pages')
