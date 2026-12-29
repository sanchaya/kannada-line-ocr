"""Word check: people confirm whether corpus words are real Kannada words and say what kind of word each is.
The answers grow the word lists the site checks spelling with (docs/words/) and the corpus counts known words with.

python wordcheck.py build WORDS_TSV           write docs/wordcheck/words.json: words to ask about and check words
python wordcheck.py tally ANSWERS_DIR         count the answers, write docs/words/checked.txt, word-tags.tsv, misreads.tsv, fixes.tsv
python wordcheck.py                           self-check

WORDS_TSV is the corpus's likely words (release corpus, words.tsv: word, count, books). Words to ask about are the most
common of those that no word list has and nobody has settled yet. Each round on the page has two check words whose
answer is known, one real and one made-up, as reCAPTCHA does: a round that gets a check word wrong is not counted.

Answers files (ANSWERS_DIR/*.json, from the page's download or from Moju Sanchaya's service, whose rounds each carry
their own "player"):
  {"format": "kannada-word-check answers 1", "player": "<random id>", "rounds": [
     {"at": "...", "items": [{"w": "<word>", "real": "yes|no|unsure", "tag": "<tag or empty>", "fix": "<the right word, optional, for no>"}]}]}

A word is settled when at least NEED counted players answered it and AGREE of their yes/no answers agree: a real word
goes in checked.txt (which lexicon.load reads with the other lists, so the corpus and read_page.py use it), a misreading
in misreads.tsv. A tag is kept when at least two players gave it and it is more than half of the tags given; the
known real check words are tagged this way too. An agreed right word for a misread one goes in fixes.tsv and checked.txt.
"""
import glob, json, os, random, re, sys
from collections import Counter, defaultdict
import lexicon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'docs', 'wordcheck', 'words.json')
NEED, AGREE, ASK, REAL_CHECKS, FAKE_CHECKS = 3, 0.8, 20000, 2000, 2000
TAGS = ['noun', 'name', 'pronoun', 'verb', 'adjective', 'adverb', 'other', 'unsure']
FORMAT = 'kannada-word-check answers 1'
FIX = re.compile(r'[\u0C80-\u0CFF\u200C\u200D]{1,40}( [\u0C80-\u0CFF\u200C\u200D]{1,40}){0,2}')  # the right word for a misread one


def read_tsv(path):
    """{word: count} from a corpus words.tsv."""
    with open(path, encoding='utf-8') as f:
        next(f)
        return {w: int(c) for w, c, _ in (l.rstrip('\n').split('\t') for l in f)}


def settled(words=lexicon.WORDS):
    """Words already decided: in checked.txt or misreads.tsv."""
    s = set()
    for name in ('checked.txt', 'misreads.tsv'):
        p = os.path.join(words, name)
        if os.path.exists(p):
            s.update(l.split('\t')[0].strip() for l in open(p, encoding='utf-8') if l.strip())
    return s


def fake(w, known, rng):
    """A made-up word from a real one: two aksharas swapped or one vowel sign changed; None if it may be real."""
    A = lexicon.aksharas(w)
    if len(A) < 3: return None
    B = A[:]
    if rng.random() < 0.5:
        i = rng.randrange(len(B) - 1); B[i], B[i + 1] = B[i + 1], B[i]
    else:
        i = rng.randrange(len(B))
        signs = 'ಾಿೀುೂೆೇೊೋ'
        base = B[i].rstrip(signs + 'ಂಃ')
        if base.endswith('್') or not lexicon.is_cons(base[-1:]): return None
        B[i] = base + rng.choice(signs) + B[i][len(B[i].rstrip('ಂಃ')):]
    f = ''.join(B)
    return None if f == w or lexicon.found(f, known) or f in known else f


def build(words_tsv, out=OUT, seed=1):
    known, counts, done = lexicon.load() or set(), read_tsv(words_tsv), settled()
    rng = random.Random(seed)
    ranked = sorted(counts, key=lambda w: -counts[w])
    # the most common words nobody has settled; one-akshara pieces and words with Latin or digits left in are left out
    ask = [w for w in ranked if w not in done and len(lexicon.aksharas(w)) > 1
           and re.fullmatch('[\u0C80-\u0CEF]+', w) and not lexicon.found(w, known)][:ASK]
    real = [w for w in ranked if len(lexicon.aksharas(w)) >= 3 and lexicon.norm(w) in known][:REAL_CHECKS]
    every = known | set(counts)  # a made-up word must not be one the corpus has seen either
    fakes = []
    for w in real * 5:  # a few tries per word: many changes give a word that exists
        f = fake(w, every, rng)
        if f and f not in fakes: fakes.append(f)
        if len(fakes) >= FAKE_CHECKS: break
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({'format': 'kannada-word-check words 1', 'ask': ask, 'real': real, 'fake': fakes, 'tags': TAGS},
              open(out, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print(f'{len(ask)} words to ask about, {len(real)} real and {len(fakes)} made-up check words in {out}')


def tally(answers_dir, checks=OUT, words=lexicon.WORDS):
    c = json.load(open(checks, encoding='utf-8'))
    real, fakes = set(c['real']), set(c['fake'])
    votes, tags, fixes, counted, dropped = defaultdict(dict), defaultdict(Counter), defaultdict(dict), 0, 0
    for p in sorted(glob.glob(os.path.join(answers_dir, '*.json'))):
        d = json.load(open(p, encoding='utf-8'))
        if d.get('format') != FORMAT: print(f'{p}: not an answers file, skipped'); continue
        for r in d.get('rounds', []):
            player = str(r.get('player') or d.get('player', p))  # Moju's export gives each round its own player
            items = [i for i in r.get('items', []) if isinstance(i, dict) and isinstance(i.get('w'), str)]
            checks_in = [i for i in items if i['w'] in real or i['w'] in fakes]
            # checked here, not trusted from the page: a round counts only with both check words in it and right
            ok = len(checks_in) >= 2 and all(i.get('real') == ('yes' if i['w'] in real else 'no') for i in checks_in)
            if not ok: dropped += 1; continue
            counted += 1
            for i in items:
                w = i['w']
                if w in real and i.get('real') == 'yes' and i.get('tag') in TAGS and i['tag'] != 'unsure':
                    tags[w][player + '\t' + i['tag']] = 1  # known real words get tagged too (the word kinds game)
                if w in real or w in fakes or i.get('real') not in ('yes', 'no', 'unsure'): continue
                votes[w][player] = i['real']  # one vote per player per word: their latest
                if i['real'] == 'yes' and i.get('tag') in TAGS and i['tag'] != 'unsure': tags[w][player + '\t' + i['tag']] = 1
                fix = i.get('fix').strip() if i['real'] == 'no' and isinstance(i.get('fix'), str) else ''
                if fix and fix != w and FIX.fullmatch(fix): fixes[w][player] = fix
    yes, no, tagged = [], [], {}
    for w, v in votes.items():
        n = Counter(v.values()); decided = n['yes'] + n['no']
        if decided < NEED: continue
        if n['yes'] / decided >= AGREE: yes.append(w)
        elif n['no'] / decided >= AGREE: no.append(w)
    for w in yes + sorted(real & tags.keys()):
        t = Counter(k.split('\t')[1] for k in tags[w])
        if t:
            top, k = t.most_common(1)[0]
            if k >= 2 and k / sum(t.values()) > 0.5: tagged[w] = top
    fixed = {}
    for w in no:  # the right word for a misread one: two players or more give it, and more than half of the fixes given
        f = Counter(fixes[w].values())
        if f:
            top, k = f.most_common(1)[0]
            if k >= 2 and k / sum(f.values()) > 0.5: fixed[w] = top
    # earlier results stay unless the new answers settle the word the other way
    def old(name):
        p = os.path.join(words, name)
        return [l.rstrip('\n').split('\t') for l in open(p, encoding='utf-8') if l.strip()] if os.path.exists(p) else []
    flip_yes, flip_no = set(yes), set(no)
    real_words = {r[0] for r in old('checked.txt') if r[0] not in flip_no} | {lexicon.norm(w) for w in yes}
    mis = {r[0] for r in old('misreads.tsv') if r[0] not in flip_yes} | set(no)
    tag_rows = {r[0]: r[1] for r in old('word-tags.tsv')[1:] if r[0] not in flip_no} | tagged
    fix_rows = {r[0]: r[1] for r in old('fixes.tsv')[1:] if r[0] not in flip_yes} | fixed
    # the agreed right word for a misread one is a real word too, so the spell check (plain word lists) knows it
    real_words |= {lexicon.norm(x) for r in fix_rows.values() for x in r.split()} - {lexicon.norm(w) for w in mis}
    open(os.path.join(words, 'checked.txt'), 'w', encoding='utf-8').writelines(f'{w}\n' for w in sorted(real_words))
    open(os.path.join(words, 'misreads.tsv'), 'w', encoding='utf-8').writelines(f'{w}\n' for w in sorted(mis))
    with open(os.path.join(words, 'fixes.tsv'), 'w', encoding='utf-8') as f:
        f.write('misread\tright\n'); f.writelines(f'{w}\t{r}\n' for w, r in sorted(fix_rows.items()))
    with open(os.path.join(words, 'word-tags.tsv'), 'w', encoding='utf-8') as f:
        f.write('word\ttag\n'); f.writelines(f'{w}\t{t}\n' for w, t in sorted(tag_rows.items()))
    print(f'{counted} rounds counted, {dropped} not counted (a check word wrong or missing); '
          f'{len(votes)} words answered: {len(yes)} real, {len(no)} misread, {len(tagged)} tagged now, {len(fixed)} fixed now; '
          f'{len(real_words)} words in checked.txt, {len(mis)} in misreads.tsv')


def selfcheck():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        words, ans = os.path.join(t, 'words'), os.path.join(t, 'ans')
        os.makedirs(words); os.makedirs(ans)
        checks = os.path.join(t, 'w.json')
        json.dump({'real': ['ಮನೆಯಲ್ಲಿ'], 'fake': ['ಯನೆಮಲ್ಲಿ'], 'tags': TAGS}, open(checks, 'w'))
        good = [{'w': 'ಮನೆಯಲ್ಲಿ', 'real': 'yes', 'tag': 'noun'}, {'w': 'ಯನೆಮಲ್ಲಿ', 'real': 'no'}]  # check words can be tagged too
        # two of the three players give the same right word for the misread one, so it goes in fixes.tsv
        r = lambda k: {'player': f'p{k}', 'items': good + [{'w': 'ಬೆಂಗಳೂರಿನ', 'real': 'yes', 'tag': 'name'},
                                                            {'w': 'ಂಗಂಟೆಗೆ', 'real': 'no', 'fix': 'ಗಂಟೆಗೆ' if k else 'ಗಂಟೆ'}]}
        json.dump({'format': FORMAT, 'player': 'p0', 'rounds': [r(0)]}, open(os.path.join(ans, '0.json'), 'w'))
        json.dump({'format': FORMAT, 'player': 'moju', 'rounds': [r(1), r(2)]}, open(os.path.join(ans, 'moju-1.json'), 'w'))
        # a spammer who says yes to everything fails the made-up check word, so their round is dropped
        json.dump({'format': FORMAT, 'player': 'spam', 'rounds': [
            {'items': [{'w': 'ಮನೆಯಲ್ಲಿ', 'real': 'yes'}, {'w': 'ಯನೆಮಲ್ಲಿ', 'real': 'yes'}, {'w': 'ಂಗಂಟೆಗೆ', 'real': 'yes'}]}]},
            open(os.path.join(ans, 'spam.json'), 'w'))
        tally(ans, checks, words)
        rd = lambda n: open(os.path.join(words, n), encoding='utf-8').read()
        assert rd('checked.txt') == 'ಗಂಟೆಗೆ\nಬೆಂಗಳೂರಿನ\n', rd('checked.txt')  # the agreed fix is a known word too
        assert rd('misreads.tsv') == 'ಂಗಂಟೆಗೆ\n' and 'ಬೆಂಗಳೂರಿನ\tname' in rd('word-tags.tsv') and 'ಮನೆಯಲ್ಲಿ\tnoun' in rd('word-tags.tsv')
        assert rd('fixes.tsv') == 'misread\tright\nಂಗಂಟೆಗೆ\tಗಂಟೆಗೆ\n', rd('fixes.tsv')
        assert lexicon.found('ಬೆಂಗಳೂರಿನ', lexicon.load(words))
        f = fake('ಮನೆಯಲ್ಲಿ', set(), random.Random(3))
        assert f is None or f != 'ಮನೆಯಲ್ಲಿ'
    print('self-check ok')


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a: selfcheck()
    elif a[0] == 'build': build(a[1])
    elif a[0] == 'tally': tally(a[1])
    else: sys.exit(__doc__)
