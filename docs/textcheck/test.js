// node docs/textcheck/test.js [DATA_DIR] [LINES.tsv]: the same self-check as kntc.py test, and, given data and lines,
// that kntc.js gives kntc.py's answers on every line (the lines' OCR readings are checked by both).
const K = require('./kntc.js'), assert = require('assert'), { execFileSync } = require('child_process');
const c = new K.Checker(new Map([['ಮನೆಗೆ', 50], ['ಮನೆಗು', 30], ['ಮನೆಗಂ', 2], ['ಬಂದನು', 40], ['ಅವನು', 60], ['ಹೋದನು', 30]]),
  new Map([['ಅವನು ಮನೆಗೆ', 20], ['ಮನೆಗೆ ಬಂದನು', 25], ['ಮನೆಗೆ ಹೋದನು', 10]]), new Set(['ಕನ್ನಡ']));
assert.strictEqual(K.norm('ಎಮ್ಬನ್ತೆ'), 'ಎಂಬಂತೆ');
let r = c.check('ಅವನು ಮನೆಗೇ ಬಂದನು. ೧೨ ಕನ್ನಡ');
assert.deepStrictEqual(r.map(x => [x.word, x.kind, x.suggestions[0], x.start, x.end]), [['ಮನೆಗೇ', 'form', 'ಮನೆಗೆ', 5, 10]]);
K.CONTEXT_MARGIN = 3.0;  // toy counts are too small for the real margin
r = c.check('ಅವನು ಮನೆಗಂ ಬಂದನು');
K.CONTEXT_MARGIN = 10.0;
assert(r.length && r[0].kind === 'context' && r[0].suggestions[0] === 'ಮನೆಗೆ');
assert.deepStrictEqual(c.check('ಅವನು ಮನೆಗೆ ಬಂದನು'), []);
const [dir, lines] = process.argv.slice(2);
if (dir && lines) {
  const texts = require('fs').readFileSync(lines, 'utf8').split('\n').filter(Boolean).map(l => l.split('\t')[2] || '');
  const py = JSON.parse(execFileSync('python3', ['-c', `import sys, json; sys.path.insert(0, ${JSON.stringify(__dirname)}); import kntc
c = kntc.Checker(${JSON.stringify(dir)}); print(json.dumps([c.check(t) for t in json.load(sys.stdin)], ensure_ascii=False))`],
    { input: JSON.stringify(texts), maxBuffer: 1 << 28 }).toString());
  const js = K.fromFiles(dir); let n = 0;
  texts.forEach((t, i) => {
    const a = js.check(t), b = py[i];
    assert.strictEqual(a.length, b.length, t);
    a.forEach((x, k) => { const y = b[k]; assert.deepStrictEqual([x.start, x.end, x.word, x.kind, x.suggestions], [y.start, y.end, y.word, y.kind, y.suggestions], t);
      assert(Math.abs(x.confidence - y.confidence) <= 0.0015, t); n++; });
  });
  console.log(`same answers on ${texts.length} lines (${n} flags)`);
}
console.log('ok');
