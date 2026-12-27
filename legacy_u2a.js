// Unicode Kannada lines -> legacy ASCII (Nudi or Prakashak/Praja) with real vattakshara glyphs,
// using the tables of Sanchaya's converter (github.com/sanchaya/kannada-font-converter, GPL-3.0).
// Prints "unicode<TAB>ascii" only for lines whose ASCII converts back to the same Unicode.
// Usage: node legacy_u2a.js CONVERTER_APP_JS nudi|prakashak < lines > pairs.tsv
const fs = require('fs'), vm = require('vm');
const stub = new Proxy(function () {}, { get: (t, k) => k === Symbol.toPrimitive ? () => '' : stub, apply: () => stub, construct: () => stub });
const ctx = vm.createContext({ window: stub, document: stub, $: stub, jQuery: stub, localStorage: stub, navigator: stub, console, setTimeout: () => 0 });
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);
vm.runInContext(`
  // the converter writes conjuncts as explicit halants (ನ್ನ -> £ï£À); legacy type sets them as vattakshara
  // glyphs, so write base syllable + vattu bytes (+ reph byte after the syllable), as Nudi typists do
  const __orig = unicodeToASCII;
  const __vatt = {};
  for (const [a, u] of Object.entries(VATTAKSHARA_MAP)) if (a !== 'ç' && a !== 'ö') __vatt[u[0]] = a;
  const __re = /(ರ್(?=[ಕ-ಹೞ]))?([ಕ-ಹೞ])((?:್[ಕ-ಹೞ])+|(?=[ಾ-ೌೃೄ]|[^್]|$))([ಾ-ೌೃೄ]?)/g;
  unicodeToASCII = function (text, font = 'nudi') {
    if (font !== 'nudi') return __orig(text, font);
    return text.replace(__re, (m, reph, c1, sub, v) => {
      if (!reph && !sub) return m;
      let out = __orig(c1 + v, 'nudi'), n = 0;
      for (const c of (sub || '').replace(/್/g, '')) {
        out += (n && c === 'ರ') ? 'ç' : (n && c === 'ಯ') ? 'ö' : __vatt[c];
        n++;
      }
      return reph ? out + 'ð' : out;
    }).replace(/[^\\x00-\\x7f\\u0080-\\u00ff]+/g, s => __orig(s, 'nudi'));
  };`, ctx);
const font = process.argv[3];
const conv = (t, d) => ctx.convert(t, 'keep', d, true, font);
let kept = 0, all = 0;
for (const u of fs.readFileSync(0, 'utf8').split('\n')) {
  if (!u.trim()) continue;
  all++;
  const a = conv(u, 'u2a');
  if (font === 'prakashak' && /[ಕ-ಹೞ]್[ಕ-ಹೞ]್/.test(u)) continue;  // its double-vattu bytes draw ambiguously
  if (!/[\u0c80-\u0cff]/.test(a) && conv(a, 'a2u') === u) { process.stdout.write(u + '\t' + a + '\n'); kept++; }
}
process.stderr.write(`${font}: kept ${kept} of ${all} lines\n`);
