/* Kannada text check: flags Kannada words that may be wrong and suggests fixes. It never changes the text.
   The same checker as kntc.py, with the same data files (data/words.tsv, data/pairs.tsv, data/dictionary.txt).

   Browser:  <script src="kntc.js"></script>
             KNTC.load('path/to/data/').then(c => c.check('ಮನೆಗಂ ಬಂದನು'))
   Node:     const KNTC = require('./kntc.js'); const c = KNTC.fromFiles(__dirname + '/data');
   check(text) -> [{start, end, word, kind: 'form' | 'context', suggestions: [..], confidence}]
   start and end are offsets in the string (UTF-16 units; the same as Python's for Kannada text). AGPL-3.0, Sanchaya. */
(function (root) {
  'use strict';
  var WORD = /[\u0C80-\u0CE3\u200C\u200D]+/g, BASE = /[\u0C85-\u0CB9\u0CDE\u0CE0\u0CE1]/, DIGITS = /^[\u0CE6-\u0CEF0-9]+$/;
  var VOWELS = 'ಅಆಇಈಉಊಋಎಏಐಒಓಔ', CONS = 'ಕಖಗಘಙಚಛಜಝಞಟಠಡಢಣತಥದಧನಪಫಬಭಮಯರಱಲಳೞವಶಷಸಹ', SIGNS = 'ಾಿೀುೂೃೆೇೈೊೋೌ್ಂಃ';
  var LETTERS = VOWELS + CONS + SIGNS;
  var COST = { sign: 2.0, sign_insdel: 2.5, cons: 3.5, other: 4.5, swap: 4.0 };
  var BACKOFF = 0.4, MAX_SUGGEST = 5;
  var api = { CONTEXT_MARGIN: 10.0, NOVEL: 1e-6 };  // as kntc.py, tuned in eval.py

  function isSign(c) { return SIGNS.indexOf(c) >= 0; }
  function kind(a, b) {
    if (isSign(a) && isSign(b)) return (a + b === 'ುಂ' || a + b === 'ಂು') ? 1.0 : COST.sign;
    if (CONS.indexOf(a) >= 0 && CONS.indexOf(b) >= 0) return COST.cons;
    return COST.other;
  }
  // every string one edit away from w, with its cost (a Map keeps the order kntc.py's dict does)
  function edits(w) {
    var out = new Map();
    function add(s, c) { if (s !== w && (!out.has(s) || c < out.get(s))) out.set(s, c); }
    for (var i = 0; i <= w.length; i++) {
      var j;
      if (i < w.length) {
        var a = w[i];
        add(w.slice(0, i) + w.slice(i + 1), isSign(a) ? COST.sign_insdel : COST.other);
        if (i + 1 < w.length) add(w.slice(0, i) + w[i + 1] + a + w.slice(i + 2), COST.swap);
        for (j = 0; j < LETTERS.length; j++) if (LETTERS[j] !== a) add(w.slice(0, i) + LETTERS[j] + w.slice(i + 1), kind(a, LETTERS[j]));
      }
      for (j = 0; j < LETTERS.length; j++) add(w.slice(0, i) + LETTERS[j] + w.slice(i), isSign(LETTERS[j]) ? COST.sign_insdel : COST.other);
    }
    return out;
  }
  function norm(w) {
    return w.replace(/[\u0C99\u0C9E\u0CA3\u0CA8\u0CAE]\u0CCD(?=[\u0C95-\u0CAD])/g, function (m, i, s) { return s[i + 2] === m[0] ? m : '\u0C82'; })
      .replace(/\u0CB1/g, '\u0CB0').replace(/\u0CDE/g, '\u0CB3');
  }
  function tokens(text) {
    var out = [], m; WORD.lastIndex = 0;
    while ((m = WORD.exec(text))) if (BASE.test(m[0])) out.push([m.index, m.index + m[0].length, m[0].replace(/[\u200C\u200D]/g, '')]);
    return out;
  }

  function Checker(words, pairs, dictionary) {
    this.words = words; this.pairs = pairs || new Map(); this.dictionary = dictionary || new Set();
    var t = 0; words.forEach(function (n) { t += n; }); this.total = t || 1;
  }
  Checker.prototype.known = function (w) { return this.words.has(w) || this.dictionary.has(norm(w)); };
  Checker.prototype._uni = function (w) { var n = this.words.get(w); return Math.log(n ? n / this.total : api.NOVEL); };
  Checker.prototype._cond = function (a, b) {
    var n = this.pairs.get(a + ' ' + b) || 0;
    return n ? Math.log(n / this.words.get(a)) : Math.log(BACKOFF) + this._uni(b);
  };
  Checker.prototype.score = function (prev, w, nxt) {
    var s = prev != null && this.words.has(prev) ? this._cond(prev, w) : this._uni(w);
    if (nxt != null && this.words.has(nxt)) s += this._cond(w, nxt) - this._uni(nxt);
    return s;
  };
  Checker.prototype.check = function (text, opts) {
    var ctx = !(opts && opts.context === false), toks = tokens(text), out = [], self = this;
    toks.forEach(function (t, i) {
      var w = t[2], prev = i ? toks[i - 1][2] : null, nxt = i + 1 < toks.length ? toks[i + 1][2] : null;
      if (DIGITS.test(w)) return;
      var known = self.known(w);
      if (known && !ctx) return;
      var base = self.score(prev, w, nxt), ranked = [];
      edits(w).forEach(function (k, c) { if (self.words.has(c)) ranked.push([self.score(prev, c, nxt) - k, c]); });
      ranked.sort(function (x, y) { return y[0] - x[0] || (y[1] > x[1] ? 1 : y[1] < x[1] ? -1 : 0); });
      if (known && (!ranked.length || ranked[0][0] - base < api.CONTEXT_MARGIN)) return;
      var best = Math.max(base, ranked.length ? ranked[0][0] : -Infinity), z = Math.exp(base - best);
      ranked.forEach(function (r) { z += Math.exp(r[0] - best); });
      var conf = ranked.length ? 1 - Math.exp(base - best) / z : 0;
      out.push({ start: t[0], end: t[1], word: w, kind: known ? 'context' : 'form',
        suggestions: ranked.slice(0, MAX_SUGGEST).map(function (r) { return r[1]; }), confidence: Math.round(conf * 1000) / 1000 });
    });
    return out;
  };

  function parse(wordsTsv, pairsTsv, dictTxt) {
    var words = new Map(), pairs = new Map(), dict = new Set();
    wordsTsv.split('\n').forEach(function (l) { if (l) { var p = l.split('\t'); words.set(p[0], +p[1]); } });
    (pairsTsv || '').split('\n').forEach(function (l) { if (l) { var p = l.split('\t'); pairs.set(p[0] + ' ' + p[1], +p[2]); } });
    (dictTxt || '').split('\n').forEach(function (l) { if (l.trim()) dict.add(l.trim()); });
    return new Checker(words, pairs, dict);
  }
  api.Checker = Checker; api.edits = edits; api.norm = norm; api.tokens = tokens; api.parse = parse;
  // fetch the data files from base (a folder URL ending in /) and make a checker
  api.load = function (base) {
    var get = function (n, need) { return fetch(base + n).then(function (r) { if (r.ok) return r.text(); if (need) throw new Error(n + ': ' + r.status); return ''; }); };
    return Promise.all([get('words.tsv', true), get('pairs.tsv', true), get('dictionary.txt', false)]).then(function (t) { return parse(t[0], t[1], t[2]); });
  };
  api.fromFiles = function (dir) {
    var fs = require('fs'), p = require('path'), read = function (n) { var f = p.join(dir, n); return fs.existsSync(f) ? fs.readFileSync(f, 'utf8') : ''; };
    return parse(read('words.tsv'), read('pairs.tsv'), read('dictionary.txt'));
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.KNTC = api;
})(this);
