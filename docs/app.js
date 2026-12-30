// Kannada line OCR in the browser: find lines on a page, read each with the ONNX model.
const H = 40, MAX_W = 1200;  // must match synth.HEIGHT and synth.to_input
const params = new URLSearchParams(location.search);
const MODEL_DIR = (params.get('model') || 'model').replace(/[^\w\-./]/g, '');
ort.env.wasm.numThreads = 1;
let session, meta, letters, words;
const $ = id => document.getElementById(id);

async function loadModel() {
  meta = await (await fetch(`${MODEL_DIR}/model.json`)).json();
  const opts = { executionProviders: ['wasm'] };  // the 8-bit copy is a quarter of the download and reads the same
  session = params.has('full') ? null : await ort.InferenceSession.create(`${MODEL_DIR}/model-int8.onnx`, opts).catch(() => null);
  session = session || await ort.InferenceSession.create(`${MODEL_DIR}/model.onnx`, opts);
  const fmt = n => n == null ? '?' : Number(n).toLocaleString('en-IN');
  $('model').innerHTML =
    `<div>Model: <b>${meta.name || 'step ' + fmt(meta.step)}</b>, trained on ${fmt(meta.lines_seen)} lines ` +
    `(${(meta.fonts || '').replace(/fonts\//g, '').split(/[,;]/).map(f => f[0].toUpperCase() + f.slice(1)).join(' + ')} fonts), exported ${meta.exported}.</div>` +
    (meta.cer != null ? `<div>On the ${meta.pages} MILE-IISc test pages it gets <span class="num">${meta.cer}%</span> of characters wrong` +
      (meta.cer_letter_model != null ? `, or <span class="num">${meta.cer_letter_model}%</span> read with the letter model` : '') +
      (meta.tesseract_cer != null ? `; Tesseract's best Kannada model gets <span class="num">${meta.tesseract_cer}%</span>.` : '.') + '</div>' : '');
  fetch(`${MODEL_DIR}/lm.json`).then(r => r.ok ? r.json() : null).then(d => {
    if (!d) return;
    letters = new Letters(d);
    $('lm-opt').hidden = false;
  }).catch(() => {});
  // word lists (docs/words/README.md) to underline words that may be misread
  Promise.all(['ck', 'alar', 'checked'].map(n => fetch(`words/${n}.txt`).then(r => r.ok ? r.text() : ''))).then(ts => {
    const s = new Set(ts.join('\n').split('\n').filter(Boolean));
    if (!s.size) return;
    words = s;
    if (ours && !ours.res.some(r => r.fixed != null)) showLines($('ours'), ours.res);
    if (tess) showLines($('tess'), tess.lines);
    if (ours) score();
  }).catch(() => {});
}

// ---------- words not in the word lists (a port of lexicon.py) ----------
const WORD = /([\u0C80-\u0CFF\u200C\u200D]+)/;
function known(w) {
  const c = Lex.clean(w);
  return !c || /^[\u0CE6-\u0CEF]+$/.test(c) || words.has(Lex.norm(c)) || Lex.candidates(c).some(x => words.has(x));
}
function markWords(el, text) {  // the text, with words not in the lists underlined
  el.textContent = '';
  if (!words || !text) { el.textContent = text || '—'; return; }
  text.split(WORD).forEach((p, i) => {
    if (i % 2 && !known(p)) { const u = document.createElement('span'); u.className = 'unk'; u.title = 'Not in the word lists: check this word'; u.textContent = p; el.append(u); }
    else el.append(p);
  });
}
function wordShare(lines) {  // share of a reading's words found in the lists
  let n = 0, f = 0;
  for (const l of lines) for (const w of (l.fixed ?? l.text ?? '').split(WORD).filter((p, i) => i % 2)) { n++; f += known(w); }
  return n ? Math.round(100 * f / n) : null;
}

// ---------- letter model and beam search (a port of lm.py) ----------
class Letters {  // Witten-Bell interpolated letter n-gram
  constructor({ order, counts }) { this.order = order; this.counts = counts; this.tot = {}; this.cache = new Map(); }
  logp(h, c) {
    h = h.slice(-(this.order - 1));
    const key = h + '\u0000' + c;
    let v = this.cache.get(key);
    if (v !== undefined) return v;
    let p = 1 / 200;
    for (let k = 0; k <= h.length; k++) {
      const ctx = h.slice(h.length - k), cs = this.counts[ctx];
      if (!cs) break;
      let t = this.tot[ctx];
      if (!t) { const vals = Object.values(cs); t = this.tot[ctx] = [vals.reduce((a, b) => a + b, 0), vals.length]; }
      p = ((cs[c] || 0) + t[1] * p) / (t[0] + t[1]);
    }
    v = Math.log(p);
    if (this.cache.size < 500000) this.cache.set(key, v);
    return v;
  }
}

const NEG = -1e30;
const lse = (a, b) => { if (a < b) [a, b] = [b, a]; return b <= NEG ? a : a + Math.log1p(Math.exp(b - a)); };

// CTC prefix beam search over softmax rows P (T x C, column 0 the blank); same scoring as lm.beam
function beam(P, T, C, chars, lm, alpha = 0.3, beta = 0.2, width = 12, prune = 1e-3) {
  let beams = new Map([['', [0, NEG, 0]]]);
  for (let t = 0; t < T; t++) {
    const row = i => Math.log(Math.max(P[t * C + i], 1e-12)), cand = [];
    for (let k = 1; k < C; k++) if (P[t * C + k] > prune) cand.push(k);
    const nb = new Map(), get = p => { let e = nb.get(p); if (!e) nb.set(p, e = [NEG, NEG, 0, true]); return e; };
    const blank = row(0);
    for (const [pre, [pb, pnb, sc]] of beams) {
      const tot = lse(pb, pnb);
      let e = get(pre); e[0] = lse(e[0], tot + blank); e[2] = sc; e[3] = false;
      const last = pre ? pre[pre.length - 1] : null;
      for (const k of cand) {
        const c = chars[k], r = row(k);
        let nw;
        if (c === last) { e = get(pre); e[1] = lse(e[1], pnb + r); e[2] = sc; e[3] = false; nw = pb + r; }
        else nw = tot + r;
        const p2 = pre + c, e2 = get(p2);
        if (e2[3]) { e2[2] = sc + alpha * lm.logp(pre, c) + beta; e2[3] = false; }
        e2[1] = lse(e2[1], nw);
      }
    }
    beams = new Map([...nb].sort((a, b) => lse(b[1][0], b[1][1]) + b[1][2] - lse(a[1][0], a[1][1]) - a[1][2]).slice(0, width));
  }
  let best = '', bs = -Infinity;
  for (const [pre, [pb, pnb, sc]] of beams) {
    const s = lse(pb, pnb) + sc + alpha * lm.logp(pre, '\n');
    if (s > bs) { bs = s; best = pre; }
  }
  return best;
}

// ---------- image helpers (grey Uint8Array + width/height) ----------
function toGrey(canvas) {
  const { width: w, height: h } = canvas, d = canvas.getContext('2d').getImageData(0, 0, w, h).data;
  const g = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) g[i] = (d[4 * i] * 299 + d[4 * i + 1] * 587 + d[4 * i + 2] * 114) / 1000;
  return { g, w, h };
}

function otsu(g) {
  const hist = new Float64Array(256);
  for (const v of g) hist[v]++;
  let sum = 0; for (let i = 0; i < 256; i++) sum += i * hist[i];
  let wB = 0, sB = 0, best = 0, t = 128;
  for (let i = 0; i < 256; i++) {
    wB += hist[i]; if (!wB) continue;
    const wF = g.length - wB; if (!wF) break;
    sB += i * hist[i];
    const d = sB / wB - (sum - sB) / wF, v = wB * wF * d * d;
    if (v > best) { best = v; t = i; }
  }
  return t;
}

// Area-average resample along one axis (like cv2.INTER_AREA); src is Float32Array [rows][n]
function area1d(src, rows, n, m) {
  const out = new Float32Array(rows * m), s = n / m;
  for (let j = 0; j < m; j++) {
    const a = j * s, b = a + s;
    for (let r = 0; r < rows; r++) {
      let acc = 0;
      for (let k = Math.floor(a); k < Math.min(Math.ceil(b), n); k++) acc += src[r * n + k] * (Math.min(b, k + 1) - Math.max(a, k));
      out[r * m + j] = acc / s;
    }
  }
  return out;
}
const transpose = (a, r, c) => { const o = new Float32Array(r * c); for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) o[j * r + i] = a[i * c + j]; return o; };

// Grey crop -> float32 [40, W], ink high, as synth.to_input
function toInput(g, w, h) {
  const w2 = Math.max(8, Math.min(MAX_W, Math.round(w * H / h)));
  let a = area1d(Float32Array.from(g), h, w, w2);           // h x w2
  a = transpose(area1d(transpose(a, h, w2), w2, h, H), w2, H); // H x w2
  const s = Float32Array.from(a).sort(), pct = p => { const x = p / 100 * (s.length - 1), i = Math.floor(x); return s[i] + (s[Math.min(i + 1, s.length - 1)] - s[i]) * (x - i); };
  const lo = pct(2), hi = pct(98), den = Math.max(hi - lo, 1);
  for (let i = 0; i < a.length; i++) a[i] = Math.min(1, Math.max(0, (hi - a[i]) / den));
  return { data: a, w: w2 };
}

async function readLine(g, w, h) {
  const x = toInput(g, w, h);
  const out = await session.run({ image: new ort.Tensor('float32', x.data, [1, 1, H, x.w]) });
  const [, T, C] = out.logits.dims, L = out.logits.data;
  let prev = 0, s = '', pSum = 0, n = 0;
  for (let t = 0; t < T; t++) {
    let k = 0; for (let c = 1; c < C; c++) if (L[t * C + c] > L[t * C + k]) k = c;
    if (k !== prev && k !== 0) {
      let z = 0; for (let c = 0; c < C; c++) z += Math.exp(L[t * C + c] - L[t * C + k]);
      s += meta.chars[k]; pSum += 1 / z; n++;  // softmax probability of the character it chose
    }
    prev = k;
  }
  if (letters && $('lm').checked) {  // confidence stays that of the greedy reading
    const P = new Float32Array(T * C);
    for (let t = 0; t < T; t++) {
      let m = -Infinity, z = 0;
      for (let c = 0; c < C; c++) m = Math.max(m, L[t * C + c]);
      for (let c = 0; c < C; c++) z += (P[t * C + c] = Math.exp(L[t * C + c] - m));
      for (let c = 0; c < C; c++) P[t * C + c] /= z;
    }
    s = beam(P, T, C, meta.chars, letters);
  }
  return { text: s, conf: n ? 100 * pSum / n : 0 };
}

// ---------- page layout ----------
function skewAngle({ g, w, h }, t) {
  const f = Math.max(1, Math.ceil(w / 1000)), pts = [];
  for (let y = 0; y < h; y += f) for (let x = 0; x < w; x += f) if (g[y * w + x] < t) pts.push(x, y);
  let best = 0, bestScore = -1;
  for (let deg = -5; deg <= 5.001; deg += 0.25) {
    const r = deg * Math.PI / 180, sn = Math.sin(r), cs = Math.cos(r), bins = new Map();
    for (let i = 0; i < pts.length; i += 2) { const b = Math.round((pts[i + 1] * cs - pts[i] * sn) / f); bins.set(b, (bins.get(b) || 0) + 1); }
    const keys = [...bins.keys()].sort((a, b) => a - b);
    let sc = 0; for (let i = 1; i < keys.length; i++) { const d = bins.get(keys[i]) - (keys[i] - keys[i - 1] === 1 ? bins.get(keys[i - 1]) : 0); sc += d * d; }
    if (sc > bestScore) { bestScore = sc; best = deg; }
  }
  return best;
}

function rotate(canvas, deg) {
  const c = document.createElement('canvas'); c.width = canvas.width; c.height = canvas.height;
  const x = c.getContext('2d'); x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height);
  x.translate(c.width / 2, c.height / 2); x.rotate(-deg * Math.PI / 180); x.drawImage(canvas, -c.width / 2, -c.height / 2);
  return c;
}

function findLines({ g, w, h }, t, pageMed) {
  const ink = new Uint8Array(w * h); for (let i = 0; i < w * h; i++) ink[i] = g[i] < t;
  // drop scanner borders: columns or rows that are mostly ink
  const col = new Float32Array(w), row = new Float32Array(h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (ink[y * w + x]) { col[x]++; row[y]++; }
  for (let x = 0; x < w; x++) if (col[x] > 0.5 * h) for (let y = 0; y < h; y++) if (ink[y * w + x]) { ink[y * w + x] = 0; row[y]--; }
  const minInk = Math.max(2, 0.003 * w);
  let runs = [];
  for (let y = 0, s = -1; y <= h; y++) {
    const on = y < h && row[y] > minInk && row[y] < 0.6 * w;
    if (on && s < 0) s = y;
    if (!on && s >= 0) { runs.push([s, y]); s = -1; }
  }
  for (let i = 1; i < runs.length; i++) if (runs[i][0] - runs[i - 1][1] <= 2) { runs[i - 1][1] = runs[i][1]; runs.splice(i--, 1); }
  const hs = runs.map(r => r[1] - r[0]).filter(x => x >= 8).sort((a, b) => a - b);
  if (!hs.length) return [];
  if (pageMed === 'measure') return hs[hs.length >> 1];
  const med = pageMed || hs[hs.length >> 1];
  // fold thin bands (dots, vowel signs, subscript consonants) into the nearest line
  for (let i = 0; i < runs.length; i++) {
    const [a, b] = runs[i]; if (b - a >= 0.45 * med || runs.length < 2) continue;
    const up = i > 0 ? a - runs[i - 1][1] : 1e9, dn = i < runs.length - 1 ? runs[i + 1][0] - b : 1e9;
    if (Math.min(up, dn) > 0.6 * med) continue;
    if (up <= dn) runs[i - 1][1] = b; else runs[i + 1][0] = a;
    runs.splice(i--, 1);
  }
  // split bands that hold two or more touching lines at the lightest rows
  const out = [];
  for (const [a, b] of runs) {
    const k = Math.round((b - a) / med);
    if (k < 2 || (b - a) < 1.7 * med) {
      // two tightly set lines (verse) joined only by the subscripts between them: cut at a deep, clear valley
      const r = Math.round(0.6 * med);
      if (b - a >= 1.3 * med && b - a - 2 * r > 0) {
        let m = a + r, top = 0, up = 0, dn = 0;
        for (let y = a + r; y < b - r; y++) if (row[y] < row[m]) m = y;
        for (let y = a; y < b; y++) { top = Math.max(top, row[y]); if (y < m) up = Math.max(up, row[y]); else dn = Math.max(dn, row[y]); }
        if (row[m] <= 0.1 * top && up >= 0.5 * top && dn >= 0.5 * top) { out.push([a, m], [m, b]); continue; }
      }
      out.push([a, b]); continue;
    }
    const pc = label(i => ink[a * w + i], w, b - a), hs = [];
    for (let r = 0; r < pc.k; r++) if (pc.area[r] >= 0.1 * med * med) hs.push(pc.y1[r] - pc.y0[r] + 1);
    hs.sort((x, y) => x - y);
    if (hs.length && (hs.length % 2 ? hs[hs.length >> 1] : (hs[hs.length / 2 - 1] + hs[hs.length / 2]) / 2) > 0.9 * med) { out.push([a, b]); continue; }  // letters as tall as a line: one line in bigger type
    let s = a; const cut = [];
    for (let j = 1; j < k; j++) {
      const c = a + Math.round(j * (b - a) / k), r = Math.round(med * 0.3);
      let m = c; for (let y = c - r; y <= c + r; y++) if (row[y] < row[m]) m = y;
      cut.push([s, m]); s = m;
    }
    cut.push([s, b]);
    // a part far shorter than a line is the subscripts of a line in bigger type, not a line of its own
    const keep = [];  // a part far shorter than a line is the subscripts of the line above (or bigger type): join it on
    for (const [x, y] of cut) {
      const l = keep[keep.length - 1];
      if (l && (y - x < 0.6 * med || l[1] - l[0] < 0.6 * med)) l[1] = y; else keep.push([x, y]);
    }
    out.push(...keep);
  }
  return out.filter(([a, b]) => b - a >= 0.3 * med).map(([a, b]) => {
    const on = new Uint8Array(w);
    for (let y = a; y < b; y++) for (let x = 0; x < w; x++) if (ink[y * w + x]) on[x] = 1;
    const cols = []; for (let x = 0; x < w; x++) if (on[x]) cols.push(x);
    const kept = trimEnds(cols, ink, w, a, b, med);
    const l = kept.length ? kept[0] : w, r = kept.length ? kept[kept.length - 1] : 0;
    const p = Math.max(4, Math.round(0.15 * (b - a)));
    return [Math.max(0, l - p), Math.max(0, a - p), Math.min(w, r + p + 1), Math.min(h, b + p)];
  }).filter(([l, , r]) => r > l);
}

// a line's ink columns without a lone thin stroke far out at either end (a dash of a drawing, a stray mark): one
// narrower than a third of the line height, as tall as half of it, and further off than one and a half (as read_page.py)
function trimEnds(cols, ink, w, a, b, med) {
  for (;;) {
    if (cols.length < 2) return cols;
    const cut = []; for (let i = 1; i < cols.length; i++) if (cols[i] - cols[i - 1] > 0.5 * med) cut.push(i);
    if (!cut.length) return cols;
    let done = true;
    for (const [g, keep] of [[cols.slice(0, cut[0]), cols.slice(cut[0])], [cols.slice(cut[cut.length - 1]), cols.slice(0, cut[cut.length - 1])]]) {
      const far = g[0] > keep[keep.length - 1] ? g[0] - keep[keep.length - 1] : keep[0] - g[g.length - 1];
      let top = b, bot = -1;
      for (let y = a; y < b; y++) for (let x = g[0]; x <= g[g.length - 1]; x++) if (ink[y * w + x]) { if (y < top) top = y; bot = y; }
      if (g[g.length - 1] - g[0] + 1 < 0.3 * med && bot - top + 1 > 0.5 * med && far > 1.5 * med) { cols = keep; done = false; break; }
    }
    if (done) return cols;
  }
}

// ---------- page layout: frames, pictures, columns (same as read_page.py) ----------
// remove ink pieces far bigger than a letter (frames, rules, pictures); returns the ink mask and letter height x
// ink pieces (8-connected): a label per pixel (-1 for paper) and each piece's box and area
function label(isInk, w, h) {
  const n = w * h, lab = new Int32Array(n).fill(-1), par = [];
  const find = i => { while (par[i] !== i) i = par[i] = par[par[i]]; return i; };
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x; if (!isInk(i)) continue;
    let m = -1;
    for (const j of [i - 1, i - w - 1, i - w, i - w + 1]) {
      if (j < 0 || (j === i - 1 && x === 0) || (j === i - w - 1 && x === 0) || (j === i - w + 1 && x === w - 1) || lab[j] < 0) continue;
      const r = find(lab[j]);
      if (m < 0) m = r; else if (r !== m) { par[Math.max(r, m)] = Math.min(r, m); m = Math.min(r, m); }
    }
    if (m < 0) { m = par.length; par.push(m); }
    lab[i] = m;
  }
  const k = par.length, x0 = new Int32Array(k).fill(w), x1 = new Int32Array(k), y0 = new Int32Array(k).fill(h), y1 = new Int32Array(k), area = new Int32Array(k);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x; if (lab[i] < 0) continue;
    const r = lab[i] = find(lab[i]);
    area[r]++; if (x < x0[r]) x0[r] = x; if (x > x1[r]) x1[r] = x; if (y < y0[r]) y0[r] = y; if (y > y1[r]) y1[r] = y;
  }
  return { lab, k, x0, x1, y0, y1, area };
}

function clean({ g, w, h }, t) {
  const n = w * h, { lab, k, x0, x1, y0, y1, area } = label(i => g[i] < t, w, h);
  const hs = [];
  for (let r = 0; r < k; r++) if (area[r] >= 15 && y1[r] - y0[r] + 1 >= 5) hs.push(y1[r] - y0[r] + 1);
  hs.sort((a, b) => a - b);
  const xh = hs.length ? (hs.length % 2 ? hs[hs.length >> 1] : (hs[hs.length / 2 - 1] + hs[hs.length / 2]) / 2) : 20;
  const big = new Uint8Array(k);
  for (let r = 0; r < k; r++) {
    if (!area[r]) continue;
    const cw = x1[r] - x0[r] + 1, ch = y1[r] - y0[r] + 1;
    big[r] = (cw > 6 * xh && ch > 6 * xh) || (cw > 30 * xh && ch < 0.6 * xh) || (ch > 15 * xh && cw < xh);
  }
  picture({ lab, k, x0, x1, y0, y1, area }, big, xh, w);
  // letter-sized pieces only (gutters are found on these), and specks far smaller than a dot (whited out)
  const keep = new Uint8Array(k), speck = new Uint8Array(k);
  for (let r = 0; r < k; r++) {
    if (!area[r] || big[r]) continue;
    const cw = x1[r] - x0[r] + 1, ch = y1[r] - y0[r] + 1;
    keep[r] = ch <= 4 * xh && cw <= 6 * xh && area[r] >= Math.max(6, 0.02 * xh * xh) && area[r] >= 0.08 * cw * ch;
    speck[r] = area[r] < Math.max(4, 0.02 * xh * xh);
  }
  const ink = new Uint8Array(n), gone = new Uint8Array(n), letters = new Uint8Array(n), specks = new Uint8Array(n);
  for (let i = 0; i < n; i++) if (lab[i] >= 0) {
    const r = lab[i]; if (big[r]) gone[i] = 1; else { ink[i] = 1; letters[i] = keep[r]; specks[i] = speck[r]; }
  }
  return { ink, gone, letters, specks, x: xh };
}

// the pieces of drawings that are not big themselves (same as read_page.py): a big piece that is mostly ink marks its
// box, every piece centred in such a box goes, and so does every piece that is not letter-shaped, or smaller than a
// full stop, and touches one, which then marks its own box too (the separate strokes and dotted lines of a drawing)
function picture({ lab, k, x0, x1, y0, y1, area }, big, xh, w) {
  const p = 0.5 * xh, zones = [], W = r => x1[r] - x0[r] + 1, H = r => y1[r] - y0[r] + 1;
  // true when most of a piece's ink lies on rows or columns it fills across: a table's rules, not a picture
  const grid = r => {
    const rw = new Float64Array(H(r)), cl = new Float64Array(W(r));
    for (let y = y0[r]; y <= y1[r]; y++) for (let x = x0[r]; x <= x1[r]; x++) if (lab[y * w + x] === r) { rw[y - y0[r]]++; cl[x - x0[r]]++; }
    let on = 0;
    for (let y = y0[r]; y <= y1[r]; y++) for (let x = x0[r]; x <= x1[r]; x++)
      if (lab[y * w + x] === r && (rw[y - y0[r]] >= 0.8 * W(r) || cl[x - x0[r]] >= 0.8 * H(r))) on++;
    return on > 0.5 * area[r];
  };
  for (let r = 0; r < k; r++) if (big[r] && area[r] >= 0.12 * W(r) * H(r) && W(r) >= 2 * xh && H(r) >= 2 * xh && !grid(r))
    zones.push([x0[r] - p, y0[r] - p, x1[r] + 1 + p, y1[r] + 1 + p]);  // rules and tables keep their text
  if (!zones.length) return;
  const letter = r => H(r) <= 4 * xh && W(r) <= 6 * xh && area[r] >= 0.08 * W(r) * H(r) && area[r] >= 0.1 * xh * xh;
  for (let pass = 0; pass < 60; pass++) {
    const add = [];
    for (let r = 0; r < k; r++) {
      if (!area[r] || big[r]) continue;
      const cx = x0[r] + W(r) / 2, cy = y0[r] + H(r) / 2, l = letter(r);
      const hit = zones.some(([a, b, c, d]) => (a <= cx && cx <= c && b <= cy && cy <= d) || (!l && a < x1[r] + 1 && x0[r] < c && b < y1[r] + 1 && y0[r] < d));
      if (hit) { big[r] = 1; if (!l && area[r] >= 0.1 * xh * xh) add.push([x0[r] - p, y0[r] - p, x1[r] + 1 + p, y1[r] + 1 + p]); }
    }
    if (!add.length) break;  // the boxes did not grow, so nothing more can touch them
    zones.push(...add);
  }
}

// white out the removed pieces, two pixels wider, in a copy of the grey page
function whiteOut({ g, w, h }, gone) {
  const a = new Uint8Array(w * h), o = Uint8Array.from(g);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (gone[y * w + x]) for (let d = -2; d <= 2; d++) if (x + d >= 0 && x + d < w) a[y * w + x + d] = 1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (a[y * w + x]) for (let d = -2; d <= 2; d++) if (y + d >= 0 && y + d < h) o[(y + d) * w + x] = 255;
  return { g: o, w, h };
}

// text blocks in reading order (recursive XY cut) on the letters-only mask; [blocks, whether a column gutter was found].
// A gutter is a run of pixel columns that is blank in most bands three letters high, so a picture or rule crossing it
// doesn't join the columns (same as read_page.py).
function blocks(ink, w, h, x, box = [0, 0, w, h], depth = 0) {
  let [l, t, r, b] = box;
  const prof = (l, t, r, b) => {
    const cols = new Int32Array(r - l), rows = new Int32Array(b - t);
    for (let y = t; y < b; y++) for (let c = l; c < r; c++) if (ink[y * w + c]) { cols[c - l]++; rows[y - t]++; }
    return [cols, rows];
  };
  let [cols, rows] = prof(l, t, r, b);
  const first = a => a.findIndex(v => v > 0), last = a => { for (let i = a.length - 1; i >= 0; i--) if (a[i] > 0) return i; return -1; };
  if (first(cols) < 0 || depth > 8) return [[], false];
  [l, r, t, b] = [l + first(cols), l + last(cols) + 1, t + first(rows), t + last(rows) + 1];
  [, rows] = prof(l, t, r, b);
  const k = Math.max(1, Math.floor(x / 3)), bh = Math.max(1, Math.floor(3 * x)), nb = Math.max(1, Math.floor((b - t) / bh)), W2 = r - l;
  const band = new Float32Array(W2), has = new Uint8Array(W2), pre = new Int32Array(W2 + 1), bands = new Uint8Array(nb * W2);
  for (let i = 0; i < nb; i++) {
    has.fill(0);
    for (let y = t + i * bh; y < Math.min(b, t + (i + 1) * bh); y++) for (let c = l; c < r; c++) if (ink[y * w + c]) has[c - l] = 1;
    for (let c = 0; c < W2; c++) pre[c + 1] = pre[c] + has[c];
    for (let c = 0; c < W2; c++) if (pre[Math.min(W2, c + k + 1)] > pre[Math.max(0, c - k)]) { band[c]++; bands[i * W2 + c] = 1; }  // ink within k pixels
  }
  for (let c = 0; c < W2; c++) band[c] /= nb;
  const gap = (p, size, lo, hi, blank) => {  // the widest run at or under blank, of at least size, with lo..hi of the extent on each side
    let best = null;
    for (let i = 0, s = -1; i <= p.length; i++) {
      const v = i < p.length && p[i] <= blank;
      if (v && s < 0) s = i;
      if (!v && s >= 0) {
        if (i - s >= size && s >= lo * p.length && p.length - i >= hi * p.length && (!best || i - s > best[1] - best[0])) best = [s, i];
        s = -1;
      }
    }
    return best;
  };
  if (b - t > 4 * x) {
    let g = nb >= 8 ? gap(band, Math.max(x, 0.005 * w), 0.15, 0.15, 0.25) : null;
    if (g && (g[0] < 10 * x || W2 - g[1] < 10 * x)) g = null;  // a column holds at least ten letters a line; narrower splits are gaps between words
    if (!g && nb >= 8) {
      // a margin strip of stacked single letters (a running title set downwards) beside a wide column, set apart by a
      // clear gutter: left out, as its letters would only make one-letter lines (same as read_page.py)
      const blank = c => c < W2 && band[c] <= 0.25;
      for (let i = 1; i < W2; i++) {
        if (!blank(i) || blank(i - 1)) continue;
        let j = i; while (blank(j)) j++;
        const [c0, c1] = i < 3 * x ? [0, i] : [j, W2], on = [];
        for (let q = 0; q < nb; q++) { let a = 0; for (let c = c0; c < c1 && !a; c++) a = bands[q * W2 + c]; on.push(a); }
        const f = on.indexOf(1), e = on.lastIndexOf(1);  // a stack has a letter in nearly every band; verse numbers come seldom
        const stack = f >= 0 && on.slice(f, e + 1).reduce((s, v) => s + v, 0) / (e - f + 1) >= 0.6;
        if (stack && j - i >= 1.5 * x && ((i < 3 * x && W2 - j >= 10 * x) || (W2 - j < 3 * x && i >= 10 * x)))
          return [blocks(ink, w, h, x, i < 3 * x ? [l + j, t, r, b] : [l, t, l + i, b], depth + 1)[0], true];
      }
    }
    if (g) {
      const A = blocks(ink, w, h, x, [l, t, l + g[0], b], depth + 1), C = blocks(ink, w, h, x, [l + g[1], t, r, b], depth + 1);
      return [A[0].concat(C[0]), true];
    }
  }
  const g = gap(rows, 2 * x, 0, 0, 0);
  if (g) {
    const A = blocks(ink, w, h, x, [l, t, r, t + g[0]], depth + 1), C = blocks(ink, w, h, x, [l, t + g[1], r, b], depth + 1);
    if (A[1] || C[1]) return [A[0].concat(C[0]), true];
  }
  return [[[l, t, r, b]], false];
}

// the distance from one text line to the next in a block, from the repeat in its row profile, or null. On tightly set
// pages the line finder sees two lines as one band, so the page-wide line height comes out double (same as read_page.py)
function pitch({ g, w, h }, t) {
  if (h < 40) return null;
  const row = new Float64Array(h);
  for (let y = 0; y < h; y++) for (let c = 0; c < w; c++) if (g[y * w + c] < t) row[y]++;
  let mx = 0, mean = 0; for (const v of row) { mx = Math.max(mx, v); mean += v / h; }
  if (mx <= 0) return null;
  for (let y = 0; y < h; y++) row[y] -= mean;
  // the block's letter height, with heads set apart from their letters (some faces draw the top stroke detached) joined on
  const pc = label(i => { const y = (i / w) | 0; for (let d = -2; d <= 2; d++) if (y + d >= 0 && y + d < h && g[i + d * w] < t) return true; return false; }, w, h), hs = [];
  for (let q = 0; q < pc.k; q++) if (pc.area[q] >= 15 && pc.y1[q] - pc.y0[q] + 1 >= 5) hs.push(pc.y1[q] - pc.y0[q] + 1);
  hs.sort((a, b) => a - b);
  const lh = hs.length ? (hs.length % 2 ? hs[hs.length >> 1] : (hs[hs.length / 2 - 1] + hs[hs.length / 2]) / 2) : 20;
  const lo = Math.max(12, Math.floor(1.6 * lh));
  if (h < 3 * lo) return null;
  const n = h >> 1, ac = new Float64Array(n);
  for (let d = 0; d < n; d++) { let s = 0; for (let y = 0; y + d < h; y++) s += row[y] * row[y + d]; ac[d] = s; }
  const a0 = ac[0] || 1; for (let d = 0; d < n; d++) ac[d] /= a0;
  let i = lo; for (let d = lo; d < n; d++) if (ac[d] > ac[i]) i = d;
  for (let d = 2; d < 5; d++) {  // the first strong peak, not a multiple of it
    const j = Math.round(i / d), s0 = Math.max(lo, j - 3);
    if (j < lo) continue;
    let m = s0; for (let q = s0; q < Math.min(n, j + 4); q++) if (ac[q] > ac[m]) m = q;
    if (ac[m] > 0.6 * ac[i]) { i = m; break; }
  }
  return ac[i] > 0.15 ? i : null;
}

const NUMBER = /^[\s0-9೦-೯.\-–—()\[\]|]+$/;

// frames and pictures out, columns split, lines found in each: [boxes, cleaned grey page]
function layout(grey, t, columns = true) {
  const { gone, letters, specks, x } = clean(grey, t);
  grey = whiteOut(grey, gone);
  for (let i = 0; i < specks.length; i++) if (specks[i]) grey.g[i] = 255;  // scan specks in every row hide the gaps between lines
  const bl = columns ? blocks(letters, grey.w, grey.h, x)[0] : [];
  let keep = grey;
  if (bl.length > 1) {  // the line height from the columns alone, not from margin strips left out
    keep = { g: new Uint8Array(grey.w * grey.h).fill(255), w: grey.w, h: grey.h };
    for (const [l, tp, r, b] of bl) for (let y = tp; y < b; y++) keep.g.set(grey.g.subarray(y * grey.w + l, y * grey.w + r), y * grey.w + l);
  }
  const med = findLines(keep, t, 'measure');
  const boxes = [];
  for (const [l, tp, r, b] of bl.length > 1 ? bl : [[0, 0, grey.w, grey.h]]) {
    if (b - tp < 0.6 * x) continue;  // a thin block is a broken rule, not text
    const part = crop(grey, [l, tp, r, b]), p = pitch(part, t);
    const m = p && typeof med === 'number' && med / p >= 1.6 && med / p <= 4.5 ? p : med;  // two to four lines run together
    for (const [bl2, bt, br, bb] of findLines(part, t, m)) boxes.push([bl2 + l, bt + tp, br + l, bb + tp]);
  }
  // a box with fewer than two letter-high pieces centred in it (a dash, a row of dots) is no line (as read_page.py)
  const pc = label(i => grey.g[i] < t, grey.w, grey.h), tall = [];
  for (let r = 0; r < pc.k; r++) if (pc.area[r] && pc.y1[r] - pc.y0[r] + 1 >= 0.6 * x) tall.push(r);
  pc.within = (q, [l, tp, r, b]) => { const cx = (pc.x0[q] + pc.x1[q] + 1) / 2, cy = (pc.y0[q] + pc.y1[q] + 1) / 2; return cx >= l && cx < r && cy >= tp && cy < b; };
  const kept = boxes.filter(bx => { const q = tall.filter(r => pc.within(r, bx)); return q.length >= 2 || q.some(r => pc.x1[r] - pc.x0[r] + 1 >= 1.5 * x && pc.x1[r] - pc.x0[r] + 1 <= 4 * x && pc.area[r] >= 0.5 * x * x); });  // or one letter-sized cluster, like a verse number
  pc.homed = new Uint8Array(pc.k);
  for (let q = 0; q < pc.k; q++) if (pc.area[q]) pc.homed[q] = kept.some(bx => pc.within(q, bx));
  return [kept, grey, pc];
}

// a line's picture with the ink pieces centred in another line's box whited out (as read_page.py)
function lineCrop(grey, box, pc) {
  const c = crop(grey, box);
  if (!pc) return c;
  const [l, tp, r, b] = box, mine = new Map();
  for (let y = tp; y < b; y++) for (let x = l; x < r; x++) {
    const q = pc.lab[y * grey.w + x]; if (q < 0 || !pc.homed[q]) continue;
    if (!mine.has(q)) mine.set(q, pc.within(q, box));
    if (!mine.get(q)) c.g[(y - tp) * c.w + x - l] = 255;
  }
  return c;
}

function crop({ g, w }, [l, t, r, b]) {
  const cw = r - l, ch = b - t, o = new Uint8Array(cw * ch);
  for (let y = 0; y < ch; y++) o.set(g.subarray((t + y) * w + l, (t + y) * w + r), y * cw);
  return { g: o, w: cw, h: ch };
}

function cropURL(canvas, [l, t, r, b]) {
  const c = document.createElement('canvas'); c.width = r - l; c.height = b - t;
  c.getContext('2d').drawImage(canvas, l, t, r - l, b - t, 0, 0, r - l, b - t);
  return c.toDataURL('image/jpeg', 0.85);
}

// canvas -> [{box, text, src}]; exposed for tests
async function ocrCanvas(canvas, mode, onProgress = () => {}, columns = $('cols') ? $('cols').checked : true) {
  let grey = toGrey(canvas), t = otsu(grey.g), boxes, pc = null;
  if (mode === 'line') {
    boxes = [[0, 0, grey.w, grey.h]];  // the whole image is the line, as in training and scoring
  } else {
    const deg = skewAngle(grey, t);
    if (Math.abs(deg) >= 0.25) {
      canvas = rotate(canvas, deg); grey = toGrey(canvas);
      const t2 = otsu(grey.g);  // on grey paper (a phone photo) the white corners the turn leaves pull this up into the paper
      if (t2 - t <= 20) t = t2;
    }
    [boxes, grey, pc] = layout(grey, t, columns);
  }
  let res = [];
  for (let i = 0; i < boxes.length; i++) {
    onProgress(i, boxes.length);
    const c = lineCrop(grey, boxes[i], pc);
    res.push({ box: boxes[i], ...(await readLine(c.g, c.w, c.h)), src: cropURL(canvas, boxes[i]) });
  }
  if (mode !== 'line' && res.length > 2) for (const i of [res.length - 1, 0])  // a page number on its own line
    if (NUMBER.test(res[i].text) && res[i].box[2] - res[i].box[0] < 0.25 * grey.w) res.splice(i, 1);
  res.canvas = canvas;  // straightened, so the boxes fit it
  return res;
}
window.ocrCanvas = ocrCanvas;

// ---------- UI ----------
const PDFJS = 'https://cdn.jsdelivr.net/npm/pdfjs-dist@3.11.174/build/';
const isPDF = f => f.type === 'application/pdf' || /\.pdf$/i.test(f.name);
let pdfDoc = null, pdfFile = null;
async function pdfCanvas(file, n) {
  if (!window.pdfjsLib) await new Promise((ok, no) => {
    const s = document.createElement('script'); s.src = PDFJS + 'pdf.min.js'; s.onload = ok; s.onerror = () => no(new Error("the PDF reader didn't load")); document.head.append(s);
  });
  pdfjsLib.GlobalWorkerOptions.workerSrc = PDFJS + 'pdf.worker.min.js';
  if (pdfFile !== file) {
    pdfDoc = await pdfjsLib.getDocument({ data: new Uint8Array(await file.arrayBuffer()) }).promise; pdfFile = file;
    $('pdf-page').innerHTML = '';
    for (let i = 1; i <= pdfDoc.numPages; i++) $('pdf-page').append(new Option(i, i));
    $('pdf-n').textContent = `of ${pdfDoc.numPages}`;
  }
  $('pdf-page').value = n; $('pdf-pick').hidden = pdfDoc.numPages < 2;
  const page = await pdfDoc.getPage(n), v1 = page.getViewport({ scale: 1 });
  const v = page.getViewport({ scale: Math.min(5, 2600 / Math.max(v1.width, v1.height)) });  // about 300 dpi for an A4 page
  const c = document.createElement('canvas'); c.width = Math.round(v.width); c.height = Math.round(v.height);
  const x = c.getContext('2d'); x.fillStyle = '#fff'; x.fillRect(0, 0, c.width, c.height);
  await page.render({ canvasContext: x, viewport: v }).promise;
  return c;
}
async function fileToCanvas(file, n = 1) {
  if (isPDF(file)) return pdfCanvas(file, n);
  if ($('pdf-pick')) $('pdf-pick').hidden = true;
  const c = document.createElement('canvas');
  if (/\.tiff?$/i.test(file.name) || file.type === 'image/tiff') {
    const buf = await file.arrayBuffer(), ifd = UTIF.decode(buf)[0];
    UTIF.decodeImage(buf, ifd);
    c.width = ifd.width; c.height = ifd.height;
    c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(UTIF.toRGBA8(ifd)), ifd.width, ifd.height), 0, 0);
  } else {
    const img = await createImageBitmap(file);
    c.width = img.width; c.height = img.height;
    c.getContext('2d').drawImage(img, 0, 0);
  }
  const s = Math.min(1, 3500 / Math.max(c.width, c.height));  // shortcut: very large scans are scaled down for speed
  if (s === 1) return c;
  const d = document.createElement('canvas'); d.width = Math.round(c.width * s); d.height = Math.round(c.height * s);
  const x = d.getContext('2d'); x.imageSmoothingQuality = 'high'; x.drawImage(c, 0, 0, d.width, d.height);
  return d;
}

let lastText = '', tessText = '', tessWorker, runId = 0, ours = null, tess = null;
const secs = t0 => ((performance.now() - t0) / 1000).toFixed(1);
const pageConf = lines => { const n = lines.reduce((a, l) => a + l.text.length, 0); return n ? lines.reduce((a, l) => a + l.conf * l.text.length, 0) / n : 0; };

// one line per row, its confidence at the right; low ones marked
function showLines(el, lines) {
  el.innerHTML = '';
  lines.forEach((l, i) => {
    const li = document.createElement('li'), t = document.createElement('span'), c = document.createElement('span');
    markWords(t, l.fixed ?? l.text);
    if (el.id === 'ours') {  // our lines can be corrected in place, and downloaded as training lines
      t.contentEditable = 'plaintext-only'; t.spellcheck = false; t.title = 'Tap to correct this line';
      t.addEventListener('input', () => { l.fixed = t.textContent.replace(/\s+/g, ' ').trim(); li.classList.toggle('fixed', l.fixed !== l.text); fixCount(); drawText(); });
      t.addEventListener('blur', () => { if (l.fixed != null) markWords(t, l.fixed); });
    }
    c.className = 'conf' + (l.conf < 80 ? ' low' : ''); c.textContent = l.conf == null ? '' : Math.round(l.conf) + '%';
    li.append(t, c); el.append(li);
    li.addEventListener('click', () => select(el.id === 'ours' ? i : nearest(l.box), true));
  });
}

// ---------- the image being read, with its line boxes ----------
// The test page has the viewer with its divider; inscriptions.html shares this script with a plain viewer.
const STUDIO = !!$('view-text');
function showImage(canvas, title) {
  const fig = $('view-fig'), svg = $('view-boxes'), vb = `0 0 ${canvas.width} ${canvas.height}`;
  fig.querySelector('canvas')?.remove(); fig.prepend(canvas);
  svg.setAttribute('viewBox', vb); svg.innerHTML = '';
  $('view').hidden = false;
  if (!STUDIO) return;
  $('view-text').setAttribute('viewBox', vb); $('view-text').innerHTML = '';
  fig.style.setProperty('--aspect', canvas.width / canvas.height);  // fit the whole page on screen unless zoomed
  const was = $('view').classList.contains('empty');
  $('view').classList.remove('empty'); $('who').hidden = $('zoom').hidden = false;
  $('view-title').textContent = title || 'The page being read';
  document.querySelector('input[name=who][value=ours]').checked = true; document.querySelector('input[name=who][value=tess]').disabled = true;
  if (was && matchMedia('(max-width: 800px)').matches) $('view').scrollIntoView({ behavior: 'smooth' });
}
// the text read from each line, drawn over the page where that line is, so the divider can wipe between the two
function drawText() {
  const svg = $('view-text'), ns = 'http://www.w3.org/2000/svg', canvas = ours?.canvas;
  if (!canvas || !STUDIO) return;
  const who = document.querySelector('input[name=who]:checked').value, lines = who === 'tess' && tess ? tess.lines : ours.res;
  svg.innerHTML = `<rect width="${canvas.width}" height="${canvas.height}" fill="#fff"/>`;
  lines.forEach((l, i) => {
    const text = l.fixed ?? l.text;
    if (!l.box || !text) return;
    const [x0, y0, x1, y1] = l.box, h = y1 - y0, el = document.createElementNS(ns, 'text');
    Object.entries({ x: x0, y: y0 + 0.68 * h, 'font-size': 0.62 * h, 'data-i': who === 'ours' ? i : nearest(l.box) }).forEach(([k, v]) => el.setAttribute(k, v));
    el.textContent = text; svg.append(el);
    // shrink a line that runs past its box; spread a short one by its word gaps (letter spacing would break up the conjuncts)
    const len = el.getComputedTextLength(), gaps = (text.match(/ /g) || []).length;
    if (len > x1 - x0) el.setAttribute('font-size', 0.62 * h * (x1 - x0) / len);
    else if (gaps && len) el.setAttribute('word-spacing', Math.min(h, (x1 - x0 - len) / gaps));
  });
}
function showBoxes(res) {
  const svg = $('view-boxes'), ns = 'http://www.w3.org/2000/svg';
  showImage(res.canvas);
  res.forEach((r, i) => {
    const [l, t, rr, b] = r.box, el = document.createElementNS(ns, 'rect');
    Object.entries({ x: l, y: t, width: rr - l, height: b - t, 'data-i': i }).forEach(([k, v]) => el.setAttribute(k, v));
    const tip = document.createElementNS(ns, 'title'); tip.textContent = r.text; el.append(tip);
    el.addEventListener('click', () => select(i, false));
    svg.append(el);
  });
  drawText();
}
// the Tesseract line whose middle is nearest this box's middle (its lines don't come in the same order or number)
function nearest(box) {
  if (!box || !ours?.res) return -1;
  const y = (box[1] + box[3]) / 2;
  let best = -1, d = Infinity;
  ours.res.forEach((r, i) => { const e = Math.abs((r.box[1] + r.box[3]) / 2 - y); if (e < d) { d = e; best = i; } });
  return best;
}
function select(i, fromText) {
  if (i < 0 || !ours?.res) return;
  const box = ours.res[i].box, y = (box[1] + box[3]) / 2;
  document.querySelectorAll('#view-boxes rect, #view-text text, ol.page li').forEach(e => e.classList.remove('on'));
  document.querySelectorAll(`#view-text text[data-i="${i}"]`).forEach(e => e.classList.add('on'));
  const rect = document.querySelector(`#view-boxes rect[data-i="${i}"]`); rect?.classList.add('on');
  const mine = $('ours').children[i]; mine?.classList.add('on');
  let tl = null, d = Infinity;  // Tesseract line at the same height
  (tess?.lines || []).forEach((l, j) => { if (l.box) { const e = Math.abs((l.box[1] + l.box[3]) / 2 - y); if (e < d) { d = e; tl = $('tess').children[j]; } } });
  if (!tl && tess) tl = $('tess').children[i];
  tl?.classList.add('on');
  const near = { block: 'nearest', behavior: 'smooth' };
  if (fromText) rect && $('view-fig').parentElement.scrollTo({ top: Math.max(0, rect.getBoundingClientRect().top - $('view-fig').getBoundingClientRect().top - 40), behavior: 'smooth' });
  else { mine?.scrollIntoView(near); tl?.scrollIntoView(near); }
}

async function tesseract(canvas, mode, id) {
  $('tess-meta').textContent = 'Loading Tesseract and its Kannada model…'; $('tess').innerHTML = ''; tessText = ''; tess = null;
  try {
    const tl = performance.now(), fresh = !tessWorker;
    if (!tessWorker) tessWorker = await Tesseract.createWorker('kan', 1, {
      logger: m => { if (id === runId && m.status === 'recognizing text') $('tess-meta').textContent = `Reading… ${Math.round(m.progress * 100)}%`; },
    });
    const load = fresh ? secs(tl) : null, t0 = performance.now();  // time to read, not counting the one-time model download
    await tessWorker.setParameters({ tessedit_pageseg_mode: mode === 'line' ? '7' : '3' });
    const { data } = await tessWorker.recognize(canvas, {}, { text: true, blocks: true });
    if (id !== runId) return;
    let lines = (data.blocks || []).flatMap(b => b.paragraphs || []).flatMap(p => p.lines || [])
      .map(l => ({ text: (l.text || '').trim(), conf: l.confidence, box: l.bbox && [l.bbox.x0, l.bbox.y0, l.bbox.x1, l.bbox.y1] })).filter(l => l.text);
    if (!lines.length) lines = data.text.split('\n').map(t => t.trim()).filter(Boolean).map(text => ({ text, conf: null }));
    tessText = lines.map(l => l.text).join('\n');
    showLines($('tess'), lines);
    tess = { time: secs(t0), conf: Math.round(data.confidence ?? pageConf(lines)), n: lines.length, load, lines };
    if (STUDIO) document.querySelector('input[name=who][value=tess]').disabled = !lines.some(l => l.box);
    summary();
    $('tess-meta').textContent = `Tesseract.js with Tesseract's Kannada model: ${tess.n} lines in ${tess.time} s, confidence ${tess.conf}%.` + (load ? ` Loading it took ${load} s the first time.` : '');
    score();
  } catch (e) {
    if (id === runId) $('tess-meta').textContent = `Tesseract couldn't run: ${e.message || e}`;
  }
}

const MAX_MB = 25;
let pageNo = 1, pageTitle = '';
function summary() {
  if (!STUDIO) return;
  if (!ours) { $('summary').hidden = true; return; }
  const ms = n => Math.round(n * 1000).toLocaleString('en-IN') + ' ms';
  $('summary').hidden = false;
  $('summary').textContent = `${ours.n} line${ours.n === 1 ? '' : 's'} · ${ours.pages > 1 ? `page ${pageNo} of ${ours.pages}` : '1 page'} · ${ms(ours.time)}`
    + (tess ? ` · Tesseract ${ms(tess.time)}` : '');
}
async function run(file, n = 1, title = file.name) {
  if (!session) return;
  if (file.size > MAX_MB * 1024 * 1024) { $('status').textContent = `That file is ${Math.round(file.size / 1048576)} MB; this page takes files up to ${MAX_MB} MB.`; return; }
  const id = ++runId, mode = document.querySelector('input[name=mode]:checked').value;
  pageNo = n; pageTitle = title;
  $('status').textContent = 'Reading the image…'; $('out').hidden = true; ours = tess = null; summary(); $('ours-meta').textContent = ''; $('tess-meta').textContent = 'Waiting…';
  try {
    const t0 = performance.now(), canvas = await fileToCanvas(file, n);
    if (id !== runId) return;
    showImage(canvas, title);
    const res = await ocrCanvas(canvas, mode, (i, n) => { $('status').textContent = `Reading line ${i + 1} of ${n}…`; });
    if (id !== runId) return;
    const ol = $('lines'); ol.innerHTML = '';
    for (const r of res) {
      const li = document.createElement('li'), img = new Image(), p = document.createElement('div');
      img.src = r.src; img.alt = 'line image'; p.className = 't'; p.lang = 'kn'; p.textContent = (r.text || '—') + `  (${Math.round(r.conf)}%)`;
      li.append(img, p); ol.append(li);
    }
    lastText = res.map(r => r.text).join('\n');
    showLines($('ours'), res);
    ours = { time: secs(t0), conf: Math.round(pageConf(res)), n: res.length, res, canvas: res.canvas, name: file.name, pages: isPDF(file) ? pdfDoc.numPages : 1 };
    fixCount(); $('fix-note').textContent = '';
    showBoxes(res);
    $('ours-meta').textContent = `${meta.name || 'Model'}: ${ours.n} line${ours.n === 1 ? '' : 's'} in ${ours.time} s, confidence ${ours.conf}%.` + (res.length ? '' : ' No text lines found; try Single line.');
    $('count').textContent = `Each line it found, beside its text (${res.length})`;
    $('status').textContent = '';
    $('out').hidden = false;
    summary();
    score();
    const tfEl = $('typeface');  // era and year from the letter shapes (typeface.js); only the test page has the box
    if (tfEl) { tfEl.hidden = true; if (window.Typeface && mode !== 'line') Typeface.show(canvas, tfEl, () => id === runId); }
    tesseract(res.canvas, mode, id);  // the straightened page, so its lines line up with the boxes
  } catch (e) {
    $('status').textContent = `Couldn't read that image: ${e.message}`;
  }
}

// ---------- scoring against pasted correct text ----------
const normText = t => t.normalize('NFC').replace(/[\u200c\u200d]/g, '').replace(/\|/g, '।').split('\n').map(l => l.replace(/\s+/g, ' ').trim()).filter(Boolean).join('\n');
function lev(a, b) {
  a = [...a]; b = [...b];
  let prev = new Uint32Array(b.length + 1).map((_, j) => j), cur = new Uint32Array(b.length + 1);
  for (let i = 1; i <= a.length; i++) {
    cur[0] = i;
    for (let j = 1; j <= b.length; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    [prev, cur] = [cur, prev];
  }
  return prev[b.length];
}
const cer = (hyp, ref) => 100 * lev(normText(hyp), ref) / Math.max(1, [...ref].length);
function score() {
  const ref = normText($('truth').value), n = [...ref].length;
  const share = r => { const v = r && words ? wordShare(r.res || r.lines) : null; return v == null ? '…' : v + '%'; };
  const row = (name, r, text) => `<tr><th>${name}</th><td>${r ? r.n : '…'}</td><td>${r ? r.time + ' s' : '…'}</td><td>${r ? r.conf + '%' : '…'}</td>` +
    (words ? `<td>${share(r)}</td>` : '') +
    (ref ? `<td class="num">${r ? cer(text, ref).toFixed(1) + '%' : '…'}</td>` : '') + '</tr>';
  $('score').innerHTML = `<table><tr><th></th><th>Lines</th><th>Time to read</th><th>Own confidence</th>${words ? '<th>Words in the word lists</th>' : ''}${ref ? `<th>Characters wrong (of ${n})</th>` : ''}</tr>` +
    row('Sanchaya model', ours, lastText) + row('Tesseract.js', tess, tessText) + '</table>' +
    (ref ? '' : '<p class="sub">Paste the correct text above to add the characters each engine got wrong.</p>');
}
$('truth').addEventListener('input', () => { clearTimeout(score.t); score.t = setTimeout(score, 300); });
window.cer = cer;

$('file').addEventListener('change', e => { $('truth').value = ''; e.target.files[0] && run(e.target.files[0]); });
if (STUDIO) $('pdf-page').addEventListener('change', e => { $('truth').value = ''; pdfFile && run(pdfFile, +e.target.value); });

// ---------- examples: each with its checked text, so both error rates show at once ----------
const EXAMPLES = [
  { name: 'tulu', title: 'Tulu story book', tags: ['Tulu', 'Book scan'] },
  { name: 'sanskrit', title: 'Gita verses with Kannada meaning', tags: ['Sanskrit', 'Framed page'] },
  { name: 'konkani', title: 'Konkani prose, open book', tags: ['Konkani', 'Two pages'] },
  { name: 'page', title: 'Classical Kannada, drawn from our fonts', tags: ['Kannada', 'Not a scan'] },
];
if (STUDIO) for (const ex of EXAMPLES) {
  const li = document.createElement('li'), b = document.createElement('button');
  b.className = 'example'; b.type = 'button';
  b.innerHTML = `<img src="sample/thumbs/${ex.name}.jpg" alt=""><span><b></b><small></small></span>`;
  b.querySelector('b').textContent = ex.title; b.querySelector('small').textContent = ex.tags.join(' · ');
  b.addEventListener('click', async () => {
    document.querySelectorAll('.example').forEach(e => e.classList.toggle('on', e === b));
    const [img, txt] = await Promise.all([fetch(`sample/${ex.name}.jpg`).then(r => r.blob()), fetch(`sample/${ex.name}.txt`).then(r => r.text())]);
    document.querySelector('input[name=mode][value=page]').checked = true;
    $('truth').value = txt;
    run(new File([img], `${ex.name}.jpg`, { type: 'image/jpeg' }), 1, ex.title);
  });
  li.append(b); $('examples').append(li);
}
if (STUDIO) {  // palm leaves and stone need their own reader
  const li = document.createElement('li');
  li.innerHTML = '<a class="example" href="inscriptions.html"><img src="sample/thumbs/leaf-real.jpg" alt=""><span><b>Palm leaves and inscriptions</b><small>On their own page, with their own model</small></span></a>';
  $('examples').append(li);
}

// ---------- the divider between the scan and its text ----------
function setSplit(p) { p = Math.max(0, Math.min(100, p)); $('view-fig').style.setProperty('--split', p + '%'); $('split').value = p; }
if (STUDIO) {
$('split').addEventListener('input', e => setSplit(+e.target.value));
$('grip').addEventListener('pointerdown', e => {
  e.preventDefault(); $('grip').setPointerCapture(e.pointerId);
  const move = ev => { const r = $('view-fig').getBoundingClientRect(); setSplit((ev.clientX - r.left) / r.width * 100); };
  const up = () => { $('grip').removeEventListener('pointermove', move); $('grip').removeEventListener('pointerup', up); };
  $('grip').addEventListener('pointermove', move); $('grip').addEventListener('pointerup', up);
});
document.querySelectorAll('input[name=who]').forEach(r => r.addEventListener('change', drawText));
$('zoom').addEventListener('click', () => { const z = $('view').classList.toggle('zoomed'); $('zoom').textContent = z ? 'Fit page' : 'Full width'; });
}

// ---------- what it was trained on ----------
fetch('train/fonts.json?v=20261229').then(r => r.json()).then(fonts => {
  const tb = $('fonts');
  for (const f of fonts) {
    const tr = document.createElement('tr'); if (!f.trained) tr.className = 'unused';
    tr.innerHTML = '<td><img alt=""></td><td></td><td></td><td></td>';
    const [a, b, c, d] = tr.children;
    a.firstChild.src = f.image; a.firstChild.alt = 'Training line in ' + f.name; a.title = f.text;
    b.textContent = f.name; c.textContent = f.group + (f.trained ? '' : ' (from the next round)'); d.textContent = f.licence;
    tb.append(tr);
  }
  $('font-count').textContent = fonts.filter(f => f.trained).length;
});
const drop = $('drop');
['dragover', 'dragenter'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, () => drop.classList.remove('over')));
drop.addEventListener('drop', e => { e.preventDefault(); $('truth').value = ''; e.dataTransfer.files[0] && run(e.dataTransfer.files[0]); });
const corrected = () => ours ? ours.res.map(r => r.fixed ?? r.text).join('\n') : lastText;
function fixCount() {
  const n = ours ? ours.res.filter(r => r.fixed != null && r.fixed !== r.text).length : 0;
  $('fixes').textContent = n ? `Download ${n} correction${n === 1 ? '' : 's'}` : 'Download corrections';
}
// corrections as training lines: each line image (PNG) with its corrected text; train.py reads them through corrections.py
$('fixes').addEventListener('click', () => {
  if (!ours) return;
  const all = $('fix-all').checked, lines = [];
  ours.res.forEach(r => {
    const text = r.fixed ?? r.text, changed = r.fixed != null && r.fixed !== r.text;
    if (!text || !(changed || all)) return;
    const [l, t, rr, b] = r.box, c = document.createElement('canvas'); c.width = rr - l; c.height = b - t;
    c.getContext('2d').drawImage(ours.canvas, l, t, rr - l, b - t, 0, 0, rr - l, b - t);
    lines.push({ text, read: r.text, changed, image: c.toDataURL('image/png') });
  });
  if (!lines.length) { $('fix-note').textContent = 'Correct a line first, or tick “with unchanged lines”.'; return; }
  const data = { format: 'kannada-line-ocr corrections 1', page: ours.name, model: meta.name || `step ${meta.step}`, saved: new Date().toISOString(), lines };
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: 'application/json' }));
  a.download = (ours.name || 'page').replace(/\.[^.]+$/, '') + '-corrections.json'; a.click();
  $('fix-note').textContent = `${lines.length} line${lines.length === 1 ? '' : 's'} saved.`;
});
$('copy').addEventListener('click', () => navigator.clipboard.writeText(corrected()));
$('copy-tess').addEventListener('click', () => navigator.clipboard.writeText(tessText));
$('save').addEventListener('click', () => {
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([corrected()], { type: 'text/plain' })); a.download = 'kannada-ocr.txt'; a.click();
});
// a phone on a weak connection can drop the download, so try once more before giving up
loadModel().catch(() => new Promise(r => setTimeout(r, 2000)).then(loadModel))
  .catch(e => { $('model').textContent = `Couldn't load the model: ${e.message}. Check your connection, then reload the page.`; });
