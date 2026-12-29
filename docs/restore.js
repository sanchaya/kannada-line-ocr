// Inscriptions and palm leaves: restore a photo to dark letters on white before app.js reads it.
// The same steps as restore() in heritage.py: take the leaf's red channel (or luminance), take away the slab's or
// leaf's own light and tone, keep only what is darker (and for stone, lighter) than its surroundings, stretch it,
// then drop cracks and holes. The letter size is measured from a first rough pass.

// Gaussian blur of a Float32Array image by three box blurs (close to cv2.GaussianBlur)
function boxSizes(sigma) {
  const wi = Math.floor(Math.sqrt(4 * sigma * sigma + 1)), wl = wi % 2 ? wi : wi - 1, wu = wl + 2;
  const m = Math.round((12 * sigma * sigma - 3 * wl * wl - 12 * wl - 9) / (-4 * wl - 4));
  return [0, 1, 2].map(i => ((i < m ? wl : wu) - 1) / 2);
}
function boxPass(src, dst, w, h, r, horiz) {
  const n = horiz ? w : h, lines = horiz ? h : w, step = horiz ? 1 : w, k = 1 / (2 * r + 1);
  const buf = new Float32Array(n + 2 * r + 1);  // one line with its ends mirrored, as cv2's default border
  const at = i => { while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i; return n > 1 ? i : 0; };
  for (let j = 0; j < lines; j++) {
    const o = horiz ? j * w : j;
    for (let i = 0; i < n + 2 * r + 1; i++) buf[i] = src[o + at(i - r) * step];
    let acc = 0;
    for (let i = 0; i <= 2 * r; i++) acc += buf[i];
    for (let i = 0; i < n; i++) { dst[o + i * step] = acc * k; acc += buf[i + 2 * r + 1] - buf[i]; }
  }
}
function gauss(f, w, h, sigma) {
  let a = Float32Array.from(f), b = new Float32Array(f.length);
  for (const r of boxSizes(sigma)) {
    if (r < 1) continue;
    boxPass(a, b, w, h, r, true); boxPass(b, a, w, h, r, false);
  }
  return a;
}

function heritageGrey(canvas, kind) {
  const { width: w, height: h } = canvas, d = canvas.getContext('2d').getImageData(0, 0, w, h).data;
  const g = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const v = kind === 'leaf' ? d[4 * i] : (d[4 * i] * 299 + d[4 * i + 1] * 587 + d[4 * i + 2] * 114) / 1000;
    g[i] = kind === 'rubbing' ? 255 - v : v;  // a rubbing's letters are the light part
  }
  return { g, w, h };
}

function inkMask({ g, w, h }, kind, s) {
  const bg = gauss(g, w, h, 1.5 * s);
  let d = new Float32Array(w * h);
  for (let i = 0; i < d.length; i++) {
    const dark = Math.max(bg[i] - g[i], 0), lit = kind === 'stone' ? 0.5 * Math.max(g[i] - bg[i], 0) : 0;
    d[i] = (dark + lit) / (bg[i] + 8);
  }
  d = gauss(d, w, h, Math.max(0.5, s / 40));
  let lo = Infinity, hi = -Infinity;
  for (const v of d) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const u = new Uint8Array(w * h), k = 255 / Math.max(hi - lo, 1e-9);
  for (let i = 0; i < u.length; i++) u[i] = Math.round((d[i] - lo) * k);
  const t = otsu(u), ink = new Uint8Array(w * h);
  let n = 0;
  for (let i = 0; i < u.length; i++) { ink[i] = u[i] > t; n += ink[i]; }
  const flip = n > ink.length / 2;
  if (flip) for (let i = 0; i < ink.length; i++) ink[i] = 1 - ink[i];  // took the background for ink
  ink.shade = () => shade(u, flip);
  return ink;
}
// how dark each pixel's ink is, 0 to 1, the bare leaf or slab at 0 (ink_mask(shade=True))
function shade(u, flip) {
  const hist = new Float64Array(256);
  for (const x of u) hist[flip ? 255 - x : x]++;
  const pct = q => { let c = 0; for (let i = 0; i < 256; i++) { c += hist[i]; if (c >= q * u.length) return i; } return 255; };
  const lo = pct(0.5), hi = pct(0.995), v = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) v[i] = Math.min(1, Math.max(0, ((flip ? 255 - u[i] : u[i]) - lo) / Math.max(hi - lo, 1e-6))) ** 0.7;
  return v;
}

// 8-connected components: label per pixel and [x0, y0, x1, y1, area] per label
function components(ink, w, h) {
  const lab = new Int32Array(w * h), parent = [0];
  const find = x => { while (parent[x] !== x) x = parent[x] = parent[parent[x]]; return x; };
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x; if (!ink[i]) continue;
    let l = 0;
    for (const j of [x > 0 ? i - 1 : -1, y > 0 && x > 0 ? i - w - 1 : -1, y > 0 ? i - w : -1, y > 0 && x < w - 1 ? i - w + 1 : -1]) {
      if (j < 0 || !lab[j]) continue;
      const r = find(lab[j]);
      if (!l) l = r; else if (r !== l) { parent[Math.max(r, l)] = Math.min(r, l); l = Math.min(r, l); }
    }
    if (!l) { l = parent.length; parent.push(l); }
    lab[i] = l;
  }
  const st = new Map();
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x; if (!lab[i]) continue;
    const r = lab[i] = find(lab[i]), b = st.get(r);
    if (!b) st.set(r, [x, y, x, y, 1]);
    else { b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y); b[4]++; }
  }
  return { lab, st };
}

// the size the restore works at, about 0.6 of a line's height as in training (heritage.letter_size)
const PITCH = 0.45;
function letterSize(ink, w, h) {
  const p = linePitch(ink, w, h);
  if (p) return PITCH * p;
  if (w > 4 * h) return 0.6 * h;  // one line
  const hs = [];
  for (const [, [, y0, , y1, a]] of components(ink, w, h).st) if (a > 20 && y1 - y0 + 1 < h / 3) hs.push(y1 - y0 + 1);
  if (!hs.length) return Math.max(12, Math.min(w, h) / 10);
  hs.sort((a, b) => a - b);
  const m = hs.length >> 1;
  return Math.max(8, hs.length % 2 ? hs[m] : (hs[m - 1] + hs[m]) / 2);
}
// line spacing; a wide image is measured in upright strips and the median taken, so a slanting leaf still shows it
function linePitch(ink, w, h) {
  if (w <= 3 * h) return pitchOf(ink, w, h, 0, w);
  const n = Math.floor(w / (2 * h)), ps = [];
  for (let i = 0; i < n; i++) { const p = pitchOf(ink, w, h, Math.floor(i * w / n), Math.floor((i + 1) * w / n)); if (p) ps.push(p); }
  if (ps.length * 4 < n) return null;
  ps.sort((a, b) => a - b);
  const m = ps.length >> 1;
  return ps.length % 2 ? ps[m] : Math.floor((ps[m - 1] + ps[m]) / 2);
}
// the first clear peak in the autocorrelation of the ink per row, columns x0..x1
function pitchOf(ink, w, h, x0, x1) {
  const p = new Float64Array(h);
  let mean = 0;
  for (let y = 0; y < h; y++) { let n = 0; for (let x = x0; x < x1; x++) n += ink[y * w + x]; p[y] = n / (x1 - x0); mean += p[y] / h; }
  for (let y = 0; y < h; y++) p[y] -= mean;
  const lim = Math.floor(h / 2.5), ac = new Float64Array(lim + 9);
  for (let k = 0; k < ac.length && k < h; k++) { let a = 0; for (let y = 0; y + k < h; y++) a += p[y] * p[y + k]; ac[k] = a; }
  for (let k = 1; k < ac.length; k++) ac[k] /= ac[0] + 1e-9;
  ac[0] = 1;
  for (let k = 8; k < lim; k++) {
    if (ac[k] <= 0.2) continue;
    let top = true;
    for (let j = k - 8; j <= k + 8; j++) if (ac[j] > ac[k]) { top = false; break; }
    if (top) return k;
  }
  return null;
}

// a leaf photographed on a much darker cloth: {x0, y0, x1, y1, m} with m a mask a little inside its edge, or null
// (heritage.leaf_region)
function leafRegion({ g, w, h }) {
  const b = Uint8Array.from(gauss(g, w, h, Math.max(2, Math.min(w, h) / 50)), Math.round), t = otsu(b);
  const bright = new Uint8Array(w * h);
  for (let i = 0; i < b.length; i++) bright[i] = b[i] > t;
  const { lab, st } = components(bright, w, h);
  let best = 0, area = 0;
  for (const [l, s] of st) if (s[4] > area) { area = s[4]; best = l; }
  if (!best || area > 0.98 * w * h || area < 0.2 * w * h) return null;
  const inL = [], outL = [];
  for (let i = 0; i < lab.length; i += 7) (lab[i] === best ? inL : outL).push(g[i]);
  const med = a => { a.sort((x, y) => x - y); return a[a.length >> 1]; };
  if (!outL.length || med(outL) > 0.6 * med(inL)) return null;
  let m = new Uint8Array(w * h);
  for (let i = 0; i < m.length; i++) m[i] = lab[i] === best;
  m = fillHoles(morph(morph(m, w, h, 7, true), w, h, 7, false), w, h);  // close 15 x 15, then fill letters and holes
  m = morph(m, w, h, Math.max(3, Math.floor(Math.min(w, h) / 60)) >> 1, false);  // a little inside the edge
  let x0 = w, y0 = h, x1 = 0, y1 = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (m[y * w + x]) { x0 = Math.min(x0, x); x1 = Math.max(x1, x + 1); y0 = Math.min(y0, y); y1 = Math.max(y1, y + 1); }
  return x1 > x0 ? { x0, y0, x1, y1, m, med: med(inL) } : null;
}
// set every 0 pixel that can't reach the border through 0 pixels
function fillHoles(m, w, h) {
  const out = new Uint8Array(w * h).fill(1), st = [];
  for (let x = 0; x < w; x++) st.push(x, (h - 1) * w + x);
  for (let y = 0; y < h; y++) st.push(y * w, y * w + w - 1);
  while (st.length) {
    const i = st.pop();
    if (m[i] || !out[i]) continue;
    out[i] = 0;
    const x = i % w;
    if (x > 0) st.push(i - 1); if (x < w - 1) st.push(i + 1); if (i >= w) st.push(i - w); if (i + w < w * h) st.push(i + w);
  }
  return out;
}
// square dilate (grow) or erode of a 0/1 mask by radius r, done as two running-window passes
function morph(m, w, h, r, grow) {
  const pass = (src, horiz) => {
    const o = new Uint8Array(w * h), n = horiz ? w : h, lines = horiz ? h : w;
    for (let l = 0; l < lines; l++) {
      const at = i => horiz ? l * w + i : i * w + l;
      let c = 0;  // ink count in the window
      for (let i = 0; i < Math.min(r, n); i++) c += src[at(i)];
      for (let i = 0; i < n; i++) {
        if (i + r < n) c += src[at(i + r)];
        if (i - r - 1 >= 0) c -= src[at(i - r - 1)];
        const size = Math.min(n - 1, i + r) - Math.max(0, i - r) + 1;
        o[at(i)] = grow ? c > 0 : c === size;
      }
    }
    return o;
  };
  return pass(pass(m, true), false);
}

// grey photo -> Uint8Array, 0 = letter, 255 = background
function restoreGrey(grey, kind, size) {
  const { w, h } = grey;
  const s = size || letterSize(inkMask(grey, kind, Math.max(12, Math.min(w, h) / 10)), w, h);
  const ink = inkMask(grey, kind, s), { lab, st } = components(ink, w, h), gone = new Set();
  for (const [l, [x0, y0, x1, y1, a]] of st) {
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    if ((Math.max(bw, bh) > 2.5 * s && a < 0.08 * bw * bh) || (Math.min(bw, bh) > 1.5 * s && a > 0.5 * bw * bh)) gone.add(l);  // a crack or a hole
  }
  // keep the strokes' shading rather than cutting them to black and white, so faint thin strokes stay whole;
  // small marks next to a letter stay too, as they may be parts of faint strokes (restore(soft=True))
  const small = new Set(), big = new Uint8Array(w * h), hit = new Set();
  for (const [l, b] of st) if (b[4] < (s / 8) ** 2) small.add(l);
  for (let i = 0; i < big.length; i++) big[i] = lab[i] && !small.has(lab[i]);
  const near = morph(big, w, h, Math.max(1, Math.round(s / 4)), true);
  for (let i = 0; i < near.length; i++) if (near[i] && small.has(lab[i])) hit.add(lab[i]);
  for (const l of small) if (!hit.has(l)) gone.add(l);  // grain away from any letter
  const cut = new Uint8Array(w * h);
  for (let i = 0; i < cut.length; i++) cut[i] = lab[i] && gone.has(lab[i]);
  const kept = new Uint8Array(w * h);
  for (let i = 0; i < kept.length; i++) kept[i] = lab[i] && !gone.has(lab[i]);
  const v = ink.shade(), off = morph(cut, w, h, 1, true), on = morph(kept, w, h, Math.max(1, Math.round(s / 4)), true);
  const out = new Uint8Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = off[i] || !on[i] ? 255 : Math.round(255 - 255 * v[i]);  // faint grain away from letters too
  return { out, s };
}

// restore the leaf (or stone) alone, the cloth around it left white: the dark cloth would swamp the ink threshold
function leafOnly(grey, kind) {
  const L = leafRegion(grey);
  if (!L) return null;
  const { w } = grey, pw = L.x1 - L.x0, ph = L.y1 - L.y0, part = new Float32Array(pw * ph);
  for (let y = 0; y < ph; y++) for (let x = 0; x < pw; x++) {
    const i = (L.y0 + y) * w + L.x0 + x;
    part[y * pw + x] = L.m[i] ? grey.g[i] : L.med;
  }
  const r = restoreGrey({ g: part, w: pw, h: ph }, kind), out = new Uint8Array(grey.g.length).fill(255);
  for (let y = 0; y < ph; y++) for (let x = 0; x < pw; x++) {
    const i = (L.y0 + y) * w + L.x0 + x;
    if (L.m[i]) out[i] = r.out[y * pw + x];
  }
  return { out, s: r.s };
}

function restoreCanvas(canvas, kind) {
  const grey = heritageGrey(canvas, kind);
  let { out, s } = (kind !== 'rubbing' && leafOnly(grey, kind)) || restoreGrey(grey, kind);
  const c = document.createElement('canvas'); c.width = grey.w; c.height = grey.h;
  const img = new ImageData(grey.w, grey.h);
  for (let i = 0; i < out.length; i++) { img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = out[i]; img.data[4 * i + 3] = 255; }
  c.getContext('2d').putImageData(img, 0, 0);
  c.letterSize = s;
  return c;
}
window.restoreCanvas = restoreCanvas;

// ---------- hook into app.js: restore first, then read the restored image ----------
// a palm leaf's line runs the whole leaf; the model squeezes anything wider than MAX_W, so read it in pieces cut
// at the emptiest column near each cut (read_heritage.pieces)
let readWhole = readLine;
readLine = async function (g, w, h) {
  const n = Math.ceil(w / (25 * h));
  if (n < 2) return readWhole(g, w, h);
  const ink = new Float64Array(w);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) ink[x] += g[y * w + x] < 128;
  const cuts = [0];
  for (let i = 1; i < n; i++) {
    const c = Math.floor(i * w / n);
    let best = c;
    for (let x = Math.max(0, c - h); x <= Math.min(w - 1, c + h); x++) if (ink[x] < ink[best]) best = x;
    cuts.push(best);
  }
  cuts.push(w);
  const texts = [];
  let pSum = 0, len = 0;
  for (let i = 0; i + 1 < cuts.length; i++) {
    if (cuts[i + 1] - cuts[i] <= h >> 1) continue;
    const r = await readWhole(crop({ g, w }, [cuts[i], 0, cuts[i + 1], h]).g, cuts[i + 1] - cuts[i], h);
    texts.push(r.text); pSum += r.conf * r.text.length; len += r.text.length;
  }
  return { text: texts.join(' '), conf: len ? pSum / len : 0 };
};

const kindNow = () => document.querySelector('input[name=kind]:checked').value;
const readRestored = ocrCanvas;
ocrCanvas = async function (canvas, mode, onProgress, ...rest) {  // app.js's run() calls it through this global name
  $('status').textContent = 'Restoring the photo…';
  await new Promise(r => setTimeout(r, 0));  // let the message show
  const fig = $('photo-fig');
  fig.querySelector('canvas')?.remove(); fig.prepend(canvas); $('photo').hidden = false;
  const restored = restoreCanvas(canvas, kindNow());
  $('photo-meta').textContent = `Letters about ${Math.round(restored.letterSize)} pixels high. Both engines read the restored image below.`;
  return readRestored(restored, mode, onProgress, ...rest);
};
window.ocrCanvas = ocrCanvas;

$('sample-ins').addEventListener('click', async () => {
  const name = $('sample-kind').value, kind = name.split('-')[0];  // leaf-real is read as a leaf
  const real = name !== kind;  // the real leaf has no checked reading
  const [img, txt] = await Promise.all([fetch(`sample/${name}.jpg`).then(r => r.blob()), real ? '' : fetch('sample/halmidi.txt').then(r => r.text())]);
  document.querySelector(`input[name=kind][value=${kind}]`).checked = true;
  document.querySelector('input[name=mode][value=page]').checked = true;
  $('truth').value = txt;
  run(new File([img], `sample-${name}.jpg`, { type: 'image/jpeg' }));
});

// A photo waits for Process, so the kind can be picked first: catch the choice before app.js reads it at once
let chosen = null;
function choose(file) {
  if (!file) return;
  chosen = file; $('truth').value = '';
  $('process').disabled = false;
  $('chosen').textContent = `${file.name} is ready. Pick stone, palm leaf or rubbing, then press Process.`;
}
window.addEventListener('change', e => {
  if (e.target.id !== 'file') return;
  e.stopImmediatePropagation(); choose(e.target.files[0]);
}, true);
window.addEventListener('drop', e => {
  if (!$('drop').contains(e.target)) return;
  e.preventDefault(); e.stopImmediatePropagation(); $('drop').classList.remove('over'); choose(e.dataTransfer.files[0]);
}, true);
$('process').addEventListener('click', () => chosen && run(chosen));
