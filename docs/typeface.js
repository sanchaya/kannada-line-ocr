// Typeface and date finder in the browser: a port of typeface.py (page_features and guess, the letter-shape model).
// It reads the page again at most 2000 px wide, as typeface.py does, with app.js's otsu, skewAngle, layout, crop,
// toInput, area1d and transpose. Model: docs/model-typeface (export_typeface.py). Guide: TYPEFACE.md.
const Typeface = (() => {
  const DIR = 'model-typeface', PAGE_W = 2000, LINES = 40;
  let net, tf, loading;
  const load = () => loading = loading || Promise.all([
    fetch(`${DIR}/typeface.json`).then(r => r.json()),
    ort.InferenceSession.create(`${DIR}/cnn.onnx`, { executionProviders: ['wasm'] })]).then(([j, s]) => { tf = j; net = s; });

  function resize({ g, w, h }, w2, h2) {  // cv2.INTER_AREA
    const a = transpose(area1d(transpose(area1d(Float32Array.from(g), h, w, w2), h, w2), w2, h, h2), w2, h2);
    return { g: Uint8Array.from(a, Math.round), w: w2, h: h2 };
  }

  function rotate({ g, w, h }, deg) {  // read_page.rotate: cv2.warpAffine about the centre, bilinear, white outside
    const r = deg * Math.PI / 180, a = Math.cos(r), b = Math.sin(r), cx = w / 2, cy = h / 2, o = new Uint8Array(w * h);
    const px = (x, y) => x < 0 || y < 0 || x >= w || y >= h ? 255 : g[y * w + x];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const dx = x - cx, dy = y - cy, sx = a * dx - b * dy + cx, sy = b * dx + a * dy + cy;
      const x0 = Math.floor(sx), y0 = Math.floor(sy), fx = sx - x0, fy = sy - y0;
      o[y * w + x] = Math.round((px(x0, y0) * (1 - fx) + px(x0 + 1, y0) * fx) * (1 - fy) + (px(x0, y0 + 1) * (1 - fx) + px(x0 + 1, y0 + 1) * fx) * fy);
    }
    return { g: o, w, h };
  }

  // 8-connected ink pieces: label image, and each piece's area, height and first pixel
  function pieces(ink, w, h) {
    const lab = new Int32Array(w * h), area = [], height = [], first = [], stack = [];
    for (let i = 0; i < w * h; i++) {
      if (!ink[i] || lab[i]) continue;
      const L = area.length + 1; let n = 0, y0 = h, y1 = 0;
      lab[i] = L; stack.push(i);
      while (stack.length) {
        const p = stack.pop(), y = (p / w) | 0, x = p - y * w; n++; y0 = Math.min(y0, y); y1 = Math.max(y1, y);
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const yy = y + dy, xx = x + dx, q = yy * w + xx;
          if (yy >= 0 && yy < h && xx >= 0 && xx < w && ink[q] && !lab[q]) { lab[q] = L; stack.push(q); }
        }
      }
      area.push(n); height.push(y1 - y0 + 1); first.push(i);
    }
    return { lab, area, height, first };
  }

  const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
  const quantile = (a, q) => { const s = Float64Array.from(a).sort(), x = q * (s.length - 1), i = Math.floor(x); return s[i] + (s[Math.min(i + 1, s.length - 1)] - s[i]) * (x - i); };

  function distance(ink, w, h) {  // cv2.distanceTransform(DIST_L2, 3): 3x3 chamfer, outside the crop counts as ink
    const A = 0.955, B = 1.3693, d = new Float32Array(w * h), at = (y, x) => y < 0 || x < 0 || y >= h || x >= w ? Infinity : d[y * w + x];
    for (let i = 0; i < w * h; i++) d[i] = ink[i] ? Infinity : 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (d[y * w + x])
      d[y * w + x] = Math.min(d[y * w + x], at(y, x - 1) + A, at(y - 1, x - 1) + B, at(y - 1, x) + A, at(y - 1, x + 1) + B);
    for (let y = h - 1; y >= 0; y--) for (let x = w - 1; x >= 0; x--) if (d[y * w + x])
      d[y * w + x] = Math.min(d[y * w + x], at(y, x + 1) + A, at(y + 1, x + 1) + B, at(y + 1, x) + A, at(y + 1, x - 1) + B);
    return d;
  }

  // cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_NONE): the outer border of each piece not inside another piece's hole
  const DY = [0, 1, 1, 1, 0, -1, -1, -1], DX = [1, 1, 0, -1, -1, -1, 0, 1];
  function outerBorders(ink, { lab, first }, w, h) {
    const out = new Uint8Array(w * h), stack = [];  // background reached from the edge, 4-connected
    const seed = p => { if (!ink[p] && !out[p]) { out[p] = 1; stack.push(p); } };
    for (let x = 0; x < w; x++) { seed(x); seed((h - 1) * w + x); }
    for (let y = 0; y < h; y++) { seed(y * w); seed(y * w + w - 1); }
    while (stack.length) {
      const p = stack.pop(), y = (p / w) | 0, x = p - y * w;
      if (x > 0) seed(p - 1); if (x < w - 1) seed(p + 1); if (y > 0) seed(p - w); if (y < h - 1) seed(p + w);
    }
    const outside = new Uint8Array(first.length + 1);
    for (let p = 0; p < w * h; p++) if (lab[p] && !outside[lab[p]]) {
      const y = (p / w) | 0, x = p - y * w;
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1 || out[p - 1] || out[p + 1] || out[p - w] || out[p + w]) outside[lab[p]] = 1;
    }
    const borders = [];
    first.forEach((p0, k) => {
      const L = k + 1; if (!outside[L]) return;
      const on = (y, x) => y >= 0 && x >= 0 && y < h && x < w && lab[y * w + x] === L;
      const i0 = (p0 / w) | 0, j0 = p0 - i0 * w;
      let d1 = -1;
      for (let k = 0; k < 8 && d1 < 0; k++) { const d = (4 + k) % 8; if (on(i0 + DY[d], j0 + DX[d])) d1 = d; }
      if (d1 < 0) { borders.push([[j0, i0]]); return; }
      const i1 = i0 + DY[d1], j1 = j0 + DX[d1], pts = [];
      let i2 = i1, j2 = j1, i3 = i0, j3 = j0;
      for (;;) {
        let d = 0; while (DY[d] !== i2 - i3 || DX[d] !== j2 - j3) d++;
        let i4 = i3, j4 = j3;
        for (let k = 1; k <= 8; k++) { const e = (d - k + 8) % 8; if (on(i3 + DY[e], j3 + DX[e])) { i4 = i3 + DY[e]; j4 = j3 + DX[e]; break; } }
        pts.push([j3, i3]);
        if (i4 === i0 && j4 === j0 && i3 === i1 && j3 === j1) break;
        i2 = i3; j2 = j3; i3 = i4; j3 = j4;
      }
      borders.push(pts);
    });
    return borders;
  }

  function letterHeight({ area, height }) {  // read_page.letter_height
    const hs = height.filter((v, i) => area[i] >= 15 && v >= 5);
    return hs.length ? median(hs) : 20;
  }

  function shapeMeasures(c) {  // typeface.shape_measures
    const { g, w, h } = c, t = otsu(g), ink = Uint8Array.from(g, v => v < t), P = pieces(ink, w, h);
    const keep = P.area.map(a => a >= 4), nk = keep.filter(Boolean).length;
    if (nk < 3) return null;
    const x = letterHeight(P), dt = distance(ink, w, h), inkDt = [];
    let inkSum = 0;
    for (let i = 0; i < w * h; i++) if (ink[i]) { inkDt.push(dt[i]); inkSum++; }
    const stroke = 2 * quantile(inkDt, 0.9) / x;
    const ratios = outerBorders(ink, P, w, h).filter(b => b.length > 8).map(b => {
      let len = 0, ar = 0;
      for (let i = 0; i < b.length; i++) {
        const [x1, y1] = b[i], [x2, y2] = b[(i + 1) % b.length];
        len += Math.hypot(x2 - x1, y2 - y1); ar += x1 * y2 - x2 * y1;
      }
      return len * len / Math.max(Math.abs(ar) / 2, 1);
    });
    const rough = ratios.length ? median(ratios) : 0;
    const areas = P.area.filter((_, i) => keep[i]), hts = P.height.filter((_, i) => keep[i]);
    const col = new Uint8Array(w);
    for (let i = 0; i < w * h; i++) if (ink[i]) col[i % w] = 1;
    let gaps = [];  // blank runs between letters; the last one is dropped, as typeface.py does
    for (let j = 0, s = -1, seen = false; j < w; j++) {
      if (col[j]) { if (seen && s >= 0) gaps.push(j - s); s = -1; seen = true; } else if (seen && s < 0) s = j;
    }
    if (gaps.length > 1) gaps = gaps.slice(0, -1);
    const mean = a => a.reduce((s, v) => s + v, 0) / a.length, hm = mean(hts);
    return [stroke, Math.log1p(rough), nk * x / w, mean(areas.map(a => a < 0.05 * x * x)), inkSum / (x * w), h / x,
      gaps.length ? median(gaps) / x : 0, gaps.length ? mean(gaps.map(v => v > 0.4 * x)) : 0,
      Math.sqrt(mean(hts.map(v => (v - hm) ** 2))) / x];
  }

  // grey page -> 521 numbers (typeface.page_features without its paper and scan measures), or null
  async function features(grey) {
    await load();
    if (grey.w > PAGE_W) grey = resize(grey, PAGE_W, Math.round(grey.h * PAGE_W / grey.w));
    let t = otsu(grey.g);
    const deg = skewAngle(grey, t);
    if (Math.abs(deg) >= 0.25) { grey = rotate(grey, deg); t = otsu(grey.g); }
    const [boxes, clean] = layout(grey, t, true);
    const order = boxes.map((b, i) => i).sort((i, j) => (boxes[j][2] - boxes[j][0]) - (boxes[i][2] - boxes[i][0])).slice(0, LINES);
    const conv = [], shape = [];
    for (const i of order) {
      const [l, tp, r, b] = boxes[i], s = shapeMeasures(crop(grey, boxes[i]));
      if (!s || r - l < 3 * (b - tp)) continue;
      const c = crop(clean, boxes[i]), x = toInput(c.g, c.w, c.h);
      const out = await net.run({ image: new ort.Tensor('float32', x.data, [1, 1, H, x.w]) });
      conv.push(Array.from(out.features.data)); shape.push(s);
    }
    if (conv.length < 3) return null;
    const avg = rows => rows[0].map((_, k) => rows.reduce((s, r) => s + r[k], 0) / rows.length);
    return [...avg(conv), ...avg(shape)];
  }

  const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
  const linear = (z, W, b) => b.map((bk, k) => z.reduce((s, v, i) => s + v * W[i][k], bk));

  function guess(f) {  // typeface.guess, 'shape' model and closest font group
    const m = tf.shape, z = f.map((v, i) => (v - m.mu[i]) / m.sd[i]), p = softmax(linear(z, m.W, m.b)), e = p.indexOf(Math.max(...p));
    const year = Math.min(2026, Math.max(1800, Math.round(z.reduce((s, v, i) => s + v * m.beta[i], m.beta[z.length]))));
    const out = { era: tf.eras[e], printing: tf.printing[e], sure: p[e], year, eras: p };
    if (tf.fonts) {
      const fm = tf.fonts, fp = softmax(linear(f.slice(0, 512).map((v, i) => (v - fm.mu[i]) / fm.sd[i]), fm.W, fm.b));
      out.group = tf.groups[fp.indexOf(Math.max(...fp))]; out.groups = fp;
    }
    return out;
  }

  // The test page: era, year, how sure and closest type group beside the reading
  async function show(canvas, el, isCurrent) {
    el.hidden = false; el.textContent = 'Guessing when this page was printed…';
    try {
      const f = await features(toGrey(canvas));
      if (!isCurrent()) return;
      if (!f) { el.textContent = 'Too few text lines on this page to guess when it was printed.'; return; }
      const g = guess(f), pc = v => Math.round(100 * v) + '%';
      el.innerHTML = `<b>Printed:</b> probably ${g.era} (likely year ${g.year}), ${pc(g.sure)} sure. ${g.printing}.`
        + (g.group ? ` Closest of our fonts: ${g.group.replace(/ \(.*/, '')} (a weak hint).` : '')
        + ` This is a clue from the shape of the letters, not proof; it gets the era right for about ${pc(tf.score ? tf.score.book_accuracy : 0.75)} of books. <a href="typeface.html">How it works</a>`;
    } catch (e) {
      if (isCurrent()) el.textContent = `Couldn't guess when this page was printed: ${e.message}`;
    }
  }
  return { features, guess, shapeMeasures, show, load };
})();
