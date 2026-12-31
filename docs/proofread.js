// Proofreading: app.js finds and reads the lines; here each line is checked against its image and saved as training lines.
// Uses app.js's globals: session, meta, words, known, markWords, ocrCanvas, fileToCanvas, pdfDoc, isPDF, MAX_MB.
(() => {
const P = id => document.getElementById(id);
const make = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const sleep = ms => new Promise(r => setTimeout(r, ms));
const WORDS = /([\u0C80-\u0CFF\u200C\u200D]+)/;
const LOW = 80;  // same mark as the test page
let page = null, cur = -1, runNo = 0, tessW = null, file = null;
// test mode (proofread.html?test=sok): SOK test pages score the model, so their text is saved apart and never trained on
const TEST = new URLSearchParams(location.search).get('test') === 'sok';
const SET = 'testset/sok/';
let tests = null, test = null;  // manifest rows; the row being checked

// ---------- what to check ----------
const textOf = l => l.fixed ?? l.text;
const lists = () => typeof words !== 'undefined' && words;
const unknown = t => lists() ? (t || '').split(WORDS).filter((p, i) => i % 2 && !known(p)) : [];
// the text checker (textcheck/kntc.js): likeliest fixes first, and real words that another word fits much better
const SURE = 0.8;  // below this its own flags were wrong about as often as right on held-out pages
let tc = null; const tcSeen = new Map();
if (window.KNTC) KNTC.load('textcheck/data/').then(c => { tc = c; if (page) render(); }).catch(() => {});
const checked = t => { if (!tc || !t) return []; if (!tcSeen.has(t)) tcSeen.set(t, tc.check(t)); return tcSeen.get(t); };
const sure = t => checked(t).filter(x => x.confidence >= SURE && x.suggestions.length && !unknown(t).includes(t.slice(x.start, x.end)));
const why = l => [l.conf < LOW && `confidence ${Math.round(l.conf)}%`, (n => n && `${n} word${n > 1 ? 's' : ''} not in the lists`)(unknown(textOf(l)).length),
  (n => n && `${n} word${n > 1 ? 's' : ''} may be misread`)(sure(textOf(l)).length)].filter(Boolean);
const flagged = l => why(l).length > 0;
const show = (el, t) => { if (t) markWords(el, t); else el.textContent = ''; };  // an empty line stays empty to type in

// Kannada words one letter away from w that are in the word lists, nearest letters first
function suggest(w) {
  if (!lists()) return [];
  const a = [...w], kn = (meta.chars || []).filter(c => /[\u0C80-\u0CFF]/.test(c)), out = new Set();
  const add = s => { if (s !== w && words.has(Lex.norm(s))) out.add(s); };
  for (let i = 0; i <= a.length; i++) {
    if (i < a.length) {
      add(a.slice(0, i).concat(a.slice(i + 1)).join(''));
      if (i + 1 < a.length) add(a.slice(0, i).concat(a[i + 1], a[i], a.slice(i + 2)).join(''));
      for (const c of kn) add(a.slice(0, i).concat(c, a.slice(i + 1)).join(''));
    }
    for (const c of kn) add(a.slice(0, i).concat(c, a.slice(i)).join(''));
  }
  return [...out].slice(0, 4);
}

// ---------- saved work, kept in this browser per file and page ----------
const key = () => `proofread:${page.name}:${page.size}:${page.no}`;
function keep() {
  clearTimeout(keep.t);
  keep.t = setTimeout(() => {
    try { localStorage.setItem(key(), JSON.stringify({ n: page.lines.length, fixed: page.lines.map(l => l.fixed ?? null), checked: page.lines.map(l => !!l.checked) })); }
    catch (e) { P('pr-saved').textContent = "This browser couldn't keep your work; save the page before you leave."; }
  }, 300);
}
function restore() {
  try {
    const s = JSON.parse(localStorage.getItem(key()) || 'null');
    if (!s || s.n !== page.lines.length) return 0;
    page.lines.forEach((l, i) => { if (s.fixed[i] != null) l.fixed = s.fixed[i]; l.checked = s.checked[i]; });
    return s.checked.filter(Boolean).length;
  } catch (e) { return 0; }
}

// ---------- reading a page ----------
async function open(f, no = 1, sample = false) {
  if (f.size > MAX_MB * 1024 * 1024) { P('pr-status').textContent = `That file is ${Math.round(f.size / 1048576)} MB; this page takes files up to ${MAX_MB} MB.`; return; }
  const id = ++runNo;
  file = f;
  P('pr-status').textContent = 'Waiting for the model…';
  while (typeof session === 'undefined' || !session) await sleep(200);
  P('pr-status').textContent = 'Reading the image…';
  P('pr-work').hidden = true;
  try {
    const canvas = await fileToCanvas(f, no);
    if (id !== runNo) return;
    const pages = isPDF(f) ? pdfDoc.numPages : 1;
    P('pr-pdf').hidden = pages < 2;
    if (pages > 1 && P('pr-page').options.length !== pages) {
      P('pr-page').innerHTML = ''; for (let i = 1; i <= pages; i++) P('pr-page').append(new Option(i, i));
      P('pr-pdf-n').textContent = `of ${pages}`;
    }
    P('pr-page').value = no;
    const res = await ocrCanvas(canvas, 'page', (i, n) => { if (id === runNo) P('pr-status').textContent = `Reading line ${i + 1} of ${n}…`; }, P('cols').checked);
    if (id !== runNo) return;
    page = { name: f.name, size: f.size, no, pages, sample, canvas: res.canvas, lines: res.map(r => ({ box: r.box, text: r.text, conf: r.conf, src: r.src })) };
    const back = restore();
    cur = -1;
    render();
    P('pr-status').textContent = !page.lines.length ? 'No text lines found on this page.'
      : back ? `Picked up your earlier work on this page: ${back} line${back > 1 ? 's' : ''} checked.` : '';
    P('pr-work').hidden = !page.lines.length;
    P('pr-saved').textContent = '';
    if (page.lines.length) tesseract(id);
  } catch (e) {
    P('pr-status').textContent = `Couldn't read that image: ${e.message}`;
  }
}

// Tesseract's reading of each line, as an alternative; it fills in while you work
async function tesseract(id) {
  if (!P('pr-tess').checked || typeof Tesseract === 'undefined') return;
  try {
    tessW = tessW || await Tesseract.createWorker('kan', 1);
    await tessW.setParameters({ tessedit_pageseg_mode: '7' });
    for (let i = 0; i < page.lines.length; i++) {
      if (id !== runNo || !P('pr-tess').checked) return;
      const { data } = await tessW.recognize(cropCanvas(page.lines[i].box));
      if (id !== runNo) return;
      page.lines[i].tess = (data.text || '').replace(/\s+/g, ' ').trim();
      update(i);
    }
  } catch (e) {
    if (id === runNo) P('pr-saved').textContent = `Tesseract couldn't run, so only our reading shows (${e.message || e}).`;
  }
}

function cropCanvas([l, t, r, b]) {
  const c = make('canvas'); c.width = r - l; c.height = b - t;
  c.getContext('2d').drawImage(page.canvas, l, t, r - l, b - t, 0, 0, r - l, b - t);
  return c;
}

// ---------- the lines ----------
function editable(el) {
  try { el.contentEditable = 'plaintext-only'; } catch (e) { el.contentEditable = 'true'; }
  if (el.contentEditable !== 'plaintext-only') {  // older browsers: paste plain text only
    el.contentEditable = 'true';
    el.addEventListener('paste', e => { e.preventDefault(); document.execCommand('insertText', false, e.clipboardData.getData('text/plain')); });
  }
}

function render() {
  const ol = P('pr-list'); ol.innerHTML = '';
  page.lines.forEach((l, i) => ol.append(row(l, i)));
  drawPage(); page.lines.forEach((_, i) => update(i)); filter();
}

function row(l, i) {
  const li = make('li', 'pl'), img = new Image(), ed = make('div', 'ed'), info = make('div', 'pm');
  img.src = l.src; img.alt = `Image of line ${i + 1}`; img.className = 'strip';
  img.addEventListener('click', () => go(i));
  ed.lang = 'kn'; ed.spellcheck = false; ed.setAttribute('role', 'textbox'); ed.setAttribute('aria-label', `Text of line ${i + 1}`);
  editable(ed);
  const ck = make('label', 'ck'), box = make('input');
  box.type = 'checkbox'; box.checked = !!l.checked; ck.append(box, ' Checked');
  info.append(make('span', 'no', `Line ${i + 1}`), make('span', 'conf'), make('span', 'why'), ck);
  const alt = make('div', 'alt'), use = make('button', 'quiet', 'Use this');
  use.type = 'button'; use.title = 'Alt+T';
  alt.append(make('span', 'lab', 'Tesseract: '), make('span', 'tt'), use); alt.hidden = true;
  const fx = make('div', 'fx');
  li.append(img, ed, info, alt, fx);
  li.dataset.i = i;

  ed.addEventListener('focus', () => { cur = i; mark(); fixes(i); });
  ed.addEventListener('input', () => {
    const t = ed.textContent.replace(/\s+/g, ' ').trim();
    l.fixed = t === l.text ? undefined : t;
    update(i, false); keep();
    clearTimeout(ed.t); ed.t = setTimeout(() => fixes(i), 400);
  });
  ed.addEventListener('blur', () => show(ed, textOf(l)));
  ed.addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); if (!e.shiftKey) setChecked(i, true); go(e.shiftKey ? i - 1 : i + 1); }
    else if (e.key === 'Escape') { e.preventDefault(); l.fixed = undefined; ed.textContent = l.text; update(i); keep(); fixes(i); }
    else if (e.altKey && e.code === 'KeyT') { e.preventDefault(); useTess(i); }
  });
  box.addEventListener('change', () => setChecked(i, box.checked));
  use.addEventListener('click', () => useTess(i));
  return li;
}

function update(i, retext = true) {
  const l = page.lines[i], li = P('pr-list').children[i];
  if (!li) return;
  const reasons = why(l), c = li.querySelector('.conf');
  li.classList.toggle('flag', reasons.length > 0);
  li.classList.toggle('done', !!l.checked);
  li.classList.toggle('fixed', l.fixed != null);
  c.textContent = `${Math.round(l.conf)}%`; c.classList.toggle('low', l.conf < LOW); c.title = "The model's confidence in this line";
  li.querySelector('.why').textContent = reasons.length && !l.checked ? 'check: ' + reasons.join(', ') : (l.fixed != null ? 'corrected' : '');
  li.querySelector('.ck input').checked = !!l.checked;
  const alt = li.querySelector('.alt');
  alt.hidden = !l.tess || l.tess === textOf(l);
  if (l.tess) markWords(alt.querySelector('.tt'), l.tess);
  if (retext && document.activeElement !== li.querySelector('.ed')) show(li.querySelector('.ed'), textOf(l));
  drawBox(i); progress();
}

function setChecked(i, on) { page.lines[i].checked = on; update(i); keep(); filter(); }

function useTess(i) {
  const l = page.lines[i];
  if (!l.tess) return;
  l.fixed = l.tess === l.text ? undefined : l.tess;
  const ed = P('pr-list').children[i].querySelector('.ed'); ed.textContent = l.tess;
  update(i); keep(); fixes(i);
}

// suggestions for the words not in the lists, under the line being edited
function fixes(i) {
  document.querySelectorAll('.pl .fx').forEach(f => { f.innerHTML = ''; });
  const l = page.lines[i], fx = P('pr-list').children[i]?.querySelector('.fx');
  if (!fx) return;
  const tessWords = (l.tess || '').split(WORDS).filter((p, k) => k % 2 && known(p));
  const t0 = textOf(l), tcs = new Map(checked(t0).map(x => [t0.slice(x.start, x.end), x.suggestions]));
  const todo = [...new Set(unknown(t0))].map(w => [w, null]).concat(sure(t0).map(x => [t0.slice(x.start, x.end), x.kind]));
  for (const [w, k] of todo) {
    const near = (tcs.get(w) || []).concat(k ? [] : suggest(w), tessWords.filter(t => t !== w && lev(t, w) <= 2));
    if (!near.length) continue;
    const g = make('span', 'grp'); g.append(make('span', 'unk', w), ' → ');
    if (k) g.title = k === 'context' ? 'In the lists, but a word one letter away fits this sentence much better' : 'Likely misread';
    for (const s of [...new Set(near)].slice(0, 5)) {
      const b = make('button', 'chip', s); b.type = 'button'; b.lang = 'kn'; b.title = `Put ${s} in place of ${w}`;
      b.addEventListener('mousedown', e => e.preventDefault());  // keep the caret in the line
      b.addEventListener('click', () => {
        const t = textOf(l).split(WORDS).map((p, k) => k % 2 && p === w ? s : p).join('');
        l.fixed = t === l.text ? undefined : t;
        const ed = P('pr-list').children[i].querySelector('.ed'); ed.textContent = t;
        update(i); keep(); fixes(i);
      });
      g.append(b);
    }
    fx.append(g);
  }
}

function go(i) {
  if (i < 0 || i >= page.lines.length) { if (i >= page.lines.length) next(); return; }
  const li = P('pr-list').children[i];
  if (li.hidden) li.hidden = false;
  const ed = li.querySelector('.ed');
  ed.focus({ preventScroll: true });
  li.scrollIntoView({ block: 'center', behavior: 'smooth' });
  const r = document.createRange(); r.selectNodeContents(ed); r.collapse(false);
  const s = getSelection(); s.removeAllRanges(); s.addRange(r);
}

// the next line still to check: a marked one first, then any
function next() {
  const n = page.lines.length, order = [...Array(n).keys()].map(k => (cur + 1 + k) % n);
  const i = order.find(k => !page.lines[k].checked && flagged(page.lines[k])) ?? order.find(k => !page.lines[k].checked);
  if (i == null) { P('pr-saved').textContent = TEST ? 'Every line is checked. Look for lines the list missed, then save the test page.' : 'Every line is checked. Save the page for training.'; P(TEST ? 'pr-t-save' : 'pr-save').focus(); return; }
  go(i);
}

function filter() {
  const only = P('pr-only').checked;
  [...P('pr-list').children].forEach((li, i) => { li.hidden = only && page.lines[i].checked && i !== cur; });
}

function progress() {
  if (!page) return;
  const n = page.lines.length, done = page.lines.filter(l => l.checked).length, left = page.lines.filter(l => !l.checked && flagged(l)).length;
  P('pr-progress').textContent = `${done} of ${n} lines checked` + (left ? ` · ${left} marked to check` : '');
}

// ---------- the page, with a box for each line ----------
function drawPage() {
  const fig = P('pr-fig'), svg = P('pr-boxes'), c = page.canvas;
  fig.querySelector('canvas')?.remove(); fig.prepend(c);
  svg.setAttribute('viewBox', `0 0 ${c.width} ${c.height}`); svg.innerHTML = '';
  const ns = 'http://www.w3.org/2000/svg';
  page.lines.forEach((l, i) => {
    const [x0, y0, x1, y1] = l.box, r = document.createElementNS(ns, 'rect');
    Object.entries({ x: x0, y: y0, width: x1 - x0, height: y1 - y0, 'data-i': i }).forEach(([k, v]) => r.setAttribute(k, v));
    r.addEventListener('click', () => go(i));
    svg.append(r); drawBox(i);
  });
}
function drawBox(i) {
  const r = P('pr-boxes').querySelector(`rect[data-i="${i}"]`), l = page.lines[i];
  if (r) r.setAttribute('class', (l.checked ? 'done' : flagged(l) ? 'flag' : 'todo') + (i === cur ? ' on' : ''));
}
function mark() {
  page.lines.forEach((_, i) => drawBox(i));
  [...P('pr-list').children].forEach((li, i) => li.classList.toggle('on', i === cur));
}

// ---------- saving ----------
const base = () => page.name.replace(/\.[^.]+$/, '') + (page.pages > 1 ? `-p${page.no}` : '');
function download(blob, name) { const a = make('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 10000); }

// a test page: every line checked, saved in its own format so corrections.py refuses it and testset.py check catches it
function saveTest() {
  if (!page || !test) return;
  const left = page.lines.filter(l => !l.checked).length;
  if (left) { P('pr-saved').textContent = `Check every line first: ${left} still to check. A test page has to be right line by line.`; return; }
  const lines = page.lines.filter(l => textOf(l)).map(l => ({ text: textOf(l), read: l.text, conf: Math.round(l.conf), ...(l.tess ? { tesseract: l.tess } : {}), image: cropCanvas(l.box).toDataURL('image/png') }));
  const data = { format: 'kannada-line-ocr test page 1', set: 'sok', file: test.file, identifier: test.identifier, leaf: +test.leaf,
    language: P('pr-t-lang').value, kind: P('pr-t-kind').value, complete: P('pr-t-all').checked,
    model: meta.name || `step ${meta.step}`, saved: new Date().toISOString(), lines };
  const name = test.file.replace(/\.[^.]+$/, '') + '-test.json';
  download(new Blob([JSON.stringify(data)], { type: 'application/json' }), name);
  const done = savedTests(); done.add(test.file);
  try { localStorage.setItem('sok-test:saved', JSON.stringify([...done])); } catch (e) {}
  testList();
  P('pr-saved').textContent = `Saved as ${name}. Upload it to the test set's checked folder; it never goes into training.`;
}
const savedTests = () => { try { return new Set(JSON.parse(localStorage.getItem('sok-test:saved') || '[]')); } catch (e) { return new Set(); } };
function parseCSV(t) {
  const rows = []; let row = [], f = '', q = false;
  for (let i = 0; i < t.length; i++) {
    const c = t[i];
    if (q) { if (c === '"') { if (t[i + 1] === '"') { f += c; i++; } else q = false; } else f += c; }
    else if (c === '"') q = true;
    else if (c === ',') { row.push(f); f = ''; }
    else if (c === '\n') { row.push(f.replace(/\r$/, '')); rows.push(row); row = []; f = ''; }
    else f += c;
  }
  if (f || row.length) { row.push(f); rows.push(row); }
  const [head, ...rest] = rows;
  return rest.filter(r => r.length === head.length).map(r => Object.fromEntries(head.map((h, i) => [h, r[i]])));
}
async function loadTests() {
  if (!tests) tests = await fetch(SET + 'manifest.csv', { cache: 'no-cache' }).then(r => r.ok ? r.text() : '').then(parseCSV).catch(() => []);
  return tests;
}
function testList() {
  const done = savedTests(), sel = P('pr-t-page'), v = sel.value;
  sel.innerHTML = '';
  tests.forEach((r, i) => sel.append(new Option(`${done.has(r.file) ? '✓ ' : ''}${i + 1}. ${r.title.slice(0, 60)} (${r.year || 'no year'}, page ${r.leaf})`, r.file)));
  if (v) sel.value = v;
  P('pr-t-count').textContent = `${done.size} of ${tests.length} saved in this browser`;
}
async function openTest(name) {
  test = tests.find(r => r.file === name);
  if (!test) return;
  P('pr-t-page').value = name;
  P('pr-t-lang').value = test.language; P('pr-t-kind').value = test.kind; P('pr-t-all').checked = false;
  P('pr-t-src').href = `https://archive.org/details/${encodeURIComponent(test.identifier)}`; P('pr-t-leaf').textContent = `page file ${test.leaf}`;
  P('pr-status').textContent = 'Fetching the page…';
  const blob = await fetch(SET + 'images/' + encodeURIComponent(name)).then(r => { if (!r.ok) throw new Error(r.status); return r.blob(); })
    .catch(e => { P('pr-status').textContent = `Couldn't fetch that page (${e.message}).`; });
  if (blob) open(new File([blob], name, { type: 'image/jpeg' }));
}
async function startTest() {
  for (const id of ['pr-test', 'pr-t-whole', 'pr-t-save', 'pr-t-send']) P(id).hidden = false;
  for (const id of ['open-row', 'pr-save', 'pr-send', 'pr-note']) P(id).hidden = true;
  await loadTests();
  if (!tests.length) { P('pr-status').textContent = 'The test pages are not ready yet.'; return; }
  testList();
  const done = savedTests();
  const want = new URLSearchParams(location.search).get('page');  // proofread.html?test=sok&page=FILE opens that page
  openTest((tests.find(r => r.file === want) || tests.find(r => !done.has(r.file)) || tests[0]).file);
}

// the same format as the test page's corrections, which corrections.py turns into training lines
function saveTraining() {
  if (!page) return;
  if (page.sample) { P('pr-saved').textContent = "This is a practice page drawn from our own fonts, so it isn't saved for training."; return; }
  if (TEST || (tests || []).some(r => r.file === page.name)) { P('pr-saved').textContent = "This is one of the SOK test pages, which score the model, so it can't be saved for training. Open it in test mode instead."; return; }
  const lines = page.lines.filter(l => l.checked && textOf(l)).map(l => {
    const t = textOf(l);
    return { text: t, read: l.text, changed: t !== l.text, checked: true, conf: Math.round(l.conf), ...(l.tess ? { tesseract: l.tess } : {}), image: cropCanvas(l.box).toDataURL('image/png') };
  });
  if (!lines.length) { P('pr-saved').textContent = 'Check at least one line first: Enter marks a line checked.'; return; }
  const data = { format: 'kannada-line-ocr corrections 1', page: page.name, page_no: page.no, proofread: true, model: meta.name || `step ${meta.step}`, saved: new Date().toISOString(), lines };
  download(new Blob([JSON.stringify(data)], { type: 'application/json' }), base() + '-corrections.json');
  const ch = lines.filter(l => l.changed).length;
  P('pr-saved').textContent = `Saved ${lines.length} checked line${lines.length > 1 ? 's' : ''} (${ch} corrected) as ${base()}-corrections.json.`;
}
function saveText() {
  if (!page) return;
  download(new Blob([page.lines.map(textOf).join('\n') + '\n'], { type: 'text/plain;charset=utf-8' }), base() + '.txt');
  P('pr-saved').textContent = `Saved the page text as ${base()}.txt.`;
}

// ---------- controls ----------
P('pr-file').addEventListener('change', e => { const f = e.target.files[0]; if (f) { P('pr-page').innerHTML = ''; open(f); } });
const drop = P('pr-drop');
['dragover', 'dragenter'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, () => drop.classList.remove('over')));
drop.addEventListener('drop', e => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) { P('pr-page').innerHTML = ''; open(f); } });
P('pr-page').addEventListener('change', e => file && open(file, +e.target.value, page?.sample));
P('pr-sample').addEventListener('click', async () => {
  const blob = await fetch('sample/page.jpg').then(r => r.blob());
  P('pr-page').innerHTML = '';
  open(new File([blob], 'drawn-sample-page.jpg', { type: 'image/jpeg' }), 1, true);
});
P('pr-only').addEventListener('change', filter);
P('pr-next').addEventListener('click', next);
P('pr-save').addEventListener('click', saveTraining);
P('pr-t-save').addEventListener('click', saveTest);
P('pr-t-page').addEventListener('change', e => openTest(e.target.value));
P('pr-t-next').addEventListener('click', () => { const done = savedTests(), i = tests.findIndex(r => r.file === test?.file); const n = tests.slice(i + 1).concat(tests.slice(0, i + 1)).find(r => !done.has(r.file)); if (n) openTest(n.file); else P('pr-saved').textContent = 'Every test page is saved in this browser.'; });
if (TEST) startTest(); else loadTests();  // outside test mode the list only stops test pages being saved for training
P('pr-txt').addEventListener('click', saveText);
document.addEventListener('keydown', e => {
  if (!page || P('pr-work').hidden || !(e.ctrlKey || e.metaKey)) return;
  if (e.key === 'j' || e.key === 'J') { e.preventDefault(); next(); }
  else if (e.key === 's' || e.key === 'S') { e.preventDefault(); TEST ? saveTest() : saveTraining(); }
});
// flags change once the word lists arrive
(async () => { while (!lists()) await sleep(500); if (page) page.lines.forEach((_, i) => update(i)); })();
window.proofread = { get page() { return page; }, open, suggest };  // for tests
})();
