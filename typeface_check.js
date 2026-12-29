// Runs docs/typeface.js (with docs/app.js) in Node on grey pages that typeface_check.py wrote, for comparing with typeface.py.
// node typeface_check.js DIR   (needs onnxruntime-node: npm i onnxruntime-node)
const fs = require('fs'), path = require('path'), vm = require('vm');
const dir = path.resolve(process.argv[2]), docs = path.join(__dirname, 'docs');
const real = require('onnxruntime-node');  // the page asks for the wasm backend, which Node's runtime calls cpu
const ort = { Tensor: function (t, d, s) { return new real.Tensor(t, Float32Array.from(d), s); },  // arrays from the page's realm
   env: { wasm: {} }, InferenceSession: { create: p => real.InferenceSession.create(p) } };
const stub = new Proxy(function () {}, { get: (t, k) => k === 'then' ? undefined : k === Symbol.toPrimitive ? () => '' : stub, apply: () => stub, construct: () => stub, set: () => true });
const ctx = { ort, document: stub, navigator: stub, localStorage: stub, location: { search: '' }, URLSearchParams, console, setTimeout, clearTimeout,
  performance, Image: stub, fetch: f => f.startsWith('model-typeface/') ? Promise.resolve({ ok: true, json: async () => JSON.parse(fs.readFileSync(path.join(docs, f))) }) : new Promise(() => {}) };  // the page's other files never arrive
ctx.window = ctx; ctx.self = ctx;
vm.createContext(ctx);
process.chdir(docs);
for (const f of ['lex.js', 'app.js', 'typeface.js']) vm.runInContext(fs.readFileSync(path.join(docs, f), 'utf8'), ctx, { filename: f });
(async () => {
  const out = {};
  for (const f of fs.readdirSync(dir).filter(f => f.endsWith('.json') && f !== 'js.json')) {
    const m = JSON.parse(fs.readFileSync(path.join(dir, f))), g = new Uint8Array(fs.readFileSync(path.join(dir, m.raw)));
    const feat = await vm.runInContext('Typeface', ctx).features({ g, w: m.w, h: m.h });
    out[m.page] = feat && { f: feat, guess: vm.runInContext('Typeface', ctx).guess(feat) };
  }
  fs.writeFileSync(path.join(dir, 'js.json'), JSON.stringify(out));
})();
