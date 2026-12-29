// The catalogue review list: suggestions from title pages, filtered, decided and downloaded in the browser.
(async () => {
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const ia = id => `https://archive.org/details/${encodeURIComponent(id)}`;
  const page = (id, leaf) => `${ia(id)}/page/n${leaf}`;
  // shortcut: our leaf is the page's place in the item's JP2 archive, which is BookReader's n for nearly every item
  const thumb = (id, leaf) => `https://archive.org/download/${encodeURIComponent(id)}/page/n${leaf}_w300.jpg`;
  const NAMES = { title: 'title', author: 'author', editor: 'editor', translator: 'translator', publisher: 'publisher',
                  place: 'place', year: 'year', first_year: 'first printing', edition: 'edition' };
  let data;
  try { data = await (await fetch('catalogue/review.json', { cache: 'no-cache' })).json(); }
  catch (e) { $('cat-summary').textContent = 'The list is not ready yet: the first run of the catalogue workflow writes it.'; return; }
  const K = Object.fromEntries(data.keys.map((k, i) => [k, i]));
  const rows = data.rows.map(r => Object.fromEntries(data.keys.map(k => [k, r[K[k]]])));
  rows.forEach(r => { r.key = `${r.identifier}|${r.field}`; });
  const store = JSON.parse(localStorage.getItem('catalogue-decisions') || '{}');
  const save = () => localStorage.setItem('catalogue-decisions', JSON.stringify(store));

  const s = data.score, f = s.fields;
  const pct = x => x == null ? '–' : `${Math.round(x * 100)}%`;
  $('cat-summary').innerHTML = `<p><strong>${s.books.toLocaleString()}</strong> books read so far;
    <strong>${s.fill.toLocaleString()}</strong> suggestions fill a field the record leaves empty and
    <strong>${s.check.toLocaleString()}</strong> differ from what the record says.</p>
    <div class="scroll"><table class="cat-table"><thead><tr><th>Field</th><th>Read</th><th>The record has one</th><th>Both</th><th>Agree with the record</th><th>Agree, readings that pass the checks</th><th>Can fill</th></tr></thead><tbody>
    ${Object.entries(f).filter(([k]) => k !== 'printer').map(([k, v]) => `<tr><td>${NAMES[k] || k}</td><td>${v.read}</td><td>${v.archive_has}</td><td>${v.both}</td><td>${pct(v.agreement)}</td><td>${pct(v.kept_agreement)}${v.kept_both != null ? ` of ${v.kept_both}` : ''}</td><td>${v.can_fill}</td></tr>`).join('')}
    </tbody></table></div><p class="sub">Agreement counts only books where both we and the record have the field; where they differ either side can be wrong.
    ${s.serials ? `${s.serials.toLocaleString()} newspaper, magazine, gazette and debate issues are left out, as they have no title page.` : ''}</p>`;

  for (const k of [...new Set(rows.map(r => r.field))]) $('f-field').insertAdjacentHTML('beforeend', `<option value="${k}">${NAMES[k] || k}</option>`);
  let pageNo = 0, shown = [];
  const PER = 100;
  function filter() {
    const fld = $('f-field').value, kind = $('f-kind').value, c = +$('f-conf').value, q = $('f-q').value.trim().toLowerCase();
    $('f-conf-v').textContent = c.toFixed(2);
    shown = rows.filter(r => (!fld || r.field === fld) && (!kind || r.kind === kind) && r.conf >= c &&
      (!q || r.identifier.toLowerCase().includes(q) || (data.titles[r.identifier] || '').toLowerCase().includes(q)) &&
      (!$('f-open').checked || !store[r.key]));
    shown.sort((a, b) => b.conf - a.conf);
    pageNo = 0; draw();
  }
  function draw() {
    const part = shown.slice(pageNo * PER, (pageNo + 1) * PER);
    $('f-count').textContent = `${shown.length.toLocaleString()} suggestions match; ${Object.keys(store).length} decided.`;
    $('rows').innerHTML = part.map(r => {
      const d = store[r.key] || {};
      return `<tr data-key="${esc(r.key)}" class="${d.decision || ''}">
        <td class="kn"><a href="${ia(r.identifier)}" target="_blank" rel="noopener">${esc(data.titles[r.identifier] || r.identifier)}</a><div class="id">${esc(r.identifier)}</div></td>
        <td>${NAMES[r.field] || r.field} <span class="tag ${r.kind}">${r.kind === 'fill' ? 'fill' : 'check'}</span></td>
        <td class="kn">${esc(r.archive) || '<span class="sub">empty</span>'}</td>
        <td><input type="text" value="${esc(d.value ?? r.suggested)}" aria-label="Suggested ${NAMES[r.field] || r.field}"></td>
        <td><span class="meter"><i style="width:${Math.round(r.conf * 100)}%"></i></span> ${r.conf.toFixed(2)}</td>
        <td class="pg"><a href="${page(r.identifier, r.leaf)}" target="_blank" rel="noopener">page ${r.leaf}</a>
          <button type="button" class="quiet show">show</button></td>
        <td class="acts"><button type="button" data-d="yes">Accept</button><button type="button" class="quiet" data-d="no">Reject</button></td></tr>`;
    }).join('');
    const pages = Math.max(1, Math.ceil(shown.length / PER));
    $('pageno').textContent = `page ${pageNo + 1} of ${pages}`;
    $('prev').disabled = pageNo === 0; $('next').disabled = pageNo >= pages - 1;
  }
  $('rows').addEventListener('click', e => {
    const tr = e.target.closest('tr'); if (!tr) return;
    const r = rows.find(x => x.key === tr.dataset.key);
    if (e.target.classList.contains('show')) {
      e.target.replaceWith(Object.assign(document.createElement('img'), { src: thumb(r.identifier, r.leaf), alt: `Page ${r.leaf} of ${r.identifier}`, loading: 'lazy' }));
    } else if (e.target.dataset.d) {
      store[r.key] = { decision: e.target.dataset.d, value: tr.querySelector('input').value.trim() };
      save(); tr.className = e.target.dataset.d; $('f-count').textContent = `${shown.length.toLocaleString()} suggestions match; ${Object.keys(store).length} decided.`;
    }
  });
  ['f-field', 'f-kind', 'f-conf', 'f-q', 'f-open'].forEach(id => $(id).addEventListener('input', filter));
  $('prev').onclick = () => { pageNo--; draw(); $('rows').scrollIntoView({ block: 'start' }); };
  $('next').onclick = () => { pageNo++; draw(); $('rows').scrollIntoView({ block: 'start' }); };

  const csv = rs => rs.map(r => r.map(v => `"${String(v ?? '').replace(/"/g, '""')}"`).join(',')).join('\n') + '\n';
  const download = (name, text) => {
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(new Blob(['\ufeff' + text], { type: 'text/csv' })), download: name });
    a.click(); URL.revokeObjectURL(a.href);
  };
  $('export').onclick = () => {
    const out = [['identifier', 'field', 'archive', 'suggested', 'decision', 'value', 'confidence', 'page']];
    for (const r of rows) { const d = store[r.key]; if (d) out.push([r.identifier, r.field, r.archive, r.suggested, d.decision, d.value, r.conf, page(r.identifier, r.leaf)]); }
    download('catalogue-decisions.csv', csv(out));
  };

  // the sample: every field read for 25 random books, each marked right, partly or wrong by a person
  const checks = JSON.parse(localStorage.getItem('catalogue-sample') || '{}');
  const srows = [];
  for (const [id, fields] of Object.entries(data.sample)) for (const [k, [v, c, leaf]] of Object.entries(fields)) if (k !== 'printer') srows.push({ id, k, v, c, leaf });
  const archiveOf = (id, k) => (data.sample_archive?.[id] || {})[k] || '';
  $('srows').innerHTML = srows.map((r, i) => `<tr data-i="${i}"><td class="kn"><a href="${ia(r.id)}" target="_blank" rel="noopener">${esc(data.titles[r.id] || r.id)}</a><div class="id">${esc(r.id)}</div></td>
    <td>${NAMES[r.k] || r.k}</td><td class="kn">${esc(archiveOf(r.id, r.k))}</td><td class="kn">${esc(r.v)}</td>
    <td class="pg"><a href="${page(r.id, r.leaf)}" target="_blank" rel="noopener">page ${r.leaf}</a></td>
    <td>${['right', 'partly', 'wrong'].map(x => `<label><input type="radio" name="s${i}" value="${x}" ${checks[`${r.id}|${r.k}`] === x ? 'checked' : ''}> ${x}</label>`).join(' ')}</td></tr>`).join('');
  const sscore = () => {
    const by = {};
    for (const r of srows) { const v = checks[`${r.id}|${r.k}`]; if (!v) continue; (by[r.k] ||= [0, 0])[1]++; if (v === 'right') by[r.k][0]++; }
    $('sscore').textContent = Object.keys(by).length ? 'Right so far: ' + Object.entries(by).map(([k, [a, n]]) => `${NAMES[k] || k} ${a} of ${n}`).join(', ') : '';
  };
  $('srows').addEventListener('change', e => { const r = srows[+e.target.closest('tr').dataset.i]; checks[`${r.id}|${r.k}`] = e.target.value; localStorage.setItem('catalogue-sample', JSON.stringify(checks)); sscore(); });
  $('sexport').onclick = () => download('catalogue-sample-checks.csv', csv([['identifier', 'field', 'archive', 'read', 'confidence', 'page', 'right?'],
    ...srows.map(r => [r.id, r.k, archiveOf(r.id, r.k), r.v, r.c, page(r.id, r.leaf), checks[`${r.id}|${r.k}`] || ''])]));
  sscore();

  document.querySelectorAll('[data-tab]').forEach(b => b.onclick = () => {
    document.querySelectorAll('[data-tab]').forEach(x => x.setAttribute('aria-pressed', x === b));
    $('tab-list').hidden = b.dataset.tab !== 'list'; $('tab-sample').hidden = b.dataset.tab !== 'sample';
  });
  filter();
})();
