// Corpus page: reads the search files that corpus.py writes to the corpus-data branch.
(() => {
  const DATA = new URLSearchParams(location.search).get('data') ||
    'https://raw.githubusercontent.com/sanchaya/kannada-line-ocr/corpus-data/';
  const DL = 'https://github.com/sanchaya/kannada-line-ocr/releases/download/';
  const $ = id => document.getElementById(id);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const num = n => Number(n).toLocaleString('en-IN');
  const get = async p => { const r = await fetch(DATA + p); if (!r.ok) throw new Error(r.status); return r.json(); };
  let books = null, F = {};
  const shards = new Map();

  // same as corpus.py shard(): first letter, plus the sign after it
  function shard(w) {
    const m = /[\u0C85-\u0CB9\u0CDE\u0CE0\u0CE1]/.exec(w);
    if (!m) return null;
    let k = w.slice(m.index, m.index + 2);
    if (k.length < 2 || !(/[\u0CBE-\u0CCD\u0C82\u0C83]/.test(k[1]))) k = k[0];
    return [...k].map(c => c.codePointAt(0).toString(16).padStart(4, '0')).join('-');
  }

  function bookLinks(id, batch) {
    const ia = `<a href="https://archive.org/details/${encodeURIComponent(id)}">Archive</a>`;
    if (batch < 0) return ia;
    const b = String(batch).padStart(4, '0');
    return `${ia} · <a href="${DL}corpus-${Math.floor(batch / 500)}/corpus-${b}.zip" title="texts/${esc(id)}.txt inside">Text (batch ${batch})</a>`;
  }
  const row = i => { const r = books.rows[i]; return Object.fromEntries(books.fields.map((f, k) => [f, r[k]])); };

  async function start() {
    try {
      const [st, bk] = await Promise.all([get('stats.json'), get('books.json')]);
      books = bk; books.fields.forEach((f, k) => F[f] = k);
      $('c-stats').innerHTML = `<p class="c-big"><b>${num(st.books)}</b> books, <b>${num(st.pages)}</b> pages,
        <b>${num(st.lines)}</b> lines and <b>${num(st.words)}</b> words so far, from ${num(st.batches)} of the full read's 1,420 batches.</p>
        <p class="sub">${num(st.likely)} distinct words seen 5+ times in 3+ books (${num(st.distinct)} distinct in all, misreadings included).
        ${Math.round(st.known * 100)}% of the words are in the Kittel or Alar word lists. ${num(st.low)} kept lines are marked as read with low confidence.
        ${st.skipped ? num(st.skipped) + ' items are left out: lists of people such as voter rolls, and items whose rights say they are in copyright.' : ''}</p>`;
    } catch (e) {
      $('c-stats').textContent = 'The corpus files are not there yet: the first build runs once the first batches are read.';
    }
  }

  async function findWord(q) {
    q = q.normalize('NFC').trim().split(/\s+/)[0] || '';
    const out = $('w-out'), k = shard(q);
    if (!k) { out.innerHTML = '<p>Type a Kannada word.</p>'; return; }
    out.textContent = 'Looking…';
    let d = shards.get(k);
    if (!d) {
      try { d = await get(`w/${k}.json`); } catch (e) { d = {}; }
      shards.set(k, d);
    }
    const e = d[q];
    let html = '';
    if (e) {
      const [count, nb, ...top] = e, list = [];
      for (let i = 0; i < top.length; i += 2) {
        const b = books && books.rows[top[i]] ? row(top[i]) : { id: '?', title: '', year: '', batch: -1 };
        list.push(`<li>${esc(b.title || b.id)}${b.year ? ' (' + esc(b.year) + ')' : ''}: ${num(top[i + 1])} times · ${bookLinks(b.id, b.batch)}</li>`);
      }
      html += `<p class="c-big kn"><b>${esc(q)}</b>: ${num(count)} times in ${num(nb)} books.</p>
        <p>The books that use it most:</p><ol>${list.join('')}</ol>`;
    } else {
      html += `<p><span class="kn">${esc(q)}</span> is not among the searchable words.</p>`;
    }
    const more = Object.entries(d).filter(([w]) => w !== q && w.startsWith(q)).sort((a, b) => b[1][0] - a[1][0]).slice(0, 40);
    if (more.length) {
      html += `<p>Words that start with <span class="kn">${esc(q)}</span>, most used first:</p><ul class="c-words kn">` +
        more.map(([w, v]) => `<li><button type="button" data-w="${esc(w)}">${esc(w)}</button> ${num(v[0])}</li>`).join('') + '</ul>';
    }
    out.innerHTML = html;
  }

  function findBook(q) {
    const out = $('b-out');
    if (!books) { out.textContent = 'The book list is not there yet.'; return; }
    q = q.normalize('NFC').trim().toLowerCase();
    const hits = [];
    for (let i = 0; i < books.rows.length && hits.length < 100; i++) {
      const r = books.rows[i];
      if (!q || `${r[F.id]} ${r[F.title]} ${r[F.year]}`.toLowerCase().includes(q)) hits.push(i);
    }
    if (!hits.length) { out.innerHTML = '<p>No book matches.</p>'; return; }
    out.innerHTML = `<table><thead><tr><th>Book</th><th class="n">Year</th><th class="n">Pages</th><th class="n">Words</th><th class="n">Known</th><th>Licence</th><th></th></tr></thead><tbody>` +
      hits.map(i => {
        const b = row(i), lic = String(b.licence || '').replace(/^https?:\/\/(www\.)?/, '');
        return `<tr><td class="kn">${esc(b.title || b.id)}<br><small>${esc(b.id)}</small></td><td class="n">${esc(b.year)}</td>
          <td class="n">${num(b.pages)}</td><td class="n">${b.skipped ? esc(b.skipped) : num(b.words)}</td>
          <td class="n">${b.skipped ? '' : Math.round(b.known * 100) + '%'}</td><td><small>${esc(lic)}</small></td>
          <td>${b.skipped ? bookLinks(b.id, -1) : bookLinks(b.id, b.batch)}</td></tr>`;
      }).join('') + '</tbody></table>' + (hits.length === 100 ? '<p class="sub">The first 100 matches.</p>' : '');
  }

  $('w-form').addEventListener('submit', e => { e.preventDefault(); findWord($('w-q').value); });
  $('b-form').addEventListener('submit', e => { e.preventDefault(); findBook($('b-q').value); });
  $('w-out').addEventListener('click', e => {
    const w = e.target.dataset && e.target.dataset.w;
    if (w) { $('w-q').value = w; findWord(w); }
  });
  start();
})();
