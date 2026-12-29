// Word check: each round shows three corpus words nobody has settled and two check words whose answer is known
// (one real, one made up). wordcheck.py tally counts the answers and grows docs/words/.
(() => {
  // Where rounds are sent once storage is set up; empty keeps them in this browser only.
  const SUBMIT_URL = '';
  const FORMAT = 'kannada-word-check answers 1', PER_ROUND = 3;
  const TAGS = [['noun', 'ನಾಮಪದ', 'noun'], ['name', 'ವ್ಯಕ್ತಿ / ಸ್ಥಳದ ಹೆಸರು', 'name of a person or place'],
    ['pronoun', 'ಸರ್ವನಾಮ', 'pronoun'], ['verb', 'ಕ್ರಿಯಾಪದ', 'verb'], ['adjective', 'ಗುಣವಾಚಕ', 'adjective'],
    ['adverb', 'ಕ್ರಿಯಾವಿಶೇಷಣ', 'adverb'], ['other', 'ಅವ್ಯಯ / ಇತರೆ', 'other (and, but, also…)'], ['unsure', 'ಗೊತ್ತಿಲ್ಲ', 'not sure']];
  const REAL = [['yes', 'ಹೌದು, ಕನ್ನಡ ಪದ', 'yes, a word'], ['no', 'ಅಲ್ಲ', 'no: misread, or a piece of a word'], ['unsure', 'ಗೊತ್ತಿಲ್ಲ', 'not sure']];
  const $ = id => document.getElementById(id);
  const store = { get: (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch (e) { return d; } },
                  set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} } };
  let player = store.get('wordcheck:player', '');
  if (!player) { player = Math.random().toString(36).slice(2, 12); store.set('wordcheck:player', player); }
  let data, round = [];
  const pick = (a, n, avoid) => { const out = []; while (out.length < n && out.length < a.length) { const w = a[Math.floor(Math.random() * a.length)]; if (!out.includes(w) && !avoid.has(w)) out.push(w); } return out; };

  function newRound() {
    const seen = new Set(store.get('wordcheck:rounds', []).flatMap(r => r.items.map(i => i.w)));
    // most picks from the commonest unsettled words, so they reach three answers sooner; some from further down the list
    const ask = Math.random() < 0.8 ? data.ask.slice(0, 3000) : data.ask;
    const words = [...pick(ask, PER_ROUND, seen), ...pick(data.real, 1, new Set()), ...pick(data.fake, 1, new Set())];
    round = words.sort(() => Math.random() - .5).map(w => ({ w, real: '', tag: '' }));
    $('wc-words').innerHTML = round.map((it, i) => `<li data-i="${i}">
      <p class="wc-w" lang="kn">${it.w}</p>
      <p class="wc-q">ಇದು ಕನ್ನಡ ಪದವೇ? · Is this a Kannada word?</p>
      <div class="wc-row" role="group" aria-label="Is ${it.w} a Kannada word?">${REAL.map(([v, kn, en]) => `<button type="button" data-real="${v}" aria-pressed="false"><span lang="kn">${kn}</span> · ${en}</button>`).join('')}</div>
      <div class="wc-tags" hidden><p class="wc-q">ಯಾವ ಬಗೆಯ ಪದ? · What kind of word? (you can skip this)</p>
        <div class="wc-row" role="group" aria-label="What kind of word is ${it.w}?">${TAGS.map(([v, kn, en]) => `<button type="button" data-tag="${v}" aria-pressed="false"><span lang="kn">${kn}</span> · ${en}</button>`).join('')}</div></div>
    </li>`).join('');
    $('wc-status').textContent = 'Answer every word, then go to the next round.';
    $('wc-next').disabled = true;
  }

  $('wc-words').addEventListener('click', e => {
    const b = e.target.closest('button'), li = e.target.closest('li');
    if (!b || !li) return;
    const it = round[li.dataset.i], key = b.dataset.real ? 'real' : 'tag';
    it[key] = b.dataset[key];
    b.parentNode.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b));
    if (key === 'real') { li.querySelector('.wc-tags').hidden = it.real !== 'yes'; if (it.real !== 'yes') it.tag = ''; }
    $('wc-next').disabled = round.some(i => !i.real);
  });

  $('wc-next').addEventListener('click', () => {
    const checks = round.filter(i => data.real.includes(i.w) || data.fake.includes(i.w));
    const ok = checks.every(i => i.real === (data.real.includes(i.w) ? 'yes' : 'no'));
    const r = { at: new Date().toISOString(), items: round.map(({ w, real, tag }) => ({ w, real, tag })) };
    const rounds = store.get('wordcheck:rounds', []); rounds.push(r); store.set('wordcheck:rounds', rounds);
    // wordcheck.py tally checks the check words again; telling the player here helps honest mistakes
    if (SUBMIT_URL) fetch(SUBMIT_URL, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ format: FORMAT, player, round: r }) }).catch(() => {});
    count();
    newRound();
    $('wc-status').textContent = ok ? 'ಧನ್ಯವಾದ! Thank you, that round counts.'
      : "One of the check words got a different answer from the one we know, so that round won't be counted. Take your time with the next one.";
  });

  function count() {
    const rounds = store.get('wordcheck:rounds', []), n = rounds.reduce((s, r) => s + r.items.length, 0);
    $('wc-count').textContent = rounds.length ? `${rounds.length} round${rounds.length > 1 ? 's' : ''} and ${n} words answered in this browser.` : 'No answers yet.';
  }

  $('wc-download').addEventListener('click', () => {
    const blob = new Blob([JSON.stringify({ format: FORMAT, player, rounds: store.get('wordcheck:rounds', []) })], { type: 'application/json' });
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = `word-check-${player}.json`; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });

  if (SUBMIT_URL) $('wc-send-note').textContent = 'Each round is sent to Sanchaya to be counted, and also kept in this browser.';
  count();
  fetch('wordcheck/words.json?v=' + Math.floor(Date.now() / 864e5), { cache: 'no-cache' }).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then(d => { data = d; newRound(); })
    .catch(e => { $('wc-status').textContent = `The word list couldn't load (${e.message || e}). Try again later.`; });
})();
