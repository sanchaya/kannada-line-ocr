// Every page fits one screen: the menu stays put and only the area under it scrolls.
// Pages whose sections each have a heading (and the Markdown pages) show one section at a time, picked from tabs.
(() => {
  document.documentElement.classList.add('fit');
  const main = document.querySelector('body > main');
  if (!main) return;
  const box = document.createElement('div');  // everything but the menu goes in one box that scrolls
  box.className = 'scroller';
  box.append(...[...document.body.children].filter(e => !e.matches('nav, script')));
  document.body.append(box);

  const tabs = panes => {
    if (panes.length < 2) return;
    const bar = document.createElement('div');
    bar.className = 'pagetabs';
    bar.setAttribute('role', 'tablist');
    const show = i => panes.forEach((p, j) => {
      p.hidden = i !== j;
      bar.children[j].setAttribute('aria-selected', i === j);
    });
    panes.forEach((p, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.setAttribute('role', 'tab');
      b.innerHTML = p.dataset.tab;  // a heading of this page (may hold its Kannada and English spans)
      b.addEventListener('click', () => {
        show(i);
        const top = bar.parentElement.offsetTop;  // back to the start of the new section, not past the page title
        if (box.scrollTop > top) box.scrollTop = top;
        b.scrollIntoView({ block: 'nearest', inline: 'nearest' });
      });
      bar.append(b);
    });
    panes[0].before(bar);
    const toHash = () => {  // a link to #something opens the tab that holds it
      const el = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1)));
      const i = el ? panes.findIndex(p => p.contains(el)) : -1;
      if (i >= 0) { show(i); if (el !== panes[i]) el.scrollIntoView(); } else return false;
    };
    if (toHash() === false) show(0);
    addEventListener('hashchange', toHash);
  };
  const label = h => h.innerHTML.replace(/<(?!\/?span\b)[^>]*>/g, '').trim();

  if (document.body.dataset.tabs !== undefined) {  // sections of the page itself
    const panes = [...main.children].filter(s => s.matches('section') && (s.dataset.tab || s.querySelector('h2')));
    panes.forEach(s => { s.dataset.tab ||= label(s.querySelector('h2')); });
    tabs(panes);
  }

  const doc = document.getElementById('doc');  // a Markdown page: cut it at its h2 headings once md.js has drawn it
  if (doc && document.body.dataset.md) {
    let done = false;
    const cut = () => {
      if (done) return true;
      if (!doc.querySelector('h2')) return false;
      done = true;
      const panes = [];
      let cur = null;
      const intro = document.createElement('div');
      [...doc.childNodes].forEach(n => {
        if (n.nodeName === 'H2') { cur = document.createElement('div'); cur.className = 'pane'; cur.dataset.tab = label(n); panes.push(cur); doc.append(cur); }
        (cur || intro).append(n);
      });
      const h1 = intro.querySelector('h1');
      if (intro.textContent.trim() !== (h1 ? h1.textContent.trim() : '')) {  // more than a title: its own first tab
        intro.className = 'pane'; intro.dataset.tab = 'Overview'; panes.unshift(intro);
      } else panes[0].prepend(...intro.childNodes);
      doc.prepend(...panes);
      tabs(panes);
      return true;
    };
    if (!cut()) new MutationObserver((m, o) => { if (cut()) o.disconnect(); }).observe(doc, { childList: true });
  }
})();
