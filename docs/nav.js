// One menu and one footer for every page of the site, written here once.
(() => {
  const repo = 'https://github.com/sanchaya/kannada-line-ocr';
  const pages = [['try.html', 'Try it'], ['inscriptions.html', 'Inscriptions & palm leaves'], ['how.html', 'How it works'],
                 ['model.html', 'Model'], ['training.html', 'Training'], ['results.html', 'Results'], ['proofread.html', 'Proofread'],
                 ['SOK books', [['corpus-doc.html', 'Corpus'], ['catalogue.html', 'Catalogue'], ['handwriting.html', 'Handwriting'], ['spotting.html', 'Languages'], ['typeface.html', 'Typeface and date'], ['testset.html', 'Test set']]], ['admin/', 'Admin'], ['about.html', 'About']];
  const here = location.pathname.split('/').pop() || './';
  const cur = here === 'index.html' ? './' : here;
  const item = ([h, t]) => `<li><a href="${h}"${h === cur ? ' aria-current="page"' : ''}>${t}</a></li>`;
  const nav = document.createElement('nav');
  nav.className = 'site';
  nav.setAttribute('aria-label', 'Site');
  nav.innerHTML = `<a class="brand" href="./"><img src="img/ico/android-chrome-192x192.png" alt="ಸಂಚಯ Sanchaya"><span>Kannada OCR</span></a>
    <button type="button" class="menu-btn" aria-expanded="false" aria-controls="site-menu">Menu</button>
    <ul id="site-menu">${pages.map(([h, t]) => Array.isArray(t)  // a group: a button that opens its own short list
      ? `<li class="group"><button type="button" aria-expanded="false"${t.some(([x]) => x === cur) ? ' class="here"' : ''}>${h}</button><ul>${t.map(item).join('')}</ul></li>`
      : item([h, t])).join('')}
    <li><a href="${repo}">GitHub</a></li></ul>`;
  document.body.prepend(nav);
  const btn = nav.querySelector('.menu-btn');
  btn.addEventListener('click', () => {
    const open = btn.getAttribute('aria-expanded') !== 'true';
    btn.setAttribute('aria-expanded', open); nav.classList.toggle('open', open);
  });
  const subs = [...nav.querySelectorAll('.group > button')];
  const shut = except => subs.forEach(b => b !== except && b.setAttribute('aria-expanded', 'false'));
  subs.forEach(b => b.addEventListener('click', e => { e.stopPropagation(); shut(b); b.setAttribute('aria-expanded', b.getAttribute('aria-expanded') !== 'true'); }));
  document.addEventListener('click', () => shut());
  document.addEventListener('keydown', e => { if (e.key === 'Escape') shut(); });

  const foot = document.querySelector('footer') || document.body.appendChild(document.createElement('footer'));
  const notes = [...foot.querySelectorAll('.page-note')];  // a page's own note stays, above the shared credits
  foot.innerHTML = `<p class="orgs"><a href="https://sanchaya.org">ಸಂಚಯ Sanchaya</a> ·
    <a href="https://servantsofknowledge.in/">Servants Of Knowledge</a> (palm-leaf scans) · <a href="about.html">About us</a> ·
    <a href="${repo}">Code and models</a></p>
    <p>Training text: <a href="https://github.com/sanchaya/classical-kannada">Sanchaya's classical Kannada texts</a> (CC BY-SA 4.0).
    Scanned lines: MILE-IISc's Sanskrit, Tulu and Konkani sets (Apache 2.0). Test pages: the MILE-IISc Kannada benchmark, for scoring only.
    Fonts under their own open licences, listed in the <a href="model.html#licences">model card</a>.</p>
    <p>Everything runs in your browser; your files never leave your computer.</p>`;
  foot.prepend(...notes);
  document.head.append(Object.assign(document.createElement('script'), { src: 'fit.js?v=20261229a' }));  // one screen per page
})();
