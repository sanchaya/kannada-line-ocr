// Menu, footer and the ಕ/A language switch for the public pages (index.html, try.html).
// The working pages keep nav.js; they are listed on admin/.
(() => {
  const repo = 'https://github.com/sanchaya/kannada-line-ocr';
  const t = (kn, en) => `<span class="l-kn">${kn}</span><span class="l-en">${en}</span>`;
  const here = location.pathname.split('/').pop() || 'index.html';
  const links = [['try.html', t('ಪ್ರಯತ್ನಿಸಿ', 'Try it')], ['./#how', t('ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ', 'How it works')],
                 ['./#results', t('ಫಲಿತಾಂಶ', 'Results')], ['./#open', t('ಮುಕ್ತ ತಂತ್ರಾಂಶ', 'Open source')], [repo, 'GitHub']];
  const nav = document.createElement('nav');
  nav.className = 'pub';
  nav.setAttribute('aria-label', 'Site');
  nav.innerHTML = `<a class="brand" href="./"><img src="img/ico/android-chrome-192x192.png" alt="ಸಂಚಯ Sanchaya"><span>${t('ಕನ್ನಡ ಓದುಗ', 'Kannada OCR')}</span></a>
    <ul>${links.map(([h, x]) => `<li><a href="${h}"${h === here ? ' aria-current="page"' : ''}>${x}</a></li>`).join('')}</ul>
    <button type="button" class="lang" aria-label="ಕನ್ನಡ / English">${t('A', 'ಕ')}</button>`;
  document.body.prepend(nav);

  const set = l => { document.documentElement.dataset.l = l; try { localStorage.setItem('ocr-lang', l); } catch (e) {} };
  let saved = 'kn';
  try { saved = localStorage.getItem('ocr-lang') || 'kn'; } catch (e) {}
  set(saved);  // Kannada first; a visitor's switch to English is remembered
  nav.querySelector('.lang').addEventListener('click', () => set(document.documentElement.dataset.l === 'en' ? 'kn' : 'en'));

  const foot = document.querySelector('footer') || document.body.appendChild(document.createElement('footer'));
  const notes = [...foot.querySelectorAll('.page-note')];
  foot.className = 'pub';
  foot.innerHTML = `<p><a href="https://sanchaya.org">ಸಂಚಯ Sanchaya</a> · <a href="https://servantsofknowledge.in/">Servants Of Knowledge</a> ·
    <a href="${repo}">${t('ಕೋಡ್ ಮತ್ತು ಮಾದರಿ', 'Code and model')}</a></p>
    <p>${t('ಎಲ್ಲವೂ ನಿಮ್ಮ ಬ್ರೌಸರ್‌ನಲ್ಲೇ ನಡೆಯುತ್ತದೆ. ನಿಮ್ಮ ಕಡತಗಳು ನಿಮ್ಮ ಸಾಧನದಿಂದ ಹೊರಗೆ ಹೋಗುವುದಿಲ್ಲ.',
      'Everything runs in your browser. Your files never leave your device.')}</p>`;
  foot.prepend(...notes);
  document.head.append(Object.assign(document.createElement('script'), { src: 'fit.js?v=20261229a' }));  // one screen per page
})();
