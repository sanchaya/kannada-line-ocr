// Show a Markdown file of this folder (the same file GitHub shows in the repo) as a page of the site.
const src = document.body.dataset.md, repo = 'https://github.com/sanchaya/kannada-line-ocr/blob/main/';
const slug = t => t.toLowerCase().replace(/[^\w\u0C80-\u0CFF]+/g, '-').replace(/^-|-$/g, '');
fetch(src).then(r => { if (!r.ok) throw new Error(r.status); return r.text(); }).then(md => {
  const el = document.getElementById('doc');
  el.innerHTML = marked.parse(md);  // our own file, not user input
  document.title = el.querySelector('h1').textContent + ' | Kannada line OCR · Sanchaya';
  el.querySelectorAll('h2, h3').forEach(h => { h.id = slug(h.textContent); });
  el.querySelectorAll('a[href]').forEach(a => {  // links between the two pages stay on the site; others go to the repo
    const h = a.getAttribute('href');
    if (h === 'MODEL.md') a.href = 'model.html'; else if (h === 'TRAINING.md') a.href = 'training.html'; else if (h === 'RESULTS.md') a.href = 'results.html'; else if (h === 'ABOUT.md') a.href = 'about.html'; else if (h === 'HANDWRITING.md') a.href = 'handwriting.html';
    else if (h.startsWith('../')) a.href = repo + h.slice(3);
  });
  el.querySelectorAll('table').forEach(t => { const d = document.createElement('div'); d.className = 'scroll'; t.before(d); d.append(t); });
  if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
}).catch(e => { document.getElementById('doc').textContent = `Couldn't load ${src} (${e.message}). It is also in the repo: ${repo}docs/${src}`; });
