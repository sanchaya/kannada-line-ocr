// Moju Sanchaya: points, the day streak and the link to the answers service, shared by every game.
const Moju = (() => {
  const get = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch (e) { return d; } };
  const set = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} };
  const day = (t = Date.now()) => new Date(t - new Date().getTimezoneOffset() * 6e4).toISOString().slice(0, 10);
  let player = get('moju:player', '');
  if (!player) { player = Math.random().toString(36).slice(2, 12); set('moju:player', player); }
  function streak() {  // days in a row played, ending today or yesterday
    const days = new Set(get('moju:days', [])); let n = 0, t = Date.now();
    if (!days.has(day(t))) t -= 864e5;
    while (days.has(day(t))) { n++; t -= 864e5; }
    return n;
  }
  function add(points) {
    set('moju:points', get('moju:points', 0) + points);
    const days = get('moju:days', []); if (!days.includes(day())) { days.push(day()); set('moju:days', days.slice(-400)); }
    show();
  }
  function show() {
    document.querySelectorAll('[data-moju="points"]').forEach(e => e.textContent = get('moju:points', 0));
    document.querySelectorAll('[data-moju="streak"]').forEach(e => e.textContent = streak());
  }
  // the answers service runs only on moju.sanchaya.net; anywhere else /api/config is missing and answers stay in the browser
  const api = fetch('/api/config').then(r => r.ok ? r.json() : null).catch(() => null);
  document.addEventListener('DOMContentLoaded', show);
  return { get, set, add, show, streak, player, api };
})();
