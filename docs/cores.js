// GitHub Pages cannot send the two headers a page needs to use several processor cores, so sw.js adds them. That takes one reload, on the first visit only.
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
try {
  const sw = navigator.serviceWorker;
  if (!globalThis.crossOriginIsolated && sw && isSecureContext && !sessionStorage.getItem('cores')) {
    sessionStorage.setItem('cores', 'tried'); // once: if it does not help, the page still works on one core
    const ready = sw.register(new URL('sw.js', import.meta.url)).then(() => sw.ready).then(() => true);
    if (await Promise.race([ready, wait(3000)])) { location.reload(); await wait(3000); }
  }
} catch (e) { console.warn('Reading on one core:', e.message); }
