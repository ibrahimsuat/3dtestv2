// Opens a build kept at another commit inside the current page (for looking at a build before it goes live):
// await labLoad('<commit>')
window.labLoad = async (sha, { dpr = 0 } = {}) => {
  if (dpr) Object.defineProperty(window, 'devicePixelRatio', { get: () => dpr, configurable: true });
  const B = 'https://raw.githubusercontent.com/ibrahimsuat/3dtestv2/' + sha + '/';
  const get = async (f) => { const r = await fetch(B + f); if (!r.ok) throw new Error(f + ' ' + r.status); return r.text(); };
  const [html, css, js, lab] = await Promise.all([get('index.html'), get('app.css'), get('app.js'), get('lab/harness.js').catch(() => '')]);
  const url = URL.createObjectURL(new Blob([js], { type: 'text/javascript' }));
  const h = html.replace(/<script[\s\S]*?<\/script>/g, '').replace(/<link[^>]*app\.css[^>]*>/, '')
    .replace(/<head>/, '<head><base href="' + B + '">').replace('</head>', '<style>' + css + '</style></head>');
  document.documentElement.innerHTML = h.slice(h.indexOf('<head>'), h.lastIndexOf('</html>'));
  // (a pane in the background gets a frame or two a second: the page's clock is run by a timer instead)
  window.requestAnimationFrame = (f) => setTimeout(() => f(performance.now()), 8);
  try { sessionStorage.removeItem('sinter-start'); sessionStorage.removeItem('sinter-webgl'); } catch (e) { /* blocked */ }
  const sc = document.createElement('script'); sc.src = url; document.body.appendChild(sc);
  window.__labjs = lab;
  const t0 = performance.now();
  while (!(window.sinter && window.sinter.frames > 0) && performance.now() - t0 < 38000) await new Promise((r) => setTimeout(r, 100));
  if (lab) (0, eval)(lab);
  return { up: !!window.sinter, s: Math.round((performance.now() - t0) / 100) / 10 };
};
