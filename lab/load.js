// Opens a build kept at another commit inside the current page (for looking at a build before it goes live):
// await labLoad('<commit>')
window.labLoad = async (sha) => {
  const B = 'https://raw.githubusercontent.com/ibrahimsuat/3dtestv2/' + sha + '/';
  const get = async (f) => { const r = await fetch(B + f); if (!r.ok) throw new Error(f + ' ' + r.status); return r.text(); };
  const [html, css, js, lab] = await Promise.all([get('index.html'), get('app.css'), get('app.js'), get('lab/harness.js').catch(() => '')]);
  const url = URL.createObjectURL(new Blob([js], { type: 'text/javascript' }));
  let h = html.replace(/<script[^>]*boot\.js[^>]*><\/script>/, '').replace(/<link[^>]*app\.css[^>]*>/, '')
    .replace(/<head>/, '<head><base href="' + B + '">').replace('</head>', '<style>' + css.replace(/<\/style/g, '') + '</style></head>')
    .replace('</body>', '<script src="' + url + '"></script></body>');
  document.open(); document.write(h); document.close();
  window.__labjs = lab;
  const t0 = performance.now();
  while (!(window.sinter && window.sinter.frames > 0) && performance.now() - t0 < 60000) await new Promise((r) => setTimeout(r, 100));
  if (lab) (0, eval)(lab);
  return { up: !!window.sinter, s: Math.round((performance.now() - t0) / 100) / 10 };
};
