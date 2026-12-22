(() => {
  const v = window.sinter;
  let st = document.getElementById('labcss'); if (!st) { st = document.createElement('style'); st.id = 'labcss'; document.head.appendChild(st); }
  st.textContent = 'body.lab #app *{visibility:hidden!important} body.lab #app #scene{visibility:visible!important}';
  document.body.classList.add('lab');
  const C = window.CAMS = {
    home: { view: 'overview' },
    axis: { az: 0.02, el: 0.62, dist: 210, tx: 0, ty: 6, tz: -30, fov: 40, lift: 0 },
    garden: { az: 0.06, el: 0.13, dist: 88, tx: 0, ty: 14, tz: -40, fov: 50, lift: 0.02 },
    tower: { view: 'F', floor: 9 },
    back: { az: 2.4, el: 0.3, dist: 262, tx: 0, ty: 14, tz: -24, fov: 46, lift: 0.055 },
    gate: { az: 0.3, el: 0.12, dist: 52, tx: 2, ty: 5, tz: 28, fov: 48, lift: 0.02 },
    balcony: { az: 1.1, el: 0.05, dist: 46, tx: -34, ty: 34, tz: 10, fov: 28, lift: 0 },
    horizon: { az: -0.7, el: 0.16, dist: 300, tx: 0, ty: 20, tz: -24, fov: 46, lift: 0.1 },
  };
  const wait = () => { const r = v.renderer, d = r.backend.device; if (d) return d.queue.onSubmittedWorkDone(); r.backend.gl.finish(); };
  const place = (name) => {
    const c = typeof name === 'string' ? C[name] : name; v.lockQuality = true; v.setMotion(false); v.setInset(0, 0); v.inset = { x: 0, y: 0 };
    if (c.view === 'overview') v.setView({ type: 'overview' }, true);
    else if (c.view) v.setView({ type: 'tower', tower: v.markers.map((m) => m.t).find((x) => x.id === c.view), floor: c.floor }, true);
    else { v.setView({ type: 'overview' }, true); Object.assign(v.goal, c); Object.assign(v.cur, c); }
    v.vaz = 0; v._updateRig(0);
  };
  // the page's own loop is stopped; a still is drawn sample by sample
  window.shot = async (name, n = 32, t, w) => {
    v.paused = true; place(name); const t0 = performance.now();
    if (t != null || w) { if (w) v.weather = w; if (t != null) v.minutes = t; v._env(); clearTimeout(v._envT); v._envBake(); }
    if (v.gi && !v.gi.ready && !v.gi.failed) { v.gi.finish(v); v._giLook(); }
    v.refine = 0; v._moving = false;
    for (let i = 0; i < n; i++) { v._render(); if (i % 4 === 3) await wait(); }
    await wait(); await new Promise((r) => setTimeout(r, 30)); v._render(); await wait();
    return { name, refine: v.refine, ms: Math.round(performance.now() - t0), world: [v.post.w, v.post.h] };
  };
  // milliseconds a turning frame takes, processor and card together: k frames back to back at a fixed size
  window.timeit = async (name, k = 60) => {
    v.paused = true; place(name); const r = v.renderer, az = v.cur.az; v._moving = true;
    r.info.autoReset = false;
    for (let i = 0; i < 6; i++) { v.refine = 0; v._render(); } await wait();
    const i0 = { ...r.info.render }; const t0 = performance.now(); let cpu = 0;
    for (let i = 0; i < k; i++) { v.cur.az = v.goal.az = az + 0.002 * i; v._updateRig(0); v.refine = 0; const a = performance.now(); v._render(); cpu += performance.now() - a; if (i % 4 === 3) await wait(); }
    await wait(); const T = performance.now() - t0, i1 = r.info.render;
    v.cur.az = v.goal.az = az; v._moving = false;
    return { ms: +(T / k).toFixed(2), cpu: +(cpu / k).toFixed(2), draws: Math.round((i1.drawCalls - i0.drawCalls) / k), Mtris: +((i1.triangles - i0.triangles) / k / 1e6).toFixed(2), world: v.post.w + 'x' + v.post.h };
  };
  window.times = async (names = ['home', 'garden', 'tower', 'gate'], k = 60) => { const o = {}; for (const n of names) o[n] = await timeit(n, k); return o; };
  // several cameras on one sheet (2 x 2), laid over the page; sheet() with no names takes it away
  window.sheet = async (names = [], n = 24, t, w) => {
    let c = document.getElementById('labsheet'); if (c) c.remove();
    if (!names.length) return;
    const W = innerWidth, H = innerHeight, k = names.length > 1 ? 2 : 1; c = document.createElement('canvas'); c.id = 'labsheet'; c.width = W; c.height = H;
    c.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;z-index:99999'; const g = c.getContext('2d'); g.imageSmoothingQuality = 'high';
    for (let i = 0; i < names.length; i++) { await shot(names[i], n, i ? undefined : t, i ? undefined : w); v._render(); g.drawImage(v.canvas, (i % k) * W / k, Math.floor(i / k) * H / k, W / k, H / k); }
    document.body.appendChild(c); return names;
  };
  // the scene's light at a point of the last picture (0..1 across and down), before exposure and film curve
  window.probe = async (x, y) => {
    const a = v.post.acc[0], b = await v.renderer.readRenderTargetPixelsAsync(a, Math.floor(x * a.width), Math.floor(y * a.height), 4, 4);
    const h = (q) => { const s = q >> 15 ? -1 : 1, e = (q >> 10) & 31, m = q & 1023; return e ? s * 2 ** (e - 15) * (1 + m / 1024) : s * 2 ** -14 * m / 1024; };
    const o = [0, 0, 0]; for (let i = 0; i < 16; i++) for (let k = 0; k < 3; k++) o[k] += (b instanceof Uint16Array ? h(b[i * 4 + k]) : b[i * 4 + k]) / 16;
    return o.map((q) => +q.toFixed(3));
  };
  return 'ok';
})()
