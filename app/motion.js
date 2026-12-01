// EMBERIZA's motion: the field of pixels on the start page, the picture of a run, and the entrance of the results.
// None of it computes anything. Visitors who ask for reduced motion get still pictures.

const TAU = Math.PI * 2;
const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const ease = (t) => 1 - (1 - Math.min(1, Math.max(0, t))) ** 3;
const seeded = (s) => () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
const gauss = (rand) => Math.sqrt(-2 * Math.log(rand() + 1e-9)) * Math.cos(TAU * rand());
const EXTRA = ['#b48cf2', '#5fd39a', '#f3c04f', '#f2749c', '#7c9cf5'];
const palette = () => [css('--accent'), css('--cool'), ...EXTRA];

function fitCanvas(canvas) {
  const r = canvas.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(r.width * dpr));
  canvas.height = Math.max(1, Math.round(r.height * dpr));
  return { w: r.width, h: r.height, dpr };
}

// A pixel: a square on the device-pixel grid, so that it stays sharp like the logo
function pixel(ctx, x, y, size, dpr) {
  const s = Math.max(1, Math.round(size * dpr));
  ctx.fillRect(Math.round(x * dpr - s / 2), Math.round(y * dpr - s / 2), s, s);
}

// ---------------------------------------------------------------------------------------- the start page

// Scattered pixels gather into clusters, as the points of a map settle. Then a light runs through one cluster at a
// time, along the links between neighbours, as when a cluster is picked out of a map. The pointer lights points too.
export function embeddingField(canvas, isShown) {
  const ctx = canvas.getContext('2d');
  let geo, points = [], clusters = [], colours = palette(), faint = css('--faint'), born = performance.now(), running = false;
  let shines = [], nextShine = 0, pointer = null, gathered = false;

  const build = () => {
    geo = fitCanvas(canvas);
    const { w, h } = geo, rand = seeded(42);
    const narrow = w < 760;
    const x0 = narrow ? 0.1 * w : Math.min(0.56 * w, 680), x1 = w - 24;
    const k = narrow ? 5 : 7;
    clusters = Array.from({ length: k }, (_, i) => ({ x: x0 + (x1 - x0) * (0.08 + 0.84 * rand()), y: h * (0.14 + 0.72 * rand()), s: h * (0.03 + 0.028 * rand()), c: i % 7 }));
    for (let it = 0; it < 60; it++) {                  // push the centres apart so that the clusters stay distinct
      for (const a of clusters) for (const b of clusters) {
        if (a === b) continue;
        const dx = a.x - b.x, dy = a.y - b.y, d = Math.hypot(dx, dy) || 1, want = (a.s + b.s) * 2.6;
        if (d < want) { const f = (want - d) / d / 4; a.x += dx * f; a.y += dy * f; b.x -= dx * f; b.y -= dy * f; }
      }
      for (const c of clusters) {                      // and keep every cluster clear of the card's edges
        c.x = Math.min(x1 - c.s * 2.4, Math.max(x0 + c.s * 2.4, c.x));
        c.y = Math.min(h - c.s * 2.8 - 14, Math.max(c.s * 2.8 + 14, c.y));
      }
    }
    const n = Math.round(Math.min(640, Math.max(240, (x1 - x0) * h / 760)));
    points = Array.from({ length: n }, () => {
      const noise = rand() < 0.12;
      const c = Math.floor(rand() * k), cl = clusters[c];
      return {
        hx: noise ? x0 - 40 + (x1 - x0 + 40) * rand() : cl.x + gauss(rand) * cl.s,
        hy: noise ? h * (0.04 + 0.92 * rand()) : cl.y + gauss(rand) * cl.s * 1.15,
        sx: x0 + (x1 - x0) * rand(), sy: h * rand(), delay: rand() * 700, phase: rand() * TAU,
        c: noise ? -1 : c, size: noise ? 1.8 : rand() < 0.22 ? 3.6 : 2.8, links: [],
      };
    });
    for (let c = 0; c < k; c++) {                      // each point is linked to its two nearest neighbours in its cluster
      const mine = points.filter((p) => p.c === c);
      for (const p of mine) p.links = mine.filter((q) => q !== p).sort((a, b) => Math.hypot(a.hx - p.hx, a.hy - p.hy) - Math.hypot(b.hx - p.hx, b.hy - p.hy)).slice(0, 2);
    }
  };

  const frame = (now) => {
    const { w, h, dpr } = geo;
    const t = now - born, quiet = still();
    ctx.clearRect(0, 0, w * dpr, h * dpr);
    if (!quiet && t > 2600 && now > nextShine) {        // the next cluster lights up
      shines.push({ c: Math.floor(Math.random() * clusters.length), at: now });
      nextShine = now + 1500 + Math.random() * 1300;
    }
    shines = shines.filter((s) => now - s.at < 2200);
    const glow = new Float32Array(points.length);
    points.forEach((p, i) => {
      const g = quiet || gathered ? 1 : ease((t - p.delay) / 2300);
      p.x = p.sx + (p.hx - p.sx) * g + (quiet ? 0 : Math.sin(now * 0.0006 + p.phase) * 1.4);
      p.y = p.sy + (p.hy - p.sy) * g + (quiet ? 0 : Math.cos(now * 0.0005 + p.phase) * 1.4);
      for (const s of shines) {
        if (p.c !== s.c) continue;
        const cl = clusters[s.c], age = (now - s.at) / 1000, radius = age * cl.s * 3.2;
        const d = Math.hypot(p.hx - cl.x, p.hy - cl.y);
        glow[i] = Math.max(glow[i], Math.exp(-((d - radius) ** 2) / (2 * (cl.s * 0.55) ** 2)) * Math.max(0, 1 - age / 2.2) + 0.25 * Math.max(0, 1 - age / 2.2));
      }
      if (pointer) glow[i] = Math.max(glow[i], Math.max(0, 1 - Math.hypot(p.x - pointer.x, p.y - pointer.y) / 90) * 0.9);
    });
    ctx.lineWidth = Math.max(1, dpr * 0.8);
    points.forEach((p, i) => {                         // the links of lit points, as the neighbour graph of a map
      if (glow[i] < 0.08 || p.c < 0) return;
      ctx.strokeStyle = colours[p.c % colours.length];
      for (const q of p.links) {
        ctx.globalAlpha = 0.45 * glow[i];
        ctx.beginPath(); ctx.moveTo(p.x * dpr, p.y * dpr); ctx.lineTo(q.x * dpr, q.y * dpr); ctx.stroke();
      }
    });
    points.forEach((p, i) => {
      const colour = p.c < 0 ? faint : colours[p.c % colours.length];
      const shimmer = quiet ? 0.5 : 0.5 + 0.5 * Math.sin(now * 0.0021 + p.phase * 3);
      const left = p.x < Math.min(0.5 * w, 640) ? 0.35 : 1;          // quieter behind the text
      ctx.fillStyle = colour;
      if (glow[i] > 0.05) {
        ctx.globalAlpha = 0.16 * glow[i] * left;
        pixel(ctx, p.x, p.y, p.size * 4.2, dpr);
      }
      ctx.globalAlpha = Math.min(1, (p.c < 0 ? 0.26 : 0.5 + 0.3 * shimmer) * left + 0.6 * glow[i]);
      pixel(ctx, p.x, p.y, p.size + glow[i] * 1.6, dpr);
    });
    ctx.globalAlpha = 1;
    if (!gathered && t > 3200) gathered = true;
    if (!quiet && isShown() && !document.hidden) requestAnimationFrame(frame); else running = false;
  };

  const kick = () => {
    if (running || !isShown()) return;
    running = true;
    requestAnimationFrame(frame);
  };
  build();
  addEventListener('resize', () => { build(); gathered = true; if (still()) requestAnimationFrame(frame); else kick(); });
  document.addEventListener('visibilitychange', kick);
  const card = canvas.parentElement;
  card.addEventListener('pointermove', (e) => { const r = canvas.getBoundingClientRect(); pointer = { x: e.clientX - r.left, y: e.clientY - r.top }; kick(); });
  card.addEventListener('pointerleave', () => { pointer = null; });
  kick();
  return () => { colours = palette(); faint = css('--faint'); if (still()) requestAnimationFrame(frame); kick(); };   // after a change of theme
}

// ---------------------------------------------------------------------------------------- a run

// What happens in a run, drawn as it happens: the model arrives as a stream of pixels, the sound is cut into windows
// that pass through the model and land on the map as points, the points settle into clusters while the map is laid
// out, and the clusters are scored.
export class RunPicture {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.stage = null;
    this.frac = 0;
    this.shown = 0;
    this.dots = [];
    this.packets = [];
    this.motes = [];
    this.running = false;
    this.lastPacket = 0;
    this.rand = seeded(7);
    this.colours = palette();
  }

  start() { this.canvas.hidden = false; this.geo = fitCanvas(this.canvas); this.colours = palette(); this.dots = []; this.packets = []; this.stage = null; this.loop(); }

  stop() { this.canvas.hidden = true; this.stage = null; this.running = false; }

  setStage(stage, frac) {
    const order = ['model', 'embed', 'map', 'evaluate'];
    if (this.stage && order.indexOf(stage) < order.indexOf(this.stage)) { this.dots = []; this.packets = []; }   // the next model
    if (stage !== this.stage) {
      if (stage !== 'evaluate') this.shown = 0;        // the clusters stay settled while they are scored
      this.stage = stage;
      this.since = performance.now();
      this.frac = 0;
    }
    if (frac != null) this.frac = frac;
    if ((stage === 'map' || stage === 'evaluate') && this.dots.length < 60) this.seed(140 - this.dots.length);
  }

  // where things are: the sound on the left, the model in the middle, the map on the right
  layout() {
    const { w, h } = this.geo;
    const model = { x: w * 0.42, y: h / 2, s: Math.min(34, h * 0.36) };
    const map = { x0: w * 0.55, x1: w - 12, y0: 10, y1: h - 10 };
    if (!this.centres || this.centres.w !== w) {
      const r = seeded(11);
      this.centres = Array.from({ length: 5 }, (_, i) => ({ x: map.x0 + (map.x1 - map.x0) * (0.12 + 0.19 * i + 0.05 * r()), y: map.y0 + (map.y1 - map.y0) * (0.25 + 0.5 * r()), c: i }));
      this.centres.w = w;
    }
    return { w, h, model, map, wave: { x0: 12, x1: w * 0.34 } };
  }

  seed(n) {
    const { map } = this.layout();
    for (let i = 0; i < n; i++) this.dots.push(this.dot(map.x0 + (map.x1 - map.x0) * this.rand(), map.y0 + (map.y1 - map.y0) * this.rand()));
  }

  dot(x, y) {
    const c = this.centres[Math.floor(this.rand() * this.centres.length)];
    return { sx: x, sy: y, x, y, tx: c.x + gauss(this.rand) * 9, ty: c.y + gauss(this.rand) * 7, c: c.c };
  }

  loop() {
    if (this.running) return;
    this.running = true;
    const tick = (now) => {
      if (!this.running || this.canvas.hidden) { this.running = false; return; }
      this.draw(now);
      if (still()) { this.running = false; return; }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  draw(now) {
    if (!this.geo || this.geo.w !== this.canvas.getBoundingClientRect().width) this.geo = fitCanvas(this.canvas);
    const { ctx } = this, { dpr } = this.geo, L = this.layout(), { w, h, model, map, wave } = L;
    const accent = this.colours[0], cool = this.colours[1], faint = css('--faint'), line = css('--line-strong');
    const stage = this.stage ?? 'model', age = now - (this.since ?? now);
    ctx.clearRect(0, 0, w * dpr, h * dpr);

    // the sound: a waveform that moves while it is being cut into windows
    const moving = stage === 'embed' && !still();
    ctx.strokeStyle = cool; ctx.lineWidth = 1.2 * dpr; ctx.globalAlpha = stage === 'embed' ? 0.85 : 0.35;
    ctx.beginPath();
    for (let x = wave.x0; x <= wave.x1; x += 2) {
      const u = x + (moving ? now * 0.06 : 0);
      const env = 0.35 + 0.65 * Math.abs(Math.sin(u * 0.013) * Math.sin(u * 0.0047 + 1));
      const y = h / 2 + Math.sin(u * 0.21) * Math.sin(u * 0.037) * env * h * 0.32;
      if (x === wave.x0) ctx.moveTo(x * dpr, y * dpr); else ctx.lineTo(x * dpr, y * dpr);
    }
    ctx.stroke();
    if (stage === 'embed') {                           // the window being cut
      const ww = (wave.x1 - wave.x0) * 0.16, wx = wave.x1 - ww;
      ctx.globalAlpha = 0.18; ctx.fillStyle = accent; ctx.fillRect(wx * dpr, 6 * dpr, ww * dpr, (h - 12) * dpr);
      ctx.globalAlpha = 0.9; ctx.strokeStyle = accent; ctx.lineWidth = 1.5 * dpr; ctx.strokeRect(wx * dpr, 6 * dpr, ww * dpr, (h - 12) * dpr);
      if (now - this.lastPacket > 260 && !still()) {
        this.lastPacket = now;
        this.packets.push({ x: wx + ww / 2, y: h / 2, at: now });
      }
    }

    // the model: a block that fills while it downloads, and flickers while it works
    const s = model.s;
    ctx.globalAlpha = 1; ctx.lineWidth = 1.5 * dpr; ctx.strokeStyle = stage === 'model' || stage === 'embed' ? accent : line;
    ctx.strokeRect((model.x - s / 2) * dpr, (model.y - s / 2) * dpr, s * dpr, s * dpr);
    const cells = 4, cs = s / cells;
    for (let i = 0; i < cells * cells; i++) {
      const filled = stage === 'model' ? i < Math.round(this.frac * cells * cells) : true;
      if (!filled) continue;
      const busy = stage === 'embed' ? 0.35 + 0.5 * Math.abs(Math.sin(now * 0.008 + i * 1.7)) : stage === 'model' ? 0.75 : 0.3;
      ctx.globalAlpha = busy; ctx.fillStyle = accent;
      ctx.fillRect((model.x - s / 2 + (i % cells) * cs + 1) * dpr, (model.y - s / 2 + Math.floor(i / cells) * cs + 1) * dpr, (cs - 2) * dpr, (cs - 2) * dpr);
    }
    if (stage === 'model' && !still()) {               // the file arriving
      if (this.motes.length < 40) this.motes.push({ x: wave.x0 + Math.random() * 20, y: h * (0.2 + 0.6 * Math.random()), v: 0.8 + Math.random() * 1.6 });
      ctx.fillStyle = accent;
      this.motes = this.motes.filter((m) => {
        m.x += m.v * 2.2; m.y += (model.y - m.y) * 0.02;
        ctx.globalAlpha = Math.min(1, (m.x - wave.x0) / 60) * 0.8;
        pixel(ctx, m.x, m.y, 2.6, dpr);
        return m.x < model.x - s / 2;
      });
    } else this.motes = [];

    // windows on their way: through the model, onto the map
    ctx.fillStyle = accent;
    this.packets = this.packets.filter((p) => {
      const t = (now - p.at) / 900;
      if (t >= 1) {
        if (this.dots.length < 320) this.dots.push(this.dot(map.x0 + (map.x1 - map.x0) * this.rand(), map.y0 + (map.y1 - map.y0) * this.rand()));
        return false;
      }
      const d = this.dots.length;
      const tx = map.x0 + ((d * 37) % 100) / 100 * (map.x1 - map.x0), ty = map.y0 + ((d * 61) % 100) / 100 * (map.y1 - map.y0);
      const [x, y] = t < 0.45 ? [p.x + (model.x - p.x) * ease(t / 0.45), p.y + (model.y - p.y) * ease(t / 0.45)]
        : [model.x + (tx - model.x) * ease((t - 0.45) / 0.55), model.y + (ty - model.y) * ease((t - 0.45) / 0.55)];
      ctx.globalAlpha = 0.95;
      pixel(ctx, x, y, t < 0.45 ? 4 : 3, dpr);
      return true;
    });

    // the map: points scattered while they arrive, settling into clusters while the map is laid out
    if (stage === 'map') this.shown += (Math.max(this.frac, Math.min(0.95, age / 4000)) - this.shown) * 0.06;
    if (stage === 'evaluate') this.shown += (1 - this.shown) * 0.08;
    const settle = stage === 'map' || stage === 'evaluate' ? ease(this.shown) : 0;
    for (const d of this.dots) {
      d.x = d.sx + (d.tx - d.sx) * settle;
      d.y = d.sy + (d.ty - d.sy) * settle;
      ctx.fillStyle = settle > 0.05 ? this.colours[d.c % this.colours.length] : faint;
      ctx.globalAlpha = 0.85;
      pixel(ctx, d.x, d.y, 2.6, dpr);
    }
    if (stage === 'evaluate') {                        // each cluster is scored in turn
      const lit = Math.floor(age / 500) % this.centres.length;
      this.centres.forEach((c, i) => {
        const pulse = i === lit ? 0.5 + 0.5 * Math.sin((age % 500) / 500 * Math.PI) : 0;
        ctx.globalAlpha = 0.25 + 0.6 * pulse; ctx.strokeStyle = this.colours[c.c % this.colours.length]; ctx.lineWidth = 1.2 * dpr;
        ctx.beginPath(); ctx.ellipse(c.x * dpr, c.y * dpr, (22 + 5 * pulse) * dpr, (17 + 4 * pulse) * dpr, 0, 0, TAU); ctx.stroke();
      });
    }
    ctx.globalAlpha = 1;
  }
}

// ---------------------------------------------------------------------------------------- the results

// The points of a new map start as a line of sound, in the order of the recordings, and fly to their places.
// Plotly's own points are hidden meanwhile and fade in at the end.
export function flyIn(plot, done) {
  const full = plot._fullLayout, gl = plot.querySelector('.gl-container');
  if (still() || !full?.xaxis?.l2p || !full._size || !gl || !Array.isArray(plot.data)) { done?.(); return; }
  const xs = [], ys = [], colours = [], order = [];
  const scale = palette();
  for (const trace of plot.data) {
    if (!trace.x || trace.visible === false) continue;
    const colour = typeof trace.marker?.color === 'string' ? trace.marker.color : scale[0];
    trace.x.forEach((x, i) => { xs.push(x); ys.push(trace.y[i]); colours.push(colour); order.push(trace.customdata?.[i] ?? xs.length); });
  }
  const n = xs.length;
  if (!n || n > 30000) { done?.(); return; }
  const { l, t, w, h } = full._size;
  const canvas = Object.assign(document.createElement('canvas'), { className: 'fly' });
  Object.assign(canvas.style, { left: `${plot.offsetLeft}px`, top: `${plot.offsetTop}px`, width: `${plot.offsetWidth}px`, height: `${plot.offsetHeight}px` });
  plot.parentElement.append(canvas);
  const { dpr } = fitCanvas(canvas), ctx = canvas.getContext('2d');
  const rank = order.map((o, i) => [o, i]).sort((a, b) => a[0] - b[0]);
  const from = new Float32Array(2 * n), to = new Float32Array(2 * n), delay = new Float32Array(n);
  rank.forEach(([, i], k) => {
    const u = k / Math.max(1, n - 1);
    from[2 * i] = l + u * w;
    from[2 * i + 1] = t + h / 2 + Math.sin(u * TAU * 9) * Math.sin(u * TAU * 1.3 + 1) * h * 0.12;
    delay[i] = u * 420;
  });
  for (let i = 0; i < n; i++) { to[2 * i] = l + full.xaxis.l2p(xs[i]); to[2 * i + 1] = t + full.yaxis.l2p(ys[i]); }
  const size = Math.max(3, Math.min(7, 50 / Math.sqrt(n) + 2.5));
  gl.style.transition = 'none';
  gl.style.opacity = '0';
  const start = performance.now(), length = 1100;
  const tick = (now) => {
    const e = now - start;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (let i = 0; i < n; i++) {
      const k = ease((e - delay[i]) / length);
      ctx.globalAlpha = 0.35 + 0.55 * k;
      ctx.fillStyle = colours[i];
      pixel(ctx, from[2 * i] + (to[2 * i] - from[2 * i]) * k, from[2 * i + 1] + (to[2 * i + 1] - from[2 * i + 1]) * k, size, dpr);
    }
    if (e < length + 420) requestAnimationFrame(tick);
    else {
      gl.style.transition = 'opacity .35s ease';
      gl.style.opacity = '1';
      canvas.style.transition = 'opacity .35s ease';
      canvas.style.opacity = '0';
      setTimeout(() => { canvas.remove(); gl.style.transition = ''; done?.(); }, 380);
    }
  };
  requestAnimationFrame(tick);
}

// A number that counts up to its value, for the tiles above the results
export function countUp(node, text) {
  node.textContent = text;
  const m = /^([\d,]+)(.*)$/.exec(text);
  if (still() || !m) return;
  const target = Number(m[1].replaceAll(',', ''));
  if (!Number.isFinite(target) || target < 2) return;
  const start = performance.now(), length = 700;
  const tick = (now) => {
    const k = ease((now - start) / length);
    node.textContent = `${Math.round(target * k).toLocaleString('en')}${m[2]}`;
    if (k < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}
