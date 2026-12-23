// EMBERIZA's motion: the picture of the start page, the picture of a run, and the entrance of a map.
// None of it computes anything. Visitors who ask for reduced motion get still pictures.
//
// All three tell the same story with the same marks: sound is a spectrogram of pixels, a frame cuts one window out of
// it, and that window becomes one pixel of the map.

const TAU = Math.PI * 2;
const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const ease = (t) => 1 - (1 - Math.min(1, Math.max(0, t))) ** 3;
const smooth = (t) => { const k = Math.min(1, Math.max(0, t)); return k * k * (3 - 2 * k); };
const seeded = (s) => () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
const gauss = (rand) => Math.sqrt(-2 * Math.log(rand() + 1e-9)) * Math.cos(TAU * rand());
const palette = () => [1, 2, 3, 4, 5, 6].map((i) => css(`--chart-${i}`));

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

// The frame that cuts a window out of the sound: two pixels thick, with the corners cut like the logo's
function frame(ctx, x, y, w, h, dpr) {
  const at = (v) => Math.round(v * dpr), t = Math.max(1, at(2));
  ctx.fillRect(at(x) + t, at(y), at(w) - 2 * t, t);
  ctx.fillRect(at(x) + t, at(y + h) - t, at(w) - 2 * t, t);
  ctx.fillRect(at(x), at(y) + t, t, at(h) - 2 * t);
  ctx.fillRect(at(x + w) - t, at(y) + t, t, at(h) - 2 * t);
}

// ---------------------------------------------------------------------------------------- sound as pixels

// Six kinds of sound, one for each group of the map: how loud it is at a time u and a pitch v, both from 0 to 1
const near = (d, s) => Math.exp(-(d * d) / (2 * s * s));
const during = (u, a, b) => (u >= a && u < b ? 1 : 0);
const KINDS = [
  (u, v) => near(v - (0.86 - 0.5 * u), 0.05) * during(u, 0.12, 0.88),                                              // a falling whistle
  (u, v) => near(v - 0.62, 0.2) * during((u * 5.99) % 1, 0, 0.5) * during(u, 0.08, 0.92),                          // a trill
  (u, v) => (near(v - 0.36, 0.05) + 0.4 * near(v - 0.62, 0.04)) * (Math.floor(u * 16) % 2 ? 0.75 : 1),            // a reel, all through
  (u, v) => near(v - 0.74, 0.045) * during(u, 0.12, 0.44) + near(v - 0.52, 0.045) * during(u, 0.56, 0.88),         // two notes
  (u, v) => near(v - (0.4 + 0.42 * (1 - Math.abs(2 * u - 1))), 0.05) * during(u, 0.12, 0.88),                      // up and down
  (u, v) => near(v - (0.62 + 0.2 * Math.sin(u * TAU * 2)), 0.055) * during(u, 0.06, 0.94),                         // a warble
];
const COLUMNS = 16;                                    // pixels in a window, from left to right

// Windows of sound in a row, never the same kind twice running
function makeWindows(n, rows, rand) {
  let last = -1;
  return Array.from({ length: n }, () => {
    let kind;
    do kind = Math.floor(rand() * KINDS.length); while (kind === last);
    last = kind;
    const loud = 0.8 + 0.2 * rand();
    const cells = Array.from({ length: COLUMNS * rows }, (_, i) => {
      const u = (i % COLUMNS + 0.5) / COLUMNS, v = 1 - (Math.floor(i / COLUMNS) + 0.5) / rows;
      const call = KINDS[kind](u, v) * loud, hush = rand() * (v < 0.2 ? 0.34 : 0.2);
      return Math.round(Math.max(call, hush) * 5) / 5;
    });
    return { kind, cells };
  });
}

// The row of windows painted once: in one colour, or each window in the colour of its kind
function paint(windows, rows, cell, dpr, colour) {
  const canvas = document.createElement('canvas');
  const at = (v) => Math.round(v * cell * dpr), gap = Math.max(1, Math.round(dpr));
  canvas.width = at(windows.length * COLUMNS);
  canvas.height = at(rows);
  const ctx = canvas.getContext('2d');
  windows.forEach(({ kind, cells }, k) => {
    ctx.fillStyle = colour(kind);
    cells.forEach((level, i) => {
      if (!level) return;
      const x = k * COLUMNS + (i % COLUMNS), y = Math.floor(i / COLUMNS);
      ctx.globalAlpha = level;
      ctx.fillRect(at(x), at(y), at(x + 1) - at(x) - gap, at(y + 1) - at(y) - gap);
    });
  });
  return canvas;
}

// ---------------------------------------------------------------------------------------- the start page

// Along the bottom runs a spectrogram, and above it lies the map. First the whole recording rises and settles into
// groups. Then the frame goes from window to window: each lights up in the colour of its kind, flies up as one pixel,
// and lands among the windows that sound like it, which light up along the links between neighbours. The pointer
// lights points too, and over the sound it picks out a window and its group.
const GROUPS = [[0.2, 0.17, 1], [0.64, 0.1, 0.8], [0.9, 0.38, 0.9], [0.45, 0.46, 1.1], [0.12, 0.76, 0.85], [0.74, 0.82, 1.1]];   // place and size
const STEP = 1700, FLIGHT = 1200, SETTLED = 3000;

export function embeddingField(canvas, isShown) {
  const ctx = canvas.getContext('2d'), card = canvas.parentElement, words = card.querySelector('.welcome-text');
  let geo, sound, groups = [], points = [], colours = palette(), born = performance.now(), running = false;
  let at = 0, before = 0, moved = 0, sent = true, flights = [], landed = [], shines = [], pointer = null;

  const dress = () => {                                // the colours of the theme
    colours = palette();
    sound.plain = paint(sound.windows, sound.rows, sound.cell, geo.dpr, () => css('--faint'));
    sound.lit = paint(sound.windows, sound.rows, sound.cell, geo.dpr, (kind) => colours[kind]);
  };
  const build = () => {
    geo = fitCanvas(canvas);
    const { w, h } = geo, rand = seeded(42), box = canvas.getBoundingClientRect();
    const cell = 6, rows = Math.floor(parseFloat(getComputedStyle(card).getPropertyValue('--strip')) / cell), wide = COLUMNS * cell;
    sound = { cell, rows, wide, y: h - rows * cell, windows: makeWindows(Math.ceil(w / wide) + 1, rows, rand), heat: [] };
    sound.whole = Math.max(1, Math.floor(w / wide));   // windows that fit entirely
    dress();
    const text = words.getBoundingClientRect(), beside = w - (text.right - box.left) > 200;
    const area = beside ? { x0: text.right - box.left + 16, x1: w - 28, y0: 32, y1: sound.y - 32 }
      : { x0: 20, x1: w - 20, y0: words.lastElementChild.getBoundingClientRect().bottom - box.top + 28, y1: sound.y - 24 };
    const aw = area.x1 - area.x0, ah = area.y1 - area.y0, unit = Math.min(aw, ah * 1.2, 620) * 0.085;
    groups = GROUPS.map(([x, y, s]) => ({ s: unit * s, x: area.x0 + unit + (aw - 2 * unit) * x, y: area.y0 + unit + (ah - 2 * unit) * y }));
    const n = Math.round(Math.min(420, Math.max(170, (aw * ah) / 900)));
    points = Array.from({ length: n }, () => {
      const stray = rand() < 0.08, c = Math.floor(rand() * groups.length), g = groups[c];
      const from = sound.windows.map((win, i) => [win.kind, i]).filter(([kind, i]) => kind === c && i < sound.whole);
      const start = (from.length ? from[Math.floor(rand() * from.length)][1] : rand() * sound.whole) * wide + rand() * wide;
      return {
        hx: stray ? area.x0 + aw * rand() : g.x + gauss(rand) * g.s, hy: stray ? area.y0 + ah * rand() : g.y + gauss(rand) * g.s,
        sx: start, sy: sound.y + rand() * rows * cell, delay: 250 + (start / w) * 900 + rand() * 350, phase: rand() * TAU,
        c: stray ? -1 : c, size: stray ? 3 : rand() < 0.3 ? 5 : 4, links: [],
      };
    });
    groups.forEach((_, c) => {                         // each point is linked to its two nearest neighbours in its group
      const mine = points.filter((p) => p.c === c);
      for (const p of mine) p.links = mine.filter((q) => q !== p).sort((a, b) => Math.hypot(a.hx - p.hx, a.hy - p.hy) - Math.hypot(b.hx - p.hx, b.hy - p.hy)).slice(0, 2);
    });
    flights = []; landed = []; shines = [];
    at = before = Math.min(sound.whole - 1, Math.floor(sound.whole / 2));
  };
  const centre = (i) => (i + 0.5) * sound.wide;
  const shine = (c, x, y) => shines.push({ c, x, y, at: performance.now() });

  const draw = (now) => {
    const { w, h, dpr } = geo, quiet = still(), t = quiet ? 1e6 : now - born, { y: top, wide, rows, cell } = sound;
    const calm = t > SETTLED;
    ctx.clearRect(0, 0, w * dpr, h * dpr);

    if (calm && !quiet) {                              // the frame moves on, and sends its window up
      if (now - moved > STEP) { before = at; at = (at + 1) % sound.whole; moved = now; sent = false; }
      if (!sent && now - moved > 420) {
        sent = true;
        const c = sound.windows[at].kind, g = groups[c];
        flights.push({ c, at: now, x0: centre(at), y0: top, x1: g.x + gauss(Math.random) * g.s * 0.8, y1: g.y + gauss(Math.random) * g.s * 0.8 });
      }
    }
    if (pointer && pointer.y > top) {                  // the window under the pointer
      const i = Math.floor(pointer.x / wide);
      if (i < sound.whole && now - (pointer.at ?? 0) > 900) { pointer.at = now; sound.heat[i] = now; const c = sound.windows[i].kind; shine(c, groups[c].x, groups[c].y); }
    }

    // the sound
    const shown = Math.min(w, w * smooth(t / 1100));
    ctx.globalAlpha = 0.62;
    if (shown > 1) ctx.drawImage(sound.plain, 0, 0, shown * dpr, sound.plain.height, 0, Math.round(top * dpr), shown * dpr, sound.plain.height);
    for (let i = 0; i < sound.whole; i++) {
      const heat = quiet ? 0.7 : !calm ? smooth((shown - i * wide) / wide) * Math.max(0, 1 - Math.max(0, t - 1500 - (i * wide / w) * 500) / 1400) : Math.exp(-(now - (sound.heat[i] ?? -1e6)) / 5200);
      if (heat < 0.02) continue;
      ctx.globalAlpha = heat;
      const sx = Math.round(i * wide * dpr), sw = Math.round(wide * dpr);
      ctx.drawImage(sound.lit, sx, 0, sw, sound.lit.height, sx, Math.round(top * dpr), sw, sound.lit.height);
    }
    const slide = smooth((now - moved) / 320);
    const fx = !calm ? Math.min((sound.whole - 1) * wide, Math.max(0, shown - wide)) : quiet ? at * wide : (before > at ? at : before + (at - before) * slide) * wide;
    if (calm && !quiet && slide >= 1 && !(sound.heat[at] > moved)) sound.heat[at] = now;
    ctx.globalAlpha = calm || t < 1500 ? 1 : 1 - smooth((t - 1500) / 300) + smooth((t - SETTLED + 300) / 300);
    ctx.fillStyle = colours[0];
    frame(ctx, fx - 1, top - 4, wide + 1, rows * cell + 3, dpr);

    // the map
    shines = shines.filter((s) => now - s.at < 1800);
    const glow = points.map((p) => {
      const k = quiet ? 1 : (t - p.delay) / 1500;
      p.up = k;
      p.x = p.sx + (p.hx - p.sx) * smooth(k) + (quiet ? 0 : Math.sin(now * 0.0006 + p.phase) * 1.2);
      p.y = p.sy + (p.hy - p.sy) * ease(k) + (quiet ? 0 : Math.cos(now * 0.0005 + p.phase) * 1.2);
      let g = 0;
      for (const s of shines) {                        // a light runs through the group from where a window landed
        if (p.c !== s.c) continue;
        const age = (now - s.at) / 1800, size = groups[s.c].s;
        g = Math.max(g, (near(Math.hypot(p.hx - s.x, p.hy - s.y) - age * size * 5, size * 0.9) + 0.3) * (1 - age));
      }
      return pointer ? Math.max(g, 0.9 * Math.max(0, 1 - Math.hypot(p.x - pointer.x, p.y - pointer.y) / 80)) : g;
    });
    ctx.lineWidth = Math.max(1, dpr);
    points.forEach((p, i) => {                         // the links of lit points, as the neighbour graph of a map
      if (glow[i] < 0.08 || p.c < 0) return;
      ctx.strokeStyle = colours[p.c];
      ctx.globalAlpha = 0.45 * glow[i];
      ctx.beginPath();
      for (const q of p.links) { ctx.moveTo(p.x * dpr, p.y * dpr); ctx.lineTo(q.x * dpr, q.y * dpr); }
      ctx.stroke();
    });
    const faint = css('--faint');
    points.forEach((p, i) => {
      if (p.up <= 0) return;
      ctx.fillStyle = p.c < 0 ? faint : colours[p.c];
      ctx.globalAlpha = Math.min(1, (p.c < 0 ? 0.4 : 0.82) + 0.3 * glow[i]) * Math.min(1, p.up * 4);
      pixel(ctx, p.x, p.y, p.size + (glow[i] > 0.45 ? 2 : 0), dpr);
    });
    landed = landed.filter((p) => now - p.at < 16000).slice(-40);
    for (const p of landed) {
      ctx.fillStyle = colours[p.c];
      ctx.globalAlpha = Math.min(1, (16000 - (now - p.at)) / 3000);
      pixel(ctx, p.x, p.y, now - p.at < 700 ? 8 : 5, dpr);
    }

    // windows on their way up, each with a short trail
    const along = (f, k) => [f.x0 + (f.x1 - f.x0) * smooth(k), f.y0 + (f.y1 - f.y0) * ease(k * 0.9 + 0.1 * k * k)];
    flights = flights.filter((f) => {
      const k = (now - f.at) / FLIGHT;
      ctx.fillStyle = colours[f.c];
      for (let j = 5; j >= 0; j--) {
        const [x, y] = along(f, Math.max(0, Math.min(1, k - j * 0.045)));
        ctx.globalAlpha = j ? 0.5 - j * 0.08 : 1;
        pixel(ctx, x, y, j ? 4 : 8, dpr);
      }
      if (k < 1) return true;
      landed.push({ x: f.x1, y: f.y1, c: f.c, at: now });
      shine(f.c, f.x1, f.y1);
      return false;
    });
    if (quiet) {                                       // a still picture says it with a dotted way from the frame to its group
      const c = sound.windows[at].kind, f = { x0: centre(at), y0: top - 8, x1: groups[c].x, y1: groups[c].y };
      ctx.fillStyle = colours[c];
      for (let k = 0.05; k < 0.95; k += 0.06) { ctx.globalAlpha = 0.35 + 0.5 * k; const [x, y] = along(f, k); pixel(ctx, x, y, 4, dpr); }
    }
    ctx.globalAlpha = 1;
  };
  const tick = (now) => {
    draw(now);
    if (!still() && isShown() && !document.hidden) requestAnimationFrame(tick); else running = false;
  };
  const kick = () => {
    if (running || !isShown() || !canvas.getClientRects().length) return;
    if (!geo || Math.abs(geo.w - canvas.getBoundingClientRect().width) > 1) build();
    running = true;
    requestAnimationFrame(tick);
  };
  kick();
  new ResizeObserver(() => { if (canvas.getClientRects().length) { build(); born = Math.min(born, performance.now() - (geo.seen ? SETTLED : 0)); geo.seen = true; kick(); } }).observe(card);
  document.addEventListener('visibilitychange', kick);
  card.addEventListener('pointermove', (e) => { const r = canvas.getBoundingClientRect(); pointer = { ...pointer, x: e.clientX - r.left, y: e.clientY - r.top }; kick(); });
  card.addEventListener('pointerleave', () => { pointer = null; });
  return () => { if (geo) dress(); kick(); };          // after a change of theme, or when the page is shown again
}

// ---------------------------------------------------------------------------------------- a run

// What happens in a run, drawn as it happens: the model arrives as a stream of pixels, the sound passes under the
// frame, each window goes through the model and lands on the map as a point, the points settle into groups while the
// map is laid out, and the groups are scored.
const ORDER = ['model', 'embed', 'map', 'evaluate'];

export class RunPicture {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.running = false;
  }

  start() {
    Object.assign(this, { stage: null, frac: 0, shown: 0, dots: [], packets: [], motes: [], passed: 0, rand: seeded(7), geo: null });
    this.canvas.hidden = false;
    this.loop();
  }

  stop() { this.canvas.hidden = true; this.stage = null; this.running = false; }

  setStage(stage, frac) {
    if (this.stage && ORDER.indexOf(stage) < ORDER.indexOf(this.stage)) { this.dots = []; this.packets = []; }   // the next model
    if (stage !== this.stage) {
      if (stage !== 'evaluate') this.shown = 0;        // the groups stay settled while they are scored
      this.stage = stage;
      this.since = performance.now();
      this.frac = 0;
    }
    if (frac != null) this.frac = frac;
    if (still()) this.loop();                          // a still picture for each step
  }

  // Where things are: the sound on the left, the model in the middle, the map on the right
  measure() {
    this.geo = fitCanvas(this.canvas);
    const { w, h, dpr } = this.geo, rows = 20, cell = h >= 330 ? 6 : h >= 230 ? 5 : h >= 160 ? 4 : 3;
    const wide = COLUMNS * cell, tall = rows * cell, rand = seeded(5);
    this.colours = palette();
    this.windows = makeWindows(8, rows, rand);
    this.plain = paint(this.windows, rows, cell, dpr, () => css('--faint'));
    this.lit = paint(this.windows, rows, cell, dpr, (kind) => this.colours[kind]);
    const x1 = Math.max(wide * 1.5, Math.round(w * 0.36));
    this.at = { w, h, dpr, wide, tall, cell, sound: { x0: 0, x1, y: Math.round((h - tall) / 2) }, model: { x: w * 0.46, y: h / 2, s: Math.min(100, tall * 0.62) },
      map: { x0: w * 0.56, x1: w, y0: 0, y1: h } };
    const { map } = this.at, mw = map.x1 - map.x0, unit = Math.min(mw, h * 1.6) * 0.055;
    this.groups = GROUPS.map(([x, y, s], c) => ({ c, s: unit * s, x: map.x0 + 2.4 * unit + (mw - 4.8 * unit) * x, y: 2.4 * unit + (h - 4.8 * unit) * y }));
  }

  // A point of the map: scattered first, then in its group. Kept as shares of the picture, whose size may change
  dot(c) { return { c, u: this.rand(), v: this.rand(), a: gauss(this.rand), b: gauss(this.rand) }; }
  place(d, settle) {
    const { map } = this.at, g = this.groups[d.c], x = map.x0 + (map.x1 - map.x0) * (0.03 + 0.94 * d.u), y = map.y1 * (0.05 + 0.9 * d.v);
    return [x + (g.x + d.a * g.s - x) * settle, y + (g.y + d.b * g.s - y) * settle];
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
    const r = this.canvas.getBoundingClientRect();
    if (!this.geo || Math.abs(this.geo.w - r.width) > 1 || Math.abs(this.geo.h - r.height) > 1) this.measure();
    const { ctx } = this, { w, h, dpr, wide, tall, cell, sound, model, map } = this.at;
    const quiet = still(), stage = this.stage ?? 'model', age = now - (this.since ?? now), accent = this.colours[0];
    const at = (v) => Math.round(v * dpr);
    if ((stage === 'map' || stage === 'evaluate' || (quiet && stage === 'embed')) && this.dots.length < 220) {
      while (this.dots.length < 220) this.dots.push(this.dot(Math.floor(this.rand() * this.groups.length)));
    }
    ctx.clearRect(0, 0, w * dpr, h * dpr);

    // the sound, passing under the frame while it is embedded
    const embedding = stage === 'embed', span = this.windows.length * wide;
    if (embedding && !quiet) this.passed += Math.min(60, now - (this.last ?? now)) * wide / 620;
    this.last = now;
    const strip = (picture, x0, x1, alpha) => {
      ctx.save(); ctx.beginPath(); ctx.rect(at(x0), 0, at(x1) - at(x0), h * dpr); ctx.clip();
      ctx.globalAlpha = alpha;
      for (let x = -(this.passed % span); x < sound.x1; x += span) ctx.drawImage(picture, at(x), at(sound.y));
      ctx.restore();
    };
    const fx = sound.x1 - wide;
    strip(this.plain, sound.x0, embedding ? fx : sound.x1, embedding ? 0.8 : 0.35);
    if (embedding) {
      strip(this.lit, fx, sound.x1, 1);
      ctx.fillStyle = accent; ctx.globalAlpha = 1;
      frame(ctx, fx - 3, sound.y - 4, wide + 6, tall + 8, dpr);
      const index = Math.floor((this.passed + sound.x1 - wide / 2) / wide);
      if (index !== this.index && !quiet) {            // another window is under the frame
        if (this.index != null) this.packets.push({ at: now, c: this.windows[index % this.windows.length].kind });
        this.index = index;
      }
    } else this.index = null;

    // the model: a block that fills while it downloads, and works while windows pass
    const cells = 5, step = Math.round(model.s / cells), x0 = model.x - (step * cells) / 2, y0 = model.y - (step * cells) / 2;
    ctx.fillStyle = stage === 'model' || embedding ? accent : css('--line-strong');
    for (let i = 0; i < cells * cells; i++) {
      const full = stage !== 'model' || i < Math.round(this.frac * cells * cells);
      ctx.globalAlpha = !full ? 0.14 : embedding && !quiet ? 0.35 + 0.65 * Math.abs(Math.sin(now * 0.006 + i * 1.7)) : 1;
      ctx.fillRect(at(x0 + (i % cells) * step), at(y0 + Math.floor(i / cells) * step), at(step - 2), at(step - 2));
    }
    if (stage === 'model' && !quiet) {                 // the file arriving
      if (this.motes.length < 60) this.motes.push({ x: sound.x0 + Math.random() * 20, y: h * (0.15 + 0.7 * Math.random()), v: 2 + Math.random() * 4 });
      ctx.fillStyle = accent;
      this.motes = this.motes.filter((m) => {
        m.x += m.v; m.y += (model.y - m.y) * 0.018;
        ctx.globalAlpha = Math.min(1, m.x / 80) * 0.9;
        pixel(ctx, m.x, m.y, 4, dpr);
        return m.x < x0;
      });
    } else this.motes = [];

    // windows on their way: through the model, onto the map
    this.packets = this.packets.filter((p) => {
      const t = (now - p.at) / 1000;
      p.to ??= this.dot(p.c);
      const [tx, ty] = this.place(p.to, 0);
      const [x, y] = t < 0.4 ? [sound.x1 + (model.x - sound.x1) * smooth(t / 0.4), model.y]
        : [model.x + (tx - model.x) * ease((t - 0.4) / 0.6), model.y + (ty - model.y) * ease((t - 0.4) / 0.6)];
      ctx.fillStyle = this.colours[p.c]; ctx.globalAlpha = 1;
      pixel(ctx, x, y, 8, dpr);
      if (t < 1) return true;
      if (this.dots.length < 420) this.dots.push(p.to);
      return false;
    });

    // the map: points scattered while they arrive, settling into groups while the map is laid out
    if (stage === 'map') this.shown = quiet ? 1 : this.shown + (Math.max(this.frac, Math.min(0.95, age / 4000)) - this.shown) * 0.06;
    if (stage === 'evaluate') this.shown = quiet ? 1 : this.shown + (1 - this.shown) * 0.08;
    const settle = stage === 'map' || stage === 'evaluate' ? ease(this.shown) : 0;
    const size = cell >= 5 ? 5 : 3;
    for (const d of this.dots) {
      ctx.fillStyle = this.colours[d.c];
      ctx.globalAlpha = 0.45 + 0.5 * settle;
      pixel(ctx, ...this.place(d, settle), size, dpr);
    }
    if (stage === 'evaluate') {                        // each group is scored in turn
      const lit = quiet ? -1 : Math.floor(age / 500) % this.groups.length;
      for (const g of this.groups) {
        const half = g.s * 2.3;
        ctx.globalAlpha = g.c === lit ? 1 : 0.35; ctx.fillStyle = this.colours[g.c];
        frame(ctx, g.x - half, g.y - half, 2 * half, 2 * half, dpr);
      }
    }
    ctx.globalAlpha = 1;
  }
}

// ---------------------------------------------------------------------------------------- the results

// The points of a new map start as a line of sound, in the order of the recordings, and fly to their places.
// Plotly's own points are hidden meanwhile and fade in at the end.
export function flyIn(plot, done) {
  plot.querySelector('canvas.fly')?.remove();
  const full = plot._fullLayout, gl = plot.querySelector('.gl-container');
  if (still() || !full?.xaxis?.l2p || !full._size || !gl || !Array.isArray(plot.data)) { done?.(); return; }
  const xs = [], ys = [], colours = [], strengths = [], order = [];
  const scale = palette();
  for (const trace of plot.data) {
    if (!trace.customdata || trace.visible === false) continue;
    const colour = typeof trace.marker?.color === 'string' ? trace.marker.color : scale[0];
    trace.x.forEach((x, i) => { xs.push(x); ys.push(trace.y[i]); colours.push(colour); strengths.push(trace.marker?.opacity ?? 0.9); order.push(trace.customdata[i]); });
  }
  const n = xs.length;
  if (!n || n > 30000) { done?.(); return; }
  const { l, t, w, h } = full._size;
  const canvas = Object.assign(document.createElement('canvas'), { className: 'fly' });
  plot.append(canvas);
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
  const size = plot.data[0].marker?.size ?? 4;
  gl.style.transition = 'none';
  gl.style.opacity = '0';
  const start = performance.now(), length = 1100;
  const tick = (now) => {
    if (!canvas.isConnected) { if (!plot.querySelector('canvas.fly')) gl.style.opacity = ''; return; }        // the plot was drawn again meanwhile
    const e = now - start;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (let i = 0; i < n; i++) {
      const k = ease((e - delay[i]) / length);
      ctx.globalAlpha = (0.4 + 0.6 * k) * strengths[i];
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
