// "Map my clips": how long the chosen clips are, and what each model does to them. A model hears windows of one length,
// so a shorter clip is filled up and a longer one gets the average of its windows (ADR 0015). The engine does it
// (py/emberiza/clips.py). Before a run the page says it from the lengths it reads here, by the same rule: tests/test_clips.py
// checks that SLACK is the same number.
export const SLACK = 0.1;          // seconds: what is over a whole number of windows is left out when it is shorter

// ---------------------------------------------------------------------------------------- how long a file is

// WAV, AIFF and FLAC say it in their first bytes
const text = (view, at) => String.fromCharCode(...[0, 1, 2, 3].map((i) => view.getUint8(at + i)));
function* chunks(view, littleEndian) {                                               // of a WAV or an AIFF: [name, where it starts, size]
  for (let at = 12; at + 8 <= view.byteLength;) {
    const size = view.getUint32(at + 4, littleEndian);
    yield [text(view, at), at + 8, size];
    at += 8 + size + (size % 2);
  }
}
const HEADERS = {
  wav(view, bytes) {
    let rate = 0;                                                                     // samples a second times the bytes of one
    if (text(view, 0) === 'RIFF') for (const [name, at, size] of chunks(view, true)) {
      if (name === 'fmt ') rate = view.getUint32(at + 4, true) * view.getUint16(at + 12, true);
      if (name === 'data') return Math.min(size, bytes - at) / rate;
    }
  },
  aif(view) {                                                                          // the sample rate is a number of 80 bits
    if (text(view, 0) === 'FORM') for (const [name, at] of chunks(view)) if (name === 'COMM') return view.getUint32(at + 2) / (view.getUint32(at + 10) * 2 ** ((view.getUint16(at + 8) & 0x7fff) - 16414));
  },
  flac(view) {
    if (text(view, 0) === 'fLaC') return ((view.getUint8(21) & 15) * 2 ** 32 + view.getUint32(22)) / (view.getUint32(18) >>> 12);
  },
};
HEADERS.aiff = HEADERS.aif;
// The others are asked of the browser's own player
const playerSeconds = (file) => new Promise((resolve) => {
  const audio = new Audio(), url = URL.createObjectURL(file);
  const end = (seconds) => { clearTimeout(timer); audio.onloadedmetadata = audio.onerror = null; audio.removeAttribute('src'); URL.revokeObjectURL(url); resolve(seconds > 0 && Number.isFinite(seconds) ? seconds : null); };
  const timer = setTimeout(end, 10000);
  audio.preload = 'metadata';
  audio.onloadedmetadata = () => end(audio.duration);
  audio.onerror = () => end();
  audio.src = url;
});

async function secondsOf(file) {
  const read = HEADERS[file.name.split('.').pop().toLowerCase()];
  try {
    const seconds = read?.(new DataView(await file.slice(0, 65536).arrayBuffer()), file.size);
    if (seconds > 0 && Number.isFinite(seconds)) return seconds;
  } catch { /* a header that ends too soon: the player may know better */ }
  return playerSeconds(file);
}

// The length of each file in seconds, or null where it cannot be read
export async function readLengths(files) {
  const out = new Array(files.length).fill(null);
  let next = 0;
  const reader = async () => { while (next < files.length) { const i = next++; out[i] = await secondsOf(files[i]); } };
  await Promise.all(Array.from({ length: 12 }, reader));
  return out;
}

// ---------------------------------------------------------------------------------------- what a model does to them

export const sayLength = (s) => (s < 60 ? `${+s.toFixed(1)} s` : `${Math.floor(Math.round(s) / 60)} min${Math.round(s) % 60 ? ` ${Math.round(s) % 60} s` : ''}`);
export const sayLengths = (from, to) => { const [a, b] = [sayLength(from), sayLength(to)]; return a === b ? a : `${b.endsWith(' s') && a.endsWith(' s') && to < 60 ? a.slice(0, -2) : a} to ${b}`; };

const middle = (sorted) => sorted[(sorted.length - 1) >> 1];
// The same counts the engine gives after a run (count in emberiza/clips.py)
export function plan(seconds, window, padding) {
  const kinds = { filled: [], fits: [], averaged: [] }, windows = new Set();
  let short = 0;
  for (const s of [...seconds].sort((a, b) => a - b)) {
    const n = Math.max(1, Math.ceil((s - SLACK) / window)), filled = n * window - s > SLACK;
    kinds[n > 1 ? 'averaged' : filled ? 'filled' : 'fits'].push(s);
    if (n > 1) { windows.add(n); short += filled; }
  }
  return { filled: kinds.filled.length, fits: kinds.fits.length, averaged: kinds.averaged.length, last_filled: short, filled_by: padding,
    windows: [...windows].sort((a, b) => a - b), typical: { filled: middle(kinds.filled) ?? null, averaged: middle(kinds.averaged) ?? null } };
}

const FILLED_BY = { wrap: ['by repeating ', ''], constant: ['with silence'], reflect: ['by playing ', ' backwards'], symmetric: ['by playing ', ' backwards'] };
const filledBy = (padding, what = 'it') => (FILLED_BY[padding] ? FILLED_BY[padding].join(what) : `with numpy's "${padding}"`);

// A clip in the windows of a model: the sound is solid and what is filled up is hatched
function picture(seconds, window) {
  const n = Math.max(1, Math.ceil((seconds - SLACK) / window)), box = document.createElement('span');
  box.className = 'windows';
  box.setAttribute('aria-hidden', 'true');
  for (let i = 0; i < Math.min(n, 4); i++) {
    const one = document.createElement('i'), held = Math.min(window, seconds - i * window);
    one.style.setProperty('--held', `${held > window - SLACK ? 100 : (100 * held) / window}%`);
    box.append(one);
  }
  if (n > 4) box.append('…');
  return box;
}

// A line of the page: the picture, and a sentence in which what is done to the sound stands out
function line(seconds, window, before, done = '', after = '') {
  const row = document.createElement('p'), words = document.createElement('span'), strong = document.createElement('strong');
  row.className = 'made';
  strong.textContent = done;
  words.append(before, strong, after);
  row.append(picture(seconds, window), words);
  return row;
}

// What a model does to a set of clips: a line for those it fills up, one for those it averages, and one for the rest.
// `c` is from plan() before a run and from the engine after it
export function sayPlan(c, window) {
  const total = c.filled + c.fits + c.averaged;
  const which = (n, one, more) => (n < total ? `${n.toLocaleString('en')} clip${n === 1 ? ` ${one}` : `s ${more}`}` : n === 1 ? `The clip ${one}` : `All ${n.toLocaleString('en')} clips ${more}`);
  const each = (n) => (n === 1 ? 'It' : 'Each'), several = c.windows.length > 1 ? `${c.windows[0]} to ${c.windows.at(-1)}` : c.windows[0];
  return [
    c.filled ? line(c.typical.filled, window, `${which(c.filled, 'is', 'are')} shorter than the ${window} s this model hears. ${each(c.filled)} is `, 'filled up', ` ${filledBy(c.filled_by)}.`) : null,
    c.averaged ? line(c.typical.averaged, window, `${which(c.averaged, 'is', 'are')} longer than the ${window} s this model hears. ${each(c.averaged)} is cut into ${several} windows and gets the `, 'average', ` of their embeddings.${c.last_filled ? ' A last window that is too short is filled up.' : ''}`) : null,
    c.fits ? line(window, window, `${which(c.fits, 'lasts', 'last')} the ${window} s this model hears. Nothing is changed.`) : null,
  ].filter(Boolean);
}

// The same for one clip, once it is embedded: `clip` is its row of clips.csv
export function sayClip(clip, window) {
  const lasts = (than) => `This clip lasts ${sayLength(clip.seconds)}, ${than} than the ${window} s this model hears. `;
  if (clip.embedding === 'filled') return line(clip.seconds, window, `${lasts('less')}It was `, 'filled up', ` ${filledBy(clip.filled_by)}.`);
  if (clip.embedding === 'averaged') return line(clip.seconds, window, `${lasts('more')}Its embedding is the `, 'average', ` of its ${clip.windows} windows.${clip.filled_by ? ` The last one was filled up ${filledBy(clip.filled_by, 'the clip')}.` : ''}`);
  return line(window, window, `This clip lasts the ${window} s this model hears. Nothing was changed.`);
}
