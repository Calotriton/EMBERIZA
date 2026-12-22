// EMBERIZA's page: it collects the recordings and bacpipe's options, asks the worker to run bacpipe, and draws
// what bacpipe wrote. Nothing here computes a result.
import { CONFIG_FIELDS, SETTINGS_GROUPS, OPTION_TERMS } from './options.js?v=dev';
import { GUIDES, TERMS, READING } from './glossary.js?v=dev';
import { startTour, tourSeen } from './tour.js?v=dev';
import { embeddingField, RunPicture, flyIn } from './motion.js?v=dev';

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  for (const child of children.flat()) if (child != null) node.append(child);
  return node;
};
const fmtBytes = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1e3))} kB`);
const fmtTime = (s) => {
  if (s < 59.5) return `${s.toFixed(s < 9.95 ? 1 : 0)} s`;
  const two = (all, big, small) => `${Math.floor(all / 60)} ${big}${all % 60 ? ` ${all % 60} ${small}` : ''}`;
  return s < 3599.5 ? two(Math.round(s), 'min', 's') : two(Math.round(s / 60), 'h', 'min');
};
const store = {
  get(key, fallback) { try { return JSON.parse(localStorage.getItem(`emberiza.${key}`)) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(`emberiza.${key}`, JSON.stringify(value)); } catch { /* private window */ } },
};
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const deep = (obj, path) => path.split('.').reduce((o, k) => o?.[k], obj);
const setDeep = (obj, path, value) => { const keys = path.split('.'); const last = keys.pop(); keys.reduce((o, k) => (o[k] ??= {}), obj)[last] = value; };
const clone = (x) => JSON.parse(JSON.stringify(x));
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// ---------------------------------------------------------------------------------------- the worker

// The stamp "dev" in the addresses of the page's own files becomes the commit when the site is published
// (tools/stamp.py), so that a browser cannot mix the files of two versions from its cache. The worker passes the same
// stamp on to the Python files it fetches.
const worker = new Worker('worker.js?v=dev', { type: 'module' });
const waiting = new Map();
let nextId = 1;
const call = (action, args = {}) => new Promise((resolve, reject) => {
  const id = nextId++;
  waiting.set(id, { resolve, reject });
  worker.postMessage({ id, do: action, ...args });
});

const state = {
  ready: false, busy: false, defaults: null, models: {}, settings: null, config: null, gpu: false,
  dataset: null, files: [], chosenModels: store.get('models', ['perch_v2']), benchmark: store.get('benchmark', false),
  summary: null, points: {}, selection: new Set(), existing: {}, runStarted: 0, annotations: null, chosen: null, pace: null,
};

worker.onmessage = ({ data }) => {
  if (data.id) {
    const w = waiting.get(data.id);
    waiting.delete(data.id);
    if (data.ok) w.resolve(data.result); else w.reject(Object.assign(new Error(data.error), { detail: data.detail }));
    return;
  }
  if (data.type === 'ready') onReady(data);
  else if (data.type === 'failed') { setEngine('failed', 'Could not start'); showAlert(`EMBERIZA could not start: ${data.error}. Reload the page. It needs a current Chrome, Edge or Firefox.`); }
  else if (data.type === 'status' && (state.busy || !state.ready)) progress(data.text, data.done, data.total);
  else if (data.type === 'progress' && state.busy) progress(null, data.done, data.total, data.text);
  else if (data.type === 'file') onFile(data);
  else if (data.type === 'backend') log('info', `${state.models[data.model].title} runs on ${data.backend}.`);
  else if (data.type === 'log') log(data.level, data.text);
};
worker.onerror = (e) => { setEngine('failed', 'Stopped'); showAlert(`The engine stopped: ${e.message}. Reload the page.`); };

function setEngine(kind, text) { $('engine').className = `engine ${kind}`; $('engine-text').textContent = text; }

// bacpipe's errors that have a known cause, said in plain words with what to do
function explain(message) {
  const few = /n_samples=(\d+) should be >= n_clusters=(\d+)/.exec(message);
  if (few) return `k-means was asked for ${few[2]} clusters but there are only ${few[1]} windows. Without annotations bacpipe asks for 42 clusters. Set Clusters, under Advanced settings and Clustering, to ${few[1]} or fewer, or add recordings.`;
  if (/y should be a 1d array/.test(message)) return 'bacpipe 1.3.5 cannot compute the silhouette score (its "y should be a 1d array" error). EMBERIZA now leaves that option off, so run again.';
  return message;
}
// A message over the work, until it is closed or the next step begins: what went wrong, or as a note what has happened
function showAlert(text, note = false) {
  $('alert-text').textContent = text; $('alert').hidden = !text; $('alert').classList.toggle('note', note);
  if (text) $('alert').scrollIntoView({ block: 'nearest' });
}

// ---------------------------------------------------------------------------------------- log and progress

let lastLog = '';
function log(level, text) {
  if (!text || text === lastLog) return;
  lastLog = text;
  const list = $('log');
  list.append(el('li', { className: level, textContent: text }));
  while (list.children.length > 1500) list.firstChild.remove();
  $('run-log').append(el('li', { className: level, textContent: text }));
  while ($('run-log').children.length > 5) $('run-log').firstChild.remove();
}

// The stage of a run, read from what the engine says it is doing
const STAGES = [
  ['model', /^(Downloading|Checking|Starting|Reading) (Perch|BirdNET)/],
  ['map', /^(Reducing|Laying out)/],
  ['evaluate', /^Evaluating/],
];
const picture = new RunPicture($('run-canvas'));

function setStage(stage, frac) {
  if (!state.running || !stage) return;
  const order = ['model', 'embed', 'map', 'evaluate'];
  for (const li of $('stages').children) {
    const at = order.indexOf(li.dataset.stage), now = order.indexOf(stage);
    li.className = at < now ? 'done' : at === now ? 'current' : '';
  }
  picture.setStage(stage, frac);
}

let lastTitle = '';
// A run has its own panel. The engine's start and short jobs are told in the header, so that nothing on the page moves.
function progress(title, done, total, detail) {
  if (title) lastTitle = title;
  const share = total > 0 ? Math.min(1, done / total) : null;
  if (state.busy) document.title = `${share != null ? `${Math.round(100 * share)}% ` : ''}${lastTitle} · EMBERIZA`;
  if (!state.running) {
    if (title) $('engine-text').textContent = share != null ? `${title}, ${Math.round(100 * share)}%` : title;
    return;
  }
  const stage = STAGES.find(([, pattern]) => pattern.test(title ?? detail ?? ''))?.[0];
  if (stage) setStage(stage, share);
  if (title) { $('progress-title').textContent = title; $('progress-detail').textContent = ''; }
  if (detail != null) $('progress-detail').textContent = detail;
  const bar = $('progress-bar');
  if (share != null) {
    bar.classList.remove('unknown');
    bar.firstElementChild.style.setProperty('--p', share);
    bar.setAttribute('aria-valuenow', Math.round(100 * share));
    $('progress-count').textContent = total > 1e5 ? `${Math.round(100 * share)}%, ${fmtBytes(done)} of ${fmtBytes(total)}` : `${done} of ${total}`;
  } else if (title) {
    bar.classList.add('unknown');
    bar.removeAttribute('aria-valuenow');
    $('progress-count').textContent = '';
  }
  if (title) $('progress-left').textContent = '';
}

function onFile({ title, index, total, name, windows, seconds }) {
  const rate = seconds > 2 && windows ? ` · ${(windows / seconds).toFixed(1)} windows a second` : '';
  setStage('embed', index / total);
  progress(`${title}: embedding recording ${index + 1} of ${total}`, index, total, `${name}${rate}`);
  // The time left for this model, from the time its recordings have taken so far in this run
  const now = performance.now();
  if (state.pace?.title !== title) state.pace = { title, from: index, at: now };
  const done = index - state.pace.from, left = done >= 2 ? ((now - state.pace.at) / done) * (total - index) / 1000 : 0;
  $('progress-left').textContent = left >= 90 ? `about ${Math.round(left / 60)} min left for this model` : left >= 5 ? `about ${5 * Math.round(left / 5)} s left for this model` : '';
}

// ---------------------------------------------------------------------------------------- options (both YAML files)

function fieldValue(field, source) { return deep(source, field.key); }

function control(field, values, onChange, defaults) {
  const id = `opt-${field.key.replaceAll('.', '-')}`;
  const value = 'force' in field ? field.force : fieldValue(field, values);
  const off = Boolean(field.off);
  let input;
  if (field.type === 'bool') {
    input = el('input', { type: 'checkbox', id, checked: Boolean(value), disabled: off });
    input.onchange = () => onChange(field.key, input.checked);
  } else if (field.type === 'select') {
    input = el('select', { id, disabled: off }, field.options.map((o) => el('option', { value: String(o.value ?? o), textContent: o.label ?? o, selected: String(o.value ?? o) === String(value) })));
    input.onchange = () => { const picked = field.options.find((o) => String(o.value ?? o) === input.value); onChange(field.key, picked?.value ?? picked); };
  } else if (field.type === 'multi') {
    input = el('div', { className: 'multi', id }, field.options.map((o) => {
      const box = el('input', { type: 'checkbox', checked: (value ?? []).includes(o), disabled: off });
      box.onchange = () => onChange(field.key, field.options.filter((opt, i) => input.querySelectorAll('input')[i].checked));
      return el('label', {}, box, o);
    }));
  } else if (field.type === 'list') {
    input = el('input', { type: 'text', id, value: (value ?? []).join(' '), disabled: off });
    input.onchange = () => onChange(field.key, input.value.split(/[\s,]+/).filter(Boolean));
  } else if (field.type === 'text') {
    input = el('input', { type: 'text', id, value: value ?? '', disabled: off });
    input.onchange = () => onChange(field.key, field.parse ? field.parse(input.value) : input.value);
  } else {
    input = el('input', { type: 'number', id, value: value ?? '', disabled: off, step: field.step ?? (field.type === 'int' ? 1 : 'any') });
    if (field.min != null) input.min = field.min;
    if (field.max != null) input.max = field.max;
    input.onchange = () => {
      let v = Number(input.value);
      if (!Number.isFinite(v)) v = fieldValue(field, defaults);
      if (field.type === 'int') v = Math.round(v);
      if (field.min != null) v = Math.max(field.min, v);
      if (field.max != null) v = Math.min(field.max, v);
      input.value = v;
      onChange(field.key, v);
    };
  }
  const help = el('button', { type: 'button', className: 'help', textContent: '?', title: field.help });
  help.setAttribute('aria-label', `About ${field.label}`);
  help.onclick = () => showHelp(field.label, `${field.help}${field.off ? `\n\n${field.off}` : ''}`, field.keyText ? null : field.key, field.terms ?? OPTION_TERMS[field.key]);
  const label = el(field.type === 'multi' ? 'span' : 'label', { className: field.type === 'multi' ? 'label' : '', textContent: field.label });
  if (field.type !== 'multi') label.htmlFor = id;
  label.append(help);
  const changed = !off && !same(value, fieldValue(field, defaults));
  return el('div', { className: `field${off ? ' off' : ''}${changed ? ' changed' : ''}` }, label, input,
    el('span', { className: 'key', textContent: field.keyText ?? (field.key + (!field.off ? '' : 'force' in field ? ' · always off here' : ' · no effect in a browser')) }));
}

// The fields of a group that work in a browser. A heading is kept only when a working field follows it.
function liveFields(fields) {
  return fields.filter((f, i) => {
    if (!f.heading) return !f.off;
    for (let k = i + 1; k < fields.length && !fields[k].heading; k++) if (!fields[k].off) return true;
    return false;
  });
}

const isChanged = (f) => !f.off && !f.heading && !same(fieldValue(f, state.settings), fieldValue(f, state.defaults.settings));

function renderOptions() {
  const onConfig = (key, v) => { setDeep(state.config, key, v); saveOptions(); };
  // EMBERIZA's own choices ("__" keys) are kept apart from bacpipe's config.yaml
  const own = { __benchmark: state.benchmark };
  const onOwn = (key, v) => { if (key === '__benchmark') { state.benchmark = v; store.set('benchmark', v); } renderOptions(); };
  const configControl = (f) => (f.key.startsWith('__') ? control(f, own, onOwn, own) : control(f, state.config, onConfig, state.defaults.config));
  $('config-form').replaceChildren(...CONFIG_FIELDS.filter((f) => !f.advanced).map(configControl));
  $('advanced-config').replaceChildren(...CONFIG_FIELDS.filter((f) => f.advanced).map(configControl));
  const settingControl = (f) => (f.heading ? el('p', { className: 'subhead', textContent: f.heading })
    : control(f, f.key === '__backend' ? { __backend: state.gpu ? 'gpu' : 'cpu' } : state.settings,
      (key, v) => { if (key === '__backend') { state.gpu = v === 'gpu'; store.set('gpu', state.gpu); } else setDeep(state.settings, key, v); saveOptions(); },
      f.key === '__backend' ? { __backend: 'cpu' } : state.defaults.settings));
  // The groups of settings.yaml with the options that work here, then one group with every option that cannot
  // have an effect in a browser, under the name of its group in bacpipe's file
  const groups = SETTINGS_GROUPS.map((g) => ({ ...g, fields: liveFields(g.fields) })).filter((g) => g.fields.length);
  const offFields = SETTINGS_GROUPS.flatMap((g) => {
    const off = g.fields.filter((f) => f.off);
    return off.length ? [{ heading: g.title }, ...off] : [];
  });
  groups.push({ title: 'Not used here', note: "These options of bacpipe's settings.yaml have no effect here, because a browser cannot use them or because bacpipe 1.3.5 fails with them. The ? says why. They are listed so that every option is shown.", fields: offFields });
  const open = store.get('open-groups', []);
  $('settings-form').replaceChildren(...groups.map((group) => {
    const changed = group.fields.filter(isChanged).length;
    const details = el('details', { className: 'group', open: open.includes(group.title) },
      el('summary', {}, group.title, el('span', { className: 'count', textContent: changed ? `${changed} changed` : `${group.fields.filter((f) => !f.heading).length}` })),
      el('div', { className: 'form' }, group.note ? el('p', { className: 'hint', textContent: group.note }) : null, group.fields.map(settingControl)));
    details.ontoggle = () => store.set('open-groups', [...document.querySelectorAll('details.group[open] > summary')].map((s) => s.firstChild.textContent));
    return details;
  }));
  const changed = SETTINGS_GROUPS.flatMap((g) => g.fields).filter(isChanged).length + Number(state.gpu)
    + CONFIG_FIELDS.filter((f) => f.advanced && !same(fieldValue(f, state.config), fieldValue(f, state.defaults.config))).length;
  $('advanced-count').textContent = changed ? `${changed} changed` : 'optional';
  $('advanced-count').classList.toggle('changed-count', changed > 0);
}

// The settings bacpipe gets: the choices, with every option that has a fixed value here set to it
function effectiveSettings(settings = state.settings) {
  const out = clone(settings);
  for (const f of SETTINGS_GROUPS.flatMap((g) => g.fields)) if ('force' in f) setDeep(out, f.key, f.force);
  return out;
}

let annotationsKey = '';
function saveOptions() {
  store.set('config', state.config);
  store.set('settings', state.settings);
  renderOptions();
  const key = `${state.settings.annotations_filename}|${state.settings.label_column}`;
  if (key !== annotationsKey) { annotationsKey = key; if (annotationsFile()) checkAnnotations(); else { state.annotations = null; renderAnnotationsNote(); } }
  if (state.summary) redrawAll();
}

// A help dialog: paragraphs, bacpipe's name of the option, and links into the glossary
function showHelp(title, text, key, terms = []) {
  $('help-title').textContent = title;
  const parts = Array.isArray(text) ? [...text] : String(text).split('\n\n');
  if (key) parts.push(`In bacpipe: ${key}`);
  $('help-text').replaceChildren(...parts.map((t) => el('p', { textContent: t })));
  const links = (terms ?? []).map(glossaryEntry).filter(Boolean);
  $('help-terms').hidden = !links.length;
  $('help-terms').replaceChildren(...(links.length ? [el('span', { className: 'label', textContent: 'In the glossary: ' }), ...linkList(links)] : []));
  if (!$('help-dialog').open) $('help-dialog').showModal();
}
const showReading = (key) => showHelp(READING[key].title, READING[key].text, null, READING[key].terms);

// ---------------------------------------------------------------------------------------- the glossary

const glossaryEntry = (id) => GUIDES.find((g) => g.id === id) ?? TERMS.find((t) => t.id === id);
function glossaryLink(entry) {
  const a = el('a', { href: `#g-${entry.id}`, textContent: entry.title ?? entry.term });
  a.onclick = (e) => { e.preventDefault(); for (const d of document.querySelectorAll('dialog[open]')) d.close(); openGlossary(entry.id); };
  return a;
}
const linkList = (entries) => entries.flatMap((g, i) => [i ? ' · ' : '', glossaryLink(g)]);

function renderGlossary() {
  $('glossary-guides').replaceChildren(...GUIDES.map((g) => el('details', { className: 'guide-entry', id: `g-${g.id}` },
    el('summary', { textContent: g.title }), ...g.text.map((t) => el('p', { textContent: t })),
    el('p', { className: 'see' }, el('span', { className: 'label', textContent: 'Terms: ' }), ...linkList(g.terms.map(glossaryEntry).filter(Boolean))))));
  const terms = [...TERMS].sort((a, b) => a.term.localeCompare(b.term, 'en', { sensitivity: 'base' }));
  $('glossary-terms').replaceChildren(...terms.flatMap((t) => [el('dt', { id: `g-${t.id}`, textContent: t.term }),
    el('dd', {}, el('span', { textContent: t.text }), t.see?.length ? el('span', { className: 'see' }, ' See ', ...linkList(t.see.map(glossaryEntry).filter(Boolean)), '.') : null)]));
}

function filterGlossary(query) {
  const q = query.trim().toLowerCase();
  for (const dt of $('glossary-terms').querySelectorAll('dt')) {
    const dd = dt.nextElementSibling, hit = !q || dt.textContent.toLowerCase().includes(q) || dd.textContent.toLowerCase().includes(q);
    dt.hidden = !hit; dd.hidden = !hit;
  }
  for (const d of $('glossary-guides').children) {
    const hit = !q || d.textContent.toLowerCase().includes(q);
    d.hidden = !hit;
    if (q && hit) d.open = true;
  }
}

function openGlossary(id) {
  showTab('glossary');
  if ($('glossary-filter').value) { $('glossary-filter').value = ''; filterGlossary(''); }
  const target = id ? $(`g-${id}`) : null;
  if (!target) { $('panel-glossary').scrollIntoView({ block: 'start' }); return; }
  if (target.tagName === 'DETAILS') target.open = true;
  target.scrollIntoView({ block: 'center' });
  target.classList.remove('flash');
  void target.offsetWidth;                         // restart the highlight
  target.classList.add('flash');
}

function toYaml(obj, indent = '') {
  return Object.entries(obj).map(([k, v]) => {
    if (Array.isArray(v)) return `${indent}${k}: [${v.map((x) => JSON.stringify(x)).join(', ')}]`;
    if (v && typeof v === 'object') return `${indent}${k}:\n${toYaml(v, `${indent}  `)}`;
    return `${indent}${k}: ${typeof v === 'string' ? JSON.stringify(v) : v === true ? 'True' : v === false ? 'False' : v}`;
  }).join('\n');
}

function saveBlob(blob, name) {
  const a = el('a', { href: URL.createObjectURL(blob), download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}

// ---------------------------------------------------------------------------------------- recordings

const AUDIO = /\.(wav|aif|aiff|mp3|flac|ogg)$/i;
const TABLE = /\.(csv)$/i;

function setFiles(entries) {                       // entries: [{path, file}] with path relative to what was dropped
  if (state.running) { showAlert('A run is going on. Choose other recordings when it has finished.'); return; }
  const kept = entries.filter(({ path }) => (AUDIO.test(path) || TABLE.test(path)) && !path.split('/').some((p) => p.startsWith('.')));
  if (!kept.some(({ path }) => AUDIO.test(path))) { showAlert('No recordings were found there. EMBERIZA reads WAV, FLAC, OGG and MP3 files.'); return; }
  showAlert('');
  const tops = new Set(kept.map(({ path }) => path.split('/')[0]));
  const oneFolder = tops.size === 1 && kept.every(({ path }) => path.includes('/'));
  state.dataset = (oneFolder ? [...tops][0] : 'recordings').replace(/[^\w.-]+/g, '_');
  state.files = kept.map(({ path, file }) => ({ path: oneFolder ? path.slice(path.indexOf('/') + 1) : path, file }));
  const audio = state.files.filter(({ path }) => AUDIO.test(path));
  const folders = new Set(audio.map(({ path }) => path.split('/').slice(0, -1).join('/')));
  const annotations = state.files.find(({ path }) => path === (state.settings?.annotations_filename ?? 'annotations.csv'));
  const lossy = audio.filter(({ path }) => /\.mp3$/i.test(path)).length;
  const facts = [['Dataset', state.dataset], ['Recordings', `${audio.length} in ${folders.size} folder${folders.size === 1 ? '' : 's'}`],
    ['Size', fmtBytes(audio.reduce((s, { file }) => s + file.size, 0))],
    ['Annotations', annotations ? `${annotations.path} found` : 'none (optional)']];
  if (lossy) facts.push(['Note', `${lossy} MP3: lossy sound changes embeddings`]);
  const big = audio.filter(({ file }) => file.size > 4e8).length;
  if (big) facts.push(['Note', `${big} over 400 MB may not fit in memory`]);
  $('recordings-facts').replaceChildren(...facts.flatMap(([k, v]) => [el('dt', { textContent: k }), el('dd', { textContent: v })]));
  $('recordings-facts').hidden = false;
  $('drop').querySelector('.drop-title').textContent = 'Drop another folder to replace these';
  state.annotations = null;
  $('annotations-note').hidden = true;
  if (annotations) checkAnnotations();
  updateRun();
  updateAnew();
  if (state.summary?.dataset === state.dataset && !state.busy) joinRecordings();
}

// The results on screen are of the recordings just chosen: the engine gets them now, so that the windows can be heard
// and the benchmark can read annotations.csv without another run
async function joinRecordings() {
  try {
    await call('recordings', { dataset: state.dataset, files: state.files });
    state.summary = await call('summary');
  } catch (e) { showAlert(`The recordings could not be read: ${e.message}`); return; }
  if (state.chosen) showSegment(state.chosen.model, state.chosen.index);
  if (currentTab === 'evaluation') drawEvaluation();
}

const annotationsFile = () => state.files.find(({ path }) => path === (state.settings?.annotations_filename ?? 'annotations.csv'));

// What annotations.csv holds and how its labels match the classifiers' names, read by the engine as bacpipe reads it
async function checkAnnotations() {
  const found = annotationsFile();
  if (!found || !state.ready) return;
  try {
    state.annotations = await call('annotations', { text: await found.file.text(), labelColumn: state.settings.label_column ?? 'species' });
  } catch (e) {
    state.annotations = { error: e.message };
  }
  renderAnnotationsNote();
}

function renderAnnotationsNote() {
  const a = state.annotations, box = $('annotations-note');
  if (!a) { box.hidden = true; return; }
  const lines = [];
  if (a.error) lines.push(el('p', { className: 'bad', textContent: `annotations.csv could not be read: ${a.error}` }));
  else {
    if (a.missing.length) lines.push(el('p', { className: 'bad', textContent: `annotations.csv has no column ${a.missing.join(', ')}. bacpipe needs audiofilename, start and end, and label: columns.` }));
    const columns = Object.entries(a.columns).map(([c, v]) => `${c.replace('label:', '')} (${v.values})`).join(', ');
    lines.push(el('p', { textContent: `${a.rows.toLocaleString('en')} annotations in ${a.files} recording${a.files === 1 ? '' : 's'}. Labels: ${columns || 'none'}.` }));
    const chosen = new Set(state.files.map(({ path }) => path));
    const absent = (a.file_list ?? []).filter((f) => !chosen.has(String(f).replaceAll('\\', '/')));
    if (absent.length) lines.push(el('p', { className: 'warn', textContent: `${absent.length} annotated recording${absent.length === 1 ? ' is' : 's are'} not in this folder, such as ${absent[0]}. audiofilename must be the path of the recording inside the folder you chose.` }));
    if (a.check) {
      const counts = Object.entries(a.check).map(([model, rows]) => `${state.models[model]?.title ?? model} ${rows.filter((r) => r.class).length} of ${rows.length}`);
      const see = el('button', { type: 'button', className: 'link-button', textContent: 'how each name matches' });
      see.onclick = () => showNames(a.check, a.counts, `The ${Object.keys(a.counts ?? {}).length} labels of ${a.main} in annotations.csv, and the class of each classifier they match. Only the benchmark needs the names to match: clustering and probing work with any labels.`);
      lines.push(el('p', {}, `Species names the classifiers know: ${counts.join(' · ')}. See `, see, '.'));
    } else {
      lines.push(el('p', { className: 'warn', textContent: `There is no column ${a.main}, the main label that clustering and probing are scored against. Choose another under Advanced settings, Your annotations, Main label.` }));
    }
  }
  box.replaceChildren(...lines);
  box.hidden = false;
}

// The species names table: each label of the annotations, and the class of each model it matches, with how
const HOW = { exact: 'the same name', spelling: 'written differently', 'short code': 'short code', 'part of the name': 'a part of the name, check it' };
function nameCell(r) {
  if (r.class) return [el('span', { className: 'ok', textContent: r.class }), el('span', { className: 'how', textContent: ` · ${r.how === 'another name' ? `from the ${r.from}` : HOW[r.how] ?? r.how}` })];
  const text = r.how === 'ambiguous' ? `fits several classes: ${r.suggestions.join(', ')}`
    : r.suggestions.length ? `not found · closest: ${r.suggestions.join(', ')}` : 'not a class of this model';
  return [el('span', { className: 'bad', textContent: text })];
}
function showNames(check, counts, intro) {
  const models = Object.keys(check);
  const labels = check[models[0]].map((r) => r.label);
  $('names-intro').textContent = intro;
  $('names-table').tHead.replaceChildren(el('tr', {}, el('th', { textContent: 'Your label' }), counts ? el('th', { className: 'num-cell', textContent: 'Annotations' }) : null,
    ...models.map((m) => el('th', { textContent: state.models[m]?.title ?? m }))));
  $('names-table').tBodies[0].replaceChildren(...labels.map((label, i) => el('tr', {}, el('td', { textContent: label }),
    counts ? el('td', { className: 'num-cell', textContent: counts[label] ?? '' }) : null, ...models.map((m) => el('td', {}, nameCell(check[m][i]))))));
  $('names-dialog').showModal();
}

async function readDropped(items) {
  const out = [];
  const walk = async (entry, prefix) => {
    if (entry.isFile) out.push({ path: prefix + entry.name, file: await new Promise((res, rej) => entry.file(res, rej)) });
    else if (entry.isDirectory) {
      const reader = entry.createReader();
      for (;;) {
        const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        if (!batch.length) break;
        for (const child of batch) await walk(child, `${prefix}${entry.name}/`);
      }
    }
  };
  await Promise.all([...items].map((i) => i.webkitGetAsEntry?.()).filter(Boolean).map((e) => walk(e, '')));
  return out;
}

const fromInput = (input) => [...input.files].map((file) => ({ path: file.webkitRelativePath || file.name, file }));

function updateRun() {
  const hasAudio = state.files.some(({ path }) => AUDIO.test(path)), hasModel = state.ready && state.chosenModels.length > 0;
  const ok = state.ready && !state.busy && hasAudio && hasModel;
  $('run').disabled = !ok;
  const bytes = state.chosenModels.reduce((s, m) => s + (state.models[m]?.bytes ?? 0), 0);
  $('run-hint').textContent = !state.ready ? 'The engine is starting.' : state.busy ? 'Running. The tab must stay open.'
    : !hasAudio ? 'Choose recordings and at least one model.' : !hasModel ? 'Choose at least one model.'
    : `Ready. First use downloads ${fmtBytes(bytes)} of models.`;
  // The number of a step lights up when the step is done: what is still dark is what is missing
  for (const [id, done] of [['card-recordings', hasAudio], ['card-models', hasModel], ['card-make', state.ready]]) $(id).classList.toggle('done', done);
  $('hero-pick').textContent = hasAudio ? 'Choose another folder' : 'Choose a folder of recordings';
  $('hero-pick').classList.toggle('primary', !hasAudio);
}

const SPECS = { perch_v2: ['5 s windows', '32 kHz', '1,536 numbers', '14,795 classes'], birdnet_v3: ['3 s windows', '32 kHz', '1,280 numbers', '11,560 classes'] };
function renderModels() {
  $('models').replaceChildren(...Object.entries(state.models).map(([name, m]) => {
    const box = el('input', { type: 'checkbox', checked: state.chosenModels.includes(name), value: name });
    box.onchange = () => {
      state.chosenModels = Object.keys(state.models).filter((k) => $('models').querySelector(`input[value="${k}"]`).checked);
      store.set('models', state.chosenModels);
      updateRun();
    };
    return el('label', { className: 'choice' }, box, el('strong', { textContent: m.title }), el('span', { className: 'size', textContent: fmtBytes(m.bytes) }),
      el('span', { className: 'specs' }, (SPECS[name] ?? []).map((s) => el('span', { textContent: s }))));
  }));
}

// With results open the form folds away, to leave its room to them. A button brings it back, and the choice is kept.
function foldForm() {
  const fold = Boolean(state.summary) && !store.get('form-open', false);
  $('layout').classList.toggle('folded', fold);
  $('rail-toggle').setAttribute('aria-expanded', String(!fold));
  $('rail-toggle-text').textContent = fold ? 'Set up a run' : 'Hide the form';
}

// ---------------------------------------------------------------------------------------- start

function onReady(data) {
  state.ready = true;
  state.defaults = data.defaults;
  state.models = data.models;
  state.existing = data.existing;
  const savedCfg = store.get('config', {}), savedSet = store.get('settings', {});
  state.config = { ...clone(data.defaults.config), ...savedCfg };
  state.settings = { ...clone(data.defaults.settings), ...savedSet };
  state.gpu = store.get('gpu', false) && data.gpu;
  state.chosenModels = state.chosenModels.filter((m) => data.models[m]);
  setEngine('ready', 'Ready');
  $('progress').hidden = true;
  $('about-bacpipe').textContent = `1.3.5 (commit ${data.versions.bacpipe.slice(0, 7)})`;
  $('about-versions').textContent = `Pyodide ${data.versions.pyodide} · ONNX Runtime Web ${data.versions.onnxruntimeWeb} · results kept in ${data.storage === 'browser' ? 'this browser' : 'memory only'} · ${data.isolated ? 'several processor threads' : 'one processor thread'}`;
  renderModels();
  renderOptions();
  renderSaved();
  updateRun();
  annotationsKey = `${state.settings.annotations_filename}|${state.settings.label_column}`;
  if (annotationsFile()) checkAnnotations();
  const last = store.get('last');
  if (last && state.existing[last] && !location.hash.includes('fresh')) openSaved(last);
}

function renderSaved() {
  const names = Object.keys(state.existing);
  $('saved').hidden = names.length === 0;
  $('saved-list').replaceChildren(...names.map((name) => {
    const open = el('button', { type: 'button', className: 'button quiet-button', textContent: 'Open' });
    open.onclick = () => openSaved(name);
    return el('li', {}, el('span', { className: 'name', textContent: name }), el('span', { className: 'models', textContent: state.existing[name].map((m) => state.models[m]?.title ?? m).join(', ') }), open);
  }));
}

async function busy(title, fn, running = false) {
  state.busy = true;
  state.running = running;
  setEngine('busy', running ? 'Running' : title);
  if (running) {
    $('layout').classList.toggle('running', !state.summary);
    for (const li of $('stages').children) li.className = '';
    $('stages').hidden = false;
    $('progress').hidden = false;
    $('run-log').replaceChildren();
    state.pace = null;
    picture.start();
    $('progress').scrollIntoView({ block: 'nearest' });
  }
  progress(title);
  updateRun();
  updateAnew();
  try { return await fn(); } finally {
    state.busy = false;
    state.running = false;
    picture.stop();
    $('layout').classList.remove('running');
    $('stages').hidden = true;
    setEngine('ready', 'Ready');
    $('progress').hidden = true;
    document.title = 'EMBERIZA';
    updateRun();
    updateAnew();
  }
}

async function openSaved(dataset) {
  const saved = store.get(`run.${dataset}`, {});
  try {
    const out = await busy(`Opening ${dataset}`, () => call('open', { dataset, config: { ...state.config, ...(saved.config ?? {}), models: state.existing[dataset], dataset },
      settings: effectiveSettings({ ...state.settings, ...(saved.settings ?? {}) }) }));
    state.dataset = dataset;
    showResults(out.summary);
    store.set('last', dataset);
  } catch (e) { showAlert(`${dataset} could not be opened: ${e.message}`); }
}

async function runPipeline() {
  showAlert('');
  $('log').replaceChildren();
  $('stop').hidden = false;
  state.runStarted = performance.now();
  const config = { ...state.config, models: state.chosenModels, dataset: state.dataset };
  try {
    const report = await busy('Preparing', async () => {
      await call('recordings', { dataset: state.dataset, files: state.files });
      return call('run', { config, settings: effectiveSettings(), gpu: state.gpu, benchmark: state.benchmark });
    }, true);
    store.set(`run.${state.dataset}`, { config: state.config, settings: state.settings });
    store.set('last', state.dataset);
    state.existing = await call('existing');
    renderSaved();
    // The run is done and saved here: a problem in showing it must not read as a failed run
    try { showResults(report.summary); } catch (e) {
      console.error(e);
      showAlert(`The run finished and its results are saved, but they could not be shown: ${e.message}. Reload the page and open ${state.dataset} under Saved in this browser.`);
      return;
    }
    log('info', `Done in ${fmtTime(report.seconds)}: ${report.windows} windows embedded${report.backend ? ` on ${report.backend}` : ''}.`);
    if (report.evaluationError) showAlert(`The embeddings and maps are ready, but bacpipe's evaluation stopped: ${explain(report.evaluationError)}`);
    else {
      const failed = Object.entries(report.benchmark ?? {}).filter(([, why]) => why);
      if (failed.length) showAlert(`The benchmark could not run for ${failed.map(([m, why]) => `${state.models[m]?.title ?? m}: ${why}`).join('. ')}.`);
    }
    if (document.hidden && 'Notification' in window && Notification.permission === 'granted') new Notification('EMBERIZA has finished', { body: state.dataset });
  } catch (e) {
    if (e.message === 'stopped') { showAlert('Stopped. The recordings embedded so far are kept: run again to carry on from there.', true); }
    else { showAlert(`The run stopped: ${explain(e.message)}`); log('error', e.detail ?? e.message); }
  } finally {
    $('stop').hidden = true;
  }
}

// ---------------------------------------------------------------------------------------- results

// The colour and the mark of the nth label or model: eight colours, then the same eight with the next shape (ADR 0014)
const COLOURS = 8, SHAPES = ['square', 'diamond', 'triangle-up', 'cross', 'circle', 'x', 'triangle-down'];
const IN_3D = { 'triangle-up': 'circle', 'triangle-down': 'circle' };                         // Plotly has no triangles in 3-D
const look = (n) => ({ colour: css(`--chart-${(n % COLOURS) + 1}`), shape: SHAPES[Math.floor(n / COLOURS) % SHAPES.length] });
const heat = () => [[0, css('--heat-low')], [0.5, css('--heat-mid')], [1, css('--heat-high')]];     // from few to many, in the theme's order
const TWILIGHT = [[0, '#e2d9e2'], [0.125, '#9ebbc9'], [0.25, '#6785be'], [0.375, '#5e43a5'], [0.5, '#2f1436'], [0.625, '#8e2c50'], [0.75, '#ba6657'], [0.875, '#ceac94'], [1, '#e2d9e2']];
const scale = (name) => (String(name).toLowerCase() === 'twilight' ? TWILIGHT : name);
const nice = (key) => key.replaceAll('_', ' ');
const titleOf = (model) => state.models[model]?.title ?? model;
const count = (n) => n.toLocaleString('en');

function plotLayout(extra = {}) {
  const axis = { gridcolor: css('--line'), zeroline: false, linecolor: css('--line'), tickfont: { color: css('--muted'), size: 12 }, title: { font: { color: css('--muted'), size: 12 } } };
  return { paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: { family: css('--font'), color: css('--text'), size: 12 }, showlegend: false,
    margin: { l: 44, r: 12, t: 12, b: 40 }, xaxis: { ...axis }, yaxis: { ...axis }, modebar: { bgcolor: 'rgba(0,0,0,0)', color: css('--faint'), activecolor: css('--accent') },
    hoverlabel: { bgcolor: css('--raised'), bordercolor: css('--line-strong'), font: { color: css('--text'), family: css('--mono'), size: 12 } }, ...extra };
}

// A picture has what the page writes around the plot: the background and, for a map, the legend, with the labels that fit
async function savePicture(plot) {
  const isMap = plot.data.some((trace) => trace.meta != null || trace.marker?.colorbar), { width, height } = plot._fullLayout, side = isMap && plot.data.length > 1 ? 240 : 0;
  const layout = { ...plot.layout, paper_bgcolor: css('--surface'), width: width + side, height, showlegend: side > 0, legend: { font: { size: 12 }, itemsizing: 'constant', x: 1.01, y: 1 },
    margin: side ? { l: 16, r: side, t: 16, b: 16 } : plot.layout.margin, selections: (plot.layout.selections ?? []).map((s) => ({ ...s, opacity: 0.75, line: { color: css('--text'), width: 1, dash: 'solid' } })) };
  const data = plot.data.filter((trace) => trace.meta !== CURSOR).map((trace) => (trace.marker?.colorbar ? { ...trace, showlegend: false, marker: { ...trace.marker, showscale: true } } : trace));
  const order = legendOrder(new Map(data.filter((t) => t.meta != null).map((t) => [t.meta, { n: t.x.length }])));
  const fit = Math.floor((height - 42) / 19), named = order.filter((v) => !UNLABELLED.has(v)), cut = order.length > fit ? named.slice(fit - 1 - (order.length - named.length)) : [];
  for (const [i, t] of data.entries()) if (t.meta != null) data[i] = { ...t, legendrank: 1 + order.indexOf(t.meta), showlegend: !cut.includes(t.meta) };
  if (cut.length) data.push({ type: data[0].type, mode: 'markers', x: [null], y: [null], z: [null], marker: { color: 'rgba(0,0,0,0)' }, name: `and ${count(cut.reduce((n, v) => n + (data.find((t) => t.meta === v).stands ?? 1), 0))} more`, legendrank: named.length + 0.5 });
  const picture = await Plotly.toImage({ data, layout }, { format: 'png', scale: 2, width: layout.width, height });
  saveBlob(await (await fetch(picture)).blob(), `emberiza_${state.summary?.dataset ?? 'plot'}.png`);
}
// Plotly's own buttons, without the ones the page has as Move and Select
const plotConfig = (extra = {}) => ({ displaylogo: false, modeBarButtonsToRemove: ['toImage', 'autoScale2d', 'toggleSpikelines', 'zoom2d', 'pan2d', 'select2d', 'lasso2d'],
  modeBarButtonsToAdd: [{ name: 'picture', title: 'Save as a picture', icon: Plotly.Icons.camera, click: savePicture }], ...extra });

// Plots fill the room they have: it changes with the window, with the form folding away and with the legend
const room = new ResizeObserver((entries) => { for (const { target } of entries) if (target.data && target.clientWidth) Plotly.Plots.resize(target); });
const plotHeight = (id, px) => { $(id).style.height = px ? `${Math.round(px)}px` : ''; };
function clearPlot(id) { if ($(id).data) Plotly.purge(id); $(id).hidden = true; }     // no empty box where there is nothing to draw
function showPlot(id) { $(id).hidden = false; room.observe($(id)); }

async function getPoints(model) {
  state.points[model] ??= await call('points', { model });
  return state.points[model];
}

function labelOrder(values) {
  const unique = [...new Set(values)];
  const numeric = unique.every((v) => v !== '' && !Number.isNaN(Number(v)));
  return unique.sort((a, b) => (numeric ? Number(a) - Number(b) : a.localeCompare(b, undefined, { numeric: true })));
}

const mapLabels = (pts, labelKey) => pts.labels[labelKey] ?? pts.labels.audio_file_name;
const UNLABELLED = new Set(['noise', 'below_thresh']);       // windows without a label: grey, and under the others
const CURSOR = '__cursor';                                   // the trace that marks the chosen window
const OTHERS = '__others';                                   // the trace of the names too rare for a mark of their own
const picks = { ex: new Set(), cmp: new Set() };             // the labels picked out in the legends
const strength = (value, picked) => (picked.size && !picked.has(value) ? 0.06 : UNLABELLED.has(value) ? 0.4 : 0.92);

// The labels of the maps that are drawn, in the order they get their marks. Numbers, dates, files and codes keep their own
// order. Names go by their windows in all the models: the plain squares go to the labels that fill the map, and a label
// looks the same whichever model made the map and whether or not the windows without annotations are shown.
const inOrder = (labels) => labels.every((v) => UNLABELLED.has(v) || /\d/.test(v));
function markOrder(maps, labelKey) {
  const order = labelOrder(maps.flatMap((pts) => mapLabels(pts, labelKey)));
  if (inOrder(order)) return order;
  const n = new Map();
  for (const pts of Object.values(state.points)) for (const v of mapLabels(pts, labelKey)) n.set(v, (n.get(v) ?? 0) + 1);
  return order.sort((a, b) => n.get(b) - n.get(a));
}

// The traces of one map: a trace per label. When there are too many, those with an order go on one colour scale, and of
// the names the most common keep their marks and the others share one. `maps` are the maps drawn side by side with this one: they share their marks, so a colour means the same label in each.
function mapTraces(pts, labelKey, onlyAnnotated, three, picked, maps = [pts]) {
  const labels = mapLabels(pts, labelKey);
  const keep = pts.x.map((_, i) => !onlyAnnotated || pts.annotated[i]);
  const order = labelOrder(maps.flatMap((of) => mapLabels(of, labelKey).filter((_, i) => !onlyAnnotated || of.annotated[i])));
  const type = three ? 'scatter3d' : 'scattergl';
  const hover = (i) => `${pts.file[i].replaceAll('\\', '/')}<br>${pts.start[i].toFixed(1)}–${pts.end[i].toFixed(1)} s<br>${nice(labelKey)}: ${labels[i]}`;
  const size = three ? 3.5 : Math.max(4, Math.min(8, Math.round(60 / Math.sqrt(pts.n) + 3.4)));
  const base = (idx) => ({ type, mode: 'markers', x: idx.map((i) => pts.x[i]), y: idx.map((i) => pts.y[i]), ...(three ? { z: idx.map((i) => pts.z[i]) } : {}),
    customdata: idx, text: idx.map(hover), hovertemplate: '%{text}<extra></extra>' });
  const all = pts.x.map((_, i) => i).filter((i) => keep[i]);
  const most = Math.min(state.settings.max_nr_categories ?? 55, COLOURS * SHAPES.length);
  if (order.length > most && inOrder(order)) {
    const rank = new Map(order.map((v, i) => [v, i]));
    const ticks = [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1].map((f) => Math.round(f * (order.length - 1)));
    return [{ ...base(all), marker: { symbol: 'square', size, color: all.map((i) => rank.get(labels[i])), cmin: 0, cmax: order.length - 1, colorscale: scale(state.settings.color_continuous ?? 'Twilight'), opacity: 0.92, showscale: false,
      colorbar: { thickness: 10, tickvals: ticks, ticktext: ticks.map((t) => String(order[t]).replaceAll('\\', '/').slice(-28)), tickfont: { size: 12, color: css('--muted') }, outlinewidth: 0 } } }];
  }
  const marks = markOrder(maps, labelKey), coloured = marks.filter((v) => !UNLABELLED.has(v)), present = new Set(all.map((i) => labels[i]));
  const shown = new Set(order), rare = new Set(coloured.slice(most).filter((v) => shown.has(v)));
  const others = rare.size ? [{ ...base(all.filter((i) => rare.has(labels[i]))), meta: OTHERS, stands: rare.size, name: `${count(rare.size)} other label${rare.size === 1 ? '' : 's'}`,
    marker: { size, color: css('--muted'), opacity: strength(OTHERS, picked), symbol: 'circle' } }] : [];
  return marks.filter((v) => present.has(v) && !rare.has(v)).sort((a, b) => UNLABELLED.has(b) - UNLABELLED.has(a)).map((value) => {
    const { colour, shape } = UNLABELLED.has(value) ? { colour: css('--faint'), shape: 'square' } : look(coloured.indexOf(value));
    return { ...base(all.filter((i) => labels[i] === value)), meta: value, name: String(value).replaceAll('\\', '/').slice(-38), marker: { size, color: colour, opacity: strength(value, picked), symbol: three ? IN_3D[shape] ?? shape : shape } };
  }).concat(others);
}

// A map fills its card to the edges. One unit is as long across as it is up, so distances can be compared. The axes
// have no numbers, because the numbers of a UMAP or t-SNE map mean nothing.
function mapLayout(three, dragmode) {
  const name = state.summary.dim_reduction_model, base = plotLayout(), side = (n) => ({ title: `${name} ${n}`, color: css('--muted'), gridcolor: css('--line'), zerolinecolor: css('--line-strong'), backgroundcolor: 'rgba(0,0,0,0)', showticklabels: false });
  if (three) return plotLayout({ scene: { xaxis: side(1), yaxis: side(2), zaxis: side(3), camera: { eye: { x: 1.45, y: 1.75, z: 1.15 }, center: { x: 0, y: 0, z: -0.1 } } }, margin: { l: 0, r: 0, t: 0, b: 0 } });      // far enough to see the whole of it
  const note = (text, x, y) => ({ text, showarrow: false, xref: 'paper', yref: 'paper', x, y, xanchor: x ? 'right' : 'left', yanchor: y ? 'top' : 'bottom', font: { family: css('--mono'), size: 12, color: css('--faint') } });
  return plotLayout({ dragmode, margin: { l: 0, r: 0, t: 0, b: 0 }, xaxis: { ...base.xaxis, gridcolor: css('--map-grid'), showticklabels: false }, yaxis: { ...base.yaxis, gridcolor: css('--map-grid'), showticklabels: false, scaleanchor: 'x' },
    annotations: [note(`${name} 1 →`, 1, 0), note(`↑ ${name} 2`, 0, 1)] });
}

// What a plot has drawn. A colour scale known by its name comes with the colours Plotly has for it
const drawn = (plot) => plot.data.map((t, i) => (t.marker?.colorbar ? { ...t, marker: { ...t.marker, colorscale: plot._fullData[i].marker.colorscale } } : t));
const breakable = (name) => name.split(/(?<=[/_])/).flatMap((part, i) => (i ? [el('wbr'), part] : [part]));      // long file names break at / and _

// The labels as the legend lists them: names with the most windows first, numbers, dates and codes in their own order, and
// at the end the other labels and the windows without one. `keys` gives the number of windows of each label.
function legendOrder(keys) {
  const own = inOrder([...keys.keys()]), late = (v) => (v === OTHERS ? 1 : UNLABELLED.has(v) ? 2 : 0);
  return labelOrder(keys.keys()).sort((a, b) => late(a) - late(b) || (own ? 0 : keys.get(b).n - keys.get(a).n));
}

// The legend of a map, as buttons: the labels pressed are picked out, and the others stay on the map, faded
function drawLegend(box, traces, picked, changed, counts = true) {
  const ramp = traces.find((t) => t.marker?.colorbar?.ticktext);
  if (ramp) {                                                // too many labels for a list: the colours they run through
    const { colorscale, cmax, colorbar } = ramp.marker, bar = el('span', { className: 'ramp-colours' });
    if (Array.isArray(colorscale)) bar.style.setProperty('--stops', colorscale.map(([at, colour]) => `${colour} ${100 * at}%`).join(', '));
    box.hidden = false;
    box.replaceChildren(el('p', { className: 'hint', textContent: `${count(cmax + 1)} labels, coloured in order. Point at the map to read them.` }), el('div', { className: 'ramp' }, bar, el('ol', {}, colorbar.ticktext.map((text) => el('li', {}, breakable(text))))));
    return;
  }
  const keys = new Map();
  for (const t of traces) if (t.meta != null && t.meta !== CURSOR) keys.set(t.meta, { name: t.name, colour: t.marker.color, shape: t.marker.symbol, n: (keys.get(t.meta)?.n ?? 0) + t.x.length });
  for (const value of picked) if (!keys.has(value)) picked.delete(value);
  box.hidden = keys.size === 0;
  box.classList.toggle('some', picked.size > 0);
  const order = legendOrder(keys);
  const all = el('button', { type: 'button', className: 'link-button', textContent: 'Show all', hidden: !picked.size });
  all.onclick = () => { picked.clear(); changed(); };
  box.replaceChildren(all, ...order.map((value) => {
    const { name, colour, shape, n } = keys.get(value);
    const mark = el('span', { className: `mark ${shape}` });
    mark.style.setProperty('--c', colour);
    const button = el('button', { type: 'button', className: UNLABELLED.has(value) ? 'entry rest' : 'entry' }, mark, el('span', { className: 'name' }, breakable(name)), counts ? el('span', { className: 'n', textContent: count(n) }) : null);
    button.setAttribute('aria-pressed', String(picked.has(value)));
    button.onclick = async () => { if (!picked.delete(value)) picked.add(value); await changed(); [...box.querySelectorAll('.entry')][order.indexOf(value)]?.focus(); };
    return button;
  }));
}
function fadeOthers(plot, picked) {
  const at = plot.data.map((t, i) => i).filter((i) => plot.data[i].meta != null && plot.data[i].meta !== CURSOR);
  return Plotly.restyle(plot, { 'marker.opacity': at.map((i) => strength(plot.data[i].meta, picked)) }, at);
}

// The labels to colour by, in three groups: yours, the model's, and those from file names and folders
const FROM_FILES = new Set(['time_of_day', 'week_of_year', 'day_of_year', 'continuous_timestamp', 'parent_directory', 'audio_file_name']);
const FROM_MODEL = new Set(['default_classifier', 'kmeans', 'hdbscan']);
const labelGroups = (keys) => [['Your annotations', keys.filter((k) => !FROM_FILES.has(k) && !FROM_MODEL.has(k))], ['From the model', keys.filter((k) => FROM_MODEL.has(k))],
  ['From files and folders', keys.filter((k) => FROM_FILES.has(k))]].filter(([, of]) => of.length);
function fillLabels(select, keys) {
  const wanted = store.get('label', 'default_classifier');
  select.replaceChildren(...labelGroups(keys).map(([label, of]) => el('optgroup', { label }, of.map((k) => el('option', { value: k, textContent: nice(k) })))));
  select.value = keys.includes(wanted) ? wanted : select.options[0]?.value ?? '';
}
const dragOf = (id) => document.querySelector(`#${id} input:checked`).value;

function fillSelect(select, options, wanted, text = (o) => o) {
  select.replaceChildren(...options.map((o) => el('option', { value: o, textContent: text(o) })));
  select.value = options.includes(wanted) ? wanted : options[0] ?? '';
}

async function drawExplore() {
  const model = $('ex-model').value;
  if (!model) return;
  let pts;
  try { pts = await getPoints(model); } catch (e) { clearPlot('ex-plot'); $('ex-legend').hidden = true; $('ex-windows').textContent = `No map for this model: ${e.message}`; return; }
  const keys = Object.keys(pts.labels);
  if (!$('ex-label').options.length || !keys.includes($('ex-label').value)) fillLabels($('ex-label'), keys);
  const hasNoise = pts.annotated.some((a) => !a);
  $('ex-annotated-wrap').hidden = !hasNoise;
  $('ex-windows').textContent = windowsOf(model);
  const three = Array.isArray(pts.z);
  $('ex-drag').hidden = three;
  $('seg-how').textContent = `Each point is one window of sound. Scroll to zoom, and drag to ${three ? 'turn the map.' : 'move the map. Press Select to draw round several points and save them as a table.'}`;
  await Promise.all(state.summary.models.map((m) => getPoints(m.name).catch(() => null)));      // the marks go by the windows of every model
  const traces = mapTraces(pts, $('ex-label').value, hasNoise && $('ex-annotated').checked, three, picks.ex);
  if (state.selection.size) for (const trace of traces) trace.selectedpoints = trace.customdata.map((w, i) => (state.selection.has(w) ? i : -1)).filter((i) => i >= 0);      // kept under another colouring
  const layout = { ...mapLayout(three, dragOf('ex-drag')), uirevision: `${model} ${state.summary.dim_reduction_model}` };     // a new colouring keeps the view
  // bacpipe's "Height of the map" is kept when it was changed. Otherwise the map fills the window
  const height = state.settings.embed_fig_height;
  $('panel-explore').classList.toggle('sized', Boolean(height) && height !== state.defaults.settings.embed_fig_height);
  $('panel-explore').style.setProperty('--map-height', `${height}px`);
  const plot = $('ex-plot');
  showPlot('ex-plot');
  const legend = (from) => drawLegend($('ex-legend'), from, picks.ex, async () => { await fadeOthers(plot, picks.ex); legend(plot.data); });
  legend(traces);
  for (const event of ['plotly_click', 'plotly_selected', 'plotly_deselect']) plot.removeAllListeners?.(event);        // Plotly tells of the selection again while it draws
  await Plotly.react(plot, [...traces, cursor(pts, model, three)], layout, plotConfig({ scrollZoom: true }));
  if (traces[0]?.marker.colorbar) legend(drawn(plot));
  if (!three && !state.flown?.has(model)) { state.flown?.add(model); flyIn(plot); }
  plot.on('plotly_click', (ev) => showSegment(model, ev.points[0].customdata));
  plot.on('plotly_selected', (ev) => {
    if (ev) setSelection(ev.points.map((p) => p.customdata).filter((i) => i != null));
  });
  plot.on('plotly_deselect', () => setSelection([]));
}
// The windows drawn round on the map: how many, with what can be done with them, stands over the chosen window
function setSelection(windows) {
  state.selection = new Set(windows);
  $('ex-selection').hidden = state.selection.size === 0;
  $('ex-selected').textContent = `${count(state.selection.size)} window${state.selection.size === 1 ? '' : 's'} selected`;
}
function clearSelection() {
  setSelection([]);
  if ($('ex-plot').data) Plotly.update('ex-plot', { selectedpoints: null }, { selections: [] });
}
const windowsOf = (model) => { const m = state.summary.models.find((x) => x.name === model); return m ? `${count(m.embeddings)} windows of ${m.segment_s} s` : ''; };

// The mark of the chosen window on the map
function cursor(pts, model, three) {
  const i = state.chosen?.model === model ? state.chosen.index : null, on = i != null && i < pts.n;
  return { type: three ? 'scatter3d' : 'scattergl', mode: 'markers', meta: CURSOR, hoverinfo: 'skip', x: on ? [pts.x[i]] : [], y: on ? [pts.y[i]] : [], ...(three ? { z: on ? [pts.z[i]] : [] } : {}),
    marker: { symbol: 'square-open', size: three ? 9 : 18, color: css('--text'), line: { width: 2, color: css('--text') } }, unselected: { marker: { opacity: 1 } } };
}
async function moveCursor() {
  const plot = $('ex-plot'), at = plot.data?.findIndex((t) => t.meta === CURSOR) ?? -1, model = $('ex-model').value;
  if (at < 0) return;
  const pts = await getPoints(model), { x, y, z } = cursor(pts, model, Array.isArray(pts.z));
  Plotly.restyle(plot, { x: [x], y: [y], ...(z ? { z: [z] } : {}) }, [at]);
}

function wavBlob(samples, sr) {
  const n = samples.length, view = new DataView(new ArrayBuffer(44 + 2 * n));
  const text = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, 'RIFF'); view.setUint32(4, 36 + 2 * n, true); text(8, 'WAVEfmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sr, true); view.setUint32(28, 2 * sr, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true); text(36, 'data'); view.setUint32(40, 2 * n, true);
  let peak = 0;
  for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(samples[i]));
  const gain = peak > 1 ? 1 / peak : 1;
  for (let i = 0; i < n; i++) view.setInt16(44 + 2 * i, Math.round(Math.max(-1, Math.min(1, samples[i] * gain)) * 32767), true);
  return new Blob([view], { type: 'audio/wav' });
}

async function showSegment(model, index) {
  const pts = await getPoints(model);
  if (index == null || index < 0 || index >= pts.n) return;
  state.chosen = { model, index };
  $('seg-previous').disabled = index === 0;
  $('seg-next').disabled = index === pts.n - 1;
  moveCursor();
  $('seg-empty').hidden = true;
  $('seg').hidden = false;
  $('seg-title').textContent = 'Loading';
  let seg;
  try { seg = await call('segment', { model, index }); } catch (e) { $('seg-title').textContent = `Could not load this window: ${e.message}`; return; }
  if (state.chosen?.model !== model || state.chosen.index !== index) return;       // another window was chosen meanwhile
  $('seg-choose').hidden = !seg.missing;
  $('seg-sound').hidden = Boolean(seg.missing);
  if (seg.missing) {
    $('seg-title').textContent = `To hear and see ${String(seg.missing).replaceAll('\\', '/')}, choose the folder ${state.summary.dataset} again. The browser cannot open it by itself.`;
    Plotly.purge('seg-spec'); $('seg-audio').removeAttribute('src'); $('seg-facts').replaceChildren();
    return;
  }
  $('seg-title').replaceChildren(...breakable(String(seg.file).replaceAll('\\', '/')), ' · ', el('span', { textContent: `${seg.start.toFixed(1)}–${seg.end.toFixed(1)} s` }));
  const step = Math.max(1, Math.ceil(seg.rows / 512));                 // every row is drawn up to 512, then every other one
  const z = [];
  for (let r = 0; r < seg.rows; r += step) z.push(seg.spec.subarray(r * seg.cols, (r + 1) * seg.cols));
  const height = state.settings.spectrogram_plot_height;
  plotHeight('seg-spec', height && height !== state.defaults.settings.spectrogram_plot_height ? Math.min(900, Math.max(200, height)) : 0);
  const layout = plotLayout({ margin: { l: 40, r: 4, t: 4, b: 42 } });
  layout.xaxis.title = { text: 'time (s)', standoff: 6 }; layout.yaxis.title = { text: 'frequency (kHz)', standoff: 6 };
  layout.xaxis.fixedrange = true; layout.yaxis.fixedrange = true;
  const spec = $('seg-spec');
  Plotly.react(spec, [{ type: 'heatmap', z, x0: 0, dx: (seg.end - seg.start) / (seg.cols - 1), y0: 0, dy: (seg.f_max / 1000) / (z.length - 1),
    colorscale: scale(state.settings.spec_colorscale ?? 'Viridis'), showscale: false, hovertemplate: '%{x:.2f} s · %{y:.1f} kHz · %{z:.0f} dB<extra></extra>' }], layout, plotConfig({ displayModeBar: false }));
  room.observe(spec);
  const audio = $('seg-audio');
  spec.removeAllListeners?.('plotly_click');
  spec.on('plotly_click', (ev) => { audio.currentTime = ev.points[0].x; audio.play().catch(() => {}); });
  if (audio.src) URL.revokeObjectURL(audio.src);
  audio.src = URL.createObjectURL(wavBlob(seg.audio, seg.sr));
  if ($('ex-autoplay').checked) audio.play().catch(() => {});
  // Your labels first, then what the model says, then what the file name and folder tell
  const [yours, found, files] = [(k) => !FROM_FILES.has(k) && !FROM_MODEL.has(k), (k) => FROM_MODEL.has(k), (k) => FROM_FILES.has(k)]
    .map((test) => Object.entries(seg.labels).filter(([k]) => test(k) && !['audio_file_name', 'parent_directory'].includes(k)).map(([k, v]) => [nice(k), v]));
  const said = seg.predictions.length ? seg.predictions.map(([name, score], i) => [i ? '' : 'predictions', `${name} ${score.toFixed(3)}`]) : [['predictions', `none above ${state.settings.classifier_threshold}`]];
  $('seg-facts').replaceChildren(...[yours, [...said, ...found], files].filter((group) => group.length).flatMap((group, g) => group.flatMap(([k, v], i) => {
    const first = g && !i ? 'group' : '';
    return [el('dt', { className: first, textContent: k }), el('dd', { className: first, textContent: v })];
  })));
}
// The windows before and after, in the order of the recordings. It also opens the map to the keyboard
const stepWindow = (by) => { const model = $('ex-model').value; showSegment(model, state.chosen?.model === model ? state.chosen.index + by : 0); };

// A line over the spectrogram follows the sound
function movePlayhead() {
  const audio = $('seg-audio'), line = $('seg-playhead'), size = $('seg-spec')._fullLayout?._size;
  line.hidden = !(size && audio.duration > 0 && (!audio.paused || audio.currentTime > 0) && !audio.ended);
  if (line.hidden) return;
  Object.assign(line.style, { left: `${size.l + size.w * (audio.currentTime / audio.duration)}px`, top: `${size.t}px`, height: `${size.h}px` });
  if (!audio.paused) requestAnimationFrame(movePlayhead);
}

async function drawCompare() {
  const models = state.summary.models.map((m) => m.name);
  const all = await Promise.all(models.map((m) => getPoints(m).catch(() => null)));
  const usable = models.filter((_, i) => all[i]);
  const common = usable.length ? Object.keys(state.points[usable[0]].labels).filter((k) => usable.every((m) => k in state.points[m].labels)) : [];
  if (!common.includes($('cmp-label').value)) fillLabels($('cmp-label'), common);
  $('cmp-annotated-wrap').hidden = !usable.some((m) => state.points[m].annotated.some((a) => !a));
  const grid = $('cmp-grid');
  if (grid.children.length !== usable.length) grid.replaceChildren(...usable.map((m) => el('section', { className: 'card' },
    el('h3', {}, titleOf(m), el('span', { className: 'hint', textContent: windowsOf(m) })), el('div', { className: 'plot', id: `cmp-${m}` }))));
  const onlyAnnotated = $('cmp-annotated').checked, label = $('cmp-label').value;
  const plots = usable.map((m) => $(`cmp-${m}`));
  const legend = () => drawLegend($('cmp-legend'), plots.flatMap(drawn), picks.cmp, async () => { for (const p of plots) await fadeOthers(p, picks.cmp); legend(); }, false);
  for (const m of usable) {
    const pts = state.points[m], plot = $(`cmp-${m}`), three = Array.isArray(pts.z);
    showPlot(plot.id);
    await Plotly.react(plot, mapTraces(pts, label, onlyAnnotated, three, picks.cmp, usable.map((m) => state.points[m])), { ...mapLayout(three, dragOf('cmp-drag')), uirevision: m }, plotConfig({ scrollZoom: true }));
    plot.removeAllListeners?.('plotly_selected');
    plot.on('plotly_selected', (ev) => {
      const chosen = new Set((ev?.points ?? []).map((p) => `${p.text.split('<br>')[0]}|${p.text.split('<br>')[1]}`));
      for (const other of plots.filter((o) => o !== plot)) {
        Plotly.restyle(other, { selectedpoints: other.data.map((t) => (chosen.size ? t.text.map((txt, i) => (overlaps(txt, chosen) ? i : -1)).filter((i) => i >= 0) : null)) });
      }
    });
  }
  legend();
}
// Windows of two models differ in length (5 s and 3 s), so "the same sound" means the same recording and overlapping times
function overlaps(text, chosen) {
  const [file, span] = text.split('<br>');
  const [a, b] = span.replace(' s', '').split('–').map(Number);
  for (const key of chosen) {
    const [f, s] = key.split('|');
    if (f !== file) continue;
    const [c, d] = s.replace(' s', '').split('–').map(Number);
    if (a < d && c < b) return true;
  }
  return false;
}

const GROUPERS = {
  file: (t, f) => f.replaceAll('\\', '/'),
  hour: (t) => `${t.slice(11, 13)} h`,
  day: (t) => t.slice(0, 10),
  month: (t) => t.slice(0, 7),
  week: (t) => { const d = new Date(`${t.slice(0, 10)}T00:00:00Z`); const day = (d.getUTCDay() + 6) % 7; d.setUTCDate(d.getUTCDate() - day + 3); const first = new Date(Date.UTC(d.getUTCFullYear(), 0, 4));
    return `${d.getUTCFullYear()}-W${String(1 + Math.round(((d - first) / 864e5 - 3 + ((first.getUTCDay() + 6) % 7)) / 7)).padStart(2, '0')}`; },
};
// The scores of the built-in classifier (as bacpipe saved them) or of the trained linear probe, per model
const predictions = {};
const getPredictions = async (model, source) => {
  const key = `${model}|${source}`;
  predictions[key] ??= await call(source === 'probe' ? 'probePredictions' : 'predictions', { model });
  return predictions[key];
};
let shownPredictions = '';

async function drawPredictions() {
  const model = $('pr-model').value;
  if (!model) {
    clearPlot('pr-plot');
    $('pr-note').textContent = 'No model of this run has predictions. Switch on "Run the built-in classifier" under Advanced settings, or tick probing with annotations, and run again.';
    return;
  }
  const info = state.summary.models.find((m) => m.name === model) ?? {};
  const source = $('pr-source');
  source.querySelector('[value="builtin"]').disabled = !info.has_predictions;
  source.querySelector('[value="probe"]').disabled = !info.has_probe;
  if (source.selectedOptions[0]?.disabled) source.value = info.has_predictions ? 'builtin' : 'probe';
  const view = $('pr-view').value;
  for (const node of document.querySelectorAll('.pr-species-only')) node.hidden = view !== 'species';
  for (const node of document.querySelectorAll('.pr-activity-only')) node.hidden = view !== 'activity';
  if (!info.has_predictions && !info.has_probe) {
    clearPlot('pr-plot');
    $('pr-note').textContent = 'No predictions for this model. Switch on "Run the built-in classifier" under Advanced settings, or tick probing with annotations, and run again.';
    return;
  }
  let p;
  try { p = await getPredictions(model, source.value); } catch (e) { clearPlot('pr-plot'); $('pr-note').textContent = `The predictions could not be read: ${e.message}`; return; }
  if (!p || !p.bin.length) { clearPlot('pr-plot'); $('pr-note').textContent = source.value === 'probe' ? 'The linear probe scored no window above 0.01.' : 'No species scored above the threshold in any window.'; return; }
  const key = `${model}|${source.value}`;
  if (shownPredictions !== key) { shownPredictions = key; $('pr-threshold').value = p.default ?? p.threshold; }
  if (!$('pr-threshold').value || Number($('pr-threshold').value) < p.threshold) $('pr-threshold').value = p.default ?? p.threshold;
  $('pr-threshold').min = p.threshold;
  const threshold = Number($('pr-threshold').value);
  const who = source.value === 'probe' ? 'the linear probe trained on your annotations' : "the model's own classifier";
  if (view === 'activity') { drawActivity(p, threshold, who); return; }
  const group = GROUPERS[$('pr-by').value];
  const groups = labelOrder(p.time.map((t, i) => group(t, p.file[i])));
  const col = new Map(groups.map((g, i) => [g, i]));
  const counts = new Map();
  for (let i = 0; i < p.bin.length; i++) {
    if (p.score[i] < threshold) continue;
    const row = counts.get(p.class[i]) ?? counts.set(p.class[i], new Float64Array(groups.length)).get(p.class[i]);
    row[col.get(group(p.time[p.bin[i]], p.file[p.bin[i]]))] += 1;
  }
  const top = [...counts.entries()].map(([c, row]) => [c, row, row.reduce((a, b) => a + b, 0)]).sort((a, b) => b[2] - a[2]).slice(0, Number($('pr-top').value) || 25);
  // days are named as on a calendar, with the year where it starts
  const names = $('pr-by').value !== 'day' ? groups : groups.map((g, i) => (/^\d{4}-\d{2}-\d{2}$/.test(g) ? `${new Date(`${g}T00:00Z`).toLocaleDateString('en', { month: 'short', day: 'numeric', timeZone: 'UTC' })}<br>${g.slice(0, 4) === groups[i - 1]?.slice(0, 4) ? ' ' : g.slice(0, 4)}` : g));
  drawGrid({ z: top.map(([, row]) => [...row].map((n) => n || null)), x: groups, names, y: top.map(([c, , total]) => `${p.species[c]} (${count(total)})`), unit: 'windows', scale: heat(),
    hover: (species, when, n) => `${species}<br>${when}: ${n} windows` });
  $('pr-note').textContent = source.value === 'probe'
    ? `Windows in which ${who} gave a class a score of ${threshold} or more, out of ${count(p.bins)} windows. The probe knows only your annotated classes, and it labels every window as one of them, so a high score in a window with none of them is a false alarm.`
    : `Windows in which ${who} gave a confidence score of ${threshold} or more, out of ${count(p.bins)} windows. bacpipe saved the scores above ${p.threshold}. A confidence score is not a probability, and a detection is not proof of presence.`;
}

// The ink, dark or light, that reads best on a colour of the scale
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const luminance = (c) => { const [r, g, b] = c.map((v) => (v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
function inkOn(colours, at) {
  const k = Math.max(1, colours.findIndex(([stop]) => at <= stop)), [[a, from], [b, to]] = [colours[k - 1], colours[k]].map(([stop, hex]) => [stop, rgb(hex)]);
  return luminance(from.map((v, i) => v + ((to[i] - v) * (at - a)) / (b - a))) > 0.179 ? '#000000' : '#ffffff';
}
// Counts in a grid, with the columns named at the top as in a table. Each cell holds its number where there is room
// for it, and a scale stands beside the grid where there is not.
function drawGrid({ z, x, y, names = x, unit, scale: colours, hover, title }) {
  showPlot('pr-plot');
  const letters = (list) => Math.max(...list.map((v) => String(v).split('<br>')[0].length)), wide = ($('pr-plot').clientWidth - 220) / x.length;
  const numbers = wide >= 34, upright = letters(names) * 7 < wide, long = letters(x), most = Math.max(1, ...z.flat());
  plotHeight('pr-plot', 24 * y.length + (upright ? 48 : 48 + Math.min(190, long * 5.2)) + (title ? 18 : 0));
  const layout = plotLayout({ margin: { l: 8, r: numbers ? 8 : 70, t: 8, b: 8 } });
  const every = Math.ceil(18 / wide), shown = x.map((_, i) => i).filter((i) => i % every === 0), plain = { showgrid: false, showline: false, ticks: '', automargin: true, fixedrange: true };
  Object.assign(layout.xaxis, plain, { side: 'top', range: [-0.5, x.length - 0.5], tickvals: shown, ticktext: shown.map((i) => (upright ? names : x)[i]), tickangle: upright ? 0 : -40, ...(title ? { title: { ...layout.xaxis.title, text: title, standoff: 6 } } : {}) });
  Object.assign(layout.yaxis, plain, { range: [y.length - 0.5, -0.5], tickvals: y.map((_, i) => i), ticktext: y, ticksuffix: '  ' });
  const cells = z.flatMap((row, r) => row.map((n, c) => [c, r, n])).filter(([, , n]) => n != null);
  return Plotly.react('pr-plot', [{ type: 'heatmap', z, zmin: 0, zmax: most, colorscale: colours, xgap: 2, ygap: 2, hoverongaps: false, showscale: !numbers, text: z.map((row, r) => row.map((n, c) => hover(y[r], x[c], n))), hovertemplate: '%{text}<extra></extra>',
    colorbar: { thickness: 10, title: { text: unit, font: { size: 12 } }, outlinewidth: 0, tickfont: { color: css('--muted') } } },
  ...(numbers ? [{ type: 'scatter', mode: 'text', hoverinfo: 'skip', x: cells.map(([a]) => a), y: cells.map(([, b]) => b), text: cells.map(([, , n]) => count(n)),
    textfont: { family: css('--mono'), size: 12, color: cells.map(([, , n]) => (n ? inkOn(colours, n / most) : css('--muted'))) } }] : [])], layout, plotConfig());
}

// bacpipe's presence heatmap (visualize_predictions.py): for one species, or all together, the windows above the
// threshold in each hour (columns) of each day, week or month (rows). An hour with no recording stays empty.
function drawActivity(p, threshold, who) {
  const isDated = (t) => /^\d{4}-\d{2}-\d{2}_\d{2}/.test(t);                // windows of files without a date are left out
  const dated = p.time.filter(isDated).length;
  if (dated < p.time.length / 2) {
    clearPlot('pr-plot');
    $('pr-note').textContent = 'The file names of these recordings hold no date and time (such as 20250615_045602), so there is no activity by hour to show. Use "species by time", grouped by recording.';
    return;
  }
  const totals = new Map();
  for (let i = 0; i < p.bin.length; i++) if (p.score[i] >= threshold) totals.set(p.class[i], (totals.get(p.class[i]) ?? 0) + 1);
  const ranked = [...totals.entries()].sort((a, b) => b[1] - a[1]).slice(0, 300);
  const select = $('pr-species'), wanted = select.value;
  select.replaceChildren(el('option', { value: 'all', textContent: `all species (${ranked.reduce((s, [, n]) => s + n, 0)})` }),
    ...ranked.map(([c, n]) => el('option', { value: String(c), textContent: `${p.species[c]} (${n})` })));
  select.value = [...select.options].some((o) => o.value === wanted) ? wanted : (ranked.length ? String(ranked[0][0]) : 'all');
  const species = select.value === 'all' ? null : Number(select.value);
  const rowOf = { day: (t) => t.slice(0, 10), week: GROUPERS.week, month: (t) => t.slice(0, 7) }[$('pr-rows').value];
  const rows = labelOrder(p.time.filter(isDated).map(rowOf));
  const at = new Map(rows.map((r, i) => [r, i]));
  const grid = rows.map(() => new Array(24).fill(null));
  for (const t of p.time) if (isDated(t)) grid[at.get(rowOf(t))][Number(t.slice(11, 13))] ??= 0;
  for (let i = 0; i < p.bin.length; i++) {
    if (p.score[i] < threshold || (species !== null && p.class[i] !== species)) continue;
    const t = p.time[p.bin[i]];
    if (isDated(t)) grid[at.get(rowOf(t))][Number(t.slice(11, 13))] += 1;
  }
  const hours = Array.from({ length: 24 }, (_, h) => h);
  const name = species === null ? 'all species' : p.species[species], unit = species === null ? 'detections' : 'windows';
  // 0, sound without a detection, has a grey of its own, so that it is neither nothing recorded nor a few detections
  drawGrid({ z: grid, x: hours, y: rows, unit, scale: [[0, css('--line')], [0.0001, css('--heat-low')], [0.5, css('--heat-mid')], [1, css('--heat-high')]], title: 'hour of day',
    hover: (when, hour, n) => `${name}<br>${when}, ${hour} h: ${n} ${unit}` });
  $('pr-note').textContent = `${species === null ? 'Detections of all species together (a window with two species counts twice)' : `Windows with ${name}`} at a score of ${threshold} or more from ${who}, in each hour of each ${$('pr-rows').value}. An empty cell means nothing was recorded then, and 0 means there was sound but no detection.${
    p.source === 'probe' ? ' The probe knows only your annotated classes and puts every window into one of them, so windows with none of them are counted too: compare with the built-in classifier, and listen.' : ''}`;
}

const colourOf = (model) => look(state.summary.models.findIndex((m) => m.name === model)).colour;      // a model keeps its colour in every chart
const modelKey = (model) => { const mark = el('span', { className: 'mark' }); mark.style.setProperty('--c', colourOf(model)); return el('span', {}, mark, titleOf(model)); };
const fixed = (v, digits = 3) => (v == null || !Number.isFinite(Number(v)) ? '–' : Number(v).toFixed(digits));

const short = (v) => v.toFixed(2).replace(/^-(0\.00)$/, '$1');
// Scores as bars, one row per label and one bar per model, each with its score at its end
function drawBars(id, labels, series, { ticks = [[0, '0'], [0.5, '0.5'], [1, '1']], hover }) {
  showPlot(id);
  $(id).previousElementSibling.replaceChildren(...(series.length > 1 ? series.map(({ model }) => modelKey(model)) : []));
  const row = 14 * series.length + 14, least = Math.min(0, ...series.flatMap((s) => s.values.filter((v) => v != null)));
  plotHeight(id, row * labels.length + 38);
  // a score under zero is written on the left of its bar, so the axis starts early enough for it
  const wide = Math.max(160, $(id).clientWidth - 24 - 7.2 * Math.max(...labels.map((l) => l.length))), end = 1.05 + 40 / wide, start = least < 0 ? least - (44 / wide) * end : 0;
  const layout = plotLayout({ barmode: 'group', bargap: 14 / row, bargroupgap: 0.15, margin: { l: 8, r: 8, t: 4, b: 28 } });
  Object.assign(layout.xaxis, { range: [start, end], tickvals: ticks.map(([v]) => v), ticktext: ticks.map(([, name]) => name), fixedrange: true });
  Object.assign(layout.yaxis, { type: 'category', autorange: 'reversed', showgrid: false, showline: false, ticks: '', automargin: true, fixedrange: true, ticksuffix: '  ', tickfont: { color: css('--text'), size: 13 } });
  return Plotly.react(id, series.map(({ model, values, customdata }) => ({ type: 'bar', orientation: 'h', name: titleOf(model), y: labels, x: values, customdata, marker: { color: colourOf(model) },
    text: values.map((v) => (v == null ? '' : short(v))), textposition: 'outside', textangle: 0, cliponaxis: false, textfont: { family: css('--mono'), size: 12, color: css('--muted') }, hovertemplate: `${hover}<extra>%{fullData.name}</extra>` })),
  layout, plotConfig({ displayModeBar: false }));
}

// More numbers in a small table, with a column for each model
const figures = (models, rows) => el('div', { className: 'scroll-x' }, el('table', { className: 'figures' }, el('thead', {}, el('tr', {}, el('td'), models.map((m) => el('th', { scope: 'col', textContent: titleOf(m.name) })))),
  el('tbody', {}, rows.map(([name, of]) => el('tr', {}, el('th', { scope: 'row', textContent: name }), models.map((m) => el('td', { textContent: of(m) })))))));

// The answer first: one score of each test, for the models side by side
function drawBoard() {
  const models = state.summary.models, main = state.summary.label_column ?? 'species', one = (m) => m.benchmark?.shared?.length === 1;
  const rows = [
    ['Clusters', `match with your ${nice(main)} labels (AMI)`, (m) => m.clustering?.AMI?.[`${main}-kmeans`]],
    ['Linear probe', 'macro accuracy', (m) => m.probing?.linear?.overall?.macro_accuracy],
    ['kNN probe', 'macro accuracy', (m) => m.probing?.knn?.overall?.macro_accuracy],
    ['Built-in classifier', 'macro F1', (m) => m.benchmark?.report?.['macro avg']?.['f1-score']],
    ['Built-in classifier', 'mean average precision', (m) => (one(m) ? 'needs two species' : m.benchmark?.map)],       // 1 by construction with one species
  ].map(([test, score, of]) => [test, score, models.map(of)]).filter(([, , values]) => values.some((v) => v != null));
  $('ev-board-card').hidden = !rows.length;
  const cell = (v, m) => {
    if (typeof v !== 'number') return el('td', { className: 'hint', textContent: v ?? 'not run' });
    const meter = el('span', { className: 'meter' });
    meter.style.setProperty('--c', colourOf(m.name)); meter.style.setProperty('--v', Math.min(1, Math.max(0, v)));
    return el('td', {}, el('span', { className: 'score' }, fixed(v, 2), meter));
  };
  $('ev-board').tHead.replaceChildren(el('tr', {}, el('th', { textContent: 'From 0 to 1, higher is better' }), models.map((m) => el('th', { scope: 'col' }, el('span', { className: 'keys' }, modelKey(m.name))))));
  $('ev-board').tBodies[0].replaceChildren(...rows.map(([test, score, values]) => el('tr', {}, el('th', { scope: 'row' }, `${test} `, el('span', { textContent: score })), values.map((v, i) => cell(v, models[i])))));
}

function drawEvaluation() {
  drawBoard();
  drawBenchmark();
  const models = state.summary.models;
  const withClust = models.filter((m) => m.clustering);
  $('ev-groups').closest('.toolbar').hidden = !withClust.length;
  if (!withClust.length) { clearPlot('ev-clust-plot'); $('ev-clust-note').textContent = 'No clustering yet. Tick "clustering" under Run settings, and run.'; }
  else {
    // bacpipe's keys are "<grouping>-<label>": the k-means clusters against each label ("kmeans-time_of_day"), and
    // each annotated label against the others ("species-time_of_day"). k-means against an annotated label is stored
    // as "<label>-kmeans". "_no_noise" marks the scores on the annotated windows only.
    const metric = $('ev-metric').value, noise = $('ev-annotated').checked ? '_no_noise' : '';
    const keys = withClust.flatMap((m) => Object.keys(m.clustering[metric] ?? {}));
    const split = (k) => [k.slice(0, k.indexOf('-')).replace(/_no_noise$/, ''), k.slice(k.indexOf('-') + 1)];
    const annotated = new Set(keys.filter((k) => k.endsWith('-kmeans')).map((k) => split(k)[0]));
    const mainLabel = state.summary.label_column ?? 'species';
    const byAnnotations = annotated.has(mainLabel);
    const groupsBox = $('ev-groups');
    groupsBox.querySelector('[value="annotations"]').disabled = !byAnnotations;
    groupsBox.querySelector('[value="annotations"]').textContent = `your annotations (${nice(mainLabel)})`;
    if (!byAnnotations) groupsBox.value = 'kmeans';
    const groups = groupsBox.value;
    let labels, scoreOf;
    if (groups === 'annotations') {
      labels = [...new Set(keys.map(split).filter(([g, l]) => g === mainLabel && !['start', 'end', 'kmeans', mainLabel].includes(l)).map(([, l]) => l))];
      scoreOf = (scores, label) => scores[`${mainLabel}${noise}-${label}`];
    } else {
      labels = [...new Set(keys.flatMap((k) => {
        const [group, label] = split(k);
        return group === 'kmeans' ? [label] : label === 'kmeans' ? [group] : [];
      }))].filter((l) => !['start', 'end', 'kmeans'].includes(l));
      labels.sort((a, b) => Number(annotated.has(b)) - Number(annotated.has(a)));
      scoreOf = (scores, label) => scores[`kmeans${noise}-${label}`] ?? scores[`${label}${noise}-kmeans`];
    }
    $('ev-annotated-wrap').hidden = annotated.size === 0;
    const what = groups === 'annotations' ? `your ${nice(mainLabel)} annotations` : 'k-means';
    drawBars('ev-clust-plot', labels.map((l) => (annotated.has(l) ? `${nice(l)} (yours)` : nice(l))), withClust.map((m) => ({ model: m.name, values: labels.map((l) => scoreOf(m.clustering[metric] ?? {}, l) ?? null) })),
      { ticks: [[0, '0, chance'], [0.5, '0.5'], [1, '1, the same']], hover: `${what} against %{y}: ${metric} %{x:.3f}` });
    $('ev-clust-note').textContent = groups === 'annotations'
      ? `How well your ${nice(mainLabel)} annotations go with each other label: a high bar means a class is tied to a site, an hour or a date, as the bacpipe paper describes. These scores do not depend on the model's embeddings, only on which windows each model's ground truth covers.`
      : `How well the k-means clusters of the embeddings match each label.${annotated.size ? ' A label of yours is the strongest test. Labels from file names and folders show what else the embeddings are organised by.' : ''} bacpipe does not seed k-means, so the scores change a little between runs.`;
  }
  const kind = $('ev-probe').value;
  const withProbe = models.filter((m) => m.probing?.[kind]);
  $('ev-probe').closest('.toolbar').hidden = !models.some((m) => m.probing?.linear || m.probing?.knn);
  if (!withProbe.length) { clearPlot('ev-probe-plot'); $('ev-probe-note').textContent = 'No probing yet. It needs an annotations.csv file in the recordings folder, and "probing" ticked under Run settings.'; return; }
  const classes = [...new Set(withProbe.flatMap((m) => Object.keys(m.probing[kind].per_class_accuracy ?? {})))];
  drawBars('ev-probe-plot', classes, withProbe.map((m) => ({ model: m.name, values: classes.map((c) => m.probing[kind].per_class_accuracy?.[c] ?? null), customdata: classes.map((c) => m.probing[kind].items_per_class?.[c] ?? 0) })),
    { hover: '%{y}: accuracy %{x:.2f} on %{customdata} test windows' });
  const NAMES = { macro_accuracy: 'macro accuracy', micro_accuracy: 'micro accuracy', auc: 'AUC', macro_f1: 'macro F1', micro_f1: 'micro F1' };
  const scores = [...new Set(withProbe.flatMap((m) => Object.keys(m.probing[kind].overall ?? {})))];
  $('ev-probe-note').replaceChildren(figures(withProbe, [...scores.map((s) => [NAMES[s] ?? nice(s), (m) => fixed(m.probing[kind].overall?.[s])]),
    ['test windows', (m) => count(Object.values(m.probing[kind].items_per_class ?? {}).reduce((a, b) => a + b, 0))]]),
  el('p', { textContent: 'The bars show the accuracy for each class. With few test windows these numbers are noisy. Windows from one recording are in both the training and the test part, which flatters the scores.' }));
}

// The benchmark of each model's own classifier against the annotations (bacpipe's benchmark(), run by EMBERIZA).
// The species are named by your labels, so that the two models, which name species differently, line up.
function drawBenchmark() {
  const models = state.summary.models;
  const done = models.filter((m) => m.benchmark?.report);
  const canRun = Boolean(state.summary.annotations) && models.some((m) => m.has_predictions);
  $('bench-run').disabled = !canRun || state.busy;
  $('bench-run').textContent = models.some((m) => m.benchmark) ? 'Run it again' : 'Run the benchmark';
  $('bench-run').title = canRun ? '' : !state.summary.annotations ? 'Choose the recordings with their annotations.csv again (step 1)' : 'The built-in classifier did not run';
  $('bench-names').hidden = !models.some((m) => m.benchmark?.names);
  const notes = [];
  for (const m of models.filter((x) => x.benchmark?.error)) notes.push(el('p', { className: 'warn', textContent: `${titleOf(m.name)}: ${m.benchmark.error}` }));
  $('bench-metric').closest('label').hidden = !done.length;
  if (!done.length) {
    clearPlot('bench-plot');
    notes.push(el('p', { textContent: !state.summary.annotations && !models.some((m) => m.benchmark)
      ? 'The benchmark needs your annotations.csv. Choose the recordings with it in step 1, then run, or press Run the benchmark after choosing them.'
      : 'Not run yet. Tick "Benchmark the classifier" before a run, or press Run the benchmark.' }));
    $('bench-note').replaceChildren(...notes);
    return;
  }
  const metric = $('bench-metric').value;
  // your label -> the class of each model it was scored as
  const classOf = (m, label) => m.benchmark.renamed?.[label] ?? label;
  const labels = [...new Set(done.flatMap((m) => (m.benchmark.names ?? []).map((r) => r.label).filter((l) => m.benchmark.report[classOf(m, l)])))].sort();
  const value = (m, label) => {
    const cls = classOf(m, label), row = m.benchmark.report[cls];
    if (!row) return null;
    return metric === 'ap' ? m.benchmark.average_precision?.[cls] ?? null : row[metric];
  };
  drawBars('bench-plot', labels, done.map((m) => ({ model: m.name, values: labels.map((l) => value(m, l)),
    customdata: labels.map((l) => [classOf(m, l), m.benchmark.report[classOf(m, l)]?.support ?? 0, m.benchmark.detections?.[classOf(m, l)] ?? 0]) })),
  { hover: '%{y}<br>as %{customdata[0]}<br>%{x:.3f} · %{customdata[1]} annotated windows, %{customdata[2]} detected' });
  notes.push(figures(done, [['micro F1', (m) => fixed(m.benchmark.report['micro avg']?.['f1-score'])], ['macro F1', (m) => fixed(m.benchmark.report['macro avg']?.['f1-score'])], ['mAP', (m) => fixed(m.benchmark.map)],
    ['annotated windows', (m) => `${count(m.benchmark.annotated_windows)} of ${count(m.benchmark.windows)}`], ['scores above', (m) => String(m.benchmark.threshold)]]));
  for (const m of done) {
    const b = m.benchmark, title = titleOf(m.name);
    if (b.shared?.length === 1) notes.push(el('p', { className: 'warn', textContent: `${title} was scored on one species only, ${b.shared[0]}. Every window bacpipe scores then holds it, so precision and average precision are 1 by construction. Only the recall says something here.` }));
    if (b.undetected?.length) notes.push(el('p', { textContent: `${title} never detected ${b.undetected.map((u) => `${u.label}${u.class !== u.label ? ` (${u.class})` : ''}, ${u.windows} annotated window${u.windows === 1 ? '' : 's'}`).join(' · ')}. bacpipe leaves such species out of its report instead of counting them as missed. Lowering "Keep confidence scores above" and running again keeps more of the classifier's scores.` }));
    if (b.not_a_class?.length) notes.push(el('p', { className: 'warn', textContent: `Not a class of ${title}: ${b.not_a_class.map((u) => u.label).join(', ')}. See Species names.` }));
  }
  if (done.some((m) => m.benchmark.aligned)) notes.push(el('p', { textContent: "Some recordings have no annotation. bacpipe's own benchmark stops on such a dataset. EMBERIZA put each annotation on its window, and the result is the one bacpipe would give." }));
  $('bench-note').replaceChildren(...notes);
}

// bacpipe's folders as they are on disk. What a folder holds is listed when it is opened, as there can be thousands of files
const FOLDERS = { embeddings: 'the numbers of every window, one file per recording', dim_reduced_embeddings: 'the maps', evaluations: 'labels, predictions, clustering, probing and the benchmark', logs: 'the settings of each run' };
async function drawFiles() {
  const dataset = state.summary.dataset, files = await call('listing', { dataset });
  $('files-note').textContent = `${count(files.length)} files, ${fmtBytes(files.reduce((s, f) => s + f.bytes, 0))}, in bacpipe's layout: bacpipe_results/${dataset}/. bacpipe can open this folder with already_computed: True.`;
  const folder = () => ({ folders: new Map(), files: [], bytes: 0, n: 0 }), root = folder();
  for (const { path, bytes } of files) {
    const parts = path.split('/'), name = parts.pop();
    let at = root;
    for (const part of parts) {
      if (!at.folders.has(part)) at.folders.set(part, folder());
      at = at.folders.get(part);
      at.bytes += bytes; at.n += 1;
    }
    at.files.push({ name, bytes });
  }
  const list = (at, top) => [...[...at.folders].map(([name, inner]) => {
    while (!inner.files.length && inner.folders.size === 1) { const [[next, deeper]] = inner.folders; name += `/${next}`; inner = deeper; }      // a folder with only a folder in it
    const box = el('div'), about = top ? FOLDERS[name.split('/')[0]] : null;
    const details = el('details', {}, el('summary', {}, `${name}/`, about ? el('span', { className: 'about-folder', textContent: about }) : null,
      el('span', { className: 'size', textContent: `${count(inner.n)} file${inner.n === 1 ? '' : 's'}, ${fmtBytes(inner.bytes)}` })), box);
    details.ontoggle = () => { if (details.open && !box.children.length) box.append(...list(inner)); };
    return details;
  }), ...at.files.map(({ name, bytes }) => el('div', { className: 'leaf' }, el('span', { className: 'name', textContent: name }), el('span', { className: 'size', textContent: fmtBytes(bytes) })))];
  $('files-tree').replaceChildren(...list(root, true));
}

const drawers = { explore: drawExplore, compare: drawCompare, predictions: drawPredictions, evaluation: drawEvaluation, files: drawFiles, log: () => {}, about: () => {}, glossary: () => {} };
const STANDALONE = new Set(['about', 'glossary']);            // panels that open before there are results
let currentTab = 'explore', returnTab = 'explore';
function showTab(name) {
  currentTab = name;
  if (!STANDALONE.has(name)) returnTab = name;
  for (const tab of document.querySelectorAll('.tabs [role="tab"]')) { tab.setAttribute('aria-selected', String(tab.dataset.tab === name)); tab.tabIndex = tab.dataset.tab === returnTab ? 0 : -1; }
  for (const panel of document.querySelectorAll('.panel')) panel.hidden = panel.id !== `panel-${name}`;
  for (const id of STANDALONE) { if (id === name) $(`${id}-link`).setAttribute('aria-current', 'page'); else $(`${id}-link`).removeAttribute('aria-current'); }
  $('welcome').hidden = Boolean(state.summary) || STANDALONE.has(name);
  if (!$('welcome').hidden) restart();
  const draw = drawers[name];
  if (draw && (state.summary || STANDALONE.has(name))) Promise.resolve().then(draw).catch((e) => showAlert(`Could not draw this: ${e.message}`));
}
function redrawAll() {
  const spec = $('seg-spec');
  if (spec?.data) {                  // the selected window keeps its spectrogram: only the theme's colours change
    const old = spec.layout, layout = plotLayout({ margin: old.margin });
    for (const axis of ['xaxis', 'yaxis']) Object.assign(layout[axis], { title: { text: old[axis].title?.text, standoff: 6 }, fixedrange: true });
    Plotly.react(spec, spec.data, layout, plotConfig({ displayModeBar: false }));
  }
  for (const id of ['ex-plot', 'pr-plot', 'ev-clust-plot', 'ev-probe-plot', 'bench-plot']) if ($(id)?.data) { $(id).querySelector('canvas.fly')?.remove(); Plotly.purge(id); }
  $('cmp-grid').replaceChildren();
  showTab(currentTab);
}

function updateAnew() {
  $('start-anew').hidden = !(state.summary || state.files.length || state.annotations);
  $('start-anew').disabled = state.busy;
}

// Start anew: close the results, forget the recordings, and optionally delete every saved result
async function startAnew(deleteSaved) {
  if (state.busy) return;
  try {
    await call('clear');
    if (deleteSaved) state.existing = await call('removeAll');
  } catch (e) { showAlert(`Not everything could be cleared: ${e.message}`); }
  Object.assign(state, { summary: null, files: [], dataset: null, points: {}, annotations: null, selection: new Set(), flown: new Set(), chosen: null });
  for (const k of Object.keys(predictions)) delete predictions[k];
  shownPredictions = '';
  store.set('last', null);
  for (const id of ['ex-plot', 'seg-spec', 'pr-plot', 'ev-clust-plot', 'ev-probe-plot', 'bench-plot']) if ($(id)?.data) Plotly.purge(id);
  const audio = $('seg-audio');
  if (audio.src) { URL.revokeObjectURL(audio.src); audio.removeAttribute('src'); }
  $('seg').hidden = true; $('seg-empty').hidden = false; $('seg-facts').replaceChildren();
  $('cmp-grid').replaceChildren(); $('stats').replaceChildren(); $('failed').hidden = true; $('log').replaceChildren();
  $('ex-label').replaceChildren(); $('cmp-label').replaceChildren();
  $('recordings-facts').hidden = true; $('annotations-note').hidden = true;
  $('drop').querySelector('.drop-title').textContent = 'Drop a folder of recordings';
  $('folder-input').value = ''; $('files-input').value = '';
  $('results').hidden = true;
  foldForm();
  showAlert('');
  returnTab = 'explore';
  showTab('explore');
  renderSaved();
  updateRun();
  updateAnew();
}

function showResults(summary) {
  state.summary = summary;
  state.points = {};
  for (const k of Object.keys(predictions)) delete predictions[k];
  state.chosen = null;
  clearSelection();
  $('seg').hidden = true; $('seg-empty').hidden = false;
  $('seg-previous').disabled = true; $('seg-next').disabled = false;
  $('results').hidden = false;
  $('welcome').hidden = true;
  foldForm();
  $('stats').replaceChildren(el('strong', { textContent: summary.dataset }),
    el('span', { textContent: `${count(Math.max(...summary.models.map((m) => m.files)))} recordings, ${fmtTime(Math.max(...summary.models.map((m) => m.seconds)))}` }));
  state.flown = new Set();
  $('failed').hidden = !summary.failed.length;
  if (summary.failed.length) $('failed').replaceChildren(el('strong', { textContent: `${summary.failed.length} recording${summary.failed.length === 1 ? ' was' : 's were'} skipped: ` }),
    summary.failed.slice(0, 20).map((f) => `${f.file} (${f.reason})`).join(' · '));
  const names = summary.models.map((m) => m.name);
  fillSelect($('ex-model'), names, $('ex-model').value, titleOf);
  fillSelect($('pr-model'), names.filter((n) => { const m = summary.models.find((x) => x.name === n); return m.has_predictions || m.has_probe; }), $('pr-model').value, titleOf);
  $('ex-label').replaceChildren();
  $('cmp-label').replaceChildren();
  $('tab-compare').hidden = names.length < 2;
  shownPredictions = '';
  updateAnew();
  showTab(names.length < 2 && currentTab === 'compare' ? 'explore' : (STANDALONE.has(currentTab) ? 'explore' : currentTab));
}

// ---------------------------------------------------------------------------------------- wiring

const ask = (text, yes, no = 'Cancel') => new Promise((resolve) => {
  $('ask-text').textContent = text; $('ask-yes').textContent = yes; $('ask-no').textContent = no;
  $('ask').onclose = () => resolve($('ask').returnValue === 'yes');
  $('ask').showModal();
});

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  store.set('theme', theme);
  if (state.summary) redrawAll();
}

document.documentElement.dataset.theme = store.get('theme', 'dark');
const restart = embeddingField($('constellation'), () => !$('welcome').hidden);
$('theme').onclick = () => { applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'); restart(); };
// The tour points at the form too, so the form is shown while it lasts
const tour = () => { if (STANDALONE.has(currentTab)) showTab(returnTab); $('layout').classList.remove('folded'); startTour(undefined, foldForm); };
$('alert-close').onclick = () => showAlert('');
$('tour-start').onclick = tour;
$('tour-again').onclick = tour;
$('about-back').onclick = () => showTab(returnTab);
$('advanced').open = store.get('advanced-open', false);
$('advanced').ontoggle = () => store.set('advanced-open', $('advanced').open);
if (!tourSeen() && !location.hash.includes('notour')) setTimeout(() => { if (!document.querySelector('.tour')) tour(); }, 700);
for (const id of ['pick-folder', 'hero-pick', 'seg-choose']) $(id).onclick = () => $('folder-input').click();
$('pick-files').onclick = () => $('files-input').click();
$('folder-input').onchange = (e) => {
  setFiles(fromInput(e.target));
  if (!state.summary) toForm();
};
$('files-input').onchange = (e) => setFiles(fromInput(e.target));
// A folder can be dropped anywhere on the page
const holdsFiles = (e) => [...(e.dataTransfer?.types ?? [])].includes('Files');
addEventListener('dragenter', (e) => { if (holdsFiles(e) && !state.running) $('drop-anywhere').hidden = false; });
addEventListener('dragover', (e) => { if (holdsFiles(e)) e.preventDefault(); });
addEventListener('dragleave', (e) => { if (!e.relatedTarget) $('drop-anywhere').hidden = true; });
addEventListener('drop', async (e) => { if (!holdsFiles(e)) return; e.preventDefault(); $('drop-anywhere').hidden = true; setFiles(await readDropped(e.dataTransfer.items)); });
const toForm = () => { if ($('rail').offsetParent && $('rail').getBoundingClientRect().top > 0.7 * innerHeight) $('rail').scrollIntoView({ block: 'start' }); };      // in one column, the form is under the rest
$('rail-toggle').onclick = () => { store.set('form-open', $('layout').classList.contains('folded')); foldForm(); toForm(); };
$('run').onclick = () => { if ('Notification' in window && Notification.permission === 'default') Notification.requestPermission().catch(() => {}); runPipeline(); };
$('stop').onclick = () => { worker.postMessage({ do: 'stop' }); progress('Stopping after this batch'); };
$('reset-settings').onclick = async () => {
  if (!(await ask("Put every option back to bacpipe's defaults?", 'Reset', 'Keep mine'))) return;
  state.config = clone(state.defaults.config); state.settings = clone(state.defaults.settings); state.gpu = false; store.set('gpu', false); saveOptions();
};
$('export-settings').onclick = () => {
  const config = { ...state.config, models: state.chosenModels, audio_dir: state.dataset ?? '' };
  saveBlob(new Blob([`# EMBERIZA: bacpipe's config.yaml\n${toYaml(config)}\n\n# bacpipe's settings.yaml\n${toYaml(effectiveSettings())}\n`], { type: 'text/yaml' }), 'emberiza_bacpipe_options.yaml');
};
document.querySelector('.tabs').addEventListener('keydown', (e) => {               // the arrow keys go from tab to tab
  const tabs = [...e.currentTarget.children].filter((tab) => !tab.hidden), at = tabs.indexOf(document.activeElement);
  const to = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: tabs.length - 1 }[e.key];
  if (at < 0 || to === undefined) return;
  e.preventDefault();
  const tab = tabs[(to + tabs.length) % tabs.length];
  tab.click(); tab.focus();
});
for (const tab of document.querySelectorAll('[data-tab]')) tab.addEventListener('click', (e) => {
  e.preventDefault();
  if (tab.dataset.tab === 'glossary') { openGlossary(); return; }
  showTab(tab.dataset.tab);
  if (tab.dataset.tab === 'about') $('panel-about').scrollIntoView({ block: 'start' });
});
for (const button of document.querySelectorAll('[data-read]')) button.onclick = () => showReading(button.dataset.read);
renderGlossary();
$('glossary-filter').oninput = () => filterGlossary($('glossary-filter').value);
$('glossary-back').onclick = () => showTab(returnTab);
$('start-anew').onclick = () => { $('anew-delete').checked = false; $('anew-dialog').showModal(); };
$('anew-dialog').onclose = () => { if ($('anew-dialog').returnValue === 'yes') startAnew($('anew-delete').checked); };
$('ex-model').onchange = () => { clearSelection(); drawExplore(); };
$('ex-label').onchange = () => { store.set('label', $('ex-label').value); picks.ex.clear(); drawExplore(); };
$('ex-annotated').onchange = drawExplore;
$('cmp-label').onchange = () => { picks.cmp.clear(); drawCompare(); };
$('ex-drag').onchange = () => Plotly.relayout('ex-plot', { dragmode: dragOf('ex-drag') });
$('cmp-drag').onchange = () => { for (const plot of $('cmp-grid').querySelectorAll('.plot')) Plotly.relayout(plot, { dragmode: dragOf('cmp-drag') }); };
$('seg-previous').onclick = () => stepWindow(-1);
$('seg-next').onclick = () => stepWindow(1);
for (const what of ['play', 'pause', 'seeked', 'ended', 'emptied']) $('seg-audio').addEventListener(what, movePlayhead);
$('cmp-annotated').onchange = drawCompare;
for (const id of ['pr-model', 'pr-source', 'pr-view', 'pr-by', 'pr-threshold', 'pr-top', 'pr-species', 'pr-rows']) $(id).onchange = drawPredictions;
for (const id of ['ev-probe', 'ev-metric', 'ev-annotated', 'ev-groups']) $(id).onchange = drawEvaluation;
$('bench-metric').onchange = drawBenchmark;
$('bench-names').onclick = () => {
  const done = state.summary.models.filter((m) => m.benchmark?.names);
  const labels = [...new Set(done.flatMap((m) => m.benchmark.names.map((r) => r.label)))];
  const check = Object.fromEntries(done.map((m) => [m.name, labels.map((l) => m.benchmark.names.find((r) => r.label === l) ?? { label: l, class: null, suggestions: [] })]));
  showNames(check, null, 'How the benchmark matched each annotated label to a class of each classifier.');
};
$('bench-run').onclick = async () => {
  const names = state.summary.models.filter((m) => m.has_predictions).map((m) => m.name);
  try {
    const out = await busy('Benchmarking the classifiers', () => call('benchmark', { models: names, settings: effectiveSettings() }));
    state.summary = out.summary;
    const failed = Object.entries(out.errors ?? {}).filter(([, why]) => why);
    showAlert(failed.length ? `The benchmark could not run for ${failed.map(([m, why]) => `${state.models[m]?.title ?? m}: ${why}`).join('. ')}.` : '');
    drawEvaluation();
  } catch (e) { showAlert(`The benchmark could not run: ${e.message}`); }
};
$('ex-clear-selection').onclick = clearSelection;
$('ex-save-selection').onclick = async () => {
  const pts = await getPoints($('ex-model').value), label = $('ex-label').value;
  const rows = [...state.selection].sort((a, b) => a - b).map((i) => [pts.file[i].replaceAll('\\', '/'), pts.start[i], pts.end[i], pts.labels[label][i], pts.x[i], pts.y[i]].join(','));
  saveBlob(new Blob([`audiofilename,start,end,label:${label},x,y\n${rows.join('\n')}\n`], { type: 'text/csv' }), `selection_${$('ex-model').value}_${state.summary.dataset}.csv`);
};
$('download').onclick = async () => {
  const { dataset } = state.summary;                 // what is on screen, also when another folder has been chosen since
  try { const { blob } = await busy('Packing the results', () => call('download', { dataset })); saveBlob(blob, `bacpipe_results_${dataset}.zip`); } catch (e) { showAlert(`The ZIP could not be made: ${e.message}`); }
};
$('delete-results').onclick = async () => {
  const { dataset } = state.summary;
  if (!(await ask(`Delete the results of "${dataset}" stored in this browser? Files you downloaded are kept.`, 'Delete', 'Keep'))) return;
  state.existing = await call('remove', { dataset });
  state.summary = null; store.set('last', null);
  $('results').hidden = true; $('welcome').hidden = false; foldForm(); renderSaved(); restart(); updateAnew();
};
$('open-results').onclick = () => $('results-input').click();
$('results-input').onchange = async (e) => {
  const files = fromInput(e.target).filter(({ path }) => /\/(embeddings|dim_reduced_embeddings|evaluations)\//.test(`/${path}`));
  if (!files.length) { showAlert('That folder has no bacpipe results. Choose the folder of one dataset inside bacpipe_results: it holds "embeddings" and "evaluations".'); return; }
  const marker = files[0].path.split('/').findIndex((p) => ['embeddings', 'dim_reduced_embeddings', 'evaluations'].includes(p));
  const dataset = files[0].path.split('/')[marker - 1] ?? 'results';
  try {
    state.existing = await busy(`Copying ${dataset}`, () => call('importResults', { dataset, files: files.map(({ path, file }) => ({ path: path.split('/').slice(marker).join('/'), file })) }));
    renderSaved();
    await openSaved(dataset);
  } catch (err) { showAlert(`The results could not be opened: ${err.message}`); }
};
addEventListener('beforeunload', (e) => { if (state.busy) e.preventDefault(); });
updateRun();
