// The guided tour: everything but one part of the page is darkened, and a card next to that part says what it does
// and where it runs. It opens by itself on the first visit, and again from About or the start page.

const SEEN = 'emberiza.toured';

export const STEPS = [
  { title: 'Welcome to EMBERIZA',
    text: 'This short tour shows how a run works and where each part of it happens. It takes about a minute. Press Esc to leave it. You can take it again from About.' },
  { target: ['#engine'], title: 'The engine starts first',
    text: 'On the first visit this tab downloads Python and bacpipe, about 28 MB. Later visits start from the copy the browser keeps. The light turns green when the engine is ready.',
    where: 'In this browser tab' },
  { target: ['#card-recordings'], title: '1. Choose your recordings',
    text: 'Say first what you have. Analyse recordings cuts whole recordings into windows. Map my clips is for sounds that are already cut out, and gives each clip one point. Then choose the folder, or drop it anywhere on the page. A file annotations.csv in the top folder adds your own labels.',
    where: 'Read from this computer. Never uploaded.' },
  { target: ['#card-models'], title: '2. Pick a model',
    text: 'Perch 2.0 listens to 5 second windows and BirdNET+ V3.0 to 3 second windows. Each turns a window of sound into a list of numbers, its embedding. Tick both to compare them. With clips, each model says here which ones it fills up or averages.',
    where: 'Downloaded once, then run by your processor' },
  { target: ['#card-make'], title: '3. Check the run settings',
    text: 'The map method puts windows that sound alike close together. Clustering groups the embeddings and scores the groups. Probing tests how well the embeddings tell your annotated labels apart, so it needs annotations.',
    where: "bacpipe's own Python code, in this tab" },
  { target: ['#advanced'], title: 'Advanced settings',
    text: "Every other option of bacpipe, with bacpipe's defaults. A first run does not need them. The ? next to an option explains it." },
  { target: ['.run-bar'], title: '4. Run',
    text: 'Press Run bacpipe. A panel shows each stage of the run, with a button to stop it. Stop keeps what is done, and the next run carries on from there. Keep the tab open while it runs.',
    where: 'Everything is computed on this computer' },
  { target: ['#results:not([hidden])', '#welcome:not([hidden])', '.main'], title: 'Your results',
    text: 'The results open here, in tabs, and the form folds away to give them the room. Set up a run brings it back. Explore shows the map: click a point to hear it and see its spectrogram. You can also compare the models, see which species the model found, read the evaluation and download every file as one ZIP that bacpipe can open.',
    where: 'Kept in this browser until you delete them' },
  { target: ['#glossary-link', '#about-link'], title: 'Help: the Glossary and About',
    text: 'The Glossary explains how embeddings, maps, clustering, probing and the benchmark work, and every term the page uses. The ? buttons lead there too. About has a step by step guide, the credits and licences, and a button to take this tour again. Start anew, next to them, clears the page for a new analysis.' },
];

export function tourSeen() {
  try { return localStorage.getItem(SEEN) === 'true'; } catch { return true; }
}

const visible = (node) => node && node.getClientRects().length > 0 && getComputedStyle(node).visibility !== 'hidden';
const find = (selectors = []) => selectors.map((s) => document.querySelector(s)).find(visible) ?? null;

let active = null;

export function startTour(steps = STEPS, after) {
  if (active) return;
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const before = document.activeElement;
  const root = Object.assign(document.createElement('div'), { className: 'tour' });
  root.innerHTML = `
    <div class="tour-catch"></div>
    <div class="tour-hole"></div>
    <section class="tour-pop" role="dialog" aria-modal="true" aria-labelledby="tour-title" aria-describedby="tour-text">
      <p class="tour-count mono"></p>
      <h3 id="tour-title"></h3>
      <p id="tour-text"></p>
      <p class="tour-where"><span class="tour-where-dot" aria-hidden="true"></span><span></span></p>
      <div class="tour-dots" aria-hidden="true"></div>
      <div class="row spread tour-actions">
        <button type="button" class="link-button tour-skip">Skip the tour</button>
        <span class="row"><button type="button" class="button quiet-button tour-back">Back</button><button type="button" class="button primary tour-next">Next</button></span>
      </div>
    </section>`;
  document.body.append(root);
  const hole = root.querySelector('.tour-hole'), pop = root.querySelector('.tour-pop');
  const dots = root.querySelector('.tour-dots');
  dots.replaceChildren(...steps.map(() => document.createElement('span')));
  let index = 0, target = null, frame = 0;
  const watch = new ResizeObserver(() => place());     // a part can change size under the tour, when the engine is ready

  const place = () => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      const vw = innerWidth, vh = innerHeight, pad = 8, gap = 16;
      if (!target) {
        Object.assign(hole.style, { left: `${vw / 2}px`, top: `${vh / 2}px`, width: '0px', height: '0px' });
        hole.classList.add('none');
        const r = pop.getBoundingClientRect();
        Object.assign(pop.style, { left: `${Math.max(16, (vw - r.width) / 2)}px`, top: `${Math.max(16, (vh - r.height) / 2)}px` });
        return;
      }
      hole.classList.remove('none');
      const t = target.getBoundingClientRect();
      const box = { left: Math.max(4, t.left - pad), top: Math.max(4, t.top - pad), right: Math.min(vw - 4, t.right + pad), bottom: Math.min(vh - 4, t.bottom + pad) };
      Object.assign(hole.style, { left: `${box.left}px`, top: `${box.top}px`, width: `${box.right - box.left}px`, height: `${box.bottom - box.top}px` });
      const p = pop.getBoundingClientRect();
      const clampX = (x) => Math.min(vw - p.width - 16, Math.max(16, x));
      const clampY = (y) => Math.min(vh - p.height - 16, Math.max(16, y));
      let left, top;
      if (box.right + gap + p.width <= vw - 16) { left = box.right + gap; top = clampY(box.top); }
      else if (box.left - gap - p.width >= 16) { left = box.left - gap - p.width; top = clampY(box.top); }
      else if (box.bottom + gap + p.height <= vh - 16) { left = clampX(box.left); top = box.bottom + gap; }
      else if (box.top - gap - p.height >= 16) { left = clampX(box.left); top = box.top - gap - p.height; }
      else { left = clampX(vw - p.width - 16); top = clampY(vh - p.height - 16); }
      Object.assign(pop.style, { left: `${left}px`, top: `${top}px` });
    });
  };

  const show = (i) => {
    index = i;
    const step = steps[i];
    target = step.target ? find(step.target) : null;
    watch.disconnect();
    if (target) watch.observe(target);
    if (target) target.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: still ? 'auto' : 'smooth' });
    root.querySelector('.tour-count').textContent = `${i + 1} of ${steps.length}`;
    root.querySelector('#tour-title').textContent = step.title;
    root.querySelector('#tour-text').textContent = step.text;
    const where = root.querySelector('.tour-where');
    where.hidden = !step.where;
    where.lastElementChild.textContent = step.where ?? '';
    [...dots.children].forEach((d, k) => d.classList.toggle('on', k === i));
    root.querySelector('.tour-back').hidden = i === 0;
    root.querySelector('.tour-next').textContent = i === steps.length - 1 ? 'Done' : i === 0 ? 'Start' : 'Next';
    pop.classList.remove('enter');
    void pop.offsetWidth;                        // restart the card's entrance
    pop.classList.add('enter');
    place();
    setTimeout(place, still ? 0 : 380);          // again once a smooth scroll has settled
    root.querySelector('.tour-next').focus({ preventScroll: true });
  };

  const end = () => {
    try { localStorage.setItem(SEEN, 'true'); } catch { /* private window */ }
    watch.disconnect();
    removeEventListener('resize', place);
    removeEventListener('scroll', place, true);
    removeEventListener('keydown', keys, true);
    root.classList.add('leaving');
    setTimeout(() => root.remove(), still ? 0 : 220);
    active = null;
    after?.();
    before?.focus?.({ preventScroll: true });
  };
  const next = () => (index < steps.length - 1 ? show(index + 1) : end());
  const back = () => index > 0 && show(index - 1);

  function keys(e) {
    if (e.key === 'Escape') { e.preventDefault(); end(); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); next(); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); back(); }
    else if (e.key === 'Tab') {                  // the focus stays in the card
      const items = [...pop.querySelectorAll('button:not([hidden])')];
      const at = items.indexOf(document.activeElement);
      e.preventDefault();
      items[(at + (e.shiftKey ? -1 : 1) + items.length) % items.length].focus();
    }
  }

  root.querySelector('.tour-next').onclick = next;
  root.querySelector('.tour-back').onclick = back;
  root.querySelector('.tour-skip').onclick = end;
  addEventListener('resize', place);
  addEventListener('scroll', place, true);
  addEventListener('keydown', keys, true);
  active = { end };
  requestAnimationFrame(() => root.classList.add('on'));
  show(0);
}
