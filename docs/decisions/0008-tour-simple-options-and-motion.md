# 0008. A first-visit tour, a short form with advanced settings, and motion that shows the run
Status: Accepted
Date: 2026-12-01

## Context

The owner asked for four changes to the page after using it:

- About held a comparison with bacpipe ("How close to bacpipe"). The owner asked for a step by step guide to the site and all it can do in its place.
- A first-time visitor should get a tour that darkens everything but the part it explains, and says what runs where. About should be able to start it again.
- The welcome text read as filler. It should be simpler and clearer.
- The whole of `settings.yaml` was open on the left, with more than 50 options. The owner asked whether a simple run needs them all, or whether they could go under "Advanced settings".
- The analysis and the results should move, and the pixels on the start page should shine like an embedding or a cluster.

## Options considered

For the tour:
1. **A small tour written for this page** (`app/tour.js`, about 150 lines). A box with a very wide shadow darkens the page around the part being explained.
2. **A tour library** such as Shepherd or driver.js.
   - Loses: a new dependency to check and credit, for a feature this small.

For the options:
1. **Steps 1 to 3 hold what a first run needs**: the recordings, the models, the map method and the evaluation tasks. Everything else goes in one closed "Advanced settings" section. Options that cannot have an effect here are gathered in its last group.
2. **Keep every group open, as before.**
   - Loses: the simple run the owner asked for.

For the motion:
1. **Pictures that show what happens.** The start page shows points gathering into clusters, with a light running through one cluster at a time along the links between neighbours. The run shows the sound cut into windows that pass through the model and land on a map, then settle into clusters and are scored. A new map's points start as a line of sound and fly to their places.
2. **Generic effects only** (fades and spinners).
   - Loses: the link between the motion and what the page does.

## Decision

- **Tour:** option 1. It opens by itself on the first visit (`emberiza.toured` in the browser's storage), and again from "Take the tour" on the start page and "Take the tour again" in About. It has nine steps. Each card says where that part runs. Esc, the arrow keys and Tab work, and the focus stays in the card.
- **About:** "What runs here" and "How close to bacpipe" are replaced by a numbered guide in twelve steps and a table of what runs where. The comparison stays in the README and in `docs/research/0001-parity-with-bacpipe.md`. The header has an "About and guide" button, so About can be reached before there are results.
- **Welcome:** two sentences on what the page does, the three steps of a run, and one line saying that everything stays on this computer.
- **Options:** option 1. "Redo the evaluation" (`overwrite`) moves to Advanced settings. The option ids are unchanged, so `tests/test_vendored.py` still finds every bacpipe option.
- **Motion:** option 1, in `app/motion.js`. The points are drawn as squares on the device-pixel grid, like the logo. All of it stops for visitors who ask for reduced motion, as ADR 0005 says.

## Evidence

- Driven in Edge with Playwright: the tour on the first visit (all nine steps), on a phone-sized window (390 px wide, no sideways scrolling) and again from About. A run on three recordings with each stage of the run picture. The results with the fly-in, About, and the light theme. No page errors.
- `tests/tools/browser_e2e.py` sets `emberiza.toured` before it fills the form, and opens Advanced settings before it changes a setting there.

## Consequences

- **Easier:** a first run needs three choices. A visitor learns where each part runs before anything is downloaded.
- **Harder:** a new part of the page needs a step in the tour if it matters to a first run.
- **Reversal:** each change is in its own place: `tour.js`, `motion.js`, the `advanced` flag in `options.js`, and the About section of `index.html`.
