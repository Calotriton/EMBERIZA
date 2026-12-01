# 0011. The rest of the bacpipe paper in the page, a glossary, help on reading results, and Start anew
Status: Accepted
Date: 2026-12-01

## Context

The owner asked for:
- everything the bacpipe paper (Kather et al. 2026) describes to be in EMBERIZA;
- a glossary of every technical term, with how the statistics behind embeddings, clustering and probing work;
- a ? on the results and the evaluation that says how to read them, after the paper;
- a button to clear what is loaded on opening, to start anew;
- two texts removed: the note at the top of Advanced settings, and "(After bacpipe's own explanation.)" at the end of two help texts.

The paper was read in full and checked against the page. Besides the benchmark (ADR 0010), three of its features were missing:
- **Section 3.3:** the presence heatmap of the dashboard, dates by hour of day for one species chosen from a list, or for all.
- **Section 3.3:** a trained linear probe used as a classifier for the whole dataset, shown like the built-in classifier (its Figure 4c).
- **Sections 2.5 and 3.2:** the clustering scores of the annotations against the metadata labels, to see whether species are heard only at some sites, hours or dates. bacpipe computes them (`species-parent_directory` and similar), but the page showed only the k-means scores.

Everything else the paper describes was there already: the windows and embeddings, the standard folder layout, resuming, the metadata labels, the annotations with several label: columns, clustering against every label and against the annotated windows only, both probes, the map with zoom, pan, listening and a lasso to save a selection, side by side models, and results that move between computers.

## Options considered

For the paper's missing features:
1. **Use bacpipe's own functions** where they exist: `prepare_probe_inference` and `run_probe_inference` for the probe, and the results bacpipe already wrote for the clustering. Draw the presence heatmap in the page from bacpipe's predictions, with the dashboard's rules: a cell counts the windows above the threshold, and an hour without recording stays empty.
2. **Leave them to bacpipe's dashboard.**
   - Loses: they are in the paper, and the dashboard does not run in a browser.

For the glossary and the help:
1. **One file of texts** (`app/glossary.js`): six guides to how each part works, 60 terms, and the reading help of each result. Each ? links to its entries, and the glossary is a panel like About, open before there are results.
2. **Longer help texts only.**
   - Loses: the same terms explained many times, and nothing to look up.

For Start anew:
1. **A button in the header**, shown when something is loaded. It closes the results, forgets the chosen recordings and the last opened dataset, and keeps the settings. A box in its dialog also deletes every saved result. The model files are kept.
2. **Only the existing "Delete from this browser"** in Files.
   - Loses: it deletes, and it does not forget the recordings or stop the page from reopening the last dataset.

## Decision

Option 1 in each case.
- **Predictions:** "Classifier" chooses the built-in classifier or the linear probe (when probing saved one). "Show" chooses species by time, as before, or the activity of one species, with "Species" (or all) and "Rows" (days, weeks or months). The probe's scores are kept from 0.01, and the threshold starts at 0.5, bacpipe's default.
- **Clustering:** "Groups" chooses the k-means clusters or your annotations, against each other label.
- **Glossary:** in the header, in About and behind every ?, with a search box. Each option's ? links to its terms (`OPTION_TERMS` in `options.js`). The guides follow the paper's glossary and sections 2 and 3, bacpipe's code and scikit-learn's definitions.
- **Help on results:** a ? on Explore, Compare models, Predictions, Clustering, Probing, the benchmark and Files.
- **Start anew:** as option 1. While a run is going it is disabled.
- **The two texts are removed.** The old `HELP` texts are replaced by the reading help.
- **Start-up:** the page fetches its Python files with two retries, and the development server accepts 128 waiting connections instead of Python's 5. A start in Edge failed once with "Failed to fetch" while the processor was busy.

## Evidence

- Driven in Edge with `tests/tools/browser_e2e.py` on bacpipe's test data, with clustering, probing and the benchmark: the activity heatmap, the probe as a classifier, the annotations view of clustering, the benchmark card, the glossary and Start anew, with no page errors. The results compared with bacpipe's as before.
- In Edge: 66 glossary entries and 195 links between them and from the options, none broken. A ? link opens the glossary at its term.
- The probe's predictions line up with the window times: the embeddings come in the same order as bacpipe's labels, on both test sets.

## Consequences

- **Easier:** every feature of the paper can be tried in the page, and each result says how to read it.
- **Harder:** the glossary has to follow changes of bacpipe and of the page.
- **Reversal:** each part is in its own place: the Predictions and Evaluation code in `app.js`, `probe_predictions` in `views.py`, the texts in `glossary.js`, and `startAnew` with the worker's `clear` and `removeAll`.
