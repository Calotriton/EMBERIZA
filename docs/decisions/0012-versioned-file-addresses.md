# 0012. Each published version loads its files under its own addresses
Status: Accepted
Date: 2026-12-01

## Context

After the update of 2026-12-01 was published, the owner found the glossary empty, its search dead, and a run ending with "The run stopped: drawers[name] is not a function".

The published files were right: a fresh browser showed all 60 terms. GitHub Pages sends every file with `Cache-Control: max-age=600`, so a browser may reuse a file for 10 minutes without asking again. The owner's browser had the new `index.html`, with its Glossary button and empty glossary panel, and the previous `app.js` and modules from its cache. The previous `app.js` has no glossary code. Once results existed, its `showTab` looked up a drawing function for "glossary" that it did not have. A run that finished with the glossary open failed there. Loading the current `index.html` with the previous commit's four scripts reproduced the empty glossary.

The page loads its own files under fixed names: the stylesheet, `app.js`, the modules it imports, the worker, and the worker's 68 Python files. Any of them can come from the cache of another version. The libraries from CDNs and the model files are not affected, because their addresses carry their versions.

## Options considered

1. **A version stamp in every address**, set when the site is published. The repository loads `app.js?v=dev`, `./options.js?v=dev` and so on, and the worker passes its own stamp on to the Python files. The Pages workflow replaces "dev" with the commit before it uploads the site.
   - Gains: a browser can only combine files of one version. Nothing to remember before a commit. The development server already sends `no-store`.
   - Loses: every update downloads the page's own files again, about 5 MB. The models are not affected.
2. **Content hashes written into the repository** by a tool run before each commit, as for the logo.
   - Loses: a forgotten run publishes the old stamps again.
3. **A service worker that fetches the page's files fresh.**
   - Loses: more code in the one part of the page that must stay simple, and the page already uses coi-serviceworker for cross-origin isolation.

## Decision

Option 1.
- `tools/stamp.py` replaces "?v=dev" in `index.html` and the page's JavaScript with "?v=<stamp>". `.github/workflows/pages.yml` runs it on its copy of `app/` with the first 10 characters of the commit, before uploading.
- `worker.js` reads the "v" of its own address and adds it to the manifest and to each Python file it fetches.
- `coi-serviceworker.min.js` keeps its address: it registers itself by that address, and it does not change.
- `tests/test_stamps.py` fails when a module is imported, or a worker started, without "?v=dev", and when the workflow does not stamp before it publishes.
- Two guards in `app.js`: a tab with no drawing function is skipped instead of throwing, and an error in showing finished results says that the results are saved instead of "The run stopped".

## Evidence

- A stamped copy of the site, run in Edge: the engine started, the glossary had its 60 terms, and all 76 of the page's own files were requested with the stamp, the 68 Python files included. No page errors.
- In development mode (`?v=dev`): all tests, and `tests/tools/browser_e2e.py` on bacpipe's test data with clustering, probing and the benchmark, with no page errors.
- The owner's case with the new code: a run that finished with the glossary open showed its results, with no alert.

## Consequences

- **Easier:** an update can no longer break a visitor's page for 10 minutes.
- **Harder:** a new file that the page loads by address needs "?v=dev" (the test says so).
- **Reversal:** remove the workflow step. The "?v=dev" addresses work without it.
