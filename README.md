# EMBERIZA

**E**mbedding **M**aps for **B**acpipe: **E**xplore **R**ecordings **I**n a **Z**ero-install **A**pp. *Emberiza* is the genus of the buntings.

EMBERIZA is a browser interface for [bacpipe](https://github.com/bioacoustic-ai/bacpipe), the bioacoustic pipeline by Kather, Haupert, Ghani and Stowell. It runs bacpipe's own code in a browser tab. It computes embeddings of your recordings with Perch 2.0 and BirdNET+ V3.0, then maps, clusters and probes them. It takes whole recordings, or clips you have already cut out. There is nothing to install and nothing is uploaded.

EMBERIZA is an independent project. It is not part of bacpipe and is not endorsed by its authors.

## Using it

Open **<https://calotriton.github.io/EMBERIZA/>** in Chrome, Edge or Firefox. The first visit downloads Python and its packages (about 28 MB). Each model downloads the first time it is used: Perch 2.0 is 413 MB and BirdNET+ V3.0 is 542 MB. The browser keeps them.

To run it from your own computer instead, start the local server with `python tools/serve.py` and open <http://127.0.0.1:8000/app/>. The local server reads the model files from `model/` (see Developing).

On the first visit a short tour points at each part of the page and says where it runs. It can be taken again from **About and guide**, which also has a step by step guide. The **Glossary** explains how embeddings, maps, clustering, probing and the benchmark work, and every term the page uses. Every **?** leads there too. **Start anew** clears the page for a new analysis, and can also delete the saved results.

In the page:

1. **Recordings.** Choose what you have. **Analyse recordings** is for whole recordings: they are cut into windows, and each model's own classifier names the species. **Map my clips** is for sounds you have already cut out (see [Map my clips](#map-my-clips)). Then drop a folder anywhere on the page, or choose it. The folder is the dataset and its sub-folders are kept. WAV, FLAC, OGG and MP3 are read. A file `annotations.csv` in the top folder is used as bacpipe uses it. As soon as it is chosen, the page shows its labels and how each species name matches the class names of each classifier (see Species names below).
2. **Models.** Tick Perch 2.0, BirdNET+ V3.0 or both. For clips, each model says what it will do with them.
3. **Run settings.** The method for the map (UMAP, t-SNE, PCA, sparse PCA or none) and the evaluation tasks (clustering, probing), from bacpipe's `config.yaml`, and the benchmark of the classifier, which bacpipe offers as the Python function `benchmark()`.
4. **Advanced settings** (optional, closed at first). The other options of `config.yaml` and every option of `settings.yaml`, in the same groups, with bacpipe's defaults. The **?** next to an option explains it. Options that cannot have an effect here are gathered in the last group, greyed, with the reason. Your choices are remembered, and can be saved as YAML.

Then press **Run bacpipe**. The progress panel shows the stage of the run: getting the model, embedding the sound, drawing the map and evaluating. A stopped run carries on where it stopped. If bacpipe's evaluation stops with an error, the embeddings and maps are still shown, with the error in plain words. The results open in tabs, and the form folds away to give them the room. **Set up a run**, above the results, brings it back.

- **Explore:** the map of one model's embeddings, coloured by any label bacpipe makes (time of day, date, folder, recording, the model's own classifier, your annotations, the clusters). Click a point to hear that window and see its spectrogram, and step to the window before or after it. Press labels in the legend to pick them out. Press **Select** to draw round several points and save them as a table.
- **Compare models:** the maps of both models side by side. A selection in one map is shown in the other.
- **Predictions:** what the model's own classifier found, by recording, hour, day, week or month, or the activity of one species by date and hour of day, as in bacpipe's dashboard. After probing, the trained linear probe can classify every window into your annotated classes and be shown the same way.
- **Evaluation:** the main scores of the models side by side. Then the clustering scores of the k-means clusters, or of your annotations, against each label, the accuracy of the probes per class, and the benchmark of each classifier against your annotations (precision, recall, F1, mAP).
- **Files:** the folders and files bacpipe wrote, and one ZIP of them.
- **Log:** bacpipe's own log.

Each tab has a **?** that says how to read it, after the bacpipe paper.

The results stay in the browser and open again on the next visit. The ZIP holds bacpipe's own folder layout, `bacpipe_results/<dataset>/`, so bacpipe can open it with `already_computed: True`. A results folder made by bacpipe on another computer opens in EMBERIZA the same way, with "Open a bacpipe results folder".

## Map my clips

This is for sounds you have already cut out, by hand or with a detector, for example to compare the individuals of one species. Each file gets one embedding and one point on the map, whatever its length. No species are predicted.

A model hears windows of one length: 5 s for Perch 2.0 and 3 s for BirdNET+ V3.0. So some clips have to be changed:

| A clip | What happens to it | Its numbers |
|---|---|---|
| shorter than the window | it is **filled up** by repeating it, or as chosen in "Fill a short window by" | the same as bacpipe's |
| as long as the window | nothing | the same as bacpipe's |
| longer than the window | it is cut into windows and gets the **average** of their embeddings. Each window counts by the seconds of the clip it holds | EMBERIZA's own |

What is left over after the last whole window is left out when it is shorter than 0.1 s.

The page tells you which clips are filled up or averaged: on each model before the run, above the map, and next to the clip you click. On its spectrogram the filled part is hatched and the windows are set apart. `clips.csv`, next to the embeddings, says it for every clip.

- **Folders:** the map is first coloured by folder. Put the clips of each bird, or of each site, in a folder of its own.
- **Evaluation:** clustering and probing work as for recordings. An annotation anywhere in a clip labels the clip. The benchmark needs the predictions, so it is not offered.
- **Results:** they are called `<folder>_clips`, so they never mix with those of whole recordings. To open them in bacpipe, the folder of the clips has to be called that too.

Groups on the map are not proof of individuals. Clips from the same recording share its background, and can group by it more than by the bird. The measurements are in [ADR 0015](docs/decisions/0015-one-embedding-for-each-clip.md).

## How it works

- **bacpipe itself runs.** `app/py/bacpipe/` holds bacpipe 1.3.5's files, copied unchanged from one commit. They run in [Pyodide](https://pyodide.org), which is Python compiled for the browser. `app/py/emberiza/engine.py` makes the calls `bacpipe.play()` makes, in the same order.
- **The networks run in ONNX Runtime Web.** Python in a browser cannot wait for the network, so the loop over recordings is cut in two. bacpipe prepares the audio windows of a recording. The page runs the network on them. bacpipe then carries on with the results. The model files are the ones bacpipe downloads, from bacpipe's own repository on Hugging Face, checked by their SHA-256.
- **Stand-ins replace what a browser cannot load.** PyTorch, librosa, audioread and tqdm are replaced by small modules in `app/py/shims/` that do what bacpipe needs from them. The audio one uses the libraries librosa itself calls, soundfile and soxr.
- **UMAP is a port.** umap-learn needs numba, which has no build for the browser. `app/py/emberiza/umap_port.py` follows umap-learn's source step by step. Its update loop also exists in JavaScript, for speed.
- **The page draws.** bacpipe's dashboard needs a Python server, so the page draws the plots itself from bacpipe's result files. bacpipe's picture files (PNG) are not made.

The decisions behind this are in [docs/decisions/](docs/decisions/).

## How close to bacpipe

Measured against bacpipe 1.3.5 on two sets of recordings: three one-minute recordings at 32 kHz, and bacpipe's own test data (seven recordings at 48 kHz, mono and stereo, in two folders, with annotations). The details are in [docs/research/0001-parity-with-bacpipe.md](docs/research/0001-parity-with-bacpipe.md).

| What | Compared with bacpipe |
|---|---|
| Audio windows fed to the models | identical, all 20 recording and model pairs |
| Embeddings, with ONNX Runtime on a processor | identical, all 20 files |
| Embeddings, in the browser | within 0.000005 |
| Clips no longer than a window (Map my clips) | the same windows and embeddings |
| Clips longer than a window | averages, which bacpipe does not make |
| `metadata.yml`, labels, ground truth, the split for probing | identical |
| BirdNET's predictions | identical outside the browser, within 0.000006 in it |
| Perch's predictions | within 0.000006 |
| kNN probe, and every clustering score without k-means | identical |
| Benchmark of the classifier (bacpipe's `benchmark()`) | identical report with the name matching switched off. With it, more species are scored (see Species names) |
| k-means and the linear probe | vary from run to run in bacpipe too, because bacpipe does not seed them |
| PCA map | the same method, scikit-learn's |
| UMAP map | the same neighbour graph, other positions (see below) |
| Picture files (PNG) | not made |

bacpipe's Raven tables write the confidence times the sample rate as "High Freq (Hz)". There the same small differences read as up to 0.2 Hz.

**UMAP maps are not the same picture as bacpipe's.** The port builds the graph umap-learn builds: the same edges, with weights within 0.00001. From the same start, its update loop ends at umap-learn's positions to the last bit. But the start is computed by SciPy's `eigsh`, and Pyodide has SciPy 1.18 where bacpipe's environment had 1.17. The graph's weights also differ in their last digits. umap-learn seeds each point's random numbers from the bits of its start position, so a start that differs in the last bit takes another path. The maps keep neighbours as well as bacpipe's: trustworthiness was within 0.018 of bacpipe's maps on both sets.

## Limits

- **Two models.** bacpipe's other 25 models need PyTorch or TensorFlow.
- **Memory.** A whole recording is read at once, as in bacpipe. Recordings of some hundreds of megabytes may not fit in a browser tab.
- **Speed.** On a laptop processor with 4 threads, Perch 2.0 embedded up to about 4.5 windows a second and BirdNET+ V3.0 up to about 4. Three minutes of sound took 33 s with both models at best, and up to 186 s with the laptop on battery.
- **The graphics card** (WebGPU) can be switched on in Advanced settings. It is experimental and was not validated.
- **No silhouette score.** The option is shown but stays off (see below).

## Species names and the benchmark

The benchmark compares a classifier with your annotations by name, so the names must be the classifier's. Perch 2.0 names its classes by scientific name and BirdNET+ V3.0 by English common name. bacpipe alone matches annotations in common names with BirdNET only, and annotations in scientific names with Perch 2.0 only.

EMBERIZA matches each label to a class of each model first: the exact name, the same name written differently, the same species under another name (scientific, common or eBird code, through the eBird taxonomy and BirdNET's label file shipped with bacpipe), a six or eight letter short code such as Embsch, and last bacpipe's own rule of a unique part of the name. A label that fits two classes is not matched, and the closest names are suggested. `annotations.csv` is never changed. Clustering and probing work with any labels.

The report keeps bacpipe's numbers, and says what bacpipe leaves out: species the model never detected, and labels that are not one of its classes. bacpipe's benchmark also stops when some recordings have no annotation. EMBERIZA places each annotation on its own window instead. The details are in [docs/decisions/0010-benchmark-and-species-names.md](docs/decisions/0010-benchmark-and-species-names.md).

## A bacpipe bug in the silhouette score

With clustering on and `evaluate_with_silhouette: True`, bacpipe 1.3.5 stops with "y should be a 1d array, got an array of shape () instead". `clustering_pipeline` passes its whole dictionary of clusterings to scikit-learn's `silhouette_score`, which expects one array of labels. bacpipe 1.3.6 has the same line. EMBERIZA shows the option greyed, with this reason, and always sends it as off.

## A bacpipe bug on Windows

With recordings in sub-folders, bacpipe 1.3.5 on Windows puts the "default classifier" label on the wrong windows. It sorts paths written with "\" and with "/" together, so the labels fall out of step with the windows. In bacpipe's own test data this moved the label for 28 of 37 Perch windows. EMBERIZA writes paths with "/", as on Linux, and its labels line up with the windows. The research note has the details.

## A bacpipe bug in the order of the labels

bacpipe 1.3.5 pairs labels with embeddings by position, from two lists that it sorts in different ways. When one name begins like another, as in `song.wav` and `song_2.wav`, or in the folders `bird` and `bird 2`, labels land on the wrong points. EMBERIZA sorts both lists by the name of the recording. bacpipe's files stay unchanged. The details are in [ADR 0015](docs/decisions/0015-one-embedding-for-each-clip.md).

Results made before this change, or by bacpipe itself, keep the old order. If your names are like those, run again with "Use a saved map" switched off and "Redo the evaluation" ticked. The sound is not embedded again.

## A bacpipe bug with the names of clips

bacpipe 1.3.5 reads the date of a recording from the last digits of its name. BirdNET names the clips it cuts out after the recording and the seconds where the clip starts and ends, as in `0.811_1_A_20240601_193002_2361.0s_2364.0s.wav`. In many of these names bacpipe takes the seconds for the date. It then stops with an error, or finds a year such as 1930. EMBERIZA reads the date and the time that stand together in the name. bacpipe's files stay unchanged.

## Developing

- **Environment:** `uv sync` makes `.venv` with the package versions Pyodide provides. No PyTorch is needed.
- **Tests:** `uv run pytest`. With `EMBERIZA_AUDIO` set to a folder of recordings, `tests/test_parity.py` also compares the engine with a bacpipe reference, and its benchmark with bacpipe's own.
- **A bacpipe reference:** `tools/bacpipe_reference.py <audio folder>`, run with bacpipe's own environment. It also downloads the model files into `model/`. `tests/tools/bacpipe_benchmark.py <audio folder>` then saves bacpipe's own benchmark reports.
- **The real page:** `tests/tools/browser_e2e.py <audio folder> <reference folder>` drives it in Edge and compares the ZIP with the reference. `--benchmark` ticks the benchmark.
- **Updating bacpipe:** `tools/vendor_bacpipe.py <clone of bacpipe> [commit]`, then `tools/make_manifest.py`, then the tests.
- **Versions in addresses:** the page loads its own files as `app.js?v=dev` and so on. When the site is published, the workflow runs `tools/stamp.py`, which turns "dev" into the commit, so that a browser cannot mix the files of two versions from its cache. A new file the page loads by address needs `?v=dev` too (`tests/test_stamps.py` checks it).
- **The page's code:** `app/app.js` collects the choices and draws the results, `app/options.js` holds every bacpipe option, `app/clips.js` what is done to clips and how the page says it, `app/glossary.js` the glossary and the help on reading results, `app/tour.js` is the first-visit tour and `app/motion.js` draws the moving pictures. Motion stops for visitors who ask for reduced motion. `app/py/emberiza/names.py` matches species names, `clips.py` holds the rule for clips, and `views.py` the benchmark and the probe's predictions.
- **The logo:** a male reed bunting in pixel art. Its pixels are text maps in `tools/make_logo.py`, which writes `app/icons/logo.svg` and `app/icons/favicon.svg`. The same tool writes the pixel name and the small marks of the buttons into `app/index.html`.
- **Colours:** every colour is a token at the top of `app/style.css`, once for the dark theme and once for the light one. The chart colours were chosen by measurement, so that colour-blind readers can tell them apart ([ADR 0014](docs/decisions/0014-pixels-and-room-for-the-map.md)), and `tests/test_colours.py` checks them.

## Credits

- **bacpipe** by Vincent S. Kather, Sylvain Haupert, Burooj Ghani and Dan Stowell, Apache 2.0. Kather et al. (2026), *Methods in Ecology and Evolution*, [doi:10.1111/2041-210X.70406](https://doi.org/10.1111/2041-210X.70406).
- **Perch 2.0** © Google, Apache 2.0. van Merriënboer et al. (2025), [arXiv:2508.04665](https://arxiv.org/abs/2508.04665). ONNX conversion by Justin Chu.
- **BirdNET+ V3.0 developer preview** by the BirdNET team, [doi:10.5281/zenodo.20703646](https://doi.org/10.5281/zenodo.20703646), CC BY-SA 4.0 with terms of use. Powered by BirdNET.
- **UMAP** after umap-learn by Leland McInnes and contributors, BSD 3-Clause. McInnes, Healy and Melville (2018), [arXiv:1802.03426](https://arxiv.org/abs/1802.03426).
- Built on Pyodide, ONNX Runtime Web, scikit-learn, SciPy, NumPy, pandas, libsndfile, soxr, Plotly.js, fflate and coi-serviceworker.

All licences are in [LICENSES.md](LICENSES.md).

## Citing

If you use EMBERIZA, cite it as given in [CITATION.cff](CITATION.cff) ("Cite this repository" on GitHub). The results are bacpipe's, so cite bacpipe and the models you ran too.

## Licence

EMBERIZA is released under the Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), the licence of bacpipe, whose files it includes. The models keep their own licences.
