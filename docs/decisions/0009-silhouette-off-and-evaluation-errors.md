# 0009. The silhouette score stays off, and results are shown when bacpipe's evaluation fails
Status: Accepted
Date: 2026-12-01

## Context

The owner ran some recordings and got "The run stopped: y should be a 1d array, got an array of shape () instead."

That is scikit-learn's message when it gets one value where it expects a list. In bacpipe 1.3.5, `clustering_pipeline` ends with:

```python
if kwargs.get("evaluate_with_silhouette"):
    results = eval_with_silhouette(embeds, clusterings, results)
```

`clusterings` is a dictionary (`{"kmeans": labels, ...}`), and `eval_with_silhouette` hands it to `silhouette_score` as the labels. `np.asarray` of a dictionary has the shape `()`. So any run with clustering and "Also the silhouette score" on stops there, in bacpipe as in EMBERIZA. bacpipe 1.3.6 has the same line. The option is off in bacpipe's defaults, so the owner had switched it on.

While checking the fix, a run of three minutes of sound with clustering and no annotations stopped with "n_samples=37 should be >= n_clusters=42". Without annotations bacpipe asks k-means for 42 clusters, and Perch 2.0 made 37 windows. bacpipe does the same. The embeddings and the map were saved, but the page showed only the error.

## Options considered

For the silhouette score:
1. **Grey the option out, with the reason, and always send it as off.** This is how HDBSCAN is shown, which bacpipe 1.3.5 lists but does not run.
2. **Compute a silhouette score in EMBERIZA**, for example of the k-means clusters.
   - Loses: bacpipe does not say which labels it meant. A score bacpipe never made would be EMBERIZA's guess.
3. **Change bacpipe's file.**
   - Loses: `app/py/bacpipe/` is bacpipe's files, unchanged (ADR 0001, `tests/test_vendored.py`).

For a failed evaluation:
1. **Show the embeddings and maps, with the error in plain words.** The files on disk are what bacpipe wrote up to the error.
2. **Count the whole run as failed**, as before.
   - Loses: minutes of embedding the owner cannot see until they open the dataset from "Saved in this browser".

## Decision

- Option 1 for both.
- `options.js` gives the silhouette field `off` (the reason) and `force: false`. `effectiveSettings()` in `app.js` applies every `force` before a run, before opening saved results and in "Save as YAML". So a value stored from before cannot turn the option on again.
- `worker.js` catches an error in `engine.evaluate()`, logs it in full and returns it with the run. The page shows the results and a notice. `explain()` in `app.js` turns the two known errors into what to do: lower "Clusters" under Advanced settings, or run again without the silhouette score.

## Evidence

- In the project's environment, `silhouette_score(X, {"kmeans": labels})` raises exactly the owner's message.
- Driven in Edge: the silhouette option stored as on in the browser, clustering ticked, Perch 2.0 on three one-minute recordings. The first run, with bacpipe's 42 clusters, showed the map with the notice about the number of clusters. The second run, with Clusters set to 8, finished with the clustering scores and no error.
- `tests/tools/browser_e2e.py` with clustering and probing on bacpipe's test data, compared with bacpipe's own results.

## Consequences

- **Easier:** the owner's error cannot happen again, and a failed evaluation no longer hides finished embeddings.
- **Harder:** when bacpipe fixes the silhouette score, the `off` and `force` lines must be removed by hand.
- **Open:** the bug could be reported to bacpipe, if the owner wants.
