# 0010. The benchmark runs in the page, with the species names matched first
Status: Accepted
Date: 2026-12-01

## Context

The owner asked for everything the bacpipe paper (Kather et al. 2026) describes to be in EMBERIZA, and how EMBERIZA deals with species names that differ a little from what bacpipe needs. The paper says the names in the annotations must be the classifier's own: its common names or eBird codes.

The paper's section 2.5 describes benchmarking: the model's own classifier against annotations, with precision, recall, F1 and mean average precision. bacpipe offers it as the Python function `benchmark()`, not as a step of a run, so EMBERIZA did not have it.

Running bacpipe's `benchmark()` on two sets of recordings (`tests/tools/bacpipe_benchmark.py`) showed four things:
- **The two models name species differently.** Perch 2.0 uses scientific names (`perch_v2/labels.txt`). BirdNET+ V3.0 uses English common names (the `com_name` column of its label file). On bacpipe's test data, annotated in common names, bacpipe found no species for Perch 2.0 at all. On a set of the owner's field recordings, annotated in scientific names, it found none for BirdNET.
- **Close names are missed.** "Eurasian Blackbird" and "Common Chaffinch" are BirdNET's "Common Blackbird" and "Eurasian Chaffinch". bacpipe's eBird-code step runs only when no name matched exactly, and it turns codes into common names only.
- **Undetected species disappear.** bacpipe takes its list of classes from the saved predictions. A species the model never detected above the threshold is left out of the report, instead of lowering the recall. On the test data, Tree Pipit and Eurasian Kestrel are BirdNET classes, but they were missing from bacpipe's BirdNET report.
- **A recording without annotations stops it.** bacpipe's ground truth skips recordings with no annotation, while the predictions cover every window. On those field recordings, 30 recordings of which one has no annotation, `benchmark()` stops with an IndexError ("dimension is 1800 but corresponding boolean dimension is 1740").

## Options considered

1. **bacpipe's benchmark steps, in EMBERIZA's views, with the names matched first.** `Views.benchmark()` makes bacpipe's calls: `ground_truth_by_model`, `Loader.predictions`, bacpipe's own `associate_ground_truth_and_prediction_labels`, scikit-learn's `classification_report` and `average_precision_score`. Before bacpipe's association, each label is renamed to the class EMBERIZA matched it to.
   - Gains: the same numbers as bacpipe wherever bacpipe works (`tests/test_parity.py` checks this with the matching switched off), and a report where it does not.
   - Loses: EMBERIZA's own matching is code to keep correct (`tests/test_names.py`).
2. **Call `bacpipe.benchmark()` unchanged.**
   - Loses: no report for one of the two models on any dataset with one kind of name. It also rewrites the ground truth files clustering and probing used.
3. **Rewrite the user's annotations.csv** with the classifiers' names.
   - Loses: the owner's file would change, and one file cannot carry both models' names.

## Decision

Option 1.
- **Name matching** (`app/py/emberiza/names.py`), each label on its own, in this order:
  1. the exact class name;
  2. the same name written differently, by bacpipe's own `normalize_name` (case, spaces, hyphens, punctuation, grey and gray);
  3. the same species under another kind of name: scientific name, English common name or eBird code, through the eBird taxonomy and BirdNET's label file, both shipped with bacpipe;
  4. a short code of six or eight letters in equal halves, the starts of the genus and of the epithet (Embsch for Emberiza schoeniclus), when exactly one class fits. Shorter codes would read words such as "rain" as species;
  5. bacpipe's own last rule, a unique part of the name, so that the table shows what bacpipe would match.

  A label that fits several classes is not matched. A label that is not found keeps its name, and up to three close names are suggested.
- **Where it shows.** Step 1 reads `annotations.csv` as soon as it is chosen. It shows the columns, any annotated recording missing from the folder, and how many labels each classifier knows, with a table of every match and how it was made. The benchmark card in Evaluation has the same table.
- **The report** names apart what bacpipe leaves out: species the model never detected ("undetected") and labels that are not a class of the model ("not a class").
- **Alignment.** When the ground truth and the predictions differ in length, each ground truth row is placed on its own window by recording and start time, and the other windows get no species. They hold no annotation, so the benchmark leaves them out anyway. With equal lengths nothing changes. With "Embed only annotated sounds" a difference is reported as an error.
- **Files.** The benchmark writes its ground truth and its results to `evaluations/<model>/benchmark/`, a folder bacpipe does not make, so the ground truth that clustering and probing used stays as it was.
- **When it runs.** "Benchmark the classifier" under What to make (`__benchmark`, EMBERIZA's own option, not part of `config.yaml`) runs it after bacpipe's evaluation. The Evaluation tab can run it again.
- **Not changed:** the threshold. A detection is a prediction bacpipe saved, that is a score above "Keep confidence scores above" during the run, as in bacpipe.

## Evidence

- `tests/test_names.py`: each rule, the reported kind of name, suggestions for a misspelling, ordinary words not read as codes, and ambiguous names not matched.
- `tests/test_parity.py` on bacpipe's test data: with the matching switched off, the BirdNET report is identical to bacpipe's own, and Perch 2.0 finds no species in both.
- With the matching, on the test data: Perch 2.0 scores three species (micro F1 0.836, mAP 0.794) where bacpipe scores none. BirdNET scores four species where bacpipe scores two. The same numbers came out of the engine outside the browser and out of the page in Edge.
- On the owner's field recordings (2.5 hours, two species, 860 annotations), where `bacpipe.benchmark()` stops for Perch 2.0 and finds nothing for BirdNET, EMBERIZA gives a report for both, in the engine and in the page.

## Consequences

- **Easier:** a benchmark for both models from one annotations file, in any of the usual kinds of names, and an answer to "why is my species missing".
- **Harder:** the alignment and the name matching are EMBERIZA's, so a change of bacpipe's benchmark needs a look at both.
- **Open, to offer upstream:** the length mismatch with unannotated recordings, the undetected species left out of the report, and the eBird step that runs only when no name matched.
