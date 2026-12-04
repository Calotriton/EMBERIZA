# 0013. "Redo the evaluation" makes the probes' split again
Status: Accepted
Date: 2026-12-03

## Context

Probing splits the annotated windows of each class at random into training, test and validation windows. bacpipe saves this split as `probing_dataframe.csv` in each model's `labels` folder the first time it probes a dataset. On every later run, `generate_annotations_for_probing_task` loads the file whenever it exists. It takes no `overwrite`, so bacpipe's own `overwrite`, which EMBERIZA calls "Redo the evaluation", does not reach it. bacpipe's log says to delete the file by hand. EMBERIZA keeps its results in the browser, where nobody can reach that file.

So, after the first evaluation of a dataset, the probes kept the first split, whatever changed in:
- the main label;
- the annotations;
- the shares for training and testing;
- the rare-label filter;
- the shortest annotation used.

A run with the same windows went on silently with the old classes. A run with other windows could stop with an error about lengths that differ. Calling bacpipe's function twice, the second time with other labels and shares, returned the first split.

## Options considered

1. **"Redo the evaluation" removes the saved split** before bacpipe's evaluation, in each model's `labels` folder.
   - Gains: the option does what its name says. It's the change bacpipe's log asks for, done for the user. bacpipe's files are unchanged.
   - Loses: a redone evaluation draws a new split. With the same annotations and settings it's the same split, because bacpipe's seed is fixed at 42.
2. **Remove the split whenever the settings it depends on change**, without "Redo the evaluation".
   - Loses: bacpipe also skips the clustering and the linear probe when their results exist and `overwrite` is off. Remaking only the split would mix a new split with old results.
3. **Change bacpipe's function.**
   - Loses: the vendored files stay unchanged (ADR 0001). It's an offer for an upstream report instead.

## Decision

Option 1.
- `Engine.evaluate` calls `Engine.forget_probing_splits` when `overwrite` is on. That removes the split under the name each probe's configuration gives (`dataset_csv_path`), and its `_only_annotated` copy.
- The log says which files were removed.
- The help of "Redo the evaluation" says to tick it after changing the annotations, the main label, the shares or the rare-label filter.

## Evidence

- `tests/test_redo_evaluation.py`, first test: bacpipe's function returns the old split for new labels and shares. After `forget_probing_splits` it makes the new one.
- Second test: the engine runs twice on bacpipe's test data with Perch 2.0, with the main label `species` and then `call_type`, and "Redo the evaluation" on. The second split holds call types.
- Both tests fail without the change.

## Consequences

- **Easier:** changing what the probes test needs one tick, not deleting the saved results and embedding again.
- **Harder:** nothing new to keep in step, unless bacpipe renames the file or adds an `overwrite` of its own.
- **Reversal:** remove the call in `Engine.evaluate`.
