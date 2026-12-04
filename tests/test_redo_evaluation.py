""""Redo the evaluation" makes the probes' split of the annotated windows again (ADR 0013).

bacpipe reloads a saved split whenever the file exists, so without this a new main label never reached the probes.
The second test runs the engine on real recordings: EMBERIZA_AUDIO must name a folder whose annotations.csv has two
label columns, such as bacpipe's test data (label:species and label:call_type), and model/ must hold Perch 2.0.
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
AUDIO = os.environ.get("EMBERIZA_AUDIO")


def _ground_truth(labels):
    rows = []
    for i, label in enumerate(labels):
        row = {"start": i * 5.0, "end": i * 5.0 + 5, "audiofilename": "a.wav", "simultaneous_labels": 1}
        row.update({name: int(name == label) for name in set(labels)})
        rows.append(row)
    return pd.DataFrame(rows)


def test_redo_removes_the_saved_split_and_bacpipe_makes_a_new_one(tmp_path):
    from emberiza.engine import Engine        # first: it puts in place the stand-ins bacpipe imports
    from bacpipe.embedding_evaluation.probing.dataset_probe import generate_annotations_for_probing_task

    paths = SimpleNamespace(labels_path=tmp_path)
    first = generate_annotations_for_probing_task(_ground_truth(["Tree Pipit", "Wren"] * 10), paths, "species",
                                                  train_ratio=0.65, test_ratio=0.2)
    assert set(first.label) == {"Tree Pipit", "Wren"}
    # bacpipe on its own: a new main label and new shares, and still the first split
    again = generate_annotations_for_probing_task(_ground_truth(["A", "B"] * 10), paths, "call_type",
                                                  train_ratio=0.5, test_ratio=0.3)
    assert set(again.label) == {"Tree Pipit", "Wren"}

    (tmp_path / "probing_dataframe_only_annotated.csv").write_text("kept apart per mode by bacpipe\n")
    engine = Engine(model_base_path=tmp_path / "markers")
    engine.kwargs = {"probe_configs": {"config_1": {"dataset_csv_path": "probing_dataframe.csv"},
                                       "config_2": {"dataset_csv_path": "probing_dataframe.csv"}}}
    engine._after = {"perch_v2": {"paths": paths}}
    assert sorted(engine.forget_probing_splits(["perch_v2"])) == ["perch_v2/probing_dataframe.csv",
                                                                   "perch_v2/probing_dataframe_only_annotated.csv"]
    assert not list(tmp_path.glob("probing_dataframe*.csv"))

    redone = generate_annotations_for_probing_task(_ground_truth(["A", "B"] * 10), paths, "call_type",
                                                   train_ratio=0.5, test_ratio=0.3)
    assert set(redone.label) == {"A", "B"}
    assert (redone.predefined_set == "train").sum() == 10


def _two_label_columns():
    if not AUDIO or not (Path(AUDIO) / "annotations.csv").exists():
        return None
    columns = [c.split(":", 1)[1] for c in pd.read_csv(Path(AUDIO) / "annotations.csv", nrows=1).columns
               if c.startswith("label:")]
    return columns[:2] if len(columns) >= 2 else None


@pytest.mark.skipif(not (_two_label_columns() and (ROOT / "model" / "perch_v2" / "perch_v2_no_dft.onnx").exists()),
                    reason="needs EMBERIZA_AUDIO with two label columns in annotations.csv, and model/ (see the docstring)")
def test_a_new_main_label_reaches_the_probes(tmp_path):
    sys.path.insert(0, str(ROOT / "tests" / "tools"))
    from run_engine import run

    first_label, second_label = _two_label_columns()
    annotations = pd.read_csv(Path(AUDIO) / "annotations.csv")
    out = tmp_path / "bacpipe_results"
    split = out / Path(AUDIO).name / "evaluations" / "perch_v2" / "labels" / "probing_dataframe.csv"
    for label in (first_label, second_label):       # the second run reuses the embeddings, with overwrite on
        run(AUDIO, out, models=("perch_v2",), dim="pca", tasks=["probing"], settings={"label_column": label},
            log=lambda *_: None)
        made = set(pd.read_csv(split).label.astype(str))
        assert made and made <= set(annotations[f"label:{label}"].astype(str)), (label, made)
