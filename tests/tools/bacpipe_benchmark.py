"""bacpipe's own benchmark() on the reference results that tools/bacpipe_reference.py made, for each model. Run it
with bacpipe's environment:

    <bacpipe>/.venv/Scripts/python tests/tools/bacpipe_benchmark.py <audio folder> [--models perch_v2,birdnet_v3]

The reports go to tests/reference/benchmark/<dataset>_<model>.json, with bacpipe's error when no annotated species is
found among the classifier's classes. overwrite=False keeps the reference's ground truth files as they are (bacpipe's
benchmark would write them again, with the same content, since bool_filter_labels is False in both).
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("audio_dir")
parser.add_argument("--models", default="perch_v2,birdnet_v3")
parser.add_argument("--reference", default=str(ROOT / "tests" / "reference"))
args = parser.parse_args()

import bacpipe  # noqa: E402

audio_dir = str(Path(args.audio_dir).resolve())
reference = Path(args.reference)
bacpipe.config.audio_dir = audio_dir
bacpipe.settings.main_results_dir = str(reference / "bacpipe_results")
bacpipe.settings.model_base_path = str(ROOT / "model")
bacpipe.settings.device = "cpu"
out = reference / "benchmark"
out.mkdir(parents=True, exist_ok=True)
for model in args.models.split(","):
    try:
        result = bacpipe.benchmark(model=model, dataset=audio_dir, annotations_file="annotations.csv", overwrite=False,
                                   min_annotation_length=0, main_results_dir=bacpipe.settings.main_results_dir,
                                   model_base_path=bacpipe.settings.model_base_path, device="cpu")
        saved = {"report": result.get("report"), "not_found": result.get("not_found"), "error": result.get("error"),
                 "map": None}
    except Exception as e:                       # bacpipe raises when no annotated species is a class of the model
        saved = {"error": f"{type(e).__name__}: {e}"}
    (out / f"{Path(audio_dir).name}_{model}.json").write_text(json.dumps(saved, indent=1, default=float))
    print(model, "->", saved.get("error") or {k: v for k, v in (saved["report"] or {}).items() if "avg" in k})
