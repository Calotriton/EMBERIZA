"""What the page shows, read from bacpipe's result files with bacpipe's own loaders.

Everything here works from the results folder alone, so results made earlier, or by bacpipe itself on another
computer, open the same way. Only the spectrogram needs the recordings.
"""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import clips, names
from .engine import _SPLIT_OUT, _without

import bacpipe                                                                    # noqa: E402
import librosa as lb                                                              # noqa: E402
from bacpipe.core.experiment_manager import replace_default_kwargs_with_user_kwargs   # noqa: E402
from bacpipe.embedding_evaluation import label_embeddings as le                  # noqa: E402
from bacpipe.embedding_evaluation.visualization.visualize_embeddings import EmbedAndLabelLoader   # noqa: E402
from scipy.signal.windows import tukey                                            # noqa: E402

NOT_LABELS = {"start", "end"}
PROBE_FLOOR = 0.01            # probe scores below this are not sent to the page (the page's threshold starts at 0.5)
SPEC_COLUMNS = 1250           # the most columns of a spectrogram: ten seconds of sound at bacpipe's step of 256 samples


def _finite(value):
    """JSON for the page: NaN and infinities (an undefined average precision, for example) become null."""
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


class Views:
    def __init__(self, engine):
        self.engine = engine
        self._points, self._json = {}, {}

    def _kwargs(self):
        kwargs = _without(self.engine.kwargs, "models", *_SPLIT_OUT)
        return replace_default_kwargs_with_user_kwargs(remove_keys=list(_SPLIT_OUT), **kwargs)

    def _paths(self, model):
        k = self._kwargs()
        return le.make_set_paths_func(self.engine.kwargs["audio_dir"], **k)(model)

    def _read_json(self, path):
        path = Path(path)
        key = (str(path), path.stat().st_mtime)
        if key not in self._json:
            self._json[key] = json.loads(path.read_text())
        return self._json[key]

    def _clips(self, model):
        """What was done to each clip, when these are results of "Map my clips" (clips.csv). None otherwise."""
        folder = Path(self.engine.loaders[model].embed_dir)
        key = ("clips", str(folder))
        if key not in self._json:
            self._json[key] = clips.read(folder)
        return self._json[key]

    def _useless(self, model):
        """The labels that say nothing of these results: those of time, for clips without a date in their names. bacpipe
        gives them all the year 2000. Its files keep the labels, because its dashboard asks for them."""
        rows = self._clips(model)
        return () if rows is None or clips.any_date(rows, le.get_dt_filename) else clips.DATE_LABELS

    # ------------------------------------------------------------------ overview

    def summary(self):
        """One entry per model: what was embedded, and which evaluations exist."""
        kw = self.engine.kwargs
        out = {"dataset": Path(kw["audio_dir"]).stem, "dim_reduction_model": kw["dim_reduction_model"],
               "evaluation_task": list(kw.get("evaluation_task") or []), "failed": self.engine.failed, "models": []}
        for model, loader in self.engine.loaders.items():
            md, paths, rows = loader.metadata_dict, self._paths(model), self._clips(model)
            probes = {p.stem.replace("probe_results_", ""): self._read_json(p)
                      for p in sorted(paths.probe_path.glob("probe_results_*.json"))}
            clust = paths.clust_path / "clust_results.json"
            bench = self._benchmark_file(paths)
            out["models"].append({
                "name": model, "files": len(md["files"]["audio_files"]),
                "embeddings": int(sum(md["files"]["nr_embeds_per_file"])),
                "embedding_size": md.get("embedding_size"), "sample_rate": md.get("sample_rate (Hz)"),
                "segment_s": md["segment_length (samples)"] / md["sample_rate (Hz)"],
                "seconds": float(sum(r["seconds"] for r in rows.values()) if rows else sum(md["files"]["file_lengths (s)"])),
                "has_predictions": (paths.preds_path / "original_classifier_outputs").exists(),
                "has_probe": (paths.probe_path / "linear_probe.pt").exists() and (paths.probe_path / "label2index.json").exists(),
                "clustering": self._clustering(self._read_json(clust), self._useless(model)) if clust.exists() else None,
                "clusters": self._clusters(paths),
                "probing": {name: {k: v for k, v in result.items() if k != "config"} for name, result in probes.items()},
                "benchmark": self._read_json(bench) if bench.exists() else None,
                "clips": clips.count(rows) if rows else None,
            })
        out["clips"] = any(m["clips"] for m in out["models"])
        out["annotations"] = (Path(kw["audio_dir"]) / kw.get("annotations_filename", "annotations.csv")).exists()
        out["label_column"] = kw.get("label_column", "species")
        return json.dumps(_finite(out), default=float)

    @staticmethod
    def _clustering(saved, useless):
        """clust_results.json holds {metric: {"<grouping>-<label>": score}}."""
        return saved if not useless else {metric: {key: score for key, score in scores.items() if key.rsplit("-", 1)[-1] not in useless}
                                          for metric, scores in saved.items()}

    @staticmethod
    def _clusters(paths):
        """How many clusters k-means made. bacpipe asks for as many as there are annotated labels, so with one label there
        is one cluster, and scores of 0 and 1 that say nothing."""
        saved = paths.clust_path / "clust_labels.npy"
        made = np.load(saved, allow_pickle=True).item().get("kmeans") if saved.exists() else None
        return None if made is None else len(np.unique(made))

    # ------------------------------------------------------------------ the embedding plot

    def points(self, model):
        """The reduced embeddings of one model with every label bacpipe offers for them (its `label_by` list).

        Loaded with bacpipe's EmbedAndLabelLoader, which also writes the label files if they are missing.
        """
        if model not in self._points:
            k = self._kwargs()
            self._paths(model)                                    # sets the paths bacpipe's loaders read
            vis = EmbedAndLabelLoader(dim_reduction_model=self.engine.kwargs["dim_reduction_model"], **k)
            labels, embeds, _ = vis.get_data(model, "audio_file_name")
            n, useless = len(embeds["x"]), {*NOT_LABELS, *self._useless(model)}
            data = {"model": model, "n": n, "x": embeds["x"], "y": embeds["y"], "z": embeds.get("z"),
                    "file": list(embeds["metadata"]["audio_files"]), "start": [float(v) for v in labels["start"]],
                    "end": [float(v) for v in labels["end"]],
                    "annotated": (~np.asarray(vis.bool_noise[model])).tolist(),
                    "labels": {key: [str(v) for v in values] for key, values in labels.items()
                               if key not in useless and len(values) == n}}
            if self._clips(model):
                self._whole_clips(data, self._clips(model))
            self._points[model] = data
        return json.dumps(self._points[model])

    @staticmethod
    def _whole_clips(data, rows):
        """bacpipe gives each point the times of the model's first window. The point of a clip stands for all of it.
        Clips that were not all made alike can be coloured by their length and by what was done to them."""
        of = [rows[f.replace("\\", "/")] for f in data["file"]]
        data["start"], data["end"], data["made"] = [0.0] * len(of), [row["seconds"] for row in of], [row["embedding"] for row in of]
        more = {"clip_length": [f"{row['seconds']:.1f} s" for row in of], "how_it_was_embedded": data["made"]}
        data["labels"].update({key: values for key, values in more.items() if len(set(values)) > 1})

    def forget(self):
        self._points, self._json = {}, {}

    # ------------------------------------------------------------------ one window: sound and spectrogram

    def segment(self, model, index):
        """The sound of one embedding and its spectrogram, made as bacpipe's dashboard makes them:
        librosa.load at the model's sample rate, stft with a 1024-sample window, decibels relative to the maximum."""
        pts = json.loads(self.points(model))
        md = self.engine.loaders[model].metadata_dict
        sr, segment_length = md["sample_rate (Hz)"], md["segment_length (samples)"]
        start, end, file = pts["start"][index], pts["end"][index], pts["file"][index]
        path = Path(self.engine.kwargs["audio_dir"]) / file
        if not path.exists():
            return {"missing": file}
        clip = (self._clips(model) or {}).get(file.replace("\\", "/"))
        if clip:
            audio = self._load_clip(path, sr)
            sound = min(len(audio), clip["windows"] * segment_length)
            audio = lb.util.fix_length(audio[:sound], size=clip["windows"] * segment_length, mode=clip["filled_by"] or "wrap")
        else:
            audio, _ = lb.load(path, sr=sr, offset=float(start), duration=float(end) - float(start))
            sound = len(audio)
            if (float(end) - float(start)) * sr < segment_length or len(audio) < segment_length:
                audio = (tukey(len(audio), alpha=0.01) * audio).astype(np.float32)
                audio = lb.util.fix_length(audio, size=segment_length, mode=self.engine.kwargs["padding"])
        hop = 256 * math.ceil(len(audio) / (256 * SPEC_COLUMNS))              # 256 is bacpipe's, for all but long clips
        spec = lb.amplitude_to_db(np.abs(lb.stft(audio, win_length=1024, hop_length=hop)), ref=np.max).astype(np.float32)
        return {"file": file, "start": float(start), "end": float(end), "sr": int(sr), "clip": clip,
                "window_s": segment_length / sr, "sound_s": sound / sr, "shown_s": len(audio) / sr,
                "audio": np.ascontiguousarray(audio, dtype=np.float32), "spec": np.ascontiguousarray(spec).reshape(-1),
                "rows": int(spec.shape[0]), "cols": int(spec.shape[1]), "f_max": sr / 2,
                "labels": {k: v[index] for k, v in pts["labels"].items()},
                "predictions": self._predictions_at(model, file, start)}

    def _load_clip(self, path, sr):
        """A clip as the model heard it: whole, and at the speed bacpipe was told to play it (load_and_resample)."""
        if not self.engine.kwargs.get("bool_change_speed"):
            return lb.load(path, sr=sr)[0]
        audio, own = lb.load(path, sr=None)
        return lb.resample(audio, orig_sr=int(own * self.engine.kwargs["new_speed"]), target_sr=sr)

    def _predictions_at(self, model, file, start):
        paths, md = self._paths(model), self.engine.loaders[model].metadata_dict
        rel = Path(file)
        f = paths.preds_path / "original_classifier_outputs" / rel.parent / f"{rel.stem}_{model}.json"
        if not f.exists():
            return []
        time_bin = int(round(start / (md["segment_length (samples)"] / md["sample_rate (Hz)"])))
        found = []
        for species, d in self._read_json(f).items():
            if species != "head" and time_bin in d["time_bins_exceeding_threshold"]:
                found.append([species, d["classifier_predictions"][d["time_bins_exceeding_threshold"].index(time_bin)]])
        found.sort(key=lambda item: -item[1])
        return found[: int(self.engine.kwargs.get("nr_predictions_to_display", 3))]

    # ------------------------------------------------------------------ the classifier's predictions

    def predictions(self, model):
        """Every saved prediction of the model's own classifier, with the time of each window, for the heatmap.

        bacpipe saves the predictions above `classifier_threshold`. The page can only raise that threshold.
        """
        loader = self.engine.loaders[model]
        array, keys = loader.get_preds_array(return_type="array")
        if array is None:
            return json.dumps(None)
        labels = le.metadata_labels(model=model, paths=self._paths(model), overwrite=False, return_type="dict",
                                    **_without(self._kwargs(), "overwrite", "paths"))
        rows, cols = np.nonzero(array)
        return json.dumps({"species": list(keys), "bin": rows.tolist(), "class": cols.tolist(),
                           "score": [round(float(v), 5) for v in array[rows, cols]], **self._when_and_where(labels),
                           "threshold": float(self.engine.kwargs["classifier_threshold"]), "bins": int(array.shape[0])})

    @staticmethod
    def _when_and_where(labels):
        """The time and the recording of each window. The time is empty when bacpipe was not asked for it, as with clips
        whose names hold no date."""
        files = list(labels["audio_file_name"])
        return {"time": list(labels.get("continuous_timestamp", [""] * len(files))), "file": files}

    # ------------------------------------------------------------------ the linear probe as a classifier

    def probe_predictions(self, model):
        """The trained linear probe classifies every saved embedding, as bacpipe's dashboard does when "Linear" is
        chosen for its heatmap: prepare_probe_inference and run_probe_inference (embedding_evaluation/probing/
        inference_probe.py), with the probabilities kept instead of bacpipe's 0 or 1, so that the page can set the
        threshold (bacpipe's default is 0.5). Returns the same layout as predictions(), or null without a probe."""
        from bacpipe.embedding_evaluation.probing.inference_probe import prepare_probe_inference, run_probe_inference

        paths = self._paths(model)
        probe_file = paths.probe_path / "linear_probe.pt"
        if not (probe_file.exists() and (paths.probe_path / "label2index.json").exists()):
            return json.dumps(None)
        probe, label2index = prepare_probe_inference(model, probe_path=str(probe_file), device="cpu")
        embeds = self.engine.loaders[model].embeddings(return_type="array")
        probs = np.asarray(run_probe_inference(model, probe, embeds=embeds, return_binary_presence=False, device="cpu"))
        labels = le.metadata_labels(model=model, paths=paths, overwrite=False, return_type="dict",
                                    **_without(self._kwargs(), "overwrite", "paths"))
        species = [name for name, _ in sorted(label2index.items(), key=lambda kv: kv[1])]
        rows, cols = np.nonzero(probs >= PROBE_FLOOR)
        return json.dumps({"species": species, "bin": rows.tolist(), "class": cols.tolist(),
                           "score": [round(float(v), 5) for v in probs[rows, cols]], **self._when_and_where(labels),
                           "threshold": PROBE_FLOOR, "default": 0.5, "bins": int(probs.shape[0]), "source": "probe"})

    # ------------------------------------------------------------------ benchmark: the classifier against the annotations

    @staticmethod
    def _benchmark_file(paths):
        return paths.labels_path.parent / "benchmark" / "benchmark_results.json"

    def benchmark(self, model, match_names=True):
        """bacpipe.benchmark(model, dataset) on the saved predictions, with EMBERIZA's name matching first.

        The steps are bacpipe's own (embedding_evaluation/benchmark.py): the ground truth mapped onto the model's
        windows without filtering rare labels, the saved predictions as one array, bacpipe's association of the two
        by name, scikit-learn's classification_report on the annotated windows, and the average precision over the
        species (mAP). A prediction counts when bacpipe saved it, that is when its confidence score was above
        "classifier_threshold" during the run. Two things differ:
          - the ground truth is written to evaluations/<model>/benchmark/ instead of evaluations/<model>/labels/, so
            that the files clustering and probing used stay as they were;
          - before bacpipe's association, a label that names.match() found under another name is renamed to the
            class name (a scientific name for BirdNET, a common name for Perch 2.0, an eBird code, a short code).
            match_names=False leaves this out, which gives bacpipe's own report (tests/test_parity.py).
        bacpipe's benchmark() first calls run_pipeline_for_single_model to make missing predictions. Here they exist.

        bacpipe knows a class only when the model detected it at least once above the threshold: its class list comes
        from the saved predictions. An annotated species the model never detected is therefore left out of bacpipe's
        report, rather than counted with a recall of 0. The result lists those species under "undetected", apart from
        the labels that are not a class of the model at all ("not_a_class").
        """
        from sklearn.metrics import average_precision_score, classification_report

        from bacpipe.embedding_evaluation.benchmark import associate_ground_truth_and_prediction_labels

        kw, paths = self._kwargs(), self._paths(model)
        folder = paths.labels_path.parent / "benchmark"
        folder.mkdir(parents=True, exist_ok=True)
        bench_paths = SimpleNamespace(**vars(paths))
        bench_paths.labels_path = folder
        label_column = kw.get("label_column", "species")
        gt = le.ground_truth_by_model(
            model, audio_dir=self.engine.kwargs["audio_dir"], paths=bench_paths,
            annotations_filename=kw.get("annotations_filename", "annotations.csv"), label_column=label_column,
            only_embed_annotations=kw.get("only_embed_annotations", False), overwrite=True, bool_filter_labels=False,
            min_annotation_length=kw.get("min_annotation_length", 0))

        # bacpipe: isolate the species columns from the metadata columns
        species_cols = [c for c in gt.columns if c not in ("start", "end", "audiofilename", "simultaneous_labels")]
        gt_species = gt[species_cols].copy()
        preds, label2idx = self.engine.loaders[model].predictions(return_type="array")
        if preds is None:
            return json.dumps({"error": "No predictions were saved for this model. Run it with the built-in classifier."})

        # bacpipe's ground truth leaves out the recordings that have no annotation at all (build_ground_truth_labels_by_file:
        # "No annotations found ... Continuing with next file"), while the predictions cover every window. bacpipe's
        # benchmark() then stops with an IndexError. EMBERIZA puts each ground truth row on its own window, by recording
        # and start, and gives the other windows no species. Those windows hold no annotation, so the benchmark leaves
        # them out anyway: the result is the one bacpipe would give if it did not stop. With the same lengths, nothing
        # changes.
        aligned = False
        if len(gt_species) != len(preds):
            if kw.get("only_embed_annotations"):
                return json.dumps({"error": f"The ground truth has {len(gt_species)} windows and the predictions {len(preds)}, so they cannot be compared."})
            import pandas as pd
            md = self.engine.loaders[model].metadata_dict
            seg_len = md["segment_length (samples)"] / md["sample_rate (Hz)"]
            windows = pd.MultiIndex.from_tuples([(str(f), i) for f, n in zip(md["files"]["audio_files"], md["files"]["nr_embeds_per_file"])
                                                 for i in range(int(n))])
            gt_species.index = pd.MultiIndex.from_arrays([gt["audiofilename"].astype(str), (gt["start"].astype(float) / seg_len).round().astype(int)])
            gt_species = gt_species[~gt_species.index.duplicated()].reindex(windows, fill_value=0).reset_index(drop=True)
            aligned = True

        # EMBERIZA: rename the labels found under another name, joining two labels that name the same class
        matched = names.check(species_cols, [model])[model]
        rename = {r["label"]: r["class"] for r in matched if r["class"] and r["class"] != r["label"]} if match_names else {}
        if rename:
            gt_species = gt_species.rename(columns=rename)
            gt_species = gt_species.T.groupby(level=0, sort=False).max().T
        columns = list(gt_species.columns)

        # bacpipe from here on
        label_tuple = associate_ground_truth_and_prediction_labels(columns, label2idx, gt_species)
        # The annotated species bacpipe cannot score: never detected by the model, or not a class of it at all
        support = gt_species.sum(axis=0)
        undetected = [{"label": r["label"], "class": r["class"], "windows": int(support.get(rename.get(r["label"], r["label"]), 0))}
                      for r in matched if r["class"] and r["class"] not in label2idx]
        not_a_class = [{"label": r["label"], "windows": int(support.get(r["label"], 0)), "suggestions": r["suggestions"]}
                       for r in matched if not r["class"]]
        result = {"model": model, "label_column": label_column, "names": matched, "renamed": rename,
                  "threshold": float(kw.get("classifier_threshold", 0.5)), "windows": int(len(preds)),
                  "undetected": undetected, "not_a_class": not_a_class, "names_matched": bool(match_names),
                  "aligned": aligned}
        if len(label_tuple) == 1:
            result["error"] = ("None of the annotated labels is a class of this model's classifier, so there is nothing "
                               "to compare. The names table shows the closest class names.")
        else:
            gt_aligned, shared_labels, shared_indices, not_found = label_tuple
            gt_binary = gt_aligned[shared_labels].to_numpy()
            pred_binary = (preds[:, shared_indices] > 0).astype(int)
            annotated = gt_binary.sum(axis=1) > 0
            gt_binary, pred_binary = gt_binary[annotated], pred_binary[annotated]
            if len(shared_labels) == 1:
                report = classification_report(gt_binary.ravel(), pred_binary.ravel(), labels=[1],
                                               target_names=shared_labels, zero_division=0, output_dict=True)
            else:
                report = classification_report(gt_binary, pred_binary, target_names=shared_labels, zero_division=0,
                                               output_dict=True)
            scores = preds[:, shared_indices][annotated, :]
            with np.errstate(all="ignore"):
                map_score = average_precision_score(gt_binary, scores, average="macro")
                per_class_ap = {name: float(average_precision_score(gt_binary[:, i], scores[:, i]))
                                for i, name in enumerate(shared_labels) if gt_binary[:, i].any()}
            result.update(report=report, map=float(map_score), average_precision=per_class_ap, shared=shared_labels,
                          not_found=list(not_found), annotated_windows=int(annotated.sum()),
                          detections={name: int(pred_binary[:, i].sum()) for i, name in enumerate(shared_labels)})
        result = _finite(result)
        self._benchmark_file(paths).write_text(json.dumps(result, indent=1))
        return json.dumps(result)

    # ------------------------------------------------------------------ the annotations, before a run

    @staticmethod
    def annotations(path, label_column="species"):
        """What annotations.csv holds, read as bacpipe reads it (pandas.read_csv), and how its main labels match the
        class names of each model's classifier. For step 1 of the page, before anything runs."""
        import pandas as pd

        path = Path(path)
        if not path.exists():
            return json.dumps(None)
        df = pd.read_csv(path)
        need = ["audiofilename", "start", "end"]
        columns = [c for c in df.columns if str(c).startswith("label:")]
        main = label_column if str(label_column).startswith("label:") else f"label:{label_column}"
        files = sorted(df["audiofilename"].dropna().astype(str).unique().tolist()) if "audiofilename" in df.columns else []
        out = {"rows": int(len(df)), "missing": [c for c in need if c not in df.columns], "columns": {}, "main": main,
               "files": len(files), "file_list": files[:5000]}
        for col in columns:
            counts = df[col].dropna().astype(str).value_counts()
            out["columns"][col] = {"values": int(len(counts)), "empty": int(df[col].isna().sum()),
                                   "top": [[str(k), int(v)] for k, v in counts.head(12).items()]}
        if main in df.columns:
            values = sorted(df[main].dropna().astype(str).unique().tolist())
            out["check"] = names.check(values)
            out["counts"] = {str(k): int(v) for k, v in df[main].dropna().astype(str).value_counts().items()}
        return json.dumps(_finite(out))
