"""One embedding for each clip ("Map my clips", ADR 0015), and labels that stay on their own embeddings.

The network is played by a function that can be checked by hand: the embedding of a window is the mean level of the
window, repeated. bacpipe's own code does everything else, so no model file is needed.
"""
import copy
import json
import re
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = yaml.safe_load((ROOT / "app" / "py" / "bacpipe" / "settings.yaml").read_text(encoding="utf-8"))
SIZES = {"perch_v2": ("embedding", 1536, "label", 14795), "birdnet_v3": ("embeddings", 1280, "predictions", 11560)}
RATE = 32000


@pytest.fixture(autouse=True)
def bacpipe_keeps_its_settings():
    """A run writes its choices on bacpipe.config and bacpipe.settings, where the tests after this one would find them."""
    from emberiza import engine
    before = [(space, copy.deepcopy(vars(space))) for space in (engine.bacpipe.config, engine.bacpipe.settings)]
    yield
    for space, values in before:
        vars(space).clear()
        vars(space).update(values)


def write(path, *parts):
    """A recording made of stretches of constant level: (seconds, level), (seconds, level) ..."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.concatenate([np.full(round(s * RATE), level, np.float32) for s, level in parts]), RATE, subtype="FLOAT")


def run(audio, results, model="perch_v2", clips=True, stop_after=None, dim="pca", tasks=(), **settings):
    from emberiza.engine import Engine

    engine = Engine(results.parent / "markers")
    engine.configure({"audio_dir": str(audio), "models": [model], "dim_reduction_model": dim, "evaluation_task": list(tasks),
                      "overwrite": True},
                     {**copy.deepcopy(SETTINGS), "main_results_dir": str(results), "device": "cpu", **settings}, clips=clips)
    info = engine.start_model(model)
    embedding, size, scores, classes = SIZES[model]
    engine.seen = {}
    for i, name in enumerate(info["files"][:stop_after]):
        frames = engine.prepare(i)
        if frames is None:
            continue
        engine.seen[name] = frames
        engine.store(i, {embedding: np.repeat(frames.mean(axis=1, keepdims=True), size, axis=1),
                         scores: np.full((len(frames), classes), 0.9 if model == "birdnet_v3" else 1.0, np.float32)})
    if stop_after is None:
        engine.finish_model()
        engine.reduce(model)
        if tasks:
            engine.evaluate()
    return engine


def embeddings(engine, model="perch_v2"):
    """{clip: the first number of each of its embeddings}"""
    found = engine.loaders[model].embeddings(return_type="dict")
    return {name.replace("\\", "/").replace(f"_{model}.npy", ""): values[:, 0] for name, values in found.items()}


@pytest.mark.parametrize("seconds, window, windows, made", [
    (3, 5, 1, "filled"), (4.89, 5, 1, "filled"), (4.95, 5, 1, "fits"), (5, 5, 1, "fits"), (5.1, 5, 1, "fits"), (5.2, 5, 2, "averaged"),
    (10.02, 5, 2, "averaged"), (12, 5, 3, "averaged"), (3, 3, 1, "fits"), (3.05, 3, 1, "fits"), (5, 3, 2, "averaged"), (0.4, 3, 1, "filled")])
def test_what_is_done_to_a_clip(seconds, window, windows, made):
    from emberiza import clips
    row = clips.describe(seconds, window, "wrap")
    assert (row["windows"], row["embedding"]) == (windows, made)


def test_one_embedding_for_each_clip_filled_as_it_is_or_averaged(tmp_path):
    audio = tmp_path / "songs_clips"
    write(audio / "bird_1" / "short.wav", (3, 0.1))
    write(audio / "bird_1" / "fits.wav", (5, 0.2))
    write(audio / "bird_1" / "a_hair_longer.wav", (5, 0.3), (0.02, 0.9))
    write(audio / "bird_2" / "two_windows.wav", (5, 0.2), (5, 0.4))
    write(audio / "bird_2" / "one_and_a_bit.wav", (5, 0.2), (1, 0.8))
    engine = run(audio, tmp_path / "results", padding="constant")
    found = embeddings(engine)
    assert {name: len(v) for name, v in found.items()} == dict.fromkeys(found, 1) and len(found) == 5
    assert found["bird_1/short"][0] == pytest.approx(0.1 * 3 / 5, abs=1e-6)            # filled with silence, as asked
    assert found["bird_1/fits"][0] == pytest.approx(0.2, abs=1e-6)
    assert found["bird_1/a_hair_longer"][0] == pytest.approx(0.3, abs=1e-6)            # the hair is left out
    assert found["bird_2/two_windows"][0] == pytest.approx(0.3, abs=1e-6)
    # the second window holds 1 s of the clip and 4 s of filling, so it counts for one sixth
    assert found["bird_2/one_and_a_bit"][0] == pytest.approx((5 * 0.2 + 1 * (0.8 / 5)) / 6, abs=1e-6)

    folder = Path(engine.loaders["perch_v2"].embed_dir)
    assert (folder / "clips.csv").read_text().splitlines() == [
        "audiofilename,seconds,windows,embedding,filled_by",
        "bird_1/a_hair_longer.wav,5.02,1,fits,",
        "bird_1/fits.wav,5.0,1,fits,",
        "bird_1/short.wav,3.0,1,filled,constant",
        "bird_2/one_and_a_bit.wav,6.0,2,averaged,constant",
        "bird_2/two_windows.wav,10.0,2,averaged,"]


def test_a_clip_that_fits_gets_the_embedding_bacpipe_makes_and_a_long_one_the_average_of_them(tmp_path):
    rng = np.random.default_rng(0)
    audio = tmp_path / "mixed"
    for name, seconds in (("three", 3), ("five", 5), ("nine", 9)):
        path = audio / f"{name}.wav"
        path.parent.mkdir(exist_ok=True)
        sf.write(path, rng.uniform(-0.5, 1, round(seconds * RATE)).astype(np.float32), RATE, subtype="FLOAT")
    for model, fits, long, windows in (("perch_v2", "five", "nine", [5, 4]), ("birdnet_v3", "three", "nine", [3, 3, 3])):
        clips = run(audio, tmp_path / f"clips_{model}", model)
        whole = run(audio, tmp_path / f"whole_{model}", model, clips=False)
        for name, frames in clips.seen.items():                                        # the network hears the same windows
            np.testing.assert_array_equal(frames, whole.seen[name])
        one, each = embeddings(clips, model), embeddings(whole, model)
        assert one[fits][0] == each[fits][0] and len(each[fits]) == 1
        assert len(each[long]) == len(windows)
        assert one[long][0] == pytest.approx(np.average(each[long], weights=windows), abs=1e-6)


def test_the_page_is_told_what_was_done_to_the_clips(tmp_path):
    from emberiza.views import Views

    audio = tmp_path / "songs"
    write(audio / "bird_1" / "a.wav", (3, 0.1))
    write(audio / "bird_1" / "b.wav", (5, 0.2))
    write(audio / "bird_2" / "c.wav", (7, 0.3))
    views = Views(run(audio, tmp_path / "results"))
    summary = json.loads(views.summary())
    model = summary["models"][0]
    assert summary["clips"] is True and model["embeddings"] == 3 and model["seconds"] == 15
    assert model["clips"] == {"filled": 1, "fits": 1, "averaged": 1, "last_filled": 1, "filled_by": "wrap", "windows": [2],
                              "typical": {"filled": 3, "averaged": 7}}
    points = json.loads(views.points("perch_v2"))
    assert list(zip(points["start"], points["end"])) == [(0, 3), (0, 5), (0, 7)]
    assert points["labels"]["parent_directory"] == ["bird_1", "bird_1", "bird_2"]
    assert points["labels"]["clip_length"] == ["3.0 s", "5.0 s", "7.0 s"]
    assert points["labels"]["how_it_was_embedded"] == points["made"] == ["filled", "fits", "averaged"]
    for index, (sound, shown, windows) in enumerate([(3, 5, 1), (5, 5, 1), (7, 10, 2)]):
        seg = views.segment("perch_v2", index)
        assert (seg["sound_s"], seg["shown_s"], seg["clip"]["windows"], len(seg["audio"])) == (sound, shown, windows, shown * RATE)
        assert seg["predictions"] == []


def test_the_classifier_does_not_run_on_clips(tmp_path):
    audio = tmp_path / "songs"
    write(audio / "a.wav", (3, 0.1))
    write(audio / "b.wav", (3, 0.2))
    write(audio / "c.wav", (3, 0.3))
    engine = run(audio, tmp_path / "results", "birdnet_v3", run_pretrained_classifier=True, only_embed_annotations=True)
    assert engine.kwargs["run_pretrained_classifier"] is False and engine.kwargs["only_embed_annotations"] is False
    assert not list((tmp_path / "results").rglob("original_classifier_outputs"))
    assert list((tmp_path / "results").rglob("*.npy"))


@pytest.mark.parametrize("names, dated", [
    (("song_1", "song_2", "song_3", "song_4"), False),
    (("99999999_999999_1", "99999999_999999_2", "99999999_999999_3", "99999999_999999_4"), False),      # digits enough, but no date
    (("A_20240601_050000", "A_20240602_060000", "A_20240603_070000", "song_4"), True)])
def test_the_page_shows_no_dates_when_no_clip_has_one(tmp_path, caplog, names, dated):
    """bacpipe gives a name without a date the year 2000. Its files keep that, so that its dashboard opens them."""
    from emberiza.views import Views

    dates = {"time_of_day", "week_of_year", "day_of_year", "continuous_timestamp"}
    for i, name in enumerate(names):
        write(tmp_path / "songs" / f"{name}.wav", (3, 0.1 * (i + 1)))
    engine = run(tmp_path / "songs", tmp_path / "results", tasks=("clustering",),
                 clust_configs={"config_1": {"name": "kmeans", "bool": True, "params": {"n_clusters": 2}},
                                "config_2": {"name": "hdbscan", "bool": False, "params": {}}})
    saved = next((tmp_path / "results").rglob("metadata_labels.csv")).read_text().splitlines()[0].split(",")
    assert set(SETTINGS["metadata_label_keys"]) <= set(saved)
    views = Views(engine)
    shown, scored = json.loads(views.points("perch_v2"))["labels"], json.loads(views.summary())["models"][0]["clustering"]
    for labels in (set(shown), {key.split("-", 1)[1] for key in scored["AMI"]}, {key.split("-", 1)[1] for key in scored["ARI"]}):
        assert "parent_directory" in labels and (dates & labels) == (dates if dated else set())
    assert "valid datetime" not in caplog.text                                         # bacpipe's two warnings for each name


@pytest.mark.parametrize("name, date", [
    ("A_20240601_050000", (2024, 6, 1, 5, 0, 0)),
    ("20240601T050000Z", (2024, 6, 1, 5, 0, 0)),
    ("240601_050000", (2024, 6, 1, 5, 0, 0)),
    ("0.811_1_A_20240601_193002_2361.0s_2364.0s", (2024, 6, 1, 19, 30, 2)),            # bacpipe stops
    ("0.811_12_A_20240601_050000_12.00s_15.00s", (2024, 6, 1, 5, 0, 0)),               # bacpipe stops
    ("0.811_4_20240601_193005_1317.0s_1320.0s", (2024, 6, 1, 19, 30, 5)),              # bacpipe finds the year 1930
    ("XC123456_song_000123", (2000, 10, 10, 0, 0, 0)),                                 # bacpipe stops
    ("song_1", (2000, 10, 10, 0, 0, 0))])
def test_the_date_in_the_name_of_a_clip(name, date):
    from emberiza import engine
    assert engine.label_embeddings.get_dt_filename(name).timetuple()[:6] == date


@pytest.mark.parametrize("clips", [True, False])
def test_clips_that_birdnet_cut_have_the_date_of_their_recording(tmp_path, clips):
    """The names hold the seconds where the clip starts and ends. bacpipe takes them for the date and stops."""
    from emberiza.views import Views

    audio = tmp_path / "found" / "Common Reed Bunting"
    for i, name in enumerate(("0.811_1_A_20240601_193002_9.0s_12.0s", "0.804_2_A_20240601_193002_2361.0s_2364.0s",
                              "0.797_1_A_20240602_050000_12.0s_15.0s")):
        write(audio / f"{name}.wav", (3, 0.1 * (i + 1)))
    labels = json.loads(Views(run(tmp_path / "found", tmp_path / "results", clips=clips, run_pretrained_classifier=False))
                        .points("perch_v2"))["labels"]
    assert sorted(zip(labels["day_of_year"], labels["time_of_day"])) == [
        ("2024-06-01", "19-30-02"), ("2024-06-01", "19-30-02"), ("2024-06-02", "05-00-00")]


def test_a_stopped_run_carries_on_and_keeps_the_lengths(tmp_path):
    audio = tmp_path / "songs"
    for i, seconds in enumerate((3, 8, 5, 12)):
        write(audio / f"clip_{i}.wav", (seconds, 0.1 * (i + 1)))
    run(audio, tmp_path / "results", stop_after=2)
    engine = run(audio, tmp_path / "results")
    assert list(engine.seen) == ["clip_2.wav", "clip_3.wav"]                          # only what was missing
    assert engine.loaders["perch_v2"].metadata_dict["files"]["file_lengths (s)"] == [3, 8, 5, 12]
    assert [len(v) for v in embeddings(engine).values()] == [1, 1, 1, 1]
    table = next((tmp_path / "results").rglob("clips.csv")).read_text().splitlines()
    assert [line.split(",")[:3] for line in table[1:]] == [["clip_0.wav", "3.0", "1"], ["clip_1.wav", "8.0", "2"],
                                                          ["clip_2.wav", "5.0", "1"], ["clip_3.wav", "12.0", "3"]]


@pytest.mark.parametrize("first, stop_after", [(True, None), (False, None), (True, 2), (False, 2)])
def test_saved_windows_are_never_taken_for_clips(tmp_path, first, stop_after):
    audio = tmp_path / "songs"
    for i in range(3):
        write(audio / f"clip_{i}.wav", (7, 0.1 * (i + 1)))
    run(audio, tmp_path / "results", clips=first, stop_after=stop_after)
    with pytest.raises(ValueError, match="are of clips" if first else "are of whole recordings"):
        run(audio, tmp_path / "results", clips=not first)


@pytest.mark.parametrize("label, clusters", [("individual", 2), ("species", 1)])
def test_annotated_clips_can_be_clustered_and_probed(tmp_path, label, clusters):
    """An annotation anywhere in a long clip labels its one embedding. With one species every score is 1 whatever the
    model, so the page is told how many clusters there were."""
    audio = tmp_path / "songs"
    rows = ["audiofilename,start,end,label:species,label:individual"]
    for i in range(24):
        bird = "AB"[i % 2]
        write(audio / f"bird_{bird}" / f"song_{i}.wav", (8, 0.1 if bird == "A" else 0.4), (0.5, 0.01 * i))
        rows.append(f"bird_{bird}/song_{i}.wav,6,8,Reed Bunting,{bird}")
    (audio / "annotations.csv").write_text("\n".join(rows) + "\n")
    engine = run(audio, tmp_path / "results", tasks=("clustering", "probing"), label_column=label,
                 bool_filter_labels=False)
    from emberiza.views import Views
    model = json.loads(Views(engine).summary())["models"][0]
    assert model["clusters"] == len(model["probing"]["knn"]["per_class_accuracy"]) == clusters
    assert model["probing"]["knn"]["overall"]["macro_accuracy"] == 1
    assert model["clustering"]["AMI"][f"{label}-kmeans"] == pytest.approx(1)
    assert model["clustering"]["AMI"]["kmeans-parent_directory"] == pytest.approx(clusters - 1)


@pytest.mark.parametrize("clips", [True, False])
def test_labels_stay_on_their_own_embeddings_when_names_begin_alike(tmp_path, clips):
    """bacpipe sorts labels by name and saved files as paths. Alone it gives most of these the label of another."""
    from emberiza.views import Views

    names = ["bird/song.wav", "bird/song_2.wav", "bird/song_3.wav", "bird-2/song.wav", "bird-2/song_2.wav", "bird 3/song.wav",
             "bird1/song.wav", "bird10/song.wav", "bird/a.wav", "top.wav", "bird_4/z.wav", "bird_4/z_3.wav", "bird_4/z_3.5.wav"]
    level = {name: 0.05 * (i + 1) for i, name in enumerate(names)}
    audio = tmp_path / "songs"
    for name in names:
        write(audio / name, (5, level[name]))
    (audio / "annotations.csv").write_text("audiofilename,start,end,label:species\n" + "".join(f"{n},1,2,{n}\n" for n in names))
    engine = run(audio, tmp_path / "results", clips=clips, tasks=("clustering",), run_pretrained_classifier=False, bool_filter_labels=False,
                 clust_configs={"config_1": {"name": "kmeans", "bool": True, "params": {"n_clusters": 3}},
                                "config_2": {"name": "hdbscan", "bool": False, "params": {}}})
    values = engine.loaders["perch_v2"].embeddings(return_type="array")[:, 0]
    points = json.loads(Views(engine).points("perch_v2"))
    for label in (points["file"], points["labels"]["audio_file_name"], points["labels"]["species"]):
        assert [level[name.replace("\\", "/")] for name in label] == pytest.approx(values.tolist(), abs=1e-6)


def test_the_page_and_the_engine_share_one_rule():
    """The page says what will happen to the clips before a run. It reads them with the engine's own numbers."""
    from emberiza import clips
    from emberiza.engine import MODELS
    from bacpipe.model_pipelines.feature_extractors import birdnet_v3, perch_v2

    for name, module in (("perch_v2", perch_v2), ("birdnet_v3", birdnet_v3)):
        assert MODELS[name]["window_s"] == module.LENGTH_IN_SAMPLES / module.SAMPLE_RATE
    source = (ROOT / "app" / "clips.js").read_text(encoding="utf-8")
    assert float(re.search(r"SLACK = ([\d.]+)", source)[1]) == clips.SLACK
