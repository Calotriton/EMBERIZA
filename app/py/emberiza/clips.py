"""One embedding for each clip, whatever its length: "Map my clips" on the page (ADR 0015).

bacpipe cuts every recording into windows of the model's length and makes an embedding for each window. A folder of
sounds that somebody has already cut out needs one point for each sound instead. So a clip is:

    filled      when it is shorter than the model's window, as bacpipe fills a short last window (its "padding")
    left as is  when it fits the window. The embedding is then the one bacpipe makes
    averaged    when it is longer: bacpipe's windows, and the average of their embeddings

In the average each window counts by the seconds of the clip it holds, so a last window that is mostly filling counts
little. Clips are often a few hundredths of a second longer than asked for (MP3 adds that much), so what is left over
after the last whole window is dropped when it is shorter than SLACK.

clips.csv, next to the embeddings, keeps what was done to each clip. It is how saved results are known to be of clips.
"""
import csv
import math
import re
import statistics
from pathlib import Path

import numpy as np

SLACK = 0.1                    # seconds
FILE = "clips.csv"
COLUMNS = ("audiofilename", "seconds", "windows", "embedding", "filled_by")

# What a run of clips always sends to bacpipe: the classifier scores windows, and a clip is embedded whole
SETTINGS = {"run_pretrained_classifier": False, "only_embed_annotations": False}
DATE_LABELS = ("time_of_day", "week_of_year", "day_of_year", "continuous_timestamp")


def windows(seconds, window):
    """How many of the model's windows a clip takes."""
    return max(1, math.ceil((seconds - SLACK) / window))


def describe(seconds, window, padding):
    """One row of clips.csv."""
    n = windows(seconds, window)
    filled = n * window - seconds > SLACK
    return {"seconds": round(float(seconds), 4), "windows": n,
            "embedding": "averaged" if n > 1 else "filled" if filled else "fits",
            "filled_by": str(padding) if filled else ""}


def any_date(rows, read_date):
    """Whether there is a date in the name of any clip. `read_date` is bacpipe's get_dt_filename, which gives a name without
    one the 10th of October 2000. A date takes 12 digits, in groups of an even number of them. bacpipe is slow with names
    that have fewer, so it is not asked about those."""
    def dated(name):
        digits = sum(len(group) for group in re.findall("[0-9]+", name) if len(group) % 2 == 0)
        return digits >= 12 and read_date(name).timetuple()[:3] != (2000, 10, 10)
    return any(dated(Path(name).stem) for name in rows)


def average(embeddings, seconds, window):
    """The embedding of a clip from those of its windows, each weighted by the seconds of the clip in it."""
    if len(embeddings) == 1:
        return embeddings
    held = [min(window, seconds - i * window) for i in range(len(embeddings))]
    return np.average(embeddings, axis=0, weights=held, keepdims=True).astype(embeddings.dtype)


def read(folder):
    """clips.csv of a folder of embeddings, as {clip: row}. None when the embeddings are not of clips."""
    path = Path(folder) / FILE
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return {row["audiofilename"]: {"seconds": float(row["seconds"]), "windows": int(row["windows"]),
                                       "embedding": row["embedding"], "filled_by": row["filled_by"]}
                for row in csv.DictReader(f)}


def write(folder, rows):
    """The whole table, in the order given."""
    with open(Path(folder) / FILE, "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, COLUMNS)
        table.writeheader()
        table.writerows({"audiofilename": name, **row} for name, row in rows.items())


def add(folder, name, row):
    """One more clip at the end of the table, so that a stopped run keeps the lengths of the clips it did."""
    path = Path(folder) / FILE
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, COLUMNS)
        if new:
            table.writeheader()
        table.writerow({"audiofilename": name, **row})


def count(rows):
    """What the page says about a model's clips (sayPlan in clips.js)."""
    rows = list(rows.values())
    seconds = {made: [row["seconds"] for row in rows if row["embedding"] == made] for made in ("filled", "fits", "averaged")}
    return {**{made: len(of) for made, of in seconds.items()},
            "last_filled": sum(row["embedding"] == "averaged" and bool(row["filled_by"]) for row in rows),
            "filled_by": next((row["filled_by"] for row in rows if row["filled_by"]), None),
            "windows": sorted({row["windows"] for row in rows if row["windows"] > 1}),
            "typical": {made: statistics.median_low(seconds[made]) if seconds[made] else None for made in ("filled", "averaged")}}
