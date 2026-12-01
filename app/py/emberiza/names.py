"""Species names: how the labels of annotations.csv are matched to the class names of each model's classifier.

bacpipe compares the classifier with the annotations by name, in `benchmark()` (bacpipe/embedding_evaluation/
benchmark.py). The bacpipe paper says the names in the annotations must be the classifier's own: its common names, or
eBird codes. The two models here name their classes differently:

    Perch 2.0       scientific names        (perch_v2/labels.txt, 14,795 classes)
    BirdNET+ V3.0   English common names    (the com_name column of its label file, 11,560 classes)

So annotations written with common names match no class of Perch 2.0, and scientific names match no class of BirdNET.
bacpipe's own matching tries the exact name, then eBird codes turned into common names (only when no name matched at
all), then the name without spaces, hyphens and punctuation, grey and gray as one, and a unique substring.

EMBERIZA matches each label on its own, before bacpipe's matching, in this order:

 1. the exact class name;
 2. the same name written differently: case, spaces, hyphens, punctuation, grey and gray (bacpipe's normalize_name);
 3. the same species under another kind of name: a scientific name, an English common name or an eBird code, looked up
    in the eBird taxonomy and in BirdNET's label file, both shipped with bacpipe;
 4. a short code of the first letters of the genus and of the species epithet, such as Embsch for Emberiza schoeniclus,
    when exactly one class fits.

A label that is still not found is left as it is, so that bacpipe's own matching still applies to it, and its closest
class names are suggested. Nothing is matched when two classes fit equally.
"""
import csv
import difflib
import re
from functools import lru_cache
from pathlib import Path

import bacpipe
from bacpipe.embedding_evaluation.benchmark import normalize_name

_ROOT = Path(bacpipe.__file__).parent
_EBIRD = _ROOT / "embedding_evaluation" / "eBird_taxonomy_v2025-4.csv"
_BIRDNET = _ROOT / "model_pipelines" / "model_specific_utils" / "birdnet_v3" / "BirdNET+_V3.0-preview3.1_Global_11K_Labels.csv"
_PERCH = _ROOT / "model_pipelines" / "model_specific_utils" / "perch_v2" / "labels.txt"
_CODE = re.compile(r"^[a-z0-9]{4,8}$")
_SHORT = re.compile(r"^[A-Za-z]{4,8}$")


def _rows(path, delimiter=","):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


@lru_cache(maxsize=None)
def _birdnet_pairs():
    """[(scientific name, common name)] of BirdNET's classes, in its own order."""
    return [(r["sci_name"], r["com_name"]) for r in _rows(_BIRDNET, ";")]


@lru_cache(maxsize=None)
def _taxonomy():
    """Who a name refers to: {normalized name or code: [(scientific, common, eBird code, kind of name)]}."""
    out = {}

    def add(key, entry):
        if key and entry not in out.setdefault(key, []):
            out[key].append(entry)

    for r in _rows(_EBIRD):
        sci, com, code = r["SCI_NAME"], r["PRIMARY_COM_NAME"], r["SPECIES_CODE"]
        add("code:" + code.lower(), (sci, com, code, "eBird code"))
        if r["CATEGORY"] == "species":
            add(normalize_name(sci), (sci, com, code, "scientific name"))
            add(normalize_name(com), (sci, com, code, "common name"))
    for sci, com in _birdnet_pairs():
        add(normalize_name(sci), (sci, com, None, "scientific name"))
        add(normalize_name(com), (sci, com, None, "common name"))
    return out


@lru_cache(maxsize=None)
def classes(model):
    """The class names of a model's classifier, as bacpipe names them in its predictions."""
    if model == "perch_v2":
        return tuple(line.strip() for line in _PERCH.read_text(encoding="utf-8").splitlines() if line.strip())
    if model == "birdnet_v3":
        return tuple(com for _, com in _birdnet_pairs())
    raise ValueError(f"No class list for {model}")


@lru_cache(maxsize=None)
def _index(model):
    """{normalized class name: class}, {normalized scientific name: class} and the scientific names, for one model."""
    names = classes(model)
    by_name = {normalize_name(c): c for c in names}
    if model == "perch_v2":
        by_sci = dict(by_name)
    else:
        by_sci = {normalize_name(sci): com for sci, com in _birdnet_pairs()}
    scientific = {c: c for c in names} if model == "perch_v2" else {com: sci for sci, com in _birdnet_pairs()}
    return by_name, by_sci, scientific


def _short_code(label, model):
    """Embsch -> Emberiza schoeniclus: the first three (or four) letters of the genus and of the epithet.

    Only codes of six or eight letters in two equal halves are read this way, the common conventions. Shorter codes
    would read ordinary words as species ("rain" as Rallus indicus), and four-letter codes are usually banding codes
    of common names."""
    if not _SHORT.match(label) or len(label) not in (6, 8):
        return []
    text = label.lower()
    half = len(text) // 2
    head, tail = text[:half], text[half:]
    _, _, scientific = _index(model)
    found = set()
    for cls, sci in scientific.items():
        parts = sci.lower().split()
        if len(parts) >= 2 and parts[0].startswith(head) and parts[1].startswith(tail):
            found.add(cls)
    return sorted(found)


def match(label, model):
    """How one label of the annotations finds a class of the model.

    Returns {"label", "class" (None when not found), "how", "from" (the kind of name the label is) and "suggestions"}.
    """
    label = str(label).strip()
    out = {"label": label, "class": None, "how": None, "from": None, "suggestions": []}
    names = classes(model)
    by_name, by_sci, _ = _index(model)
    norm = normalize_name(label)
    if label in names:
        return {**out, "class": label, "how": "exact"}
    if norm in by_name:
        return {**out, "class": by_name[norm], "how": "spelling"}

    # The same species under another kind of name
    taxonomy = _taxonomy()
    entries = list(taxonomy.get("code:" + label.lower(), [])) if _CODE.match(label.lower()) else []
    entries += taxonomy.get(norm, [])
    found = {}
    for sci, com, _code, kind in entries:
        target = by_sci.get(normalize_name(sci)) or by_name.get(normalize_name(com))
        if target:
            found.setdefault(target, kind)
    if len(found) == 1:
        (target, kind), = found.items()
        return {**out, "class": target, "how": "another name", "from": kind}
    if len(found) > 1:
        return {**out, "how": "ambiguous", "suggestions": sorted(found)[:5]}

    short = _short_code(label, model)
    if len(short) == 1:
        return {**out, "class": short[0], "how": "short code", "from": "short code"}
    if len(short) > 1:
        return {**out, "how": "ambiguous", "suggestions": short[:5]}

    # bacpipe's last rule (associate_labels_regardless_of_spelling_and_substrings): one name contains the other, at
    # least five letters long, and only one class fits
    if len(norm) >= 5:
        parts = sorted({cls for key, cls in by_name.items() if norm in key or key in norm})
        if len(parts) == 1:
            return {**out, "class": parts[0], "how": "part of the name"}
        if len(parts) > 1:
            return {**out, "how": "ambiguous", "suggestions": parts[:5]}

    close =difflib.get_close_matches(norm, list(by_name) + list(by_sci), n=4, cutoff=0.72)
    suggestions = []
    for key in close:
        name = by_name.get(key) or by_sci.get(key)
        if name not in suggestions:
            suggestions.append(name)
    return {**out, "suggestions": suggestions[:3]}


def check(labels, models=("perch_v2", "birdnet_v3")):
    """match() for each label and model: {model: [result, ...]} in the order of `labels`."""
    labels = [str(l) for l in labels]
    return {model: [match(label, model) for label in labels] for model in models}


def renames(labels, model):
    """{label: class} for the labels that EMBERIZA matched to a class with another name."""
    return {r["label"]: r["class"] for r in (match(label, model) for label in labels)
            if r["class"] and r["class"] != r["label"]}
