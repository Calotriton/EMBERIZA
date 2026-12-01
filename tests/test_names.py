"""How annotation labels are matched to the class names of the two classifiers (app/py/emberiza/names.py)."""
import pytest

from emberiza import runtime

runtime.install()
from emberiza import names  # noqa: E402


def m(label, model):
    return names.match(label, model)


def test_the_two_models_name_species_differently():
    assert "Emberiza schoeniclus" in names.classes("perch_v2")
    assert "Common Reed Bunting" in names.classes("birdnet_v3")
    assert len(names.classes("perch_v2")) == 14795
    assert len(names.classes("birdnet_v3")) == 11560


@pytest.mark.parametrize("label, model, cls, how", [
    ("Emberiza schoeniclus", "perch_v2", "Emberiza schoeniclus", "exact"),
    ("Common Reed Bunting", "birdnet_v3", "Common Reed Bunting", "exact"),
    ("emberiza  SCHOENICLUS", "perch_v2", "Emberiza schoeniclus", "spelling"),
    ("common reed-bunting", "birdnet_v3", "Common Reed Bunting", "spelling"),
    ("Emberiza schoeniclus", "birdnet_v3", "Common Reed Bunting", "another name"),     # scientific -> common
    ("Common Reed Bunting", "perch_v2", "Emberiza schoeniclus", "another name"),       # common -> scientific
    ("Reed Bunting", "birdnet_v3", "Common Reed Bunting", "another name"),             # eBird's common name
    ("reebun", "perch_v2", "Emberiza schoeniclus", "another name"),                    # eBird code
    ("Embsch", "perch_v2", "Emberiza schoeniclus", "short code"),
    ("Loclus", "birdnet_v3", "Savi's Warbler", "short code"),
    ("Eurasian Grey Heron", "birdnet_v3", "Grey Heron", "part of the name"),         # bacpipe's substring rule
])
def test_matches(label, model, cls, how):
    r = m(label, model)
    assert (r["class"], r["how"]) == (cls, how), r


def test_kinds_of_names_are_reported():
    assert m("reebun", "birdnet_v3")["from"] == "eBird code"
    assert m("Emberiza schoeniclus", "birdnet_v3")["from"] == "scientific name"
    assert m("Common Reed Bunting", "perch_v2")["from"] == "common name"


def test_misspelled_names_are_suggested_not_matched():
    r = m("Emberiza shoeniclus", "perch_v2")
    assert r["class"] is None and r["suggestions"][0] == "Emberiza schoeniclus"


def test_ordinary_words_are_not_read_as_short_codes():
    for word in ("rain", "wind", "noisy", "silence"):
        r = m(word, "birdnet_v3")
        assert r["how"] != "short code", (word, r)


def test_a_name_that_fits_several_classes_is_not_matched():
    r = m("Warbler", "birdnet_v3")
    assert r["class"] is None and r["how"] == "ambiguous" and len(r["suggestions"]) > 1


def test_check_and_renames():
    out = names.check(["Embsch", "Locustella luscinioides"])
    assert [r["class"] for r in out["birdnet_v3"]] == ["Common Reed Bunting", "Savi's Warbler"]
    assert names.renames(["Embsch", "Locustella luscinioides"], "perch_v2") == {"Embsch": "Emberiza schoeniclus"}
