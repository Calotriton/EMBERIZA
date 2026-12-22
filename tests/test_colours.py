"""The colours of the page, read from the tokens at the top of app/style.css, in both themes (ADR 0014).

Text needs a contrast of 4.5 with what is under it, and marks and the edges of controls need 3 (WCAG 2.2, AA). Any two
labels can lie side by side on a map, so every pair of chart colours has to differ, for colour-blind readers too."""
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

APP = Path(__file__).resolve().parent.parent / "app"
CSS = (APP / "style.css").read_text(encoding="utf-8")


def tokens(selector):
    start = CSS.index(selector)
    return dict(re.findall(r"--([\w-]+):\s*(#[0-9a-f]{6}|rgba\([^)]+\));", CSS[start:CSS.index("}", start)]))


DARK = tokens(":root {")
THEMES = {"dark": DARK, "light": {**DARK, **tokens(':root[data-theme="light"] {')}}


def rgb(value, under="#000000"):
    """The colour as three numbers from 0 to 1. A see-through one is laid over `under`."""
    if value.startswith("#"):
        return np.array([int(value[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    r, g, b, alpha = (float(v) for v in re.findall(r"[\d.]+", value))
    return np.array([r, g, b]) / 255 * alpha + rgb(under) * (1 - alpha)


def linear(colour):
    return np.where(colour <= 0.04045, colour / 12.92, ((colour + 0.055) / 1.055) ** 2.4)


def luminance(colour):
    return float(linear(colour) @ [0.2126, 0.7152, 0.0722])


def contrast(a, b):
    low, high = sorted((luminance(a), luminance(b)))
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("theme", THEMES)
def test_text_and_marks_can_be_read(theme):
    t = THEMES[theme]
    grounds = {name: rgb(t[name]) for name in ("bg", "surface", "raised", "accent", "accent-strong", "line")}
    grounds |= {name: rgb(t[name], t["surface"]) for name in ("accent-soft", "bad-soft")}
    text = [(ink, ground) for ink in ("text", "muted", "faint", "accent-strong", "warn", "bad") for ground in ("bg", "surface", "raised")]
    text += [("on-accent", "accent"), ("on-accent", "accent-strong"), ("accent-strong", "accent-soft"), ("text", "accent-soft"), ("faint", "accent-soft"), ("text", "bad-soft"), ("muted", "line")]
    marks = [("ok", "bg"), ("accent", "bg"), ("accent", "surface"), ("edge", "bg"), ("edge", "surface"), ("edge", "raised")]
    marks += [(f"chart-{i}", "surface") for i in range(1, 9)]
    low = [f"{ink} on {ground}: {ratio:.2f}, needs {need}" for need, pairs in ((4.5, text), (3, marks)) for ink, ground in pairs
           if (ratio := contrast(rgb(t[ink]), grounds[ground])) < need]
    assert not low, low


@pytest.mark.parametrize("theme", THEMES)
def test_numbers_on_the_heat_scale_can_be_read(theme):
    """app.js writes each number in black or white, by the luminance of its cell (`inkOn`)."""
    script = (APP / "app.js").read_text(encoding="utf-8")
    limit = float(re.search(r"function inkOn.*?> (0\.\d+)", script, re.S).group(1))
    low, mid, high = (rgb(THEMES[theme][f"heat-{name}"]) for name in ("low", "mid", "high"))
    for share in np.linspace(0, 1, 101):
        for a, b in ((low, mid), (mid, high)):
            cell = a + (b - a) * share
            assert contrast(cell, np.zeros(3) if luminance(cell) > limit else np.ones(3)) >= 4.5


# How the two common kinds of colour blindness see linear RGB (Machado, Oliveira and Fernandes, 2009, full severity)
SEEN_BY = {"everyone else": np.eye(3),
           "protanopes": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
           "deuteranopes": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]])}
TO_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
TO_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def oklab(colour, eyes):
    """The colour in OKLab, times 100, where equal steps look equally large."""
    return 100 * TO_LAB @ np.cbrt(TO_LMS @ np.clip(eyes @ linear(colour), 0, 1))


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("reader, needed", [("everyone else", 15), ("protanopes", 8), ("deuteranopes", 8)])
def test_every_two_chart_colours_can_be_told_apart(theme, reader, needed):
    seen = {i: oklab(rgb(THEMES[theme][f"chart-{i}"]), SEEN_BY[reader]) for i in range(1, 9)}
    close = {f"chart-{a} and chart-{b}": round(float(d), 1) for a, b in combinations(seen, 2) if (d := np.linalg.norm(seen[a] - seen[b])) < needed}
    assert not close, close
