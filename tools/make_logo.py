"""Draws EMBERIZA's logo: a male reed bunting (Emberiza schoeniclus) in breeding plumage, as 16-bit pixel art.

    python tools/make_logo.py [preview folder]

Writes app/icons/logo.svg (20 x 20 pixels, shown at 40 px in the header) and app/icons/favicon.svg (16 x 16, for the
browser tab). Each pixel is a character in the maps below, and each character a colour in PALETTE. With a folder,
it also writes PNG previews, enlarged and at their real sizes, on the page's dark and light backgrounds.

The name next to the logo and the page's small icons are one-colour pixel art too, in MARKS below. They take the
colour of the text around them, so they are paths inside app/index.html (`data-art="name"`), and this script writes
those paths. All of it is shown at 2 screen pixels per art pixel, like the logo.

Browsers keep tab icons in a cache of their own and show the stored one as long as its address is the same. So the
links in app/index.html carry a fingerprint of each drawing (`favicon.svg?v=...`), and a new drawing gets a new address.
"""
import hashlib
import re
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PALETTE = {
    ".": None,          # outside the tile (the cut corners)
    "~": "#ff8a4c",     # tile: ember orange (the page's accent)
    "K": "#141418",     # black head and bib
    "k": "#34363f",     # sheen on the crown
    "E": "#f2efe8",     # catch-light of the eye
    "W": "#f6f2ea",     # white moustache, collar and breast
    "w": "#d9d3c8",     # white in shade
    "g": "#a9a196",     # breast, deeper shade
    "Y": "#4a4c55",     # upper mandible
    "y": "#8c8f99",     # lower mandible
    "B": "#8a5734",     # back, brown
    "R": "#b8693a",     # chestnut (shoulder, feather edges)
    "r": "#d9a066",     # buff feather edges
    "D": "#2b1b12",     # dark streaks and outline of the back
    "s": "#8f7a66",     # faint flank streak
}

LOGO = """
..~~~~~~~~~~~~~~~~..
.~~~~~~~~~~~~~~~~~~.
~~~~~~~~KKKKK~~~~~~~
~~~~~~KKKkkKKKK~~~~~
~~~~~KKkKKKKKKKK~~~~
~~~~~KKKKKKKKEKK~~~~
~~~~~KKKKKKKKKKKYYY~
~~~~~KKKKKKKKKKKyy~~
~~~~~KKKKKKWWWKK~~~~
~~~~WWWKWWWWKKKK~~~~
~~~DBRWWWWWWKKKw~~~~
~~DBDRBwWWWWKKWw~~~~
~DBDRBDRwWWWKWWWw~~~
DBDRBRRRRwWWWWWWWw~~
BDBRRRRDDDwWWWWWWw~~
DDRBRDDRBDswWWWWWw~~
DRBRDDRBRDswWWWWWg~~
RBRDDRBRDDwswWWWwg~~
.RDDRBRDDDswwWWWg~~.
..DRBRDDRDgswwWwg~..
"""

FAVICON = """
.~~~~~~~~~~~~~~.
~~~~~~KKKK~~~~~~
~~~~~KKkKKKK~~~~
~~~~KKKKKKEKK~~~
~~~~KKKKKKKKKYY~
~~~~KKKKKKKKKy~~
~~~~KKKKKWWKK~~~
~~~WWWKWWWKKK~~~
~~DBWWWWWWKKw~~~
~DBDRwWWWWKWWw~~
DBDRRRwWWWWWWw~~
DRBRDDRDwWWWWWw~
RBRDDRBDswWWWWw~
BRDDRBRDswWWWWg~
RDDRBRDDwswWWwg~
.DRBRDDDswwwg~~.
"""

# One colour: "#" is a pixel, "." is nothing
MARKS = {
    "wordmark": """
#####..##...##..#####...#####..#####...##..######...####.
##.....###.###..##..##..##.....##..##..##......##..##..##
##.....#######..##..##..##.....##..##..##.....##...##..##
####...##.#.##..#####...####...#####...##....##....######
##.....##...##..##..##..##.....##.##...##...##.....##..##
##.....##...##..##..##..##.....##..##..##..##......##..##
#####..##...##..#####...#####..##..##..##..######..##..##
""",
    "sun": """
....#....
.#.....#.
...###...
..#####..
#.#####.#
..#####..
...###...
.#.....#.
....#....
""",
    "moon": """
...###...
..###....
.###.....
.###.....
.###.....
.####...#
..######.
...####..
.........
""",
    "panel": """
#########
#..#....#
#..#....#
#..#....#
#..#....#
#..#....#
#########
""",
    "close": """
#.....#
##...##
.##.##.
..###..
.##.##.
##...##
#.....#
""",
    "previous": """
...#
..##
.##.
##..
.##.
..##
...#
""",
    "next": """
#...
##..
.##.
..##
.##.
##..
#...
""",
}


def grid(art):
    rows = [r for r in art.strip("\n").split("\n")]
    width = len(rows[0])
    assert all(len(r) == width for r in rows), [len(r) for r in rows]
    assert all(c in PALETTE for r in rows for c in r), {c for r in rows for c in r} - set(PALETTE)
    return rows


def svg(rows, title):
    """One <rect> per run of equal colour in a row, with crisp edges."""
    h, w = len(rows), len(rows[0])
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w * 2}" height="{h * 2}" '
           f'shape-rendering="crispEdges" role="img" aria-label="{title}">']
    for y, row in enumerate(rows):
        x = 0
        while x < w:
            end = x
            while end < w and row[end] == row[x]:
                end += 1
            if PALETTE[row[x]]:
                out.append(f'<rect x="{x}" y="{y}" width="{end - x}" height="1" fill="{PALETTE[row[x]]}"/>')
            x = end
    out.append("</svg>")
    return "\n".join(out) + "\n"


def path(art):
    """The `d` of an SVG path that draws a one-colour mark: a rectangle for each run of pixels in a row."""
    rows = art.strip("\n").split("\n")
    assert len({len(r) for r in rows}) == 1, [len(r) for r in rows]
    return "".join(f"M{m.start()} {y}h{len(m[0])}v1h-{len(m[0])}z" for y, row in enumerate(rows) for m in re.finditer("#+", row))


def png(rows, scale, background):
    """A PNG of the art, enlarged by `scale` with square pixels, on a plain background (for the previews)."""
    def rgb(hexa):
        return bytes(int(hexa[i:i + 2], 16) for i in (1, 3, 5))
    h, w = len(rows), len(rows[0])
    lines = []
    for row in rows:
        line = b"".join((rgb(PALETTE[c]) if PALETTE[c] else rgb(background)) * scale for c in row)
        lines += [line] * scale
    raw = b"".join(b"\x00" + line for line in lines)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w * scale, h * scale, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    logo, favicon = grid(LOGO), grid(FAVICON)
    page = ROOT / "app/index.html"
    html = page.read_text(encoding="utf-8")
    for name, rows in (("logo", logo), ("favicon", favicon)):
        text = svg(rows, "EMBERIZA")
        (ROOT / f"app/icons/{name}.svg").write_bytes(text.encode("utf-8"))
        stamp = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
        html, found = re.subn(rf'icons/{name}\.svg(\?v=\w+)?"', f'icons/{name}.svg?v={stamp}"', html)
        assert found == 1, f"app/index.html should link icons/{name}.svg once, found {found}"
    for name, art in MARKS.items():
        html, found = re.subn(rf'(data-art="{name}" d=")[^"]*"', rf'\g<1>{path(art)}"', html)
        assert found == 1, f'app/index.html should hold one path data-art="{name}", found {found}'
    page.write_bytes(html.encode("utf-8"))
    if len(sys.argv) > 1:
        out = Path(sys.argv[1])
        out.mkdir(parents=True, exist_ok=True)
        for name, rows in (("logo", logo), ("favicon", favicon)):
            for theme, bg in (("dark", "#0b0e13"), ("light", "#f6f7f9")):
                for scale in (1, 2, 16):
                    (out / f"{name}-{theme}-{scale}x.png").write_bytes(png(rows, scale, bg))
    print("logo.svg", len(logo[0]), "x", len(logo), "| favicon.svg", len(favicon[0]), "x", len(favicon))
