"""Gives the addresses of the page's own files the version they belong to, so that a browser cannot mix two versions.

    python tools/stamp.py [stamp] [folder]

GitHub Pages lets a browser keep each file for 10 minutes ("Cache-Control: max-age=600"). Right after an update, a
browser can take the new index.html together with an app.js, a module or a Python file it kept from the version
before. The page then breaks in odd ways, such as an empty glossary or "drawers[name] is not a function".

In the repository, the page loads its own files with the stamp "dev": style.css?v=dev, app.js?v=dev, the modules that
app.js imports and worker.js?v=dev. The worker passes its own stamp on to the manifest and the Python files. Before
publishing, the Pages workflow (.github/workflows/pages.yml) runs this script on its copy of app/, which replaces every
"?v=dev" with "?v=<stamp>", the commit. Each version then has its own addresses, and a browser can only combine the
files of one version. The development server sends "Cache-Control: no-store", so "dev" is enough there.

Without a stamp, a hash of the folder's files is used. The model files and the libraries from CDNs are not touched:
their addresses carry their own versions.
"""
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARK = "?v=dev"


def files(folder):
    """The files that hold stamped addresses: index.html and the JavaScript of the page."""
    folder = Path(folder)
    return [folder / "index.html", *sorted(folder.glob("*.js"))]


def stamp(value, folder=ROOT / "app"):
    """Replaces every "?v=dev" in the folder's index.html and JavaScript with "?v=<value>". Returns how many."""
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,40}", value):
        raise ValueError(f"A stamp is letters, digits, dots, dashes and underscores: {value!r}")
    count = 0
    for f in files(folder):
        text = f.read_bytes().decode("utf-8")
        if MARK in text:
            count += text.count(MARK)
            f.write_bytes(text.replace(MARK, f"?v={value}").encode("utf-8"))
    return count


def content_hash(folder):
    digest = hashlib.sha256()
    for f in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
        digest.update(f.relative_to(folder).as_posix().encode() + b"\0" + f.read_bytes())
    return digest.hexdigest()[:10]


if __name__ == "__main__":
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "app"
    value = sys.argv[1] if len(sys.argv) > 1 else content_hash(folder)
    n = stamp(value, folder)
    if n == 0:
        sys.exit(f"No address with {MARK} was found in {folder}: is it stamped already?")
    print(f"{n} addresses stamped with ?v={value}")
