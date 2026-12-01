"""Every file of the page is loaded under an address that carries its version (tools/stamp.py), so that a browser
cannot combine files of two versions from its cache after an update."""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
sys.path.insert(0, str(ROOT / "tools"))
import stamp  # noqa: E402


def test_every_module_the_page_imports_carries_the_stamp():
    for js in APP.glob("*.js"):
        text = js.read_text(encoding="utf-8")
        for target in re.findall(r"""from\s+['"](\.[^'"]+)['"]""", text) + re.findall(r"""import\(\s*['"](\.[^'"]+)['"]""", text):
            assert target.endswith("?v=dev"), f"{js.name} imports {target} without ?v=dev"
        for target in re.findall(r"""new Worker\(\s*['"]([^'"]+)['"]""", text):
            assert target.endswith("?v=dev"), f"{js.name} starts {target} without ?v=dev"


def test_the_page_loads_its_own_script_and_style_with_the_stamp():
    html = (APP / "index.html").read_text(encoding="utf-8")
    assert 'src="app.js?v=dev"' in html
    assert 'href="style.css?v=dev"' in html


def test_the_worker_passes_its_stamp_to_the_python_files():
    worker = (APP / "worker.js").read_text(encoding="utf-8")
    assert "searchParams.get('v')" in worker
    assert "py/manifest.json?v=${stamp}" in worker and "py/${f}?v=${stamp}" in worker


def test_stamping_replaces_every_mark(tmp_path):
    copy = tmp_path / "app"
    shutil.copytree(APP, copy, ignore=shutil.ignore_patterns("py"))
    before = sum(f.read_text(encoding="utf-8").count("?v=dev") for f in stamp.files(copy))
    assert before >= 7
    assert stamp.stamp("0e5f1fa123", copy) == before
    for f in stamp.files(copy):
        text = f.read_text(encoding="utf-8")
        assert "?v=dev" not in text
    assert "./options.js?v=0e5f1fa123" in (copy / "app.js").read_text(encoding="utf-8")


def test_the_workflow_stamps_before_it_publishes():
    workflow = (ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    assert workflow.index("tools/stamp.py") < workflow.index("upload-pages-artifact")
