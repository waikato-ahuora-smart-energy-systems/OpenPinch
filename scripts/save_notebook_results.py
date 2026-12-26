"""Run packaged notebooks and save their results for the documentation site.

    python scripts/save_notebook_results.py [NAME ...]

Each named notebook (all of them by default) runs from a clean folder, is held
to what ``tests/support/notebook_results.py`` declares for it, and has the
outputs of its code cells written to ``docs/_data/notebook-results/``. The
docs build puts them into the notebook's page and runs nothing.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PACKAGED = ROOT / "OpenPinch" / "tutorials" / "notebooks"
SAVED = ROOT / "docs" / "_data" / "notebook-results"

# Figures load plotly.js from its CDN, so a page stays small; the dashboard
# would wait for a browser.
_SETUP = """
import plotly.io
from OpenPinch import PinchProblem, PinchWorkspace
plotly.io.renderers.default = "notebook_connected"
PinchProblem.show_dashboard = PinchWorkspace.show_dashboard = (
    lambda *_args, **_kwargs: None
)
del PinchProblem, PinchWorkspace, plotly
"""


def notebook_page(
    notebook: Mapping[str, Any], saved: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The packaged notebook with its saved outputs, for the site.

    A cell whose code has changed since the run gets no outputs.
    """
    page = copy.deepcopy(dict(notebook))
    results = {(cell["id"], cell["source"]): cell["outputs"] for cell in saved}
    number = 0
    for cell in page["cells"]:
        if cell["cell_type"] != "code":
            continue
        number += 1
        outputs = results.get((cell["id"], "".join(cell["source"])))
        cell["outputs"] = copy.deepcopy(outputs or [])
        cell["execution_count"] = None if outputs is None else number
        for output in cell["outputs"]:
            if output["output_type"] == "execute_result":
                output["execution_count"] = number
    return page


def run_notebook(
    notebook: Mapping[str, Any], folder: Path, *, check: str
) -> list[dict[str, Any]]:
    """Run a notebook in ``folder``, then ``check`` in its own names; return
    each code cell's id, source and outputs.

    Standard error (solver chatter, warnings with local paths) and plotly's
    second copy of a figure are left out, and paths are given from ``folder``.
    """
    import nbformat
    from nbclient import NotebookClient

    code = [
        nbformat.v4.new_code_cell("".join(cell["source"]))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    run = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_code_cell(_SETUP),
            *code,
            nbformat.v4.new_code_cell(check),
        ]
    )
    NotebookClient(
        run,
        timeout=None,
        kernel_name="python3",
        record_timing=False,
        resources={"metadata": {"path": str(folder)}},
    ).execute()
    ids = [cell["id"] for cell in notebook["cells"] if cell["cell_type"] == "code"]
    return [
        {
            "id": cell_id,
            "source": cell["source"],
            "outputs": [
                _tidied(output, folder)
                for output in cell["outputs"]
                if output.get("name") != "stderr"
            ],
        }
        for cell_id, cell in zip(ids, code, strict=True)
    ]


def _tidied(output: Mapping[str, Any], folder: Path) -> dict[str, Any]:
    output = json.loads(json.dumps(output))
    output.get("data", {}).pop("application/vnd.plotly.v1+json", None)
    text = json.dumps(output)
    for path in (folder.resolve(), folder):
        text = text.replace(f"{path}/", "").replace(str(path), ".")
    return json.loads(text)


def _check(name: str, text: str) -> str:
    """Code that fails unless the notebook gave its declared results."""
    return f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
from tests.support import notebook_results as _declared
assert _declared.empty_results({name!r}, globals()) == []
assert _declared.wrong_figures(
    _declared.NOTEBOOK_FIGURES[{name!r}], {text!r}, globals()
) == []
"""


def save(name: str) -> Path:
    """Run one packaged notebook and write its results; return the file."""
    notebook = json.loads((PACKAGED / name).read_text(encoding="utf-8"))
    text = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    with tempfile.TemporaryDirectory() as folder:
        saved = run_notebook(notebook, Path(folder), check=_check(name, text))
    SAVED.mkdir(parents=True, exist_ok=True)
    path = (SAVED / name).with_suffix(".json")
    path.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")
    return path


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="notebook files; all by default")
    names = parser.parse_args(arguments).names
    for name in names or sorted(path.name for path in PACKAGED.glob("*.ipynb")):
        path = save(name)
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1e3:,.0f} kB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
