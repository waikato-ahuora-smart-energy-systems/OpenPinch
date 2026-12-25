"""The notebook pages of the site: packaged text and code, saved results."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pytest

from OpenPinch.resources import list_notebooks
from scripts.save_notebook_results import notebook_page, run_notebook

ROOT = Path(__file__).resolve().parents[2]
PACKAGED = ROOT / "OpenPinch" / "tutorials" / "notebooks"
SAVED = ROOT / "docs" / "_data" / "notebook-results"


def _notebook(*sources: str) -> dict:
    cells = [nbformat.v4.new_code_cell(source) for source in sources]
    for index, cell in enumerate(cells, start=1):
        cell["id"] = f"cell-{index:02d}"
    return nbformat.v4.new_notebook(cells=cells)


def test_a_run_keeps_what_a_reader_sees_and_leaves_out_the_rest(tmp_path) -> None:
    notebook = _notebook(
        "import sys, pathlib\nprint('off', file=sys.stderr)\ntotal = 42",
        "print(pathlib.Path('out.csv').resolve())\ntotal",
    )

    saved = run_notebook(notebook, tmp_path, check="assert total == 42")

    assert [cell["id"] for cell in saved] == ["cell-01", "cell-02"]
    assert saved[0]["outputs"] == []
    printed, shown = saved[1]["outputs"]
    assert printed["text"] == "out.csv\n"
    assert shown["data"]["text/plain"] == "42"


def test_a_run_that_fails_its_check_is_not_saved(tmp_path) -> None:
    with pytest.raises(Exception, match="only 41"):
        run_notebook(
            _notebook("total = 41"), tmp_path, check="assert total == 42, 'only 41'"
        )


def test_a_page_shows_results_only_for_the_code_they_came_from() -> None:
    notebook = _notebook("1 + 1", "2 + 2")
    output = nbformat.v4.new_output(
        "execute_result", {"text/plain": "2"}, execution_count=1
    )
    saved = [
        {"id": "cell-01", "source": "1 + 1", "outputs": [output]},
        {"id": "cell-02", "source": "2 + 3", "outputs": [output]},
    ]

    page = notebook_page(notebook, saved)

    assert [cell["outputs"] for cell in page["cells"]] == [[output], []]
    assert [cell["execution_count"] for cell in page["cells"]] == [1, None]
    assert notebook["cells"][0]["outputs"] == []


@pytest.mark.parametrize("name", list_notebooks())
def test_every_notebook_has_the_results_of_its_code(name: str) -> None:
    # After a change to a notebook's code, rerun
    # scripts/save_notebook_results.py NAME.
    notebook = json.loads((PACKAGED / name).read_text(encoding="utf-8"))
    text = (SAVED / name).with_suffix(".json").read_text(encoding="utf-8")

    assert [(cell["id"], cell["source"]) for cell in json.loads(text)] == [
        (cell["id"], "".join(cell["source"]))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    assert any(cell["outputs"] for cell in json.loads(text))
    for private in ("/Users/", "/home/", "/private/", "/var/folders/"):
        assert private not in text
