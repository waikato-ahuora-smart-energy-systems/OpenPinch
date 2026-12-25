"""Sphinx configuration for the OpenPinch documentation site."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - safety net for older interpreters
    import tomli as tomllib  # type: ignore

# The build runs from docs/, and reads the package and scripts of this checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.save_notebook_results import PACKAGED, SAVED, notebook_page

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])

# -- Project information -----------------------------------------------------
project = "OpenPinch"
author = "Tim Walmsley"
current_year = datetime.now().year
copyright = f"{current_year}, {author}"


def _read_version(default: str = "0.0.0") -> str:
    """Pull the package version from ``pyproject.toml`` for consistent docs."""
    pyproject_path = os.path.join(PROJECT_ROOT, "pyproject.toml")
    try:
        with open(pyproject_path, "rb") as fh:
            data = tomllib.load(fh)
        return data["project"]["version"]
    except Exception:
        return default


release = _read_version()
version = release

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "myst_nb",
]

# The packaged tutorials are pages of the notebook series, with the results of
# a checked run: the build never runs them (user, 2026-12-25). Each is copied
# from the package into examples/notebooks/ (git-ignored) on every build, with
# the outputs scripts/save_notebook_results.py saved for its code.
nb_execution_mode = "off"
_NOTEBOOK_PAGES = os.path.join(os.path.dirname(__file__), "examples", "notebooks")
os.makedirs(_NOTEBOOK_PAGES, exist_ok=True)
for _notebook in sorted(PACKAGED.glob("*.ipynb")):
    _saved = (SAVED / _notebook.name).with_suffix(".json")
    _page = notebook_page(
        json.loads(_notebook.read_text(encoding="utf-8")),
        json.loads(_saved.read_text(encoding="utf-8")),
    )
    with open(
        os.path.join(_NOTEBOOK_PAGES, _notebook.name), "w", encoding="utf-8"
    ) as _file:
        json.dump(_page, _file, indent=1)

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
]

autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "show-inheritance": True,
}

autodoc_typehints = "description"
autoclass_content = "both"
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True

autodoc_mock_imports = [
    "openpyxl",
    "plotly",
    "pyxlsb",
    "streamlit",
    "tespy",
]

# Every cross-reference must resolve (wave 11, decision 7). Class names in
# type hints that the reference does not document are left out: those of
# Python, numpy, pandas and pydantic (no intersphinx, so the build needs no
# network), pydantic's field metadata, names autodoc reads from string
# annotations, and OpenPinch classes no page documents. Explicit roles
# (:func:, :meth:, :mod:, :doc:) are still checked.
nitpicky = True
nitpick_ignore_regex = [
    (
        "py:class",
        r"(numpy|np|pandas|pd|pydantic|annotated_types|collections|enum|pathlib"
        r"|types|abc|argparse|typing|datetime|os)\..*",
    ),
    ("py:class", r".*=.*"),
    ("py:class", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("py:class", r"'[^']*'"),
    # Prose napoleon reads as a return type ("Compressor shaft power in kW").
    ("py:class", r".* .*"),
    ("py:class", r"OpenPinch\..*"),
]

# -- Options for HTML output -------------------------------------------------
try:  # Prefer the Read the Docs theme when available
    import sphinx_rtd_theme  # type: ignore  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - fall back for local builds
    html_theme = "alabaster"
else:
    html_theme = "sphinx_rtd_theme"

html_static_path = ["_static"]
html_css_files = ["notebook-results.css"]
