"""Sphinx configuration for the OpenPinch documentation site."""

from __future__ import annotations

import os
import shutil
import sys
from datetime import datetime

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - safety net for older interpreters
    import tomli as tomllib  # type: ignore

# -- Path setup --------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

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

# The packaged tutorials are pages of the notebook series, static and without
# outputs: the build never runs them (wave 11, decision 2). They are copied
# from the package into examples/notebooks/ (git-ignored) on every build.
nb_execution_mode = "off"
_NOTEBOOK_SOURCE = os.path.join(PROJECT_ROOT, "OpenPinch", "tutorials", "notebooks")
_NOTEBOOK_PAGES = os.path.join(os.path.dirname(__file__), "examples", "notebooks")
os.makedirs(_NOTEBOOK_PAGES, exist_ok=True)
for _name in sorted(os.listdir(_NOTEBOOK_SOURCE)):
    if _name.endswith(".ipynb"):
        shutil.copyfile(
            os.path.join(_NOTEBOOK_SOURCE, _name),
            os.path.join(_NOTEBOOK_PAGES, _name),
        )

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
