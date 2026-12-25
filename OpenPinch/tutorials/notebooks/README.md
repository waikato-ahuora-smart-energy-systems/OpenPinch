# Packaged tutorial notebooks

## Overview
Jupyter notebooks (`01` to `25`) shipped inside the wheel; the `__init__.py` holds only a docstring so `importlib.resources` can find the data. `OpenPinch/resources.py` lists, describes and copies them. Each notebook's `metadata["openpinch"]` block gives its title and topics (the title falls back to the file stem) [resources.py:_notebook_metadata], and they run from first solve and core curves through heat pumps, cogeneration, heat exchanger network synthesis, and exports.

## Interface
- Data files: `01_first_solve_and_core_curves.ipynb` to `25_heat_pumps_on_real_networks.ipynb`; the numbered sequence covers first solves, focused and total-site targeting, multi-segment streams, workspaces and persistence, multiperiod integration, area, cost and exergy, heat pumps and refrigeration, vapour compression, process MVR, cogeneration, energy transfer, HEN synthesis, results and exports, utility placement, heat pump network design, organic Rankine cycles, site and retrofit network design, prices, objectives and carbon, your own data, and heat pumps on real networks.
- Loaders (outside this directory): `list_notebooks`, `notebook_metadata`, `copy_notebook` in `OpenPinch/resources.py`.
- Subdirectories: none.

## Invariants
- A file is listed as a notebook only if its name ends in `.ipynb`. [resources.py:list_notebooks]
- `copy_notebook` treats the destination as a directory when it exists as one or ends with a path separator. [resources.py:_names_directory]
- An unknown name raises `FileNotFoundError` listing the available names. [resources.py:_resolve_resource]
- Every notebook produces the results declared for it in `NOTEBOOK_RESULTS`, none of them missing, zero or empty. [tests/support/notebook_results.py]
- Every notebook quotes figures from its own run, and each one declared in `NOTEBOOK_FIGURES` is in the text and matches the run. It shows no printed objects over 400 characters, and raises no warning outside `EXPECTED_WARNINGS`, which its text explains. [tests/support/notebook_results.py]

## Side Effects
- None in this directory. `copy_notebook` writes the file and creates the parent directory. [resources.py:copy_notebook]

## Verification
- Run: `uv run --no-sync pytest tests/packaging/test_notebooks.py`
