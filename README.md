# OpenPinch

[![CI](https://github.com/waikato-ahuora-smart-energy-systems/OpenPinch/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/waikato-ahuora-smart-energy-systems/OpenPinch/actions/workflows/ci.yml)
[![Documentation Status](https://readthedocs.org/projects/openpinch/badge/?version=latest)](https://openpinch.readthedocs.io/en/latest/)
[![PyPI version](https://img.shields.io/pypi/v/openpinch.svg)](https://pypi.org/project/OpenPinch/)
[![Python versions](https://img.shields.io/pypi/pyversions/openpinch.svg)](https://pypi.org/project/OpenPinch/)
[![License: MIT](https://img.shields.io/github/license/waikato-ahuora-smart-energy-systems/OpenPinch.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23619779.svg)](https://doi.org/10.5281/zenodo.23619779)

OpenPinch is an open-source Python toolkit for advanced Pinch Analysis and
Total Site Integration. It supports direct and indirect heat integration
targeting, graph interpretation, Heat Pump and refrigeration screening, exergy
and cogeneration post-processing, heat exchanger network synthesis,
multi-period analysis, stream piece-wise linearisation (for variable heat capacity
and phase change streams), and file-backed or schema-first workflows.

Full documentation is available at
https://openpinch.readthedocs.io/en/latest/.

## Install

Install the base package for validation, targeting, summaries, and schema-first
Python workflows:

```bash
python -m pip install openpinch
```

Install optional extras only for the workflows that need them:

```bash
python -m pip install "openpinch[notebook]"      # Jupyter kernel, Plotly graphs, Excel I/O
python -m pip install "openpinch[dashboard]"     # Streamlit dashboard
python -m pip install "openpinch[synthesis]"     # HEN synthesis: Pyomo, HiGHS and Ipopt
python -m pip install "openpinch[brayton_cycle]" # alias of the tespy extra; Brayton targeting is unavailable
python -m pip install "openpinch[tespy]"          # TESPy HPR targeting and performance maps
python -m pip install "openpinch[full]"          # all optional surfaces, including synthesis
```

OpenPinch supports Python 3.12, 3.13 and 3.14 (`>=3.12`); development uses
the version in `.python-version`.

The `synthesis` extra installs Pyomo, HiGHS and Ipopt, which pinch design and
network evolution need. The thermal derivative's default solver, Couenne,
comes with the `couenne` extra (and with `full`) through the IDAES solver
download; without it that step runs on MindtPy (HiGHS and Ipopt), with a
warning. To add Couenne:

```bash
python -m pip install "openpinch[synthesis,couenne]"
idaes get-extensions
```

## First Solve

OpenPinch exposes two package-root workflow classes. Use `PinchProblem` for one
case and `PinchWorkspace` for named cases and scenarios.

```python
from OpenPinch import PinchProblem

problem = PinchProblem(
    {
        "streams": [
            {
                "name": "Hot feed",
                "zone": "Process",
                "t_supply": 180.0,
                "t_target": 80.0,
                "heat_flow": 1000.0,
            },
            {
                "name": "Cold feed",
                "zone": "Process",
                "t_supply": 20.0,
                "t_target": 120.0,
                "heat_flow": 800.0,
            },
        ],
        "utilities": [],
    },
    project_name="First solve",
)
problem.validate()
problem.target.all_heat_integration()

print(problem.summary_frame())
```

Analysis is explicit: named methods execute work, while summaries, reports,
plots, and exports consume prepared or cached state.

## Packaged Resources

OpenPinch ships maintained sample cases and notebook workflows. The resource
helpers below are useful repository tooling, but are not compatibility
protected:

```python
from OpenPinch.resources import (
    list_notebooks,
    list_sample_cases,
    notebook_metadata,
    sample_case_metadata,
)

print(list_sample_cases())
print(sample_case_metadata("basic_pinch.json").description)
print(list_notebooks())
print(notebook_metadata("01_first_solve_and_core_curves.ipynb").title)
```

Copy the notebook series from the CLI:

```bash
openpinch notebook -o notebooks
```

Notebooks and sample cases live in `OpenPinch/tutorials/notebooks` and
`OpenPinch/tutorials/sample_cases`, with discovery and copying available through
`OpenPinch.resources`.

The twenty-five-notebook series progresses from first solve through multiperiod
HPR, cogeneration, HEN synthesis, heat pump network design, ORC, site and
retrofit design, prices and objectives, and publication workflows.

The CLI copies notebooks (`openpinch notebook`) and writes the contract JSON
Schemas (`openpinch schema -o DIR`). Solves, validation, graph export, Excel
export, dashboards, and advanced targeting happen through Python.

## Documentation Map

- Getting started: https://openpinch.readthedocs.io/en/latest/getting-started.html
- Workflow choice: https://openpinch.readthedocs.io/en/latest/overview/workflow-map.html
- Guides: https://openpinch.readthedocs.io/en/latest/guides/index.html
- API reference: https://openpinch.readthedocs.io/en/latest/api/index.html

## Testing

Run the same checks as CI on your own machine with one command:

```bash
scripts/ci_local.sh          # lint, unit tests with 95% coverage, docs, build + wheel smoke test
scripts/ci_local.sh quick    # lint + unit tests, stop at the first failure
scripts/ci_local.sh all      # every lane, including TESPy, performance, solver and notebooks
scripts/ci_local.sh solver   # any lane by name: lint unit docs tespy performance solver notebooks build
scripts/ci_local.sh --linux notebooks  # run inside a Linux x86_64 container, like the CI runners (needs Docker)
```

CI runs on Linux x86_64. Numerical searches (for example the heat pump notebooks) can
behave slightly differently on macOS arm64, so use `--linux` to reproduce a CI-only failure;
on Apple silicon it runs under emulation and is slower.

It syncs the locked environment with `uv` first and prints a pass/fail summary per lane.
The solver lane downloads the IDAES solver binaries on first use.

CI does this on pull requests into `develop`, with the map from the latest release
run. To run only the unit tests a branch can affect locally, build a map of which
test files run which source files once, then select from it. Rebuild the map after large changes; a
change the map cannot trace (dependencies, conftests, test helpers, package data, a new
source file) selects the whole suite. The first command records which test files run which
source files with a pytest plugin, `scripts/record_test_map.py`, which adds a few percent
to the run's time.

```bash
uv run --no-sync pytest -n auto -p scripts.record_test_map --test-map-records=reports/test-map-records -m "not solver and not tespy and not performance and not docs" --hypothesis-seed=20260715
uv run --no-sync python scripts/select_tests.py build --records reports/test-map-records --output reports/test-map.json
uv run --no-sync pytest $(uv run --no-sync python scripts/select_tests.py select --map reports/test-map.json) -m "not solver and not tespy and not performance and not docs" --hypothesis-seed=20260715
```

To have this run automatically before every `git push`, enable the repository's
hooks once per clone (skip a run with `git push --no-verify`):

```bash
git config core.hooksPath .githooks
```

Before pushing work meant for `main`, also run `scripts/ci_local.sh all`, which adds the
TESPy, performance, solver and notebook lanes. CI runs the solver lane on every
pull request, without the packaged notebook runs except for pull requests into
`main`; it runs the performance lane only for pull requests into `main`.

The script does not run every CI lane. CI also runs the lowest-allowed-versions `floors` lane
and the Python 3.12 and 3.13 unit lanes (both for pull requests into `main` only), the wheel smoke tests of the optional surfaces
and other operating systems, and the dependency audit.

Ubuntu runs the complete CI suite. For pull requests into `main` and releases,
Windows and macOS also install the generated wheel and verify the core import,
CLI, and packaged resources. Tests marked
`solver` require external solver binaries; CI installs the IDAES extensions
and runs them on every pull request and release (the packaged notebook runs
only for pull requests into `main` and releases).

## Release Process

The first merge into `develop` after a release automatically bumps the patch
version (`bump-version.yml`); bump minor or major yourself with
`uvx bump-my-version bump minor`. Merge the `develop → main` pull request once
**CI OK (main)** is green. Every push to `main` runs the full CI suite; when the
version has no `v<version>` tag yet, `release.yml` publishes the wheel and sdist
that CI built to PyPI through the protected `pypi` environment, then creates
the tag and GitHub release. See
[Releasing](docs/developer/releasing.rst) for details and recovery.

Build the documentation locally:

```bash
uv run scripts/build_docs.py
```

## History and Citation

OpenPinch started in 2011 as an Excel workbook with macros. The Python
implementation began in 2021 to make the workflows scriptable and testable.

In publications and forks, please cite and link the foundational article and
this repository:

Timothy Gordon Walmsley, 2026. OpenPinch: An Open-Source Python Library for
Advanced Pinch Analysis and Total Site Integration. Process Integration and
Optimization for Sustainability. https://doi.org/10.1007/s41660-026-00729-6

Each release of the software is archived on Zenodo with its own DOI. The DOI
https://doi.org/10.5281/zenodo.23619779 always resolves to the latest release;
cite the DOI of the version you used, listed on its Zenodo page.

## Contributors

Founder: Tim Walmsley, University of Waikato

Stephen Burroughs, Benjamin Lincoln, Alex Geary, Harrison Whiting, Khang Tran,
Roger Padulles, Jasper Walden, Caleb Archer

## License

OpenPinch is released under the MIT License. See `LICENSE` for details.
