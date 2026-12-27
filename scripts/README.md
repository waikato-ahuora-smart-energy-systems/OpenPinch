# Repository scripts

## Overview
CI, release, toolchain and fixture-generation helpers. They are not part of the `OpenPinch`
package and sit outside its namespace; there is no `scripts/__init__.py`, and tests import some of
them as `scripts.<name>`. Most are invoked by the GitHub workflows in `.github/workflows` or by a
developer from the repository root. The scripts that import `OpenPinch` need an environment where
the package is installed.

## Interface
CI and release
- `ci_local.sh` (`ci_local.sh`): bash. Runs CI lanes locally (`lint unit docs tespy performance
  solver notebooks build`, plus `quick` and `all`; `--linux` reruns inside a Docker container).
  Its performance lane runs with `OPENPINCH_TEST_REAL_POOLS=1`, as CI's does.
  Called by `.githooks/pre-push`; documented in `README.md` and `AGENTS.md`.
- `check_lockfile_version.py` (`check_lockfile_version.py`): exits 1 when the editable `openpinch`
  entry in `uv.lock` is missing or differs from `pyproject.toml`. Used by `ci.yml` and `bump-version.yml`, and by
  the `lint` lane of `ci_local.sh`.
- `check_release_version.py` (`check_release_version.py`): `read_project_version`,
  `validate_version_advance`; prints a strict `X.Y.Z` version, optionally requiring it to exceed
  `--base-pyproject`. Used by `ci.yml`, `release.yml`, `bump-version.yml`.
- `release_plan.py` (`release_plan.py`): `decide`, `parse`, `expected_files`, `UnsafeRelease`;
  prints `publish=true|false` from tag and release listings and whether PyPI holds the version.
  Used by `release.yml`.
- `pypi_version_state.py` (`pypi_version_state.py`): `version_state`, `LookupFailed`; prints `present`
  (HTTP 200) or `absent` (404) for an OpenPinch version on PyPI and exits 1 on any other answer.
  Used by `release.yml` and the Version bump check in `ci.yml`.
- `build_dist.py` (`build_dist.py`): builds sdist and wheel into `dist/` (or `--output-dir`).
- `build_docs.py` (`build_docs.py`): builds the Sphinx HTML tree with `--fail-on-warning`
  into `docs/_build/html` (or `--output-dir`).
- `artifact_install_smoke.py` (`artifact_install_smoke.py`): `is_checkout_source_import`; smoke-checks
  an installed wheel (`--surface core|tespy`). Used by `ci.yml` and `ci_local.sh`.
- `optional_install_smoke.py` (`optional_install_smoke.py`): smoke-checks an install surface
  (`core dashboard notebook brayton_cycle tespy synthesis highs couenne full`). Used by `ci.yml` and `ci_local.sh`.

Developer tooling
- `update_toolchain.py` (`update_toolchain.py`): runs `uv python install`, `uv python pin`,
  `uv lock --upgrade` and `uv sync` for the version in `.python-version`.
- `save_notebook_results.py` (`save_notebook_results.py`): `run_notebook`, `notebook_page`; runs
  packaged notebooks (all, or the names given), holds each to what `tests/support/notebook_results.py`
  declares, and writes its outputs to `docs/_data/notebook-results/`. `docs/conf.py` puts them into the
  notebook's page. Run it for a notebook whose code changed: `tests/packaging/test_notebook_pages.py`
  fails until then.
- `format_repo.py` (`format_repo.py`): runs `uv run --group dev ruff format .`.
- `select_tests.py` (`select_tests.py`): `build_map`, `select_tests`, `changed_files`, `find_test_importers`,
  `Selection`.
  `build --records <dir> --output <map.json>` joins the records of a unit run with
  `record_test_map.py` into a JSON map from each `OpenPinch/` source file to the test files that
  ran it; `select --map <map.json> [--base origin/develop]` prints the test files a branch's
  changes can affect, one per line, or `tests` for the whole suite. Used by the unit lane of
  `ci.yml`: main-bound runs build the map and publish it as the `test-map` artifact, and pull
  requests into `develop` select from the latest release run's map.
- `record_test_map.py` (`record_test_map.py`): `Recorder`; a pytest plugin, loaded with
  `-p scripts.record_test_map --test-map-records=<dir>`. Each process that runs tests writes
  `<dir>/record-<worker>.json` (`record-main.json` without `pytest-xdist`): for each `OpenPinch/` source
  file, the test files that started one of its functions. Used by the main-bound runs of the unit lane of `ci.yml`.

Generators
- `generate_analysis_catalog.py` (`generate_analysis_catalog.py`): `render_catalog`, `DESTINATION`;
  writes `docs/_data/analysis-methods.csv` from `METHOD_CATALOG`.
- `generate_configuration_reference.py` (`generate_configuration_reference.py`): `render_reference`,
  `DESTINATION`; writes `docs/_data/configuration-options.inc` from `configuration_options()`.
- `generate_tutorial_coverage.py` (`generate_tutorial_coverage.py`): writes
  `docs/_data/tutorial-coverage.csv` by introspecting the public accessors and notebook metadata (`render_manifest`),
  and `docs/_data/tutorial-option-coverage.csv` from `KEY_OPTIONS` (`render_option_manifest`): each key option of a
  mapped operation with the source text that shows it and the notebook that demonstrates it, or "not yet demonstrated".
  Also `docs/_data/configuration-option-coverage.csv` (`render_configuration_manifest`): every configuration option with
  the first notebook or guide that names it. `option_coverage` raises for an option that is neither shown nor in
  `REFERENCE_ONLY_OPTIONS`, and for a listed option that is shown or no longer exists.
- `generate_hpr_performance_map_contract.py` (`generate_hpr_performance_map_contract.py`):
  `render_contract_resources`, `check_contract_resources`, `write_contract_resources`
  (`--check` or `--write`); owns `OpenPinch/contracts/resources/hpr_performance_map`.

OpenHENS migration and benchmarks (manual, not run in CI)
- `convert_openhens_fixtures.py` (`convert_openhens_fixtures.py`): `parse_openhens_csv`,
  `convert_case_to_target_input`, `write_migration_fixtures`, `ConversionError`; converts OpenHENS
  CSV cases to JSON fixtures (needs `--write`).
- `compare_openhens_openpinch_top5.py` (`compare_openhens_openpinch_top5.py`): runs OpenHENS and
  OpenPinch on fixture cases and writes top-5 comparison CSV and Markdown reports.
- `benchmark_performance.py` (`benchmark_performance.py`): `time_hens_depth_case`,
  `time_hens_depth_case_with_timeout`, `summarize_hens_depth_comparisons`,
  `small_hens_benchmark_cases`, `resolve_hens_case`, `acceptance_metrics`,
  `network_meets_pinch_targets`, `pdm_topology_summary`, `compare_acceptance`,
  `BenchmarkSolverCallTracer`, `BenchmarkTraceExecutor`; non-gating HEN synthesis search-depth
  benchmark writing incremental JSON. `--hens-case` takes an OpenHENS fixture, a packaged sample
  case (for example `pulp_mill.json`, the large manual case) or a path; `--baseline-json`
  compares acceptance metrics with an earlier run's JSON.
- `benchmark_hpr_search.py` (`benchmark_hpr_search.py`): `run_case`, `summarise`, `CASES`; runs the default Carnot (or, with `--cycle vapour_compression`, vapour compression) heat pump or refrigeration target on seven sample cases and duties under `HPR_SEARCH_SEED` 0 to `--seeds`-1 (default 8), at `--restarts` (default the search's own; a vapour compression target has neither and runs once, `seeds`, `search_settings`), with `--options` (JSON) added to every run, on `--workers` processes, writes one JSON line per run to `--out` and prints each case's worst gap to the best objective seen (in this run and any `--reference` files, matched by case, duty, cycle and options, so a run with other `--options` is never compared with one without; records without a cycle are Carnot, records without options have none) and its mean time. Non-gating; it takes minutes.
- `benchmark_nine_stream.py` (`benchmark_nine_stream.py`): `compare_to_expected`; the live-solver
  nine-stream OpenHENS run with eight workers, checked against the expected values. Can take
  hours, no CI use.

- Subdirectories: none.

## Invariants
- Release versions must match `X.Y.Z` exactly and, with a base file, be no lower than it; an equal
  version re-releases one merged into main but never published, and the CI job refuses it once
  its tag exists [check_release_version.py:validate_version_advance].
- `select_tests.py` selects test files, never single tests. A changed test file also selects the
  test files that import from it, transitively, since the map sees only package code; mapped
  test files the branch deleted are dropped [select_tests.py:select_tests, find_test_importers].
  It always adds the test files the map never saw (they run no package code). A change outside
  `OpenPinch/` and `tests/` (docs, scripts, examples, workflows) or to a package `README.md` also
  adds every file under `tests/packaging/` and `tests/architecture/`, and a changed Python file
  there adds the test files whose text names its module. It selects
  the whole suite when a change cannot be traced: `pyproject.toml`, `uv.lock`, `.python-version`, `pytest.ini`,
  any file under `tests/` other than a `test_*.py`, package data under `OpenPinch/`, or a source
  file missing from the map (new, renamed, or only run at import)
  [select_tests.py:select_tests, _untraceable]. A stale map can miss a test; the full suite stays the
  backstop. `build` exits 1 and writes no map when the folder holds no records, only records without
  entries, or a record that its process began and never filled [select_tests.py:main].
- `record_test_map.py` records every thread of the process, but not its child processes, and not code
  run while pytest collects. It uses `sys.monitoring` tool id 4 (coverage uses 1) and stops the run when
  another tool holds it. It switches each function off after its first start and all on again
  when the test file changes, which also restarts the events of coverage's `sys.monitoring` core; what
  coverage measures stays the same [record_test_map.py:Recorder, pytest_configure].
- A release is skipped only when its GitHub release has both the wheel and sdist attached; when the version is not already released, a lower
  version than any existing tag, a tag on another commit, or a version on PyPI (`--on-pypi`,
  which `release.yml` passes when PyPI holds it) with no tag or release, is an error (exit 1)
  [release_plan.py:decide].
- The CSV generators write a fixed column order. `generate_tutorial_coverage.py` and `generate_hpr_performance_map_contract.py` write LF line endings on every platform, but `generate_analysis_catalog.py` calls `write_text` without `newline=""`, so it writes CRLF on Windows; HPR resources are
  sorted-key JSON, and the fixture version is pinned so golden files do not change with the
  installed release [generate_hpr_performance_map_contract.py:FIXTURE_GENERATOR_VERSION].
- `artifact_install_smoke.py` must run against the installed wheel, not the checkout
  [artifact_install_smoke.py:is_checkout_source_import].
- The `core` smoke surface requires optional packages such as plotly and tespy to be absent from the environment, so run it in a core-only install
  [optional_install_smoke.py:_check_core_surface].
- The converter rejects OpenHENS cases whose exchange, heating and cooling economics differ, because
  OpenPinch costing has one set [convert_openhens_fixtures.py:_validate_costing_can_use_openpinch_configuration].
- A benchmark record's acceptance metrics count only successful PDM networks whose hot and cold
  utility in every period is within max(1e-3 kW, 1e-6 relative) of the pinch target, above or below, at that
  network's own dt_cont multiplier; topologies are distinct sets of active matches (recovery
  matches by stage), whatever their duties. Heuristic pinch design networks are summarised the same way under
  `heuristic`, and `combined_distinct_target_meeting_topologies` counts both; the heuristic stage is labelled
  `heuristic_pdm` and evolution seeded from either pinch design method `direct_evm_from_pdm`
  [benchmark_performance.py:network_meets_pinch_targets, pdm_topology_summary, acceptance_metrics, _stage_label].
- The benchmark trace executor runs tasks one at a time and returns every outcome the delegate gives for a task, so the
  extra networks of a pinch design or heuristic task are kept [benchmark_performance.py:BenchmarkTraceExecutor.execute].
- The OpenHENS comparison needs an OpenHENS checkout that exposes the modules it imports
  [compare_openhens_openpinch_top5.py:_supported_openhens_checkout].
- Public members of the target, all-period, design and plot accessors (and their batch counterparts) need a tutorial mapping or an entry in
  `UNDER_DEVELOPMENT_METHODS`, or generation raises `KeyError`; `PinchProblem` and `PinchWorkspace` fall back to a default notebook
  [generate_tutorial_coverage.py:UNDER_DEVELOPMENT_METHODS].

## Side Effects
- Subprocesses: `build_dist.py` (`python -m build` or `uv run`), `build_docs.py` (sphinx),
  `format_repo.py`, `update_toolchain.py` (uv), `artifact_install_smoke.py` (`python -m OpenPinch
  notebook --help`; with `--surface tespy` it temporarily replaces `cascade.solve_hpr_placement` and runs a real TESPy target and map build), `optional_install_smoke.py` (calls `OpenPinch.__main__.main` in process and imports optional modules), `ci_local.sh` (uv, pytest, coverage, docker, git).
- `benchmark_hpr_search.py` starts `--workers` processes and writes `--out` (JSON lines) [benchmark_hpr_search.py:main].
- `build_dist.py` deletes stale `openpinch-*` wheels, sdists and attestation files in the output
  directory before building [build_dist.py:_clean_output_dir].
- `ci_local.sh` creates `reports/`; its `build` lane removes and recreates `dist/` [ci_local.sh:lane_build]; it syncs the uv environment;
  the `solver` lane may download IDAES extensions.
- `update_toolchain.py` changes the pinned Python, `uv.lock` and the synced environment
  [update_toolchain.py:main].
- Writes repository files: `generate_analysis_catalog.py`, `generate_configuration_reference.py`, `generate_tutorial_coverage.py`,
  `generate_hpr_performance_map_contract.py --write`, `convert_openhens_fixtures.py --write`
  (fixtures under `tests/fixtures/openhens`, packaged sample cases and adapter snapshots).
- `compare_openhens_openpinch_top5.py` writes into `--output-dir` (default `docs/developer/openhens-openpinch-top5-comparison`), temporarily edits `sys.path` and
  `sys.modules`, prepends `~/.idaes/bin` to `PATH` without restoring it, uses temporary directories, and spawns
  multiprocessing workers [compare_openhens_openpinch_top5.py:_configure_solver_path].
- `benchmark_performance.py` forks worker processes (POSIX only: it requests the `fork` start method), monkeypatches
  `solver_backend.solve_pyomo_model` while tracing, runs solvers, and writes the JSON results file
  (default under `results/`) [benchmark_performance.py:BenchmarkSolverCallTracer.patched_backend].
- `benchmark_nine_stream.py` runs the full OpenHENS workflow with the local solvers and imports the
  helpers in `tests/analysis/heat_exchanger_networks/test_solver_regressions.py` when run.
- `release_plan.py` reads the tag and release files named on its command line.
- `select_tests.py select` runs `git merge-base`, `git diff` and `git ls-files`; `build` writes the
  map file named by `--output`, creating its folder.
- `record_test_map.py` creates the folder named by `--test-map-records` and first deletes the
  `record-*.json` files of an earlier run there.

## Verification
- Run: `uv run --no-sync pytest tests/packaging` (covers the build, release, entrypoint and workflow
  scripts; the generators and OpenHENS tools are covered by
  `tests/application/test_analysis_contracts.py`, `tests/contracts/test_hpr_performance_map.py`,
  `tests/analysis/heat_exchanger_networks/test_benchmark_performance.py` and
  `tests/analysis/heat_exchanger_networks/test_heat_exchanger_network_array_adapter.py`).
- `generate_tutorial_coverage.py`: `tests/packaging/test_tutorial_coverage.py` compares `render_manifest`, `render_option_manifest` and `render_configuration_manifest` with the committed CSVs, and checks that a demonstrated option's source text is in its notebook's code cells.
- `format_repo.py` and `update_toolchain.py` have no direct test of their own beyond
  `tests/packaging/test_packaging_metadata.py` for the latter.
