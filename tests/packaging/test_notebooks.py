"""Executable contract checks for the packaged process-engineer tutorials."""

from __future__ import annotations

import ast
import csv
import json
import re
import tomllib
import warnings
from pathlib import Path
from typing import Any, NamedTuple

import nbformat
import pytest
from hypothesis import given
from hypothesis import strategies as st

from OpenPinch.resources import (
    copy_notebook,
    list_notebooks,
    list_sample_cases,
    notebook_metadata,
    read_sample_case,
    sample_case_metadata,
)
from tests.support.notebook_results import (
    NOTEBOOK_FIGURES,
    NOTEBOOK_RESULTS,
    empty_results,
    is_raw_output,
    unexplained_warnings,
    wrong_figures,
)

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs" / "_data" / "tutorial-coverage.csv"
FORBIDDEN_IMPORT_PREFIXES = (
    "OpenPinch.analysis",
    "OpenPinch.application",
    "OpenPinch.contracts",
    "OpenPinch.domain",
    "OpenPinch.presentation",
)
ALLOWED_SPECIALIST_IMPORTS = frozenset(
    {
        "OpenPinch.analysis.heat_exchanger_networks.results.record",
        "OpenPinch.contracts.hpr",
        "OpenPinch.contracts.hpr_performance_map",
        "OpenPinch.presentation.reporting.hpr",
    }
)


def _manifest_rows() -> list[dict[str, str]]:
    """Return the manifest rows a notebook demonstrates.

    Public methods still under development have no tutorial and are left out.
    """
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        return [
            row
            for row in csv.DictReader(stream)
            if row["coverage_status"] != "unmapped; under development"
        ]


EXPECTED_NOTEBOOKS = sorted({row["primary_tutorial"] for row in _manifest_rows()})
TUTORIAL_NAMES = st.sampled_from(EXPECTED_NOTEBOOKS)


def _load_notebook(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _copied_notebook(tmp_path: Path, name: str) -> dict:
    return _load_notebook(copy_notebook(name, tmp_path / name))


def _code_sources(notebook: dict) -> list[str]:
    return [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]


def _combined_source(notebook: dict) -> str:
    return "\n".join(_code_sources(notebook))


def _markdown_text(notebook: dict) -> str:
    return "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )


class _NotebookRun(NamedTuple):
    namespace: dict[str, Any]
    warnings: list[str]
    shown: list[Any]


def _run_cell(source: str, label: str, namespace: dict[str, Any]) -> Any:
    """Run a cell; return its last expression, which Jupyter would show."""
    tree = ast.parse(source, filename=label)
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    exec(compile(tree, label, "exec"), namespace)
    return None if last is None else eval(compile(last, label, "eval"), namespace)


def _execute_notebook(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> _NotebookRun:
    namespace = {"__name__": "__main__"}
    shown: list[Any] = []
    messages: list[str] = []
    monkeypatch.setattr("IPython.display.display", lambda *items: shown.extend(items))
    notebook = _copied_notebook(tmp_path, name)
    for index, source in enumerate(_code_sources(notebook), start=1):
        try:
            with warnings.catch_warnings(record=True) as raised:
                warnings.simplefilter("always")
                shown.append(_run_cell(source, f"{name}:cell-{index}", namespace))
            messages += [
                str(item.message) for item in raised if item.category is UserWarning
            ]
        except Exception as error:
            # Structured solver diagnostics (e.g. HPRTargetingError) explain
            # *why* a cell failed; include them so CI logs are actionable.
            diagnostics = getattr(error, "diagnostics", None)
            detail = (
                f": {error}\n{diagnostics.model_dump_json(indent=1)}"
                if hasattr(diagnostics, "model_dump_json")
                else f": {type(error).__name__}: {error}"
            )
            raise AssertionError(
                f"{name} failed in code cell {index}{detail}"
            ) from error
    return _NotebookRun(namespace, messages, shown)


def test_utility_placement_has_one_executable_thermodynamic_notebook() -> None:
    names = [
        path.name
        for path in (ROOT / "OpenPinch" / "tutorials" / "notebooks").glob("*.ipynb")
        if "utility_placement" in path.name
    ]

    assert names == ["19_utility_placement_optimisation.ipynb"]
    notebook = _load_notebook(
        ROOT
        / "OpenPinch"
        / "tutorials"
        / "notebooks"
        / "19_utility_placement_optimisation.ipynb"
    )
    source = _combined_source(notebook)
    assert source.count("target.utility_placement(") == 2
    assert source.count("isothermal=4") == 2
    assert source.count("sensible=0") == 2
    assert 'zone="Almond"' in source
    assert "base_target" not in source
    assert "isothermal_level_count" not in source
    assert "sensible_level_count" not in source
    assert "monetary" not in source.lower()
    assert "cogeneration_eligible" not in source
    assert "process_maximum_duties" not in source
    assert "maximum_duties=" not in source
    assert "process_evidence.best.fallback_penalty" in source
    assert 'process_evidence.termination.model_dump(mode="json")' in source
    assert 'site_evidence.termination.model_dump(mode="json")' in source
    assert "display(level_table)" in source
    assert "display(search_table)" in source
    # The placement result tabulates its own retarget comparison (wave 11).
    assert "def retarget_comparison" not in source
    assert source.count(".retarget_frame()") == 2
    assert "display(process_retarget_comparison)" in source
    assert "display(site_retarget_comparison)" in source
    assert "assert " not in source
    assert "process_case.utility_placement_result" in source
    assert "site_case.utility_placement_result" in source
    assert "process_case.summary_frame()" in source
    assert "site_case.summary_frame()" in source
    assert "problem.plot.utility_placement(" not in source
    assert 'name="optimized_process_utilities"' in source
    assert 'name="optimized_site_utilities"' in source
    assert "replacement_input" not in source
    assert "workspace.add(" in source
    assert "process_case.target.direct_heat_integration(" not in source
    assert "site_case.target.total_site_heat_integration(" not in source
    assert "process_case.plot.grand_composite_curve(" in source
    assert "site_case.plot.total_site_profiles(" in source
    assert "display(process_gcc)" in source
    assert "display(site_tsp)" in source
    assert "argparse" not in source
    assert "openpinch utility" not in source
    markdown = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    assert "balanced composite curves" in markdown
    assert "CP * ln(T_out / T_in)" in markdown
    assert "signed Q / T limit" in markdown
    assert "Utility GCC must not cross the Process GCC" in markdown
    assert "monetary" not in markdown.lower()


def test_utility_placement_notebook_searches_past_its_starting_levels() -> None:
    notebook = _load_notebook(
        ROOT
        / "OpenPinch"
        / "tutorials"
        / "notebooks"
        / "19_utility_placement_optimisation.ipynb"
    )
    tree = ast.parse(_combined_source(notebook))
    search_options = next(
        ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "search_options"
            for target in node.targets
        )
    )

    assert search_options["iteration_limit"] <= 30
    # At 10 evaluations the site's best levels were the evenly spaced start.
    assert 200 <= search_options["evaluation_limit"] <= 500
    assert search_options["candidate_limit"] <= 4
    assert search_options["run_count"] <= 2


def test_inverse_heat_recovery_has_complete_selected_period_notebook_example() -> None:
    notebook = _load_notebook(
        ROOT
        / "OpenPinch"
        / "tutorials"
        / "notebooks"
        / "02_focused_direct_and_total_site.ipynb"
    )
    source = _combined_source(notebook)
    markdown_text = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )

    for token in (
        "problem.target.heat_recovery_dt_min(",
        'heat_recovery={"value": requested_recovery_kw, "unit": "kW"}',
        'period_id="0"',
        "direct_recovery_kw = float(direct.heat_recovery_target)",
        "requested_recovery_kw = direct_recovery_kw",
        "thermodynamic_limit_matches_direct",
        "cached_results_before_inverse",
        "ordinary_target_preserved",
        "display(recovery_dt_min_table)",
    ):
        assert token in source
    for phrase in (
        "threshold problem",
        "`at_thermodynamic_limit`",
        "left the solved results alone",
        "the greatest global `dt_min`",
        "(its EMAT)",
    ):
        assert phrase in markdown_text


def test_inverse_heat_recovery_notebook_pins_threshold_limit_solution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    notebook = _load_notebook(
        ROOT
        / "OpenPinch"
        / "tutorials"
        / "notebooks"
        / "02_focused_direct_and_total_site.ipynb"
    )
    namespace = {"__name__": "__main__"}
    for index, source in enumerate(_code_sources(notebook)[:2], start=1):
        exec(compile(source, f"notebook-02:cell-{index}", "exec"), namespace)

    direct = namespace["direct"]
    result = namespace["recovery_dt_min"]
    assert namespace["requested_recovery_kw"] == pytest.approx(
        float(direct.heat_recovery_target)
    )
    assert result.requested_heat_recovery.value == pytest.approx(
        float(direct.heat_recovery_target)
    )
    assert result.thermodynamic_limit.value == pytest.approx(
        float(direct.heat_recovery_target)
    )
    assert result.dt_min.value == pytest.approx(
        58.34505012947355,
        abs=1e-6,
    )
    assert result.status.value == "at_thermodynamic_limit"


def test_manifest_and_packaged_inventory_are_identical() -> None:
    rows = _manifest_rows()

    assert len(rows) >= 100
    assert list_notebooks() == EXPECTED_NOTEBOOKS
    assert len({row["operation"] for row in rows}) == len(rows)
    assert {row["execution_profile"] for row in rows} == {
        "base",
        "interactive",
        "slow-hpr",
        "solver",
    }
    assert all(row["operation"] for row in rows)


def test_notebooks_are_valid_nbformat_documents(tmp_path: Path) -> None:
    for name in EXPECTED_NOTEBOOKS:
        notebook = _copied_notebook(tmp_path, name)
        nbformat.validate(notebook)

        assert notebook["nbformat"] == 4, name
        assert notebook["nbformat_minor"] >= 5, name
        assert notebook["cells"], name
        assert notebook["cells"][0]["cell_type"] == "markdown", name
        introduction = "".join(notebook["cells"][0]["source"])
        for label in (
            "Learning outcome",
            "Level",
            "Execution profile",
            "Expected runtime",
            "Optional extras",
        ):
            assert label in introduction, (name, label)
        markdown_text = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell["cell_type"] == "markdown"
        )
        assert (
            sum(cell["cell_type"] == "markdown" for cell in notebook["cells"]) >= 5
        ), name
        for heading in (
            "Study question and data",
            "Interpret the result",
            "Adapt this template",
        ):
            assert heading in markdown_text, (name, heading)


def _openpinch_metadata(name: str) -> dict:
    notebook = _load_notebook(ROOT / "OpenPinch" / "tutorials" / "notebooks" / name)
    return notebook["metadata"]["openpinch"]


def test_notebook_metadata_is_the_single_source_for_intro_and_docs() -> None:
    extras = set(
        tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
            "optional-dependencies"
        ]
    )
    series = (ROOT / "docs" / "examples" / "notebook-series.rst").read_text(
        encoding="utf-8"
    )
    manifest_profiles = {
        row["primary_tutorial"]: row["execution_profile"] for row in _manifest_rows()
    }
    for name in EXPECTED_NOTEBOOKS:
        meta = _openpinch_metadata(name)
        assert manifest_profiles[name] == meta["profile"], name
        notebook = _load_notebook(ROOT / "OpenPinch" / "tutorials" / "notebooks" / name)
        intro = "".join(notebook["cells"][0]["source"])
        assert intro.startswith(f"# {meta['title']}\n"), name
        assert f"**Level:** {meta['level']}" in intro, name
        assert f"**Execution profile:** `{meta['profile']}`" in intro, name
        assert f"**Expected runtime:** {meta['expected_runtime']}" in intro, name
        assert set(meta["optional_extras"]) <= extras, name
        for extra in meta["optional_extras"]:
            assert f"`{extra}`" in intro, (name, extra)
        assert notebook_metadata(name).title == meta["title"], name
        entry = re.search(
            rf"``{re.escape(name)}`` --.*?\(``([a-z-]+)``\)", series, re.S
        )
        assert entry is not None and entry.group(1) == meta["profile"], name


def _assert_review_contract(name: str, notebook: dict) -> None:
    cells = notebook["cells"]
    review_indices = [
        index
        for index, cell in enumerate(cells)
        if cell["cell_type"] == "markdown"
        and "## Review the result" in "".join(cell.get("source", []))
    ]
    assert len(review_indices) == 1, name
    review_index = review_indices[0]
    assert cells[review_index + 1]["cell_type"] == "code", name
    display_source = "".join(cells[review_index + 1].get("source", []))
    assert "from IPython.display import display" in display_source, name
    assert "display(" in display_source, name

    interpretation_indices = [
        index
        for index, cell in enumerate(cells)
        if cell["cell_type"] == "markdown"
        and "## Interpret the result" in "".join(cell.get("source", []))
    ]
    assert len(interpretation_indices) == 1, name
    assert review_index + 1 < interpretation_indices[0], name


def test_every_notebook_has_one_explicit_result_review(tmp_path: Path) -> None:
    for name in EXPECTED_NOTEBOOKS:
        _assert_review_contract(name, _copied_notebook(tmp_path, name))


@given(name=TUTORIAL_NAMES)
def test_tutorial_review_preserves_notebook_invariants(name: str) -> None:
    notebook = _load_notebook(ROOT / "OpenPinch" / "tutorials" / "notebooks" / name)

    _assert_review_contract(name, notebook)
    assert [cell["id"] for cell in notebook["cells"]] == [
        f"cell-{index:02d}" for index in range(1, len(notebook["cells"]) + 1)
    ]
    nbformat.validate(notebook)


def test_every_code_cell_compiles_and_uses_only_public_package_imports(
    tmp_path: Path,
) -> None:
    for name in EXPECTED_NOTEBOOKS:
        notebook = _copied_notebook(tmp_path, name)
        source = _combined_source(notebook)
        assert "from OpenPinch import " in source, name
        assert "pinch_analysis_service" not in source, name

        for index, code_source in enumerate(_code_sources(notebook), start=1):
            tree = ast.parse(code_source, filename=f"{name}:cell-{index}")
            compile(tree, f"{name}:cell-{index}", "exec")
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert (
                        node.module in ALLOWED_SPECIALIST_IMPORTS
                        or not node.module.startswith(FORBIDDEN_IMPORT_PREFIXES)
                    ), (name, node.module)
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert (
                            alias.name in ALLOWED_SPECIALIST_IMPORTS
                            or not alias.name.startswith(FORBIDDEN_IMPORT_PREFIXES)
                        ), (name, alias.name)


def test_notebook_09_demonstrates_comprehensive_hpr_target_to_map() -> None:
    notebook = _load_notebook(
        ROOT / "OpenPinch" / "tutorials" / "notebooks" / "09_vapour_compression.ipynb"
    )
    source = _combined_source(notebook)

    for token in (
        "HprPerformanceMapRequest",
        "screen_heat_pump",
        "assert coolprop_target.hpr_success",
        'simulation_backend="tespy"',
        "target_simulation_record",
        "hpr_performance_map",
        "load_fractions=[0.50, 0.75, 1.00]",
        'model_dump(mode="json")',
    ):
        assert token in source
    assert "except (ImportError, RuntimeError, ValueError" not in source


def test_notebook_20_designs_with_a_bounded_heat_pump_at_one_multiplier() -> None:
    # Decision 5 (wave 11): under about two minutes, one size, bounded search.
    notebook = _load_notebook(
        ROOT
        / "OpenPinch"
        / "tutorials"
        / "notebooks"
        / "20_heat_pump_network_design.ipynb"
    )
    source = _combined_source(notebook)

    assert source.count("heat_exchanger_network(") == 3
    assert source.count("dt_cont_multipliers=[1.0]") == 3
    assert "HprSearchLimits.screening()" in source
    assert '"load": {"fraction": 1.0}' in source
    for token in (
        "with_heat_pump_streams(",
        "heat_pump=heat_pump",
        "heat_pump_cost=200.0",
        '"HENS_HEAT_PUMP_FREE": False',
        'objective="rating"',
        "ambient_source",
        "machine.free",
    ):
        assert token in source, token


def test_notebook_21_targets_carnot_and_simulated_orcs_over_periods() -> None:
    notebook = _load_notebook(
        ROOT
        / "OpenPinch"
        / "tutorials"
        / "notebooks"
        / "21_organic_rankine_cycles.ipynb"
    )
    source = _combined_source(notebook)

    for token in (
        "target.carnot_orc(",
        "target.organic_rankine_cycle(",
        "plot.grand_composite_curve_with_orc(",
        "plot.net_load_profiles_with_orc(",
        "target.all_periods.carnot_orc(",
        '"ORC_MULTIPERIOD_OPTIMIZATION_ENABLED": True',
        "with_periods(",
    ):
        assert token in source, token
    # The default search takes seconds; a capped one gave 6 % less power.
    assert "maximum_" not in source


def test_notebook_17_designs_from_a_period_and_with_an_overdesign_margin() -> None:
    notebook = _load_notebook(
        ROOT
        / "OpenPinch"
        / "tutorials"
        / "notebooks"
        / "17_multiperiod_hen_synthesis.ipynb"
    )
    source = _combined_source(notebook)

    for token in (
        ".with_periods(",
        'design_basis="period"',
        "overdesign_percentage=10.0",
        'overdesign_percentage="optimise"',
        "selected_network.overdesign",
        "PinchProblem.compare(",
    ):
        assert token in source, token
    assert "PROBLEM_PERIOD_IDS" not in source


def test_notebook_08_searches_with_the_default_limits() -> None:
    notebook = _load_notebook(
        ROOT
        / "OpenPinch"
        / "tutorials"
        / "notebooks"
        / "08_carnot_heat_pump_and_refrigeration.ipynb"
    )
    source = _combined_source(notebook)

    # A capped search costs 6 % more here and warns; the default takes seconds.
    assert "maximum_" not in source
    assert "HprSearchLimits" not in source
    # The gateway step repeats the heat pump's levels as models.
    assert source.count("condensers=1") == 3
    assert source.count("evaporators=1") == 3
    assert "assert heat_pump.hpr_success" in source
    assert "assert refrigeration.hpr_success" in source


def test_notebook_09_required_coolprop_calls_fail_loudly() -> None:
    notebook = _load_notebook(
        ROOT / "OpenPinch" / "tutorials" / "notebooks" / "09_vapour_compression.ipynb"
    )
    source = _combined_source(notebook)

    assert "coolprop_target = problem.target.vapour_compression_heat_pump(" in source
    assert (
        "vc_refrigeration = refrigeration_problem.target."
        "vapour_compression_refrigeration(" in source
    )
    assert "assert coolprop_target.hpr_success" in source
    assert "assert vc_refrigeration.hpr_success" in source
    # The default searches take seconds; a 50 evaluation cap found no TESPy
    # design at all.
    assert "HprSearchLimits" not in source
    # Water runs in both backends; R32/R125 is above its critical point here.
    assert source.count('refrigerants=["water"]') == 2
    assert "R32" not in source
    assert source.count("screen_heat_pump(") == 1
    assert "def screen_optional_hpr" not in source
    assert "except Exception" not in source


def test_notebook_10_uses_three_isolated_scalar_shared_designs() -> None:
    notebook = _load_notebook(
        ROOT
        / "OpenPinch"
        / "tutorials"
        / "notebooks"
        / "10_multiperiod_heat_pumps.ipynb"
    )
    source = _combined_source(notebook)

    assert ".target.all_periods." not in source
    assert source.count('"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True') == 1
    # The size search takes most of a shared target's time, so the tutorial
    # leaves it out and says so.
    assert source.count('"HPR_SIZE_SEARCH_EVALUATIONS": 0') == 1
    assert source.count("= new_shared_problem()") == 2
    assert source.count("= new_refrigeration_problem()") == 1
    assert '"dairy_chilling_multiperiod.json"' in source
    assert source.count('period_id="base"') == 3
    # Every search keeps its default limits: capped ones cost up to 5 % more.
    assert "maximum_" not in source
    assert "HprSearchLimits" not in source
    assert source.count(".target.carnot_heat_pump(") == 1
    # The Carnot refrigeration screen runs through the gateway.
    assert source.count(".target.heat_pump_and_refrigeration(") == 1
    # A simulated refrigerator takes half the lane's time: notebook 09 has it.
    assert ".target.vapour_compression_refrigeration(" not in source
    assert source.count(".target.mvr_heat_pump(") == 1
    assert "mvr_stages=2" in source
    assert 'EXPECTED_PERIODS = {"turndown", "base", "peak"}' in source
    assert "assert set(details.period_ids) == EXPECTED_PERIODS" in source
    assert "except" not in source


def test_notebook_16_follows_the_live_network_record() -> None:
    notebook = _load_notebook(
        ROOT / "OpenPinch" / "tutorials" / "notebooks" / "16_advanced_hen_methods.ipynb"
    )
    source = _combined_source(notebook)

    assert "record = problem.design.network_record()" in source
    assert "OpenPinch.analysis" not in source
    assert "record=record" in source
    assert "record.changed_since(seen)" in source
    assert "assert deeper.result.ranked_networks == record.outcomes()" in source
    assert 'assert record.status == "complete"' in source
    # The deeper search runs once, now on a background thread.
    assert source.count("heat_exchanger_network,") == 1
    # Not called directly; the site design's own method is another one.
    assert re.search(r"\bheat_exchanger_network\(", source) is None


def test_notebook_22_designs_sites_and_retrofits_networks() -> None:
    # Wave 11 decision 6: site design and retrofit moved from 16 into 22.
    notebook = _load_notebook(
        ROOT
        / "OpenPinch"
        / "tutorials"
        / "notebooks"
        / "22_site_and_retrofit_network_design.ipynb"
    )
    source = _combined_source(notebook)

    # One call designs the site on its own levels and on placed ones; the
    # design on its own levels is read from the ranking, not made again.
    assert source.count("total_site_heat_exchanger_network(") == 1
    assert 'levels="placed"' in source
    assert '.summary_metrics.get("site_levels") == "given"' in source
    assert "given_network = placed.network(rank=given_rank)" in source
    assert "relocation_cost=" in source
    assert "enhancement_factors=" in source
    assert "display(upgraded_frontier)" in source
    assert "retrofit_heat_pumps(" in source
    # Two retrofits of the network as built, one of a network designed here.
    assert source.count("retrofit_problem.design.retrofit(") == 3
    assert "    design.selected_network,\n" in source
    sixteen = _combined_source(
        _load_notebook(
            ROOT
            / "OpenPinch"
            / "tutorials"
            / "notebooks"
            / "16_advanced_hen_methods.ipynb"
        )
    )
    for moved in ("retrofit(", "total_site_heat_exchanger_network("):
        assert moved not in sixteen, moved


def test_notebook_11_required_mvr_paths_are_explicit() -> None:
    notebook = _load_notebook(
        ROOT
        / "OpenPinch"
        / "tutorials"
        / "notebooks"
        / "11_process_mvr_and_cascade.ipynb"
    )
    source = _combined_source(notebook)

    assert "mvr_stages=2" in source
    assert "mvr_fluids" not in source
    # The default searches take seconds each on one period.
    assert "maximum_" not in source
    assert "try:" not in source
    assert "except HPRTargetingError" not in source
    assert "assert cascade.hpr_success" in source
    assert "assert cascade.hpr_details.target_simulation_record.loops" in source


def test_checked_in_notebooks_are_the_expected_output_free_set() -> None:
    # The .ipynb files are the source of truth: edit them in Jupyter and clear
    # outputs before committing.
    notebook_dir = ROOT / "OpenPinch" / "tutorials" / "notebooks"
    # Run artifacts (e.g. openpinch-workspace.json) are git-ignored, and hatch
    # leaves ignored files out of builds, so only the notebook set is checked.
    packaged_notebooks = sorted(path.name for path in notebook_dir.glob("*.ipynb"))
    assert packaged_notebooks == sorted(EXPECTED_NOTEBOOKS)

    for name in EXPECTED_NOTEBOOKS:
        notebook = _load_notebook(notebook_dir / name)
        for cell in notebook["cells"]:
            assert "attachments" not in cell, name
            if cell["cell_type"] == "code":
                assert cell["execution_count"] is None, name
                assert cell["outputs"] == [], name


def test_notebook_11_required_hpr_service_defects_fail_loudly() -> None:
    notebook = _load_notebook(
        ROOT
        / "OpenPinch"
        / "tutorials"
        / "notebooks"
        / "11_process_mvr_and_cascade.ipynb"
    )
    source = _combined_source(notebook)

    assert "except HPRTargetingError as error" not in source
    assert "except Exception" not in source
    assert "assert all(stages for stages in stage_results.values())" in source
    assert "except (ValueError, RuntimeError, NotImplementedError)" not in source


def test_manifest_operations_are_demonstrated_in_notebook_source(
    tmp_path: Path,
) -> None:
    aliases = {
        "summary_frame.include_periods": "include_periods",
        "summary_frame.include_weighted_average": "include_weighted_average",
        "design.utility": "total_hot_utility",
        "design.selected_network": "network(rank=1)",
        "load": 'PinchProblem("basic_pinch.json"',
        "PinchProblem.__init__": "PinchProblem(",
        "PinchWorkspace.__init__": "PinchWorkspace(",
        "source": "basic_pinch.json",
        "show_dashboard": "show_dashboard",
    }
    for row in _manifest_rows():
        if row["coverage_status"] == "documented and pytest executable":
            continue
        operation = row["operation"]
        notebook_name = row["primary_tutorial"]
        source = _combined_source(_copied_notebook(tmp_path, notebook_name))
        token = aliases.get(operation, operation.rsplit(".", maxsplit=1)[-1])
        assert token in source, (notebook_name, operation)
        if row["owner"].startswith("Batch"):
            secondary = row["secondary_tutorials"]
            assert secondary == "04_workspace_cases_and_scenarios.ipynb"
            secondary_source = _combined_source(_copied_notebook(tmp_path, secondary))
            assert "workspace.cases(" in secondary_source


# Every packaged notebook executes in CI. Base and interactive notebooks run
# in the unit lane; slow HPR notebooks run in their own `notebooks-hpr` lane
# (`tespy and tutorial_profile`); HEN notebooks run in the main-bound solver job.
_PROFILE_MARKS = {
    "base": (),
    "interactive": (),
    "slow-hpr": (pytest.mark.tespy,),
    "solver": (pytest.mark.solver,),
}


def _notebook_execution_params() -> list:
    profiles = {
        row["primary_tutorial"]: row["execution_profile"] for row in _manifest_rows()
    }
    return [
        pytest.param(
            name,
            profiles[name],
            marks=(pytest.mark.tutorial_profile, *_PROFILE_MARKS[profiles[name]]),
            id=name.removesuffix(".ipynb"),
        )
        for name in EXPECTED_NOTEBOOKS
    ]


def test_every_notebook_has_one_execution_profile_with_ci_marks() -> None:
    profiles: dict[str, set[str]] = {}
    for row in _manifest_rows():
        profiles.setdefault(row["primary_tutorial"], set()).add(
            row["execution_profile"]
        )
    assert all(len(values) == 1 for values in profiles.values()), profiles
    assert {value for values in profiles.values() for value in values} <= set(
        _PROFILE_MARKS
    )


def test_every_notebook_declares_the_results_it_must_produce() -> None:
    assert sorted(NOTEBOOK_RESULTS) == EXPECTED_NOTEBOOKS
    assert all(NOTEBOOK_RESULTS.values())


def test_every_notebook_quotes_a_figure_from_its_own_run() -> None:
    assert sorted(NOTEBOOK_FIGURES) == EXPECTED_NOTEBOOKS
    assert all(NOTEBOOK_FIGURES.values())


@pytest.mark.parametrize("name", EXPECTED_NOTEBOOKS)
def test_every_notebook_promises_an_outcome_of_its_own(name: str) -> None:
    text = _markdown_text(
        _load_notebook(ROOT / "OpenPinch" / "tutorials" / "notebooks" / name)
    )

    assert "through the public" not in text


@pytest.mark.parametrize(("name", "profile"), _notebook_execution_params())
def test_notebook_executes(
    name: str, profile: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if profile == "interactive":
        from OpenPinch import PinchProblem, PinchWorkspace

        monkeypatch.setattr(PinchProblem, "show_dashboard", lambda *_a, **_k: None)
        monkeypatch.setattr(PinchWorkspace, "show_dashboard", lambda *_a, **_k: None)

    monkeypatch.chdir(tmp_path)
    run = _execute_notebook(name, tmp_path, monkeypatch)
    text = _markdown_text(_copied_notebook(tmp_path, name))

    assert empty_results(name, run.namespace) == []
    assert unexplained_warnings(name, run.warnings) == []
    assert [type(item).__name__ for item in run.shown if is_raw_output(item)] == []
    assert wrong_figures(NOTEBOOK_FIGURES[name], text, run.namespace) == []


def test_packaged_resource_metadata_and_friendly_errors() -> None:
    sample_meta = sample_case_metadata("basic_pinch.json")
    notebook_meta = notebook_metadata(EXPECTED_NOTEBOOKS[0])

    assert sample_meta.title == "Basic Pinch"
    assert sample_case_metadata("process_mvr.json").title == "Process MVR"
    assert "quickstart" in sample_meta.topics
    assert notebook_meta.title == "First Solve and Core Curves"
    assert len(sample_case_metadata()) == len(list_sample_cases())
    assert [item.name for item in notebook_metadata()] == EXPECTED_NOTEBOOKS

    with pytest.raises(FileNotFoundError, match="Unknown OpenPinch sample case") as exc:
        read_sample_case("not-a-case.json")
    assert "basic_pinch.json" in str(exc.value)
