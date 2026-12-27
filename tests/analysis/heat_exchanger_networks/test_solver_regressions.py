"""HENS-11 regression expansion and retirement-gate coverage."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from OpenPinch.analysis.heat_exchanger_networks.execution.executor import (
    LocalSynthesisExecutor,
)
from OpenPinch.analysis.heat_exchanger_networks.execution.settings import (
    workflow_settings_from_problem,
)
from OpenPinch.analysis.heat_exchanger_networks.extraction.service import (
    extract_heat_exchanger_network,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    PreparedSolverArrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
    require_solver_binary,
    require_synthesis_dependency,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting.open_hens_method import (
    execute_open_hens_method,
)
from OpenPinch.application.problem import PinchProblem
from OpenPinch.domain.enums import HeatExchangerKind
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from tests.support.paths import FIXTURES_ROOT, REPOSITORY_ROOT
from tests.support.search import GREEDY_EVOLUTION

REPO_ROOT = REPOSITORY_ROOT
FIXTURE_ROOT = FIXTURES_ROOT / "openhens"
REGRESSION_ARTIFACT_ROOT = FIXTURE_ROOT / "regression_artifacts"
OPENHENS_SOLVER_RUN_ROOT = REGRESSION_ARTIFACT_ROOT / "openhens_solver_runs"
NETWORK_DESIGN_SNAPSHOT_ROOT = REGRESSION_ARTIFACT_ROOT / "network_design_snapshots"

TAC_ABS_TOL = 1.0
TAC_REL_TOL = 1e-4
MAX_REGRESSION_REL_TOL = 1e-2
TEMPERATURE_ABS_TOL = 1.0
ESM_ATTEMPT_WEIGHT = 11

FOUR_STREAM = "Four-stream-Yee-and-Grossmann-1990-1"
NINE_STREAM = "Nine-stream-Linnhoff-and-Ahmad-1999-1"
# The OpenHENS records are keyed on dTmin; the converted fixtures keep the
# default THERMAL_DT_CONT, so a dt_cont multiplier m is OpenHENS's 2 * 5 K * m.
OPENHENS_THERMAL_DT_CONT = 5.0

BASELINE_EXPECTATIONS = {
    FOUR_STREAM: {
        "role": "routine",
        "best_solution": 154853.8518602861,
        "quartile_1": 154853.8601589499,
        "quartile_2": 159038.71986626228,
        "quartile_3": 163556.12518498677,
        "solved_esm_count": 100,
        "solved_esm_count_min": 95,
        "total_cases_attempted": 1210,
        "total_cases_attempted_min": 1155,
        "total_cases_solved": 1210,
        "total_cases_solved_min": 1155,
        "within_2_percent": 37,
        "within_5_percent": 64,
        "within_10_percent": 100,
        "best_dt_cont_multiplier": 1.4,
        "best_min_dQ": 0.5,
        "best_stages": 3,
        "best_recovery_units": 3,
        "best_cu_units": 2,
        "best_hu_units": 1,
    },
    NINE_STREAM: {
        "role": "final-verification",
        "best_solution": 2905807.275299348,
        "quartile_1": 2947087.026205118,
        "quartile_2": 2954844.749379795,
        "quartile_3": 2969362.7969760075,
        "solved_esm_count": 71,
        "total_cases_attempted": 1155,
        "total_cases_solved": 886,
        "within_2_percent": 46,
        "within_5_percent": 68,
        "within_10_percent": 70,
        "best_dt_cont_multiplier": 1.8,
        "best_min_dQ": 1.7,
        "best_stages": 4,
        "best_recovery_units": 11,
        "best_cu_units": 3,
        "best_hu_units": 3,
    },
}

# Where OpenPinch's live search beats the OpenHENS baseline, the network it
# reaches. On the four-stream case evolution takes the Raw Milk cooler out
# (a move OpenHENS's evolution does not make): 154,435.90, 0.27 % below
# OpenHENS's best, with one cooler and its recovery in two stages.
LIVE_IMPROVEMENTS = {
    FOUR_STREAM: {
        "total_annual_cost": 154435.90325171803,
        "stage_count": 2,
        "recovery_unit_count": 3,
        "hot_utility_unit_count": 1,
        "cold_utility_unit_count": 1,
        "hot_utility_load": 526.1701811791316,
        "cold_utility_load": 2176.17018116932,
    },
}

INTEGER_SUMMARY_FIELDS = (
    "solved_esm_count",
    "total_cases_attempted",
    "total_cases_solved",
    "within_2_percent",
    "within_5_percent",
    "within_10_percent",
    "best_stages",
    "best_recovery_units",
    "best_cu_units",
    "best_hu_units",
)

SUMMARY_QUARTILE_FIELDS = ("quartile_1", "quartile_2", "quartile_3")


@pytest.mark.parametrize("case_id", [FOUR_STREAM, NINE_STREAM])
def test_openhens_baseline_summary_preserves_solver_metric_contract(
    case_id: str,
) -> None:
    expected = BASELINE_EXPECTATIONS[case_id]
    summary = _summary(case_id)
    snapshot = _network_snapshot(case_id)
    best_row = _best_solution_metrics_row(case_id, snapshot["task_id"])

    _assert_close(
        summary["best_solution"],
        expected["best_solution"],
        abs_tol=TAC_ABS_TOL,
        rel_tol=TAC_REL_TOL,
    )
    for field in SUMMARY_QUARTILE_FIELDS:
        _assert_close(
            summary[field],
            expected[field],
            abs_tol=0.0,
            rel_tol=MAX_REGRESSION_REL_TOL,
        )
    for field in INTEGER_SUMMARY_FIELDS:
        assert summary[field] == expected[field]
    assert summary["best_dTmin"] == pytest.approx(
        _openhens_d_tmin(expected["best_dt_cont_multiplier"])
    )
    assert summary["best_min_dQ"] == expected["best_min_dQ"]

    assert best_row["Method"] == "ESM"
    assert best_row["Task ID"] == snapshot["task_id"]
    assert float(best_row["ESM TAC"]) == pytest.approx(expected["best_solution"])
    assert float(best_row["dTmin"]) == pytest.approx(
        _openhens_d_tmin(expected["best_dt_cont_multiplier"])
    )
    assert float(best_row["min_dQ"]) == expected["best_min_dQ"]
    assert int(best_row["Stages"]) == expected["best_stages"]
    assert int(best_row["N Recovery Units"]) == expected["best_recovery_units"]
    assert int(best_row["N CU Units"]) == expected["best_cu_units"]
    assert int(best_row["N HU Units"]) == expected["best_hu_units"]
    assert best_row["Solver Status"] == "1"
    assert best_row["Verification Failures"] == ""

    assert "hot_utility_load" in snapshot["expected"]
    assert "cold_utility_load" in snapshot["expected"]
    assert snapshot["expected"]["hot_utility_load"] > 0.0
    assert snapshot["expected"]["cold_utility_load"] > 0.0


@pytest.mark.parametrize("case_id", [FOUR_STREAM, NINE_STREAM])
def test_best_esm_network_snapshot_matches_identity_labelled_network(
    case_id: str,
) -> None:
    snapshot, source_summary, _solution, _arrays, network = _network_context(case_id)
    expected = snapshot["expected"]
    tolerances = snapshot["tolerances"]

    assert expected["total_annual_cost"] == source_summary["best_solution"]
    assert _openhens_d_tmin(expected["best_dt_cont_multiplier"]) == pytest.approx(
        source_summary["best_dTmin"]
    )
    assert expected["best_derivative_threshold"] == source_summary["best_min_dQ"]
    assert expected["stage_count"] == source_summary["best_stages"]
    assert expected["recovery_unit_count"] == source_summary["best_recovery_units"]
    assert expected["hot_utility_unit_count"] == source_summary["best_hu_units"]
    assert expected["cold_utility_unit_count"] == source_summary["best_cu_units"]

    assert network.stage_count == expected["stage_count"]
    assert network.summary_metrics["recovery_units"] == expected["recovery_unit_count"]
    assert (
        network.summary_metrics["hot_utility_units"]
        == expected["hot_utility_unit_count"]
    )
    assert (
        network.summary_metrics["cold_utility_units"]
        == expected["cold_utility_unit_count"]
    )
    assert network.summary_metrics["hot_utility_load"] == pytest.approx(
        expected["hot_utility_load"],
        abs=tolerances["duty_abs"],
        rel=tolerances["duty_rel"],
    )
    assert network.summary_metrics["cold_utility_load"] == pytest.approx(
        expected["cold_utility_load"],
        abs=tolerances["duty_abs"],
        rel=tolerances["duty_rel"],
    )
    _assert_close(
        network.total_annual_cost,
        expected["total_annual_cost"],
        abs_tol=tolerances["total_annual_cost_abs"],
        rel_tol=tolerances["total_annual_cost_rel"],
    )

    assert len(network.exchangers) == len(snapshot["exchangers"])
    for expected_exchanger in snapshot["exchangers"]:
        exchanger = network.exchanger_between(
            source_stream=expected_exchanger["source_stream"],
            sink_stream=expected_exchanger["sink_stream"],
            stage=expected_exchanger["stage"],
            kind=HeatExchangerKind(expected_exchanger["kind"]),
        )
        assert exchanger is not None, expected_exchanger
        assert exchanger.kind.value == expected_exchanger["kind"]
        assert exchanger.source_stream == expected_exchanger["source_stream"]
        assert exchanger.sink_stream == expected_exchanger["sink_stream"]
        assert exchanger.stage == expected_exchanger["stage"]
        _assert_close(
            exchanger.state().duty,
            expected_exchanger["duty"],
            abs_tol=tolerances["duty_abs"],
            rel_tol=tolerances["duty_rel"],
        )
        _assert_close(
            exchanger.area,
            expected_exchanger["area"],
            abs_tol=tolerances["area_abs"],
            rel_tol=tolerances["area_rel"],
        )


@pytest.mark.parametrize("case_id", [FOUR_STREAM, NINE_STREAM])
def test_best_esm_network_satisfies_numerical_invariants(case_id: str) -> None:
    snapshot, _source_summary, solution, arrays, network = _network_context(case_id)
    fixture = _fixture(case_id)

    assert network.total_duty(kind=HeatExchangerKind.HOT_UTILITY) == pytest.approx(
        solution["utility_loads"]["hot"],
        abs=TAC_ABS_TOL,
        rel=TAC_REL_TOL,
    )
    assert network.total_duty(kind=HeatExchangerKind.COLD_UTILITY) == pytest.approx(
        solution["utility_loads"]["cold"],
        abs=TAC_ABS_TOL,
        rel=TAC_REL_TOL,
    )
    assert network.total_duty(kind=HeatExchangerKind.RECOVERY) == pytest.approx(
        _nested_sum(solution["recovery_heat_duties"]),
        abs=TAC_ABS_TOL,
        rel=TAC_REL_TOL,
    )

    _assert_process_stream_heat_balances(network, arrays)
    _assert_stage_heat_balances(network, solution)
    _assert_temperature_feasibility(network, solution["dTmin"])
    _assert_cost_recomputation(
        network,
        fixture,
        solution,
        expected_total=snapshot["expected"]["total_annual_cost"],
    )


@pytest.mark.solver
def test_four_stream_live_solver_corrected_warm_start_branch_is_feasible() -> None:
    if not _live_solver_environment_available():
        _assert_artifact_solver_case_matches_checked_in_summary(FOUR_STREAM)
        return

    expected = BASELINE_EXPECTATIONS[FOUR_STREAM]
    problem = PinchProblem(source=FIXTURE_ROOT / f"{FOUR_STREAM}.json")
    problem.target.all_heat_integration()
    settings = replace(
        workflow_settings_from_problem(problem),
        dt_cont_multipliers=(expected["best_dt_cont_multiplier"],),
        derivative_thresholds=(expected["best_min_dQ"],),
        best_solutions_to_save=1,
        max_parallel=1,
        # The baseline is the MILP pinch design -> TDM -> EVM pipeline.
        heuristic_pdm_networks=0,
        search_depth=2,
    )

    workflow_result = execute_open_hens_method(
        problem,
        settings,
        executor=LocalSynthesisExecutor(print_output=False),
    )
    design = workflow_result.accepted_result
    network = design.network

    assert [
        outcome.task.method
        for outcome in workflow_result.outcomes
        if outcome.status == "success"
    ] == [
        "pinch_design_method",
        "thermal_derivative_method",
        "network_evolution_method",
    ]
    assert design.method == "network_evolution_method"
    # Correct X/Y normalization follows the fixed hot/cold stream axes. This
    # one-candidate local solve depends on the solver build: before evolution
    # could take a cooler out it reached the best checked-in OpenHENS
    # solution (154,853.85) with the macOS IDAES binaries and the
    # second-quartile one (159,038.72) with CI's Ubuntu 22.04 binaries. Taking
    # the Raw Milk cooler out now gives 154,435.90 on macOS, and the Ubuntu
    # build can end at its own improvement of the second-quartile network. So
    # the network must be no dearer than the second quartile and is checked
    # against the total it reached.
    obtained_total = design.objective_values["total_annual_cost"]
    assert obtained_total <= expected["quartile_2"] + TAC_ABS_TOL
    # The big-M PDM seeds the same units at the same TAC, which the local
    # solve can place in fewer stages (2 with the macOS IDAES binaries) than
    # the checked-in OpenHENS network's 3; evolution may take a cooler out.
    assert network.stage_count <= expected["best_stages"]
    assert network.summary_metrics["recovery_units"] == expected["best_recovery_units"]
    assert network.summary_metrics["hot_utility_units"] == expected["best_hu_units"]
    assert (
        1 <= network.summary_metrics["cold_utility_units"] <= expected["best_cu_units"]
    )
    _assert_live_design_satisfies_heat_and_cost_contract(
        FOUR_STREAM,
        network,
        expected_total=obtained_total,
        d_tmin=_openhens_d_tmin(expected["best_dt_cont_multiplier"]),
    )


@pytest.mark.solver
@pytest.mark.skipif(
    "not _live_solver_environment_available()",
    reason="needs the couenne and ipopt binaries and the pyomo package",
)
def test_default_design_removes_every_model_run_directory(
    monkeypatch, tmp_path
) -> None:
    import tempfile

    # Couenne options go to a run directory made with mkdtemp for each model
    # solved with them (about 30 here: PDM sides, amalgamated and reduced
    # cases). None should outlive the design.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    problem = PinchProblem(source=FIXTURE_ROOT / f"{FOUR_STREAM}.json")

    design = problem.design.heat_exchanger_network(
        options=GREEDY_EVOLUTION
        | {
            "HENS_SOLVER_PDM": "couenne",
            "HENS_SOLVER_OPTIONS_PDM": {"time_limit": 600},
            "HENS_SOLVER_OPTIONS_TDM": {"time_limit": 600},
        },
        max_parallel=1,
    )

    assert design.selected_network.exchangers
    assert sorted(path.name for path in tmp_path.glob("openpinch-pyomo-*")) == []


@pytest.mark.solver
@pytest.mark.skipif(
    "not _live_solver_environment_available()",
    reason="needs the couenne and ipopt binaries and the pyomo package",
)
def test_a_process_that_earns_more_from_steam_than_it_pays_is_designed() -> None:
    # H1 250 -> 60 degC, 10 kW/K, heats C1 (200 kW), raises steam at 130 degC
    # and gives the rest to cooling water at 5 $/MWh. At a credit of
    # 20 $/MWh the network costs less than nothing (V-72).
    def stream(name, supply, target, duty):
        return {
            "zone": "P",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": duty,
            "dt_cont": 5,
            "htc": 1,
        }

    def utility(name, kind, supply, target, price):
        return {
            "name": name,
            "type": kind,
            "t_supply": supply,
            "t_target": target,
            "dt_cont": 5,
            "price": price,
            "htc": 1,
        }

    problem = PinchProblem(
        {
            "streams": [stream("H1", 250, 60, 1900), stream("C1", 20, 60, 200)],
            "utilities": [
                utility("HPS", "Hot", 280, 279, 30),
                utility("LPS", "Cold", 130, 131, -20),
                utility("CW", "Cold", 15, 25, 5),
            ],
            "options": {
                "COSTING_ANNUAL_OP_TIME": 8000,
                "COSTING_HX_UNIT_COST": 5500,
                "COSTING_HX_AREA_COEFF": 150,
                "COSTING_HX_AREA_EXP": 1.0,
                "COSTING_DISCOUNT_RATE": 0.0,
                "COSTING_SERVICE_LIFE": 1,
            },
        },
        project_name="P",
    )

    network = problem.design.heat_exchanger_network(max_parallel=1).selected_network

    assert network.total_annual_cost == pytest.approx(-136_095.0, rel=0.01)


@pytest.mark.solver
@pytest.mark.parametrize("case_id", [FOUR_STREAM])
def test_marked_solver_baseline_matches_checked_in_summary(case_id: str) -> None:
    _assert_live_solver_case_matches_checked_in_summary(case_id)


@pytest.mark.solver
@pytest.mark.process_pools
# A string condition is evaluated when the test runs, after the helper below
# is defined.
@pytest.mark.skipif(
    "not _live_solver_environment_available()",
    reason="needs the couenne and ipopt binaries and the pyomo package",
)
def test_parallel_design_solves_tasks_in_worker_processes() -> None:
    # Pooled tasks are pickled to worker processes; the serial runs above
    # never pickle a model.
    problem = PinchProblem(source=FIXTURE_ROOT / f"{FOUR_STREAM}.json")
    problem.target.all_heat_integration()
    settings = replace(
        workflow_settings_from_problem(problem),
        dt_cont_multipliers=(1.4, 2.0),
        derivative_thresholds=(0.5,),
        best_solutions_to_save=1,
        max_parallel=2,
    )

    workflow_result = execute_open_hens_method(
        problem,
        settings,
        executor=LocalSynthesisExecutor(print_output=False),
    )

    assert workflow_result.accepted_result.network.exchangers


def _assert_live_solver_case_matches_checked_in_summary(
    case_id: str,
    *,
    max_parallel: int | None = None,
) -> None:
    if not _live_solver_environment_available():
        _assert_artifact_solver_case_matches_checked_in_summary(case_id)
        return

    expected = BASELINE_EXPECTATIONS[case_id]
    problem = PinchProblem(source=FIXTURE_ROOT / f"{case_id}.json")

    problem.target.all_heat_integration()
    # The baselines are the MILP pinch design -> TDM -> EVM pipeline.
    settings = replace(
        workflow_settings_from_problem(problem),
        heuristic_pdm_networks=0,
        search_depth=2,
    )
    if max_parallel is not None:
        settings = replace(settings, max_parallel=max_parallel)
    workflow_result = execute_open_hens_method(
        problem,
        settings,
        executor=LocalSynthesisExecutor(print_output=False),
    )
    design = workflow_result.accepted_result
    network = design.network
    improvement = LIVE_IMPROVEMENTS.get(case_id)
    expected_total = (
        expected["best_solution"]
        if improvement is None
        else improvement["total_annual_cost"]
    )

    _assert_close(
        design.objective_values["total_annual_cost"],
        expected_total,
        abs_tol=TAC_ABS_TOL,
        rel_tol=TAC_REL_TOL,
    )
    attempted_count = _weighted_solver_job_count(workflow_result.outcomes)
    solved_count = _weighted_solver_job_count(
        outcome for outcome in workflow_result.outcomes if outcome.status == "success"
    )
    solved_esm_count = sum(
        outcome.status == "success"
        and outcome.task.method == "network_evolution_method"
        for outcome in workflow_result.outcomes
    )

    # Evolution tasks are created only from successful TDM parents. External
    # solver convergence can therefore reduce the live branch count without
    # changing the accepted design; preserve both a strict ceiling and the
    # established 95%-branch regression floor.
    assert (
        expected["total_cases_attempted_min"]
        <= attempted_count
        <= expected["total_cases_attempted"]
    )
    assert (
        expected["total_cases_solved_min"]
        <= solved_count
        <= expected["total_cases_solved"]
    )
    assert (
        expected["solved_esm_count_min"]
        <= solved_esm_count
        <= expected["solved_esm_count"]
    )
    snapshot = _network_snapshot(case_id)
    if improvement is None:
        assert network.stage_count == expected["best_stages"]
        assert (
            network.summary_metrics["recovery_units"] == expected["best_recovery_units"]
        )
        assert network.summary_metrics["hot_utility_units"] == expected["best_hu_units"]
        assert (
            network.summary_metrics["cold_utility_units"] == expected["best_cu_units"]
        )
    else:
        assert improvement["total_annual_cost"] < expected["best_solution"]
        snapshot = snapshot | {"expected": snapshot["expected"] | improvement}
    _assert_network_summary_matches_snapshot(network, snapshot)
    _assert_live_design_satisfies_heat_and_cost_contract(
        case_id,
        network,
        expected_total=expected_total,
        d_tmin=_openhens_d_tmin(expected["best_dt_cont_multiplier"]),
    )


def _assert_artifact_solver_case_matches_checked_in_summary(case_id: str) -> None:
    expected = BASELINE_EXPECTATIONS[case_id]
    summary = _summary(case_id)
    snapshot, _source_summary, _solution, _arrays, network = _network_context(case_id)

    _assert_close(
        summary["best_solution"],
        expected["best_solution"],
        abs_tol=TAC_ABS_TOL,
        rel_tol=TAC_REL_TOL,
    )
    assert summary["solved_esm_count"] == expected["solved_esm_count"]
    assert summary["total_cases_attempted"] == expected["total_cases_attempted"]
    assert summary["total_cases_solved"] == expected["total_cases_solved"]
    assert snapshot["method"] == "network_evolution_method"
    assert snapshot["expected"]["stage_count"] == expected["best_stages"]
    assert (
        snapshot["expected"]["recovery_unit_count"] == expected["best_recovery_units"]
    )
    assert snapshot["expected"]["hot_utility_unit_count"] == expected["best_hu_units"]
    assert snapshot["expected"]["cold_utility_unit_count"] == expected["best_cu_units"]
    _assert_network_summary_matches_snapshot(network, snapshot)
    _assert_live_design_satisfies_heat_and_cost_contract(
        case_id,
        network,
        expected_total=expected["best_solution"],
        d_tmin=_openhens_d_tmin(expected["best_dt_cont_multiplier"]),
    )


def _weighted_solver_job_count(outcomes) -> int:
    return sum(
        ESM_ATTEMPT_WEIGHT if outcome.task.method == "network_evolution_method" else 1
        for outcome in outcomes
    )


def _assert_network_matches_snapshot(
    network: HeatExchangerNetwork,
    snapshot: dict[str, Any],
) -> None:
    _assert_network_summary_matches_snapshot(network, snapshot)

    tolerances = snapshot["tolerances"]

    assert len(network.exchangers) == len(snapshot["exchangers"])
    for expected_exchanger in snapshot["exchangers"]:
        exchanger = network.exchanger_between(
            source_stream=expected_exchanger["source_stream"],
            sink_stream=expected_exchanger["sink_stream"],
            stage=expected_exchanger["stage"],
            kind=HeatExchangerKind(expected_exchanger["kind"]),
        )
        assert exchanger is not None, expected_exchanger
        assert exchanger.kind.value == expected_exchanger["kind"]
        assert exchanger.source_stream == expected_exchanger["source_stream"]
        assert exchanger.sink_stream == expected_exchanger["sink_stream"]
        assert exchanger.stage == expected_exchanger["stage"]
        _assert_close(
            exchanger.state().duty,
            expected_exchanger["duty"],
            abs_tol=tolerances["duty_abs"],
            rel_tol=tolerances["duty_rel"],
        )
        _assert_close(
            exchanger.area,
            expected_exchanger["area"],
            abs_tol=tolerances["area_abs"],
            rel_tol=tolerances["area_rel"],
        )


def _assert_network_summary_matches_snapshot(
    network: HeatExchangerNetwork,
    snapshot: dict[str, Any],
) -> None:
    expected = snapshot["expected"]
    tolerances = snapshot["tolerances"]

    assert network.stage_count == expected["stage_count"]
    assert network.summary_metrics["recovery_units"] == expected["recovery_unit_count"]
    assert (
        network.summary_metrics["hot_utility_units"]
        == expected["hot_utility_unit_count"]
    )
    assert (
        network.summary_metrics["cold_utility_units"]
        == expected["cold_utility_unit_count"]
    )
    assert network.summary_metrics["hot_utility_load"] == pytest.approx(
        expected["hot_utility_load"],
        abs=tolerances["duty_abs"],
        rel=tolerances["duty_rel"],
    )
    assert network.summary_metrics["cold_utility_load"] == pytest.approx(
        expected["cold_utility_load"],
        abs=tolerances["duty_abs"],
        rel=tolerances["duty_rel"],
    )
    _assert_close(
        network.total_annual_cost,
        expected["total_annual_cost"],
        abs_tol=tolerances["total_annual_cost_abs"],
        rel_tol=tolerances["total_annual_cost_rel"],
    )


def _assert_live_design_satisfies_heat_and_cost_contract(
    case_id: str,
    network: HeatExchangerNetwork,
    *,
    expected_total: float,
    d_tmin: float,
) -> None:
    fixture = _fixture(case_id)
    arrays = _source_artifact_solver_arrays(fixture, d_tmin)

    _assert_live_network_utility_loads_match_summary(network)
    _assert_process_stream_heat_balances(network, arrays)
    _assert_temperature_feasibility(
        network,
        _network_solver_d_tmin(network, fallback=d_tmin),
    )
    _assert_network_cost_recomputes(
        network,
        fixture,
        expected_total=expected_total,
    )


def _network_context(
    case_id: str,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    PreparedSolverArrays,
    HeatExchangerNetwork,
]:
    snapshot = _network_snapshot(case_id)
    source_summary = _load_json(
        OPENHENS_SOLVER_RUN_ROOT / snapshot["source_solver_run_summary_artifact"]
    )
    fixture = _fixture(case_id)
    arrays = _source_artifact_solver_arrays(
        fixture, _openhens_d_tmin(snapshot["expected"]["best_dt_cont_multiplier"])
    )
    solution = _snapshot_solution(snapshot, arrays)
    network = extract_heat_exchanger_network(
        _artifact_solved_model(solution, arrays),
        arrays,
        run_id=case_id,
        task_id=snapshot["task_id"],
        method=snapshot["method"],
        stage_count=snapshot["expected"]["stage_count"],
        tolerance=snapshot["tolerances"]["duty_abs"],
    )
    return snapshot, source_summary, solution, arrays, network


def _source_artifact_solver_arrays(
    fixture: dict[str, Any],
    d_tmin: float,
) -> PreparedSolverArrays:
    hot_streams = [
        stream
        for stream in fixture["streams"]
        if stream["t_supply"]["value"] > stream["t_target"]["value"]
    ]
    cold_streams = [
        stream
        for stream in fixture["streams"]
        if stream["t_supply"]["value"] < stream["t_target"]["value"]
    ]
    hot_utilities = [
        utility for utility in fixture["utilities"] if utility["type"] == "Hot"
    ]
    cold_utilities = [
        utility for utility in fixture["utilities"] if utility["type"] == "Cold"
    ]

    return PreparedSolverArrays(
        arrays={
            "T_c_in": _float_array(
                stream["t_supply"]["value"] for stream in cold_streams
            ),
            "T_c_out": _float_array(
                stream["t_target"]["value"] for stream in cold_streams
            ),
            "T_cu_in": _float_array(
                utility["t_supply"]["value"] for utility in cold_utilities
            ),
            "T_cu_out": _float_array(
                utility["t_target"]["value"] for utility in cold_utilities
            ),
            "T_h_in": _float_array(
                stream["t_supply"]["value"] for stream in hot_streams
            ),
            "T_h_out": _float_array(
                stream["t_target"]["value"] for stream in hot_streams
            ),
            "T_hu_in": _float_array(
                utility["t_supply"]["value"] for utility in hot_utilities
            ),
            "T_hu_out": _float_array(
                utility["t_target"]["value"] for utility in hot_utilities
            ),
            "f_c": _float_array(_heat_capacity_flow(stream) for stream in cold_streams),
            "f_h": _float_array(_heat_capacity_flow(stream) for stream in hot_streams),
        },
        axis_maps={
            "cold_process_streams": {
                _stream_identity(stream): index
                for index, stream in enumerate(cold_streams)
            },
            "cold_utilities": {
                _utility_identity(utility): index
                for index, utility in enumerate(cold_utilities)
            },
            "hot_process_streams": {
                _stream_identity(stream): index
                for index, stream in enumerate(hot_streams)
            },
            "hot_utilities": {
                _utility_identity(utility): index
                for index, utility in enumerate(hot_utilities)
            },
        },
        configuration={
            "active_dt_cont_multiplier": float(d_tmin)
            / (2.0 * OPENHENS_THERMAL_DT_CONT)
        },
        preparation={
            "artifact_decoder": "OpenHENS source artifact order",
            "pinch_problem_class": "PinchProblem",
        },
        stream_identities={
            "cold_process_streams": [
                _stream_identity(stream) for stream in cold_streams
            ],
            "hot_process_streams": [_stream_identity(stream) for stream in hot_streams],
        },
        unit_conventions={
            "heat_capacity_flowrate": "kW/K",
            "temperature": "K",
        },
        utility_identities={
            "cold_utilities": [
                _utility_identity(utility) for utility in cold_utilities
            ],
            "hot_utilities": [_utility_identity(utility) for utility in hot_utilities],
        },
    )


def _artifact_solved_model(
    solution: dict[str, Any],
    arrays: PreparedSolverArrays,
) -> SimpleNamespace:
    unit_counts = solution["unit_counts"]
    utility_loads = solution["utility_loads"]
    return SimpleNamespace(
        S=solution["stages"],
        stages=solution["stages"],
        Q_r=solution["recovery_heat_duties"],
        Q_h=solution["hot_utility_duties"],
        Q_c=solution["cold_utility_duties"],
        T_h=solution["hot_stream_temperatures"],
        T_c=solution["cold_stream_temperatures"],
        T_h_out_x=solution["hot_recovery_outlet_temperatures"],
        T_c_out_y=solution["cold_recovery_outlet_temperatures"],
        theta_1=solution["theta_1"],
        theta_2=solution["theta_2"],
        area_r=solution["recovery_areas"],
        area_hu=solution["hot_utility_areas"],
        area_cu=solution["cold_utility_areas"],
        TAC=solution["total_annual_cost"],
        TAC_model=solution["model_objective_value"],
        n_units=unit_counts["total"],
        n_recovery_units=unit_counts["recovery"],
        n_hu_units=unit_counts["hot_utility"],
        n_cu_units=unit_counts["cold_utility"],
        Q_hu_total=utility_loads["hot"],
        Q_cu_total=utility_loads["cold"],
        Q_r_total=_nested_sum(solution["recovery_heat_duties"]),
        dTmin=solution["dTmin"],
        T_h_out=arrays.arrays["T_h_out"].tolist(),
        T_c_out=arrays.arrays["T_c_out"].tolist(),
        T_hu_in=arrays.arrays["T_hu_in"].tolist(),
        T_hu_out=arrays.arrays["T_hu_out"].tolist(),
        T_cu_in=arrays.arrays["T_cu_in"].tolist(),
        T_cu_out=arrays.arrays["T_cu_out"].tolist(),
    )


def _snapshot_solution(
    snapshot: dict[str, Any],
    arrays: PreparedSolverArrays,
) -> dict[str, Any]:
    expected = snapshot["expected"]
    solution_arrays = _snapshot_solution_arrays(snapshot, arrays)
    return {
        "task_id": snapshot["task_id"],
        "stages": expected["stage_count"],
        "dTmin": _openhens_d_tmin(expected["best_dt_cont_multiplier"]),
        "recovery_heat_duties": solution_arrays["Q_r"],
        "hot_utility_duties": solution_arrays["Q_h"],
        "cold_utility_duties": solution_arrays["Q_c"],
        "hot_stream_temperatures": solution_arrays["T_h"],
        "cold_stream_temperatures": solution_arrays["T_c"],
        "hot_recovery_outlet_temperatures": None,
        "cold_recovery_outlet_temperatures": None,
        "theta_1": solution_arrays["theta"],
        "theta_2": solution_arrays["theta"],
        "recovery_areas": solution_arrays["area_r"],
        "hot_utility_areas": solution_arrays["area_hu"],
        "cold_utility_areas": solution_arrays["area_cu"],
        "total_annual_cost": expected["total_annual_cost"],
        "model_objective_value": expected["total_annual_cost"],
        "unit_counts": {
            "total": expected["total_unit_count"],
            "recovery": expected["recovery_unit_count"],
            "hot_utility": expected["hot_utility_unit_count"],
            "cold_utility": expected["cold_utility_unit_count"],
        },
        "utility_loads": {
            "hot": expected["hot_utility_load"],
            "cold": expected["cold_utility_load"],
        },
    }


def _snapshot_solution_arrays(
    snapshot: dict[str, Any],
    arrays: PreparedSolverArrays,
) -> dict[str, Any]:
    expected = snapshot["expected"]
    stages = expected["stage_count"]
    hot_count = len(arrays.axis_maps["hot_process_streams"])
    cold_count = len(arrays.axis_maps["cold_process_streams"])
    q_r = _zeros(hot_count, cold_count, stages)
    area_r = _zeros(hot_count, cold_count, stages)
    theta = _zeros(hot_count, cold_count, stages)
    hot_utility_axis = arrays.axis_maps["hot_utilities"]
    cold_utility_axis = arrays.axis_maps["cold_utilities"]
    # Heaters and coolers are [stream][utility].
    q_h = _zeros(cold_count, len(hot_utility_axis))
    q_c = _zeros(hot_count, len(cold_utility_axis))
    area_hu = _zeros(cold_count, len(hot_utility_axis))
    area_cu = _zeros(hot_count, len(cold_utility_axis))

    hot_axis = arrays.axis_maps["hot_process_streams"]
    cold_axis = arrays.axis_maps["cold_process_streams"]
    for exchanger in snapshot["exchangers"]:
        kind = exchanger["kind"]
        if kind == "recovery":
            hot_index = hot_axis[exchanger["source_stream"]]
            cold_index = cold_axis[exchanger["sink_stream"]]
            stage_index = exchanger["stage"] - 1
            q_r[hot_index][cold_index][stage_index] = exchanger["duty"]
            area_r[hot_index][cold_index][stage_index] = exchanger["area"]
            theta[hot_index][cold_index][stage_index] = _openhens_d_tmin(
                expected["best_dt_cont_multiplier"]
            )
        elif kind == "hot_utility":
            cold_index = cold_axis[exchanger["sink_stream"]]
            utility_index = hot_utility_axis[exchanger["source_stream"]]
            q_h[cold_index][utility_index] = exchanger["duty"]
            area_hu[cold_index][utility_index] = exchanger["area"]
        elif kind == "cold_utility":
            hot_index = hot_axis[exchanger["source_stream"]]
            utility_index = cold_utility_axis[exchanger["sink_stream"]]
            q_c[hot_index][utility_index] = exchanger["duty"]
            area_cu[hot_index][utility_index] = exchanger["area"]

    return {
        "Q_r": q_r,
        "Q_h": q_h,
        "Q_c": q_c,
        "T_h": _stage_temperatures(
            arrays.arrays["T_h_in"].tolist(),
            arrays.arrays["T_h_out"].tolist(),
            stages,
        ),
        "T_c": _stage_temperatures(
            arrays.arrays["T_c_out"].tolist(),
            arrays.arrays["T_c_in"].tolist(),
            stages,
        ),
        "theta": theta,
        "area_r": area_r,
        "area_hu": area_hu,
        "area_cu": area_cu,
    }


def _zeros(*dimensions: int) -> list[Any]:
    if len(dimensions) == 1:
        return [0.0 for _ in range(dimensions[0])]
    return [_zeros(*dimensions[1:]) for _ in range(dimensions[0])]


def _stage_temperatures(
    inlets: list[float],
    outlets: list[float],
    stages: int,
) -> list[list[float]]:
    return [
        [inlet + (outlet - inlet) * stage / stages for stage in range(stages + 1)]
        for inlet, outlet in zip(inlets, outlets, strict=True)
    ]


def _assert_process_stream_heat_balances(
    network: HeatExchangerNetwork,
    arrays: PreparedSolverArrays,
) -> None:
    for stream_id, index in arrays.axis_maps["hot_process_streams"].items():
        expected_heat_flow = (
            arrays.arrays["T_h_in"][index] - arrays.arrays["T_h_out"][index]
        ) * arrays.arrays["f_h"][index]
        actual_heat_flow = network.total_duty(stream=stream_id)
        assert actual_heat_flow == pytest.approx(
            expected_heat_flow,
            abs=TAC_ABS_TOL,
            rel=TAC_REL_TOL,
        )

    for stream_id, index in arrays.axis_maps["cold_process_streams"].items():
        expected_heat_flow = (
            arrays.arrays["T_c_out"][index] - arrays.arrays["T_c_in"][index]
        ) * arrays.arrays["f_c"][index]
        actual_heat_flow = sum(
            exchanger.state().duty
            for exchanger in network.exchangers
            if exchanger.sink_stream == stream_id
        )
        assert actual_heat_flow == pytest.approx(
            expected_heat_flow,
            abs=TAC_ABS_TOL,
            rel=TAC_REL_TOL,
        )


def _assert_stage_heat_balances(
    network: HeatExchangerNetwork,
    solution: dict[str, Any],
) -> None:
    for stage in range(1, solution["stages"] + 1):
        expected_stage_duty = sum(
            cold_stream[stage - 1]
            for hot_stream in solution["recovery_heat_duties"]
            for cold_stream in hot_stream
        )
        assert network.total_duty(
            kind=HeatExchangerKind.RECOVERY,
            stage=stage,
        ) == pytest.approx(expected_stage_duty, abs=TAC_ABS_TOL, rel=TAC_REL_TOL)


def _assert_temperature_feasibility(
    network: HeatExchangerNetwork,
    d_tmin: float,
) -> None:
    for exchanger in network.exchangers:
        assert exchanger.area is not None
        assert exchanger.area >= 0.0
        state = exchanger.state()
        if state.source_inlet_temperature is not None:
            assert state.source_outlet_temperature is not None
            assert (
                state.source_inlet_temperature + TEMPERATURE_ABS_TOL
                >= state.source_outlet_temperature
            )
        if state.sink_inlet_temperature is not None:
            assert state.sink_outlet_temperature is not None
            assert (
                state.sink_outlet_temperature + TEMPERATURE_ABS_TOL
                >= state.sink_inlet_temperature
            )
        if exchanger.kind is HeatExchangerKind.RECOVERY:
            approach_temperatures = state.approach_temperatures or (
                state.source_inlet_temperature - state.sink_outlet_temperature,
                state.source_outlet_temperature - state.sink_inlet_temperature,
            )
            assert min(approach_temperatures) + TEMPERATURE_ABS_TOL >= d_tmin


def _openhens_d_tmin(dt_cont_multiplier: float) -> float:
    """The OpenHENS dTmin a dt_cont multiplier corresponds to, K."""
    return 2.0 * OPENHENS_THERMAL_DT_CONT * float(dt_cont_multiplier)


def _network_solver_d_tmin(
    network: HeatExchangerNetwork,
    *,
    fallback: float,
) -> float:
    """The least recovery approach the solver required, else ``fallback``."""
    by_period = network.source_metadata.get("recovery_minimum_approach_by_period")
    values = [
        float(value) for matrix in by_period or () for row in matrix for value in row
    ]
    if not values:
        return fallback
    return min(values)


def _assert_cost_recomputation(
    network: HeatExchangerNetwork,
    fixture: dict[str, Any],
    solution: dict[str, Any],
    *,
    expected_total: float,
) -> None:
    options = fixture["options"]
    fixed_cost = float(options["COSTING_HX_UNIT_COST"])
    variable_cost = float(options["COSTING_HX_AREA_COEFF"])
    cost_exp = float(options["COSTING_HX_AREA_EXP"])
    hot_utility_price = _utility_price(fixture, "Hot")
    cold_utility_price = _utility_price(fixture, "Cold")

    utility_cost = (
        hot_utility_price * solution["utility_loads"]["hot"]
        + cold_utility_price * solution["utility_loads"]["cold"]
    )
    area_cost = variable_cost * sum(
        float(exchanger.area) ** cost_exp
        for exchanger in network.exchangers
        if exchanger.area is not None
    )
    area_cost += fixed_cost * solution["unit_counts"]["total"]

    assert solution["total_annual_cost"] == pytest.approx(
        expected_total,
        abs=TAC_ABS_TOL,
        rel=TAC_REL_TOL,
    )
    assert solution["total_annual_cost"] - area_cost == pytest.approx(
        utility_cost,
        abs=TAC_ABS_TOL,
        rel=TAC_REL_TOL,
    )
    assert solution["total_annual_cost"] - utility_cost == pytest.approx(
        area_cost,
        abs=TAC_ABS_TOL,
        rel=TAC_REL_TOL,
    )


def _assert_live_network_utility_loads_match_summary(
    network: HeatExchangerNetwork,
) -> None:
    assert network.total_duty(kind=HeatExchangerKind.HOT_UTILITY) == pytest.approx(
        network.summary_metrics["hot_utility_load"],
        abs=TAC_ABS_TOL,
        rel=TAC_REL_TOL,
    )
    assert network.total_duty(kind=HeatExchangerKind.COLD_UTILITY) == pytest.approx(
        network.summary_metrics["cold_utility_load"],
        abs=TAC_ABS_TOL,
        rel=TAC_REL_TOL,
    )


def _assert_network_cost_recomputes(
    network: HeatExchangerNetwork,
    fixture: dict[str, Any],
    *,
    expected_total: float,
) -> None:
    options = fixture["options"]
    fixed_cost = float(options["COSTING_HX_UNIT_COST"])
    variable_cost = float(options["COSTING_HX_AREA_COEFF"])
    cost_exp = float(options["COSTING_HX_AREA_EXP"])
    hot_utility_price = _utility_price(fixture, "Hot")
    cold_utility_price = _utility_price(fixture, "Cold")
    total_annual_cost = network.total_annual_cost

    assert total_annual_cost is not None

    utility_cost = (
        hot_utility_price * network.summary_metrics["hot_utility_load"]
        + cold_utility_price * network.summary_metrics["cold_utility_load"]
    )
    area_cost = variable_cost * sum(
        float(exchanger.area) ** cost_exp
        for exchanger in network.exchangers
        if exchanger.area is not None
    )
    area_cost += fixed_cost * len(network.exchangers)

    assert total_annual_cost == pytest.approx(
        expected_total,
        abs=TAC_ABS_TOL,
        rel=TAC_REL_TOL,
    )
    assert total_annual_cost - area_cost == pytest.approx(
        utility_cost,
        abs=TAC_ABS_TOL,
        rel=TAC_REL_TOL,
    )
    assert total_annual_cost - utility_cost == pytest.approx(
        area_cost,
        abs=TAC_ABS_TOL,
        rel=TAC_REL_TOL,
    )


def _live_solver_environment_available() -> bool:
    try:
        require_solver_binary(
            "couenne",
            purpose="HENS-11 live solver regression coverage",
        )
        require_solver_binary(
            "ipopt",
            purpose="HENS-11 live solver regression coverage",
        )
        require_synthesis_dependency(
            "pyomo.environ",
            package="pyomo",
            purpose="HENS-11 live solver regression coverage",
        )
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _stream_identity(stream: dict[str, Any]) -> str:
    zone = str(stream["zone"]).rsplit("/", maxsplit=1)[-1]
    return f"{zone}.{stream['name'].strip()}"


def _utility_identity(utility: dict[str, Any]) -> str:
    role = "Hot Utility" if utility["type"] == "Hot" else "Cold Utility"
    return f"{role}.{utility['name'].strip()}"


def _heat_capacity_flow(stream: dict[str, Any]) -> float:
    heat_flow = float(stream["heat_flow"]["value"])
    temperature_delta = abs(
        float(stream["t_supply"]["value"]) - float(stream["t_target"]["value"])
    )
    return heat_flow / temperature_delta


def _float_array(values) -> np.ndarray:
    return np.asarray(list(values), dtype=float)


def _utility_price(fixture: dict[str, Any], utility_type: str) -> float:
    return next(
        float(utility["price"]["value"])
        for utility in fixture["utilities"]
        if utility["type"] == utility_type
    )


def _best_solution_metrics_row(case_id: str, task_id: str) -> dict[str, str]:
    with (OPENHENS_SOLVER_RUN_ROOT / case_id / "solution_metrics.csv").open(
        encoding="utf-8",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))
    return next(row for row in rows if row["Task ID"] == task_id)


def _fixture(case_id: str) -> dict[str, Any]:
    return _load_json(FIXTURE_ROOT / f"{case_id}.json")


def _summary(case_id: str) -> dict[str, Any]:
    return _load_json(OPENHENS_SOLVER_RUN_ROOT / case_id / "summary.json")


def _network_snapshot(case_id: str) -> dict[str, Any]:
    return _load_json(NETWORK_DESIGN_SNAPSHOT_ROOT / case_id / "best-esm.json")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _nested_sum(values: list[Any]) -> float:
    total = 0.0
    stack = list(values)
    while stack:
        value = stack.pop()
        if isinstance(value, list):
            stack.extend(value)
        else:
            total += float(value)
    return total


def _assert_close(
    actual: float | None,
    expected: float,
    *,
    abs_tol: float,
    rel_tol: float,
) -> None:
    assert actual is not None
    assert actual == pytest.approx(expected, abs=abs_tol, rel=rel_tol)
