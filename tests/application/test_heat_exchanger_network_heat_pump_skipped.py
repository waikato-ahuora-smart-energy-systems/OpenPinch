"""A multiplier with no heat pump is left out with a warning.

A heat pump target can fail at one multiplier and not another: at wider
approaches there may be no design that beats the baseline. The other
multipliers' heat pump networks, and every network without a heat pump,
are still ranked.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.application.workflows import heat_pump_design
from OpenPinch.contracts.hpr import HPRTargetingError
from tests.application.heat_pump_stream_cases import basic_source


def _highs_available() -> bool:
    try:
        backend.require_solver_backend("highs")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


pytestmark = [
    pytest.mark.carnot_lift_unlimited,
    pytest.mark.synthesis,
    pytest.mark.skipif(not _highs_available(), reason="needs highspy"),
]


def test_a_multiplier_whose_target_fails_is_skipped_with_a_warning(monkeypatch):
    solve = heat_pump_design.heat_pump_design_case

    def fails_at_three_quarters(problem, multiplier, **arguments):
        if multiplier == 0.75:
            raise HPRTargetingError("found no heat pump design", diagnostics={})
        return solve(problem, multiplier, **arguments)

    monkeypatch.setattr(
        heat_pump_design, "heat_pump_design_case", fails_at_three_quarters
    )
    problem = PinchProblem(source=basic_source(), project_name="basic")

    with pytest.warns(UserWarning, match="multiplier 0.75.*found no heat pump design"):
        design = problem.design.heat_exchanger_network(
            heat_pump={
                "levels": {"condensers": 1, "evaporators": 1},
                "search": {"restarts": 0, "evaluations": 1},
            },
            width=1,
            depth=0,
            max_parallel=1,
        )

    with_pump = [o.network for o in design.top(1000) if o.network.heat_pumps]
    assert {n.summary_metrics["dt_cont_multiplier"] for n in with_pump} == {1.0, 1.5}


def test_a_multiplier_with_nothing_to_heat_leaves_out_its_heat_pump():
    # The hot streams heat all there is to heat at a multiplier of 1 and all
    # but a little at 3. Reading the machine's sizes at 1 ended the whole
    # design, "no heat pump sink duty in any period" (review of #878).
    source = basic_source()
    hot, cold = (
        {**source["streams"][0], "name": name}
        | {"t_supply": {"value": supply, "unit": "degC"}}
        | {"t_target": {"value": target, "unit": "degC"}}
        | {"heat_flow": {"value": duty, "unit": "kW"}}
        | {"dt_cont": {"value": 5.0, "unit": "delta_degC"}}
        for name, supply, target, duty in (
            ("H1", 120.0, 40.0, 1500.0),
            ("C1", 30.0, 100.0, 300.0),
        )
    )
    problem = PinchProblem(
        source=source | {"streams": [hot, cold]}, project_name="basic"
    )

    with pytest.warns(UserWarning, match="multiplier 1: .*no heat pump sink duty"):
        design = problem.design.heat_exchanger_network(
            heat_pump={
                "levels": {"condensers": 1, "evaporators": 1},
                "search": {"restarts": 0, "evaluations": 1},
            },
            dt_cont_multipliers=[1.0, 3.0],
            width=0,
            depth=0,
            max_parallel=1,
        )

    assert design.selected_network.total_annual_cost > 0.0


def test_a_case_refused_as_input_is_skipped_with_a_warning(monkeypatch):
    # J6 lost the design without a machine too, when the machine's streams
    # were refused as input.
    def refused(problem, _multiplier, **_arguments):
        source = basic_source()
        source["streams"][0]["heat_flow"] = float("inf")
        return PinchProblem(source=source, project_name="basic").target()

    monkeypatch.setattr(heat_pump_design, "heat_pump_design_case", refused)
    problem = PinchProblem(source=basic_source(), project_name="basic")

    with pytest.warns(UserWarning, match="No heat pump network.*Input validation"):
        design = problem.design.heat_exchanger_network(
            heat_pump={"load": {"fraction": 1.0}},
            dt_cont_multipliers=[1.0],
            width=0,
            depth=0,
            max_parallel=1,
        )

    assert not design.selected_network.heat_pumps
