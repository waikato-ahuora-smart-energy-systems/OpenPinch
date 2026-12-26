"""Multiperiod PDM with streams that are inactive in some periods (audit H7).

The pinch decomposition clips a stream that is absent from one side of the
pinch in a period to supply = target = 0 K there. Approach constraints,
theta and area must not apply to it in that period, or the shared topology
cannot be solved (``crude_preheat_train_multiperiod`` failed at every dTmin).
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
    require_solver_binary,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.pinch_design_decomposition import (
    build_pinch_design_decomposition,
)
from OpenPinch.application.problem import PinchProblem

CRUDE_MULTIPERIOD = "crude_preheat_train_multiperiod.json"


def _couenne_available() -> bool:
    try:
        require_solver_binary("couenne", purpose="multiperiod PDM regression")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


@pytest.mark.solver
# A string condition is evaluated when the test runs, so collecting this module
# does not import the solver packages.
@pytest.mark.skipif(
    "not _couenne_available()",
    reason="needs the couenne binary",
)
@pytest.mark.parametrize("dt_cont_multiplier", [0.5, 1.0, 2.0])
def test_crude_multiperiod_pinch_design_solves(dt_cont_multiplier):
    from OpenPinch.analysis.heat_exchanger_networks.execution.executor import (
        LocalSynthesisExecutor,
    )
    from OpenPinch.analysis.heat_exchanger_networks.execution.settings import (
        workflow_settings_from_problem,
    )
    from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
        verify_network_feasibility,
    )
    from OpenPinch.analysis.heat_exchanger_networks.targeting.pinch_design_method import (
        execute_pinch_design_method_stage,
    )

    problem = PinchProblem(CRUDE_MULTIPERIOD)
    problem.target.all_heat_integration(period_id="turndown")
    settings = replace(
        workflow_settings_from_problem(problem),
        dt_cont_multipliers=(dt_cont_multiplier,),
        max_parallel=1,
    )

    _tasks, outcomes = execute_pinch_design_method_stage(
        problem=problem,
        settings=settings,
        executor=LocalSynthesisExecutor(print_output=False),
    )

    solved = [outcome for outcome in outcomes if outcome.status == "success"]
    assert solved, [outcome.error for outcome in outcomes]
    for outcome in solved:
        assert verify_network_feasibility(outcome.network) == ()


def _process(hot, cold, weights) -> PinchProblem:
    """H1 180 -> 60 and C1 40 -> 160 degC at the given kW of each period."""

    def stream(name, supply, target, duties):
        return {
            "zone": "Site/Beta",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": {"values": duties, "unit": "kW"},
            "dt_cont": 5.0,
            "htc": 1.0,
        }

    return PinchProblem(
        {
            "streams": [stream("H1", 180, 60, hot), stream("C1", 40, 160, cold)],
            "utilities": [],
            "options": {
                "PROBLEM_PERIOD_IDS": [f"p{n}" for n in range(len(weights))],
                "PROBLEM_PERIOD_WEIGHTS": weights,
            },
        }
    )


def test_a_period_the_process_is_shut_in_takes_a_running_periods_pinch():
    # Nothing runs in the first period, so nothing is split there and any
    # pinch will do: the heaviest running period's. The second is pinched at
    # H1's supply (175 degC shifted), the third at C1's (45 degC).
    problem = _process([0.0, 240.0, 180.0], [0.0, 180.0, 240.0], [0.5, 0.2, 0.3])

    decomposition = build_pinch_design_decomposition(
        problem, 10.0, pinch_location="below"
    )

    pinches = [
        target.shifted_pinch_temperature for target in decomposition.period_targets
    ]
    assert pinches == pytest.approx([318.15, 448.15, 318.15])
