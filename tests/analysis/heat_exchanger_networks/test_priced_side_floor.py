"""A side placed by price knows what its utilities cost at their targets.

The targets take the cheapest level first, so no design of the side buys its
utilities for less. Told so, the solver stops at a design that reaches them;
left to prove it, it took up to 9 s a side with several levels in place of 0.1.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.models.pinch_decomposition import (
    PinchDecompModel,
)
from OpenPinch.analysis.heat_exchanger_networks.models.problem import (
    InternalHeatExchangerNetworkProblem,
    _minimum_utility_cost,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import (
    pinch_design_decomposition as decomposition_module,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from tests.analysis.heat_exchanger_networks.test_price_placement_in_series import (
    AFTER_THE_LAST_MATCH,
)

pytestmark = pytest.mark.solver


def _cooled_side(
    utility_cost_floor: float | None = None, source=AFTER_THE_LAST_MATCH
) -> PinchDecompModel:
    """The side below the pinch at multiplier 1, its coolers placed by price."""

    problem = PinchProblem(source=source, project_name="P")
    return PinchDecompModel(
        name="below-priced",
        framework="PDM",
        solver="highs",
        solver_arrays=problem_to_solver_arrays(problem, 10.0),
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0,
        minimisation_goal="cold utility",
        non_isothermal_model=False,
        integers=True,
        tol=1e-3,
        pinch_loc="below",
        pinch_decomposition=decomposition_module.build_pinch_design_decomposition(
            problem, 10.0, pinch_location="below"
        ),
        stage_selection="automated",
        staged_utilities=True,
        utility_cost_floor=utility_cost_floor,
    )


def _least_and_solved_cost(side) -> tuple[float, float]:
    """The side's cost with its units let run in part, and as solved."""

    import pyomo.environ as pyo

    def cost(model) -> float:
        (goal,) = model.component_data_objects(pyo.Objective, active=True)
        return float(pyo.value(goal))

    relaxed = side.m.model.clone()
    pyo.TransformationFactory("core.relax_integer_vars").apply_to(relaxed)
    pyo.SolverFactory("appsi_highs").solve(relaxed)
    side.optimise(False)
    return cost(relaxed), cost(side.m.model)


def test_a_side_reaches_the_cost_of_its_targets_and_goes_no_lower():
    floor = _cooled_side().least_utility_cost()

    least, solved = _least_and_solved_cost(_cooled_side(floor))

    # 320 kW of cooling water and 150 kW of chilled water; with its units
    # free to run in part the side cooled with water alone. The floor gives
    # way by 1e-5 of the cost, for the rounding of the targets.
    assert least == pytest.approx(floor, rel=1e-9)
    assert solved == pytest.approx(floor, rel=2e-5)


def test_a_segmented_utility_that_serves_nothing_leaves_the_cost_known():
    # Its level is above every stream, so it takes no duty and its cost, which
    # has no single price, is no part of the targets' cost.
    hot_oil = {
        "name": "OIL",
        "type": "Cold",
        "dt_cont": 1.0,
        "price": 70.0,
        "htc": 1.0,
        "segments": [
            {"t_supply": 210.0, "t_target": 220.0, "heat_flow": 100.0},
            {"t_supply": 220.0, "t_target": 240.0, "heat_flow": 100.0},
        ],
    }
    utilities = [*AFTER_THE_LAST_MATCH["utilities"], hot_oil]

    side = _cooled_side(source=AFTER_THE_LAST_MATCH | {"utilities": utilities})

    floor = _cooled_side().least_utility_cost()
    assert side.least_utility_cost() == pytest.approx(floor, rel=1e-6)


def test_a_heuristic_side_dearer_than_its_targets_is_solved_once_more():
    # Every proposal cools H1 with chilled water alone, 470 kW after its last
    # match; with its matches open the side takes water first.
    source = PinchProblem(source=AFTER_THE_LAST_MATCH, project_name="P")
    problem = InternalHeatExchangerNetworkProblem(
        solver_arrays=problem_to_solver_arrays(source, 10.0),
        framework="PDM",
        solver="highs",
        dTmin=10.0,
        pinch_decompositions={
            side: decomposition_module.build_pinch_design_decomposition(
                source, 10.0, pinch_location=side
            )
            for side in ("above", "below")
        },
        heuristic_network_limit=3,
        staged_utilities=True,
    )

    problem.get_solution(print_output=False)

    floor = _cooled_side().least_utility_cost()
    assert _minimum_utility_cost(problem.below) == pytest.approx(floor, rel=2e-5)
    # The proposals stay beside it: cheaper utility may take more exchangers,
    # and the networks are ranked by their total cost.
    costs = [_minimum_utility_cost(other.below) for other in problem.pdm_variants]
    assert costs and max(costs) > 1.5 * floor
