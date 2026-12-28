"""A side placed by price knows the least its utilities can cost.

Told so, the solver stops at a design that reaches it; left to prove it, it
took up to 9 s a side with several levels in place of 0.1. The bound is the
side's own: the cost of its targets is not always the least, and held as one
it shut out cheaper designs (Codex review of #874).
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
from OpenPinch.analysis.heat_exchanger_networks.solver.utility_slices import (
    sliced_decomposition,
    with_utility_slices,
)
from tests.analysis.heat_exchanger_networks.test_price_placement_in_series import (
    AFTER_THE_LAST_MATCH,
    CHEAP_MIDDLE_LEVEL,
    WATER,
    _process,
)

pytestmark = pytest.mark.solver


def _priced_side(
    location: str,
    source,
    utility_cost_floor: float | None = None,
    sliced: bool = False,
) -> PinchDecompModel:
    """One side of the pinch at multiplier 1, its utilities placed by price."""

    problem = PinchProblem(source=source, project_name="P")
    arrays = problem_to_solver_arrays(problem, 10.0)
    decomposition = decomposition_module.build_pinch_design_decomposition(
        problem, 10.0, pinch_location=location
    )
    if sliced:
        arrays = with_utility_slices(arrays)
        decomposition = sliced_decomposition(decomposition, arrays)
    return PinchDecompModel(
        name=f"{location}-priced",
        framework="PDM",
        solver="highs",
        solver_arrays=arrays,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0,
        minimisation_goal="hot utility" if location == "above" else "cold utility",
        non_isothermal_model=False,
        integers=True,
        tol=1e-3,
        pinch_loc=location,
        pinch_decomposition=decomposition,
        stage_selection="automated",
        staged_utilities=True,
        utility_cost_floor=utility_cost_floor,
    )


def _cooled_side(
    utility_cost_floor: float | None = None, source=AFTER_THE_LAST_MATCH
) -> PinchDecompModel:
    return _priced_side("below", source, utility_cost_floor)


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


def test_a_side_reaches_its_least_cost_and_goes_no_lower():
    floor = _cooled_side().least_utility_cost()

    least, solved = _least_and_solved_cost(_cooled_side(floor))

    # 320 kW of cooling water and 150 kW of chilled water; with its units
    # free to run in part the side cooled with water alone. The floor gives
    # way by 1e-5 of the cost, for the solver's rounding.
    assert least == pytest.approx(floor, rel=1e-9)
    assert solved == pytest.approx(floor, rel=2e-5)


def test_the_floor_does_not_follow_the_order_of_the_targets():
    # Placed by price, a case's own targets may still go by temperature. Those
    # fill 560 kW from the low steam at 30 $/MWh, which the middle one serves
    # at 10; held at their cost, 247,340 $/y, the side could not take it.
    by_temperature = {"options": {"DIRECT_UTILITY_ORDER": "temperature"}}

    floor = _priced_side(
        "above", CHEAP_MIDDLE_LEVEL | by_temperature
    ).least_utility_cost()

    # By hand: C1 leaves the pinch at 60 degC and takes 1,060 kW from the
    # middle steam up to 190 degC less H1's 240, and 200 kW above it from the
    # hottest, over 8,300 h.
    assert floor == pytest.approx(8.3 * (1060.0 * 10.0 + 200.0 * 40.0), rel=2e-5)


@pytest.mark.parametrize("sliced", [False, True], ids=["whole", "in slices"])
def test_the_floor_counts_a_sliding_utility_over_its_whole_range(sliced):
    # Hot oil at 10 $/MWh runs from 260 to 110 degC, C2 from 180 to 230, so
    # only the oil's 70 K above C2's inlet and approach serve it. With q kW of
    # oil and the rest of the 1,200 kW from the steam: 1,200 - q + q 70/150
    # must be the 1,000 kW of C2, so q is 375. The oil's slices pass one flow
    # in turn: C2 cannot take the hot one alone.
    source = _process(
        [("C1", 80.0, 130.0, 4.0), ("C2", 180.0, 230.0, 20.0), ("H1", 60.0, 40.0, 1.0)],
        [
            ("HPS", "Hot", 300.0, 299.0, 60.0),
            ("OIL", "Hot", 260.0, 110.0, 10.0),
            WATER,
        ],
    )

    floor = _priced_side("above", source, sliced=sliced).least_utility_cost()

    assert floor == pytest.approx(8.3 * (375.0 * 10.0 + 825.0 * 60.0), rel=2e-5)


def test_the_floor_holds_the_limit_of_a_utility():
    # With 500 kW of the middle steam, the low one serves the other 560.
    utilities = [
        utility | {"maximum_heat_flow": 500.0} if utility["name"] == "MPS" else utility
        for utility in CHEAP_MIDDLE_LEVEL["utilities"]
    ]

    floor = _priced_side(
        "above", CHEAP_MIDDLE_LEVEL | {"utilities": utilities}
    ).least_utility_cost()

    expected = 8.3 * (500.0 * 10.0 + 560.0 * 30.0 + 200.0 * 40.0)
    assert floor == pytest.approx(expected, rel=2e-5)


def _in_segments(source, name: str, segments):
    """``source`` with stream ``name`` in (supply, target, duty) segments."""

    streams = [
        {
            "zone": "P",
            "name": name,
            "dt_cont": 5.0,
            "segments": [
                {"t_supply": supply, "t_target": target, "heat_flow": duty, "htc": 1.0}
                for supply, target, duty in segments
            ],
        }
        if stream["name"] == name
        else stream
        for stream in source["streams"]
    ]
    return source | {"streams": streams}


def test_the_floor_follows_the_segments_of_a_stream():
    # C1's 1,500 kW now lie low: 1,400 below 160 degC and 100 above. The
    # middle steam reaches 190, so only 40 kW are left to the hottest, not the
    # 200 of a straight line, which put the floor above the least cost.
    source = _in_segments(
        CHEAP_MIDDLE_LEVEL, "C1", [(60.0, 160.0, 1400.0), (160.0, 210.0, 100.0)]
    )

    floor = _priced_side("above", source).least_utility_cost()

    assert floor == pytest.approx(8.3 * (1220.0 * 10.0 + 40.0 * 40.0), rel=2e-5)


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
