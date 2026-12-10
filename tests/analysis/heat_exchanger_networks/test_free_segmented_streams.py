"""A free segmented stream: its profile moves as a whole.

The free heat pump in evolution (row 10.10, the 2026-11-25 plan's row 6.5)
lets a vapour compression condenser move: its profile shifts with the
condensing temperature and scales with its duty, keeping its shape, and the
cuts that hold the approach inside a match follow its kink.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
    FreeStream,
    solved_point,
)
from OpenPinch.analysis.heat_exchanger_networks.models.stagewise import (
    StageWiseModel,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)


def _degc(value: float) -> dict:
    return {"value": value, "unit": "degC"}


def _kink_condenser_problem() -> PinchProblem:
    """The kink case with V a heat pump's condenser, which no cold utility
    may cool: all its heat goes to C."""
    contribution = {"value": 1.0, "unit": "delta_degC"}
    return PinchProblem(
        source={
            "streams": [
                {
                    "zone": "Plant",
                    "name": "V",
                    "dt_cont": contribution,
                    "segments": [
                        {"t_supply": 224.75, "t_target": 196.3, "heat_flow": 5.7},
                        {"t_supply": 196.3, "t_target": 174.76, "heat_flow": 4.67},
                        {"t_supply": 174.76, "t_target": 174.75, "heat_flow": 177.1},
                    ],
                    "heat_pump": {"machine": "HP", "role": "condenser"},
                },
                {
                    "zone": "Plant",
                    "name": "C",
                    "t_supply": _degc(160.0),
                    "t_target": _degc(190.0),
                    "heat_flow": {"value": 150.0, "unit": "kW"},
                    "dt_cont": contribution,
                },
            ],
            "utilities": [
                {
                    "name": "HU",
                    "type": "Hot",
                    "t_supply": _degc(260.0),
                    "t_target": _degc(259.0),
                    "dt_cont": contribution,
                    "price": {"value": 50.0, "unit": "$/MWh"},
                    "heat_flow": None,
                },
                {
                    "name": "CU",
                    "type": "Cold",
                    "t_supply": _degc(20.0),
                    "t_target": _degc(25.0),
                    "dt_cont": contribution,
                    "price": {"value": 5.0, "unit": "$/MWh"},
                    "heat_flow": None,
                },
            ],
            "options": {"THERMAL_DT_CONT": 1.0},
        },
        project_name="kink-free",
    )


def _couenne_available() -> bool:
    # Checked when the test runs, not at import: several workers importing
    # at once race to create the solver's home directory.
    from tests.analysis.heat_exchanger_networks.test_stagewise_nlp_interior_approach import (
        _couenne_available as available,
    )

    return available()


def test_a_scaling_segmented_streams_stage_balances_carry_its_scale():
    # Its stage heat coordinates are in its given profile's units, so each
    # stage balance turns them into heat by its scale (Codex review of
    # #719: the scale variables were made after these balances).
    from pyomo.core.expr.visitor import identify_variables

    model = StageWiseModel(
        name="kink-scale",
        framework="ESM",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(_kink_condenser_problem(), 2.0),
        stages=2,
        dTmin=2.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="hot utility",
        non_isothermal_model=True,
        integers=False,
        tol=1e-6,
        free_streams={"Plant.V": FreeStream(scale=(0.3, 1.0))},
    )
    v = model.solver_arrays.axis_maps["hot_process_streams"]["Plant.V"]
    scale = model.free_scale_h[0][v]
    # Stage 1's balance is the one constraint on both of its boundaries'
    # coordinates (a branch balance holds its own outlet coordinate).
    inlet, outlet = model.Q_coordinate_h_by_period[0][v][1:3]

    def holds(constraint, variable) -> bool:
        return any(x is variable for x in identify_variables(constraint.body))

    (balance,) = [
        constraint
        for constraint in model.m.model.constraints.values()
        if holds(constraint, inlet) and holds(constraint, outlet)
    ]
    assert holds(balance, scale)


@pytest.mark.solver
@pytest.mark.skipif("not _couenne_available()", reason="needs couenne")
def test_the_kink_cases_crossing_is_still_cut_after_the_profile_moves():
    # V desuperheats, then condenses at 174.75 degC. Its whole duty is too
    # much for C, so it is free to shrink as well as move 5 K. More of its
    # heat saves hot utility: it moves to the hot end of its box, its kink
    # with it, to 179.75 degC, and grows until C, heated past its plateau,
    # meets it at the kink. Each slice of the match keeps the pair's 2 K at
    # both ends on the moved profile.
    problem = _kink_condenser_problem()
    model = StageWiseModel(
        name="kink-free",
        framework="ESM",
        solver="couenne",
        solver_arrays=problem_to_solver_arrays(problem, 2.0),
        stages=1,
        dTmin=2.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="hot utility",
        non_isothermal_model=True,
        integers=False,
        tol=1e-6,
        free_streams={"Plant.V": FreeStream(shift=5.0, scale=(0.3, 1.0))},
    )

    model.optimise(False)

    ((shift, _scale),) = solved_point(model)["Plant.V"]
    assert shift == pytest.approx(5.0, abs=1e-4)
    maps = model.solver_arrays.axis_maps
    v = maps["hot_process_streams"]["Plant.V"]
    c = maps["cold_process_streams"]["Plant.C"]
    slices = model.segment_area_contributions_by_period[0][v][c][0]
    assert sum(item.duty for item in slices) > 0.0
    # The match's slices break at the moved kink, 174.76 + 5 degC (kelvin).
    assert any(
        item.hot_inlet_temperature == pytest.approx(174.76 + 5.0 + 273.15, abs=1e-3)
        for item in slices
    )
    for item in slices:
        assert item.hot_inlet_temperature - item.cold_outlet_temperature >= 2.0 - 1e-3
        assert item.hot_outlet_temperature - item.cold_inlet_temperature >= 2.0 - 1e-3
