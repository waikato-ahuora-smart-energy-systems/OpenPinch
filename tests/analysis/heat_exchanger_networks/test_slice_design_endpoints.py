"""A design point's endpoints taken from its slices are mapped back onto the
solver's rounded heat curve before its slices are rebuilt (review of #585)."""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.models.fixed_structure import (
    FixedStructureSpec,
    RecoveryMatch,
    UtilityMatch,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from tests.support.scipy_nlp import scipy_fixed_structure_model


def test_a_slice_derived_endpoint_is_read_on_the_solvers_rounded_curve():
    # A record without state temperatures takes them from its slices, which
    # are cut on the exact profiles: here the match leaves H1 at its kink,
    # 423.15 K on the exact profile against the solver's 423.18 K on its
    # rounded curve. Flagged as from the slices, the endpoint is mapped back
    # to the solver's temperature with the same heat (raised by the review of
    # #585; unmapped, the rebuilt area was 2.2e-4 off).
    from OpenPinch.analysis.heat_exchanger_networks.models import fixed_structure

    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "H1",
                    "segments": [
                        {"t_supply": 200.0, "t_target": 150.0, "heat_flow": 100.0},
                        {"t_supply": 150.0, "t_target": 100.0, "heat_flow": 300.0},
                    ],
                },
                {
                    "zone": "Site",
                    "name": "C1",
                    "t_supply": 60.0,
                    "t_target": 85.0,
                    "heat_flow": 100.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 250.0, "t_target": 249.99},
                {"name": "CU", "type": "Cold", "t_supply": 20.0, "t_target": 20.01},
            ],
        }
    )
    arrays = problem_to_solver_arrays(problem, 10.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(RecoveryMatch(hot=0, cold=0, stage=0),),
        utilities=(UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),),
    )
    model = scipy_fixed_structure_model()(
        name="sized",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="total area",
        default_approach=10.0,
    )
    model.optimise()
    period = model.recovery_results[0].periods[0]
    point = (period.duty, *period.approach, period.required_area)
    point += (period.source_inlet, period.source_outlet)
    point += (period.sink_inlet, period.sink_outlet, None, None)

    exact_outlet = min(piece.hot_outlet_temperature for piece in period.slices)
    flagged = (*point[:5], exact_outlet, *point[6:], (False, True, False, False))

    rebuilt = fixed_structure._design_slice_area(model, ("recovery", 0), 0, flagged)

    assert exact_outlet != pytest.approx(period.source_outlet, abs=1e-3)
    assert rebuilt == pytest.approx(model.area_r[0].value[0], rel=1e-5)


def test_a_heaters_slice_derived_inlet_is_read_on_the_solvers_rounded_curve():
    # H1 brings C1 to its kink (110 C); a steam heater takes it on. The
    # heater's stream inlet from the slices is 383.15 K on the exact profile
    # against the solver's 383.12 K; unmapped, the rebuilt area was 1.2e-4
    # off (raised by the review of #585).
    from OpenPinch.analysis.heat_exchanger_networks.models import fixed_structure

    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "H1",
                    "t_supply": 150.0,
                    "t_target": 100.0,
                    "heat_flow": 100.0,
                },
                {
                    "zone": "Site",
                    "name": "C1",
                    "segments": [
                        {"t_supply": 60.0, "t_target": 110.0, "heat_flow": 100.0},
                        {"t_supply": 110.0, "t_target": 160.0, "heat_flow": 300.0},
                    ],
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 200.0, "t_target": 199.99},
                {"name": "CU", "type": "Cold", "t_supply": 20.0, "t_target": 20.01},
            ],
        }
    )
    arrays = problem_to_solver_arrays(problem, 10.0)
    spec = FixedStructureSpec(
        stage_count=1,
        recovery=(RecoveryMatch(hot=0, cold=0, stage=0),),
        utilities=(UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),),
    )
    model = scipy_fixed_structure_model()(
        name="sized",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="total area",
        default_approach=10.0,
    )
    model.optimise()
    period = model.utility_results[0].periods[0]
    point = (period.duty, *period.approach, period.required_area)
    point += (period.source_inlet, period.source_outlet)
    point += (period.sink_inlet, period.sink_outlet, None, None)
    exact_inlet = min(piece.cold_inlet_temperature for piece in period.slices)
    flagged = (*point[:6], exact_inlet, *point[7:], (False, False, True, False))

    rebuilt = fixed_structure._design_slice_area(model, ("utility", 0), 0, flagged)

    assert exact_inlet != pytest.approx(period.sink_inlet, abs=1e-3)
    assert rebuilt == pytest.approx(model.area_u[0].value[0], rel=1e-5)
