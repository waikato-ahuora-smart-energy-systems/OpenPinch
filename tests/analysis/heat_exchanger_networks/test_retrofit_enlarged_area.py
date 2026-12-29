"""An exchanger a retrofit enlarges gets the area its end temperatures need.

The added area was the solver's own, sized on Chen's mean at the factor of
the unit's design point, while a new unit is sized on the exact mean. Where
one end is tight the two part: a unit at ends of 119 and 2.4 K was given
637.6 m2 more where 474.4 m2 is right (review finding G-HENR-9).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.models._fixed_structure import (
    areas,
)
from OpenPinch.application.problem import PinchProblem
from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
    solvers_available,
)
from tests.analysis.heat_exchanger_networks.test_retrofit_periods import (
    _stream,
    _utility,
)

STRUCTURE = {"recovery": [("H1", "C1", 1)], "heaters": ["C1"], "coolers": ["H1"]}
# Two film coefficients of 1 kW/(m2 K).
OVERALL_COEFFICIENT = 0.5


def _problem(steam_price: float) -> PinchProblem:
    return PinchProblem(
        {
            "streams": [
                _stream("H1", 200.0, 21.0, 179.0),
                _stream("C1", 20.0, 60.0, 200.0),
            ],
            "utilities": [
                _utility("HU", "Hot", 250.0, 249.0, steam_price),
                _utility("CU", "Cold", 5.0, 10.0, 2.0),
            ],
            "options": {"COSTING_HX_AREA_COEFF": 300.0, "COSTING_HX_AREA_EXP": 1.0},
        }
    )


def _needed(exchanger) -> float:
    """The area the unit's duty needs at its exact logarithmic mean."""
    (state,) = exchanger.period_states
    hot = state.source_inlet_temperature - state.sink_outlet_temperature
    cold = state.source_outlet_temperature - state.sink_inlet_temperature
    mean = (hot - cold) / math.log(hot / cold)
    return state.duty / (OVERALL_COEFFICIENT * mean)


def test_the_limit_on_an_enlargeable_unit_follows_the_exact_mean():
    # Designed at ends of 60 and 20 K, solved at 119 and 2.4 K: Chen's mean
    # is 13 % short of the exact one there, so the solve priced a third too
    # much added area and stopped short of what pays.
    limits = []
    owner = SimpleNamespace(
        solve_try=SimpleNamespace(area_slack=1e-6),
        spec=SimpleNamespace(
            recovery=(object(),),
            utilities=(),
            recovery_areas={0: 100.0},
            utility_areas={},
            recovery_design_points={0: {0: (1.0, 60.0, 20.0, None)}},
            utility_design_points={},
            enlargeable_recovery=frozenset({0}),
            enlargeable_utilities=frozenset(),
            enhanced_recovery={},
            enhanced_utilities={},
            area_tolerance=0.0,
            max_added_area_fraction=None,
        ),
        m=object(),
        N_periods=1,
        slice_areas={},
        q_r=[[1.0]],
        recovery_U=[[1.0]],
        theta_r=[[(119.0, 2.4)]],
        _var=lambda *_args: 0.0,
        _at_least=lambda duty, _needed: limits.append(duty),
    )

    areas._retrofit_areas(owner)

    exact = (119.0 - 2.4) / math.log(119.0 / 2.4)
    assert limits == [pytest.approx(100.0 * exact, rel=0.03)]


@pytest.mark.synthesis
@pytest.mark.solver
@pytest.mark.skipif(not solvers_available(), reason="needs ipopt")
def test_an_enlarged_exchanger_gets_the_area_its_ends_need():
    designed = (
        _problem(4.0)
        .design.optimise_duties(
            STRUCTURE, objective="cost", min_approach_temperature=0.5
        )
        .selected_network
    )
    # At ten times the steam price more recovery pays, in the same unit.
    step = (
        _problem(40.0)
        .design.retrofit(
            designed,
            max_modifications=1,
            strategy="stepwise",
            new_match_candidates=0,
            min_approach_temperature=0.5,
        )
        .frontier[-1]
    )

    (addition,) = step.modifications
    before, after = (
        next(e for e in network.exchangers if e.kind.value == "recovery")
        for network in (designed, step.network)
    )
    assert addition.kind == "area_addition"
    assert addition.added_area > 0.1
    assert addition.added_area == pytest.approx(_needed(after) - before.area, rel=1e-3)
