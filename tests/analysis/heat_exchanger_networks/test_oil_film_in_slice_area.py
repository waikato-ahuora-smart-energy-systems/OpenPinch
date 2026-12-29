"""A heater on oil in segments keeps the oil's film coefficients of its design
in the factor of its slice cap (review finding V-39)."""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.models._fixed_structure.areas import (
    _slice_factor,
)
from OpenPinch.analysis.heat_exchanger_networks.models.fixed_structure import (
    FixedStructureSpec,
    UtilityMatch,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from tests.support.scipy_nlp import scipy_fixed_structure_model


def _heater_on_oil(oil_film: float):
    """C1 takes 150 kW from 60 to 160 C, on oil from 250 to 200 C in two
    segments of ``oil_film``."""
    segments = [
        {"t_supply": 250.0, "t_target": 225.0, "heat_flow": 50.0, "htc": oil_film},
        {"t_supply": 225.0, "t_target": 200.0, "heat_flow": 100.0, "htc": oil_film},
    ]
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "C1",
                    "t_supply": 60.0,
                    "t_target": 160.0,
                    "heat_flow": 150.0,
                    "htc": 1.0,
                },
                {
                    "zone": "Site",
                    "name": "H1",
                    "t_supply": 50.0,
                    "t_target": 45.0,
                    "heat_flow": 10.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "segments": segments},
                {"name": "CU", "type": "Cold", "t_supply": 20.0, "t_target": 20.01},
            ],
        }
    )
    return scipy_fixed_structure_model()(
        name="oil",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(problem, 10.0),
        spec=FixedStructureSpec(
            stage_count=1,
            recovery=(),
            utilities=(
                UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
                UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
            ),
        ),
        minimisation_goal="total area",
        default_approach=10.0,
    )


def test_fouled_oil_does_not_move_the_factor_of_its_heater():
    clean = _heater_on_oil(1.0)
    fouled = _heater_on_oil(0.5)
    oil = clean.hot_utility_profiles[0][0].identities
    films = {"hot": dict.fromkeys(oil, 1.0), "cold": {"C1": 1.0}}
    point = (150.0, 90.0, 140.0, 2.6, 523.15, 473.15, 333.15, 433.15, 1.0, 1.0)
    point += ((False,) * 4, films)

    factors = [
        _slice_factor(model, ("utility", 0), 0, point) for model in (clean, fouled)
    ]

    assert factors[1] == pytest.approx(factors[0], rel=1e-9)
