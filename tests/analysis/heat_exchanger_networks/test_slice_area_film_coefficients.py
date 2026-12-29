"""A slice cap keeps the film coefficients its exchanger was designed with.

The cap of an exchanger on a segmented stream is calibrated at its design
point. That point was rebuilt with the film coefficients of today's case, so a
side that fouled since cancelled out of the area needed: a rating found the
same duty at a film of 1, 0.5 and 0.25 kW/m2/K (review finding V-39).
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.models._fixed_structure.areas import (
    _slice_factor,
)
from OpenPinch.analysis.heat_exchanger_networks.models.fixed_structure import (
    FixedStructureSpec,
    RecoveryMatch,
    UtilityMatch,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from tests.support.scipy_nlp import scipy_fixed_structure_model


def _model(hot_film: float):
    """H1 gives 100 kW from 200 to 150 C, then 300 kW to 100 C, both at
    ``hot_film``; C1 takes 400 kW from 60 to 160 C at 1 kW/m2/K."""
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "H1",
                    "segments": [
                        {
                            "t_supply": 200.0,
                            "t_target": 150.0,
                            "heat_flow": 100.0,
                            "htc": hot_film,
                        },
                        {
                            "t_supply": 150.0,
                            "t_target": 100.0,
                            "heat_flow": 300.0,
                            "htc": hot_film,
                        },
                    ],
                },
                {
                    "zone": "Site",
                    "name": "C1",
                    "t_supply": 60.0,
                    "t_target": 160.0,
                    "heat_flow": 400.0,
                    "htc": 1.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 250.0, "t_target": 249.99},
                {"name": "CU", "type": "Cold", "t_supply": 20.0, "t_target": 20.01},
            ],
        }
    )
    return scipy_fixed_structure_model()(
        name="rated",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(problem, 10.0),
        spec=FixedStructureSpec(
            stage_count=1,
            recovery=(RecoveryMatch(hot=0, cold=0, stage=0),),
            utilities=(UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),),
        ),
        minimisation_goal="total area",
        default_approach=10.0,
    )


def test_a_slice_caps_factor_does_not_move_with_todays_film_coefficients():
    # 31.39 m2 carried 400 kW when both films were 1 kW/m2/K. The factor holds
    # only what the solver's slices and the exact ones differ by, whatever the
    # hot film is today; it was 0.665 at a film of 0.5, which hid the fouling.
    films = {
        "hot": {"Site.H1.S1": 1.0, "Site.H1.S2": 1.0},
        "cold": {"Site.C1.S1": 1.0},
    }
    point = (400.0, 40.0, 40.0, 31.39, 473.15, 373.15, 333.15, 433.15, 1.0, 1.0)
    point += ((False,) * 4, films)

    clean = _slice_factor(_model(1.0), ("recovery", 0), 0, point)
    fouled = _slice_factor(_model(0.5), ("recovery", 0), 0, point)

    assert clean == pytest.approx(1.0, abs=5e-3)
    assert fouled == pytest.approx(clean, rel=1e-9)
