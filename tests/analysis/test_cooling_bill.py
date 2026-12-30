"""One charge for the cooling a machine leaves, as the case's target bills it."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.targeting.utilities import utility_side
from OpenPinch.domain.enums import ProblemTableLabel


def _sold_main_and_water():
    """20,000 kW from 220 to 60 degC: the main at 140 degC takes what is above it."""

    def utility(name, supply, target, price):
        return {
            "name": name,
            "type": "Cold",
            "t_supply": supply,
            "t_target": target,
            "price": price,
            "dt_cont": 5.0,
        }

    return PinchProblem(
        {
            "streams": [
                {
                    "zone": "P",
                    "name": "H",
                    "t_supply": 220.0,
                    "t_target": 60.0,
                    "heat_flow": 20000.0,
                    "dt_cont": 5.0,
                }
            ],
            "utilities": [
                utility("LPS", 140.0, 141.0, -20.0),
                utility("CW", 15.0, 20.0, 2.0),
            ],
        },
        project_name="P",
    )


def test_the_cooling_of_a_case_is_charged_as_its_target_bills_it():
    from OpenPinch.analysis.targeting.cooling_bill import case_cooling

    problem = _sold_main_and_water()
    target = problem.target.direct_heat_integration()
    T = np.asarray(target.pt[ProblemTableLabel.T], dtype=float)
    H = np.asarray(target.pt[ProblemTableLabel.H_NET], dtype=float)

    cooling = case_cooling(
        target.cold_utilities,
        target.config,
        0,
        need=0.0,
        side=partial(utility_side, idx=0, is_hot=False, is_real_temperatures=False),
    )
    cost, _emissions = cooling.charge(T, H, 0.0)

    # 8,750 kW is sold at 20 $/MWh and the water takes the other 11,250 kW.
    assert cost / 1000.0 == pytest.approx(-0.020 * 8750.0 + 0.002 * 11250.0, rel=1e-6)
    assert cost / 1000.0 == pytest.approx(float(target.utility_cost), rel=1e-9)
