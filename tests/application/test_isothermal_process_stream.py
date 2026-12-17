"""A process stream that changes phase at one temperature (review finding 12).

A condenser at 120 degC was refused ("Supply and target temperatures must
differ"), though ``THERMAL_DT_PHASE_CHANGE`` says phase changes are widened
and the same stream at 120 to 119.999 degC solved. Its enthalpies say which
way it runs.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem


def _problem(**condenser) -> PinchProblem:
    return PinchProblem(
        {
            "streams": [
                {
                    "zone": "P",
                    "name": "Steam cond",
                    "t_supply": 120.0,
                    "t_target": 120.0,
                    "heat_flow": 1000.0,
                    **condenser,
                },
                {
                    "zone": "P",
                    "name": "C",
                    "t_supply": 20.0,
                    "t_target": 90.0,
                    "heat_flow": 700.0,
                },
            ],
            "utilities": [],
        }
    )


def test_a_condenser_at_one_temperature_is_widened_and_targeted():
    problem = _problem(h_supply=2706.0, h_target=503.8)

    target = problem.target.direct_heat_integration()

    condenser = next(iter(problem.master_zone.hot_streams))
    span = problem.config["THERMAL_DT_PHASE_CHANGE"]
    assert float(condenser.target_temperature) == pytest.approx(120.0 - span)
    assert float(condenser.heat_flow) == pytest.approx(1000.0)
    assert target.hot_utility_target == pytest.approx(0.0, abs=1e-6)
    assert target.cold_utility_target == pytest.approx(300.0)
    assert target.heat_recovery_target == pytest.approx(700.0)
