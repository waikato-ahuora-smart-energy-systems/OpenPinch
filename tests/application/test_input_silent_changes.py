"""Options changed when the problem is built say so (review finding 78).

THERMAL_DT_PHASE_CHANGE 0 became 0.01 and POWER_TURB_P_IN 300 became 200 with
no word; the input still said 0 and 300. The value is kept as changed (the
user chose warn, not reject) and a UserWarning names it.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem


def _payload(**options) -> dict:
    return {
        "streams": [
            {
                "zone": "Plant",
                "name": "H1",
                "t_supply": 150.0,
                "t_target": 60.0,
                "heat_flow": 100.0,
            },
            {
                "zone": "Plant",
                "name": "C1",
                "t_supply": 40.0,
                "t_target": 120.0,
                "heat_flow": 80.0,
            },
        ],
        "options": options,
    }


@pytest.mark.parametrize(
    ("options", "message", "read", "taken"),
    [
        (
            {"THERMAL_DT_PHASE_CHANGE": 0.0},
            r"THERMAL_DT_PHASE_CHANGE is 0; it is taken as 0\.01",
            lambda config: config.thermal.dt_phase_change,
            0.01,
        ),
        (
            {"POWER_TURBINE_WORK_ENABLED": True, "POWER_TURB_P_IN": 300.0},
            r"POWER_TURB_P_IN is 300; it is taken as 200",
            lambda config: config.power.turb_p_in,
            200.0,
        ),
    ],
)
def test_an_option_changed_on_build_warns_what_it_became(options, message, read, taken):
    with pytest.warns(UserWarning, match=message):
        problem = PinchProblem(_payload(**options))

    assert read(problem.master_zone.config) == pytest.approx(taken)
