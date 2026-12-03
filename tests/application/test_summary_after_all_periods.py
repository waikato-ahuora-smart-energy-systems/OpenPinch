"""A summary after an all-periods run shows that run.

After ``target.all_periods.<method>()``, ``summary_frame()``, ``metrics()``,
``report()`` and the ``report`` command said no target had been run and
told the user to run what they had just run; ``include_periods=True``
worked (review finding 61, G-DOCS/s21_followups.py).
"""

from __future__ import annotations

import pandas as pd

from OpenPinch import PinchProblem


def _vu(value, unit):
    return {"value": value, "unit": unit}


def _case():
    def stream(name, supply, target, cp):
        return {
            "zone": "Plant",
            "name": name,
            "t_supply": _vu(supply, "degC"),
            "t_target": _vu(target, "degC"),
            "heat_flow": _vu(abs(supply - target) * cp, "kW"),
            "dt_cont": _vu(5, "delta_degC"),
            "htc": _vu(1, "kW/m^2/delta_degC"),
        }

    return {
        "streams": [
            stream("H1", 250, 40, 1.5),
            stream("H2", 200, 80, 2.5),
            stream("C1", 20, 180, 2.0),
            stream("C2", 140, 230, 3.0),
        ],
        "utilities": [
            {
                "name": "Steam",
                "type": "Hot",
                "t_supply": _vu(260, "degC"),
                "t_target": _vu(259, "degC"),
                "dt_cont": _vu(5, "delta_degC"),
                "price": _vu(30, "$/MWh"),
                "htc": _vu(5, "kW/m^2/delta_degC"),
            },
            {
                "name": "CW",
                "type": "Cold",
                "t_supply": _vu(15, "degC"),
                "t_target": _vu(25, "degC"),
                "dt_cont": _vu(5, "delta_degC"),
                "price": _vu(3, "$/MWh"),
                "htc": _vu(2, "kW/m^2/delta_degC"),
            },
        ],
        "options": {},
    }


def _two_periods() -> PinchProblem:
    case = _case()
    for stream in case["streams"]:
        duty = stream["heat_flow"]["value"]
        stream["heat_flow"] = {"values": [duty, 1.5 * duty], "unit": "kW"}
    case["options"] = {
        "PROBLEM_PERIOD_IDS": ["low", "high"],
        "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
    }
    return PinchProblem(case)


def test_the_default_summary_after_an_all_periods_run_shows_every_period():
    problem = _two_periods()
    problem.target.all_periods.direct_heat_integration()

    pd.testing.assert_frame_equal(
        problem.summary_frame(), problem.summary_frame(include_periods=True)
    )
