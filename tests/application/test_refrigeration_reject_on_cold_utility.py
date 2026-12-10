"""A refrigerator whose reject lands on a utility below ambient says so.

Review finding 75 (G-HPT-12): on a case whose only cold utility is a
-35 C brine, a Carnot refrigeration target moved the brine from 1,000 to
1,194.4 kW. The heat its condenser could not give the process was left to
the cold utilities as rejection to ambient, and the brine, the utility the
machine was meant to relieve, took it, with no warning.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem

pytestmark = pytest.mark.carnot_lift_unlimited


def _stream(name, supply, target, duty):
    return {
        "zone": "Plant",
        "name": name,
        "t_supply": {"value": supply, "unit": "degC"},
        "t_target": {"value": target, "unit": "degC"},
        "heat_flow": {"value": duty, "unit": "kW"},
        "dt_cont": {"value": 2, "unit": "degC"},
        "htc": {"value": 1, "unit": "kW/m^2/degC"},
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": {"value": supply, "unit": "degC"},
        "t_target": {"value": target, "unit": "degC"},
        "price": {"value": price, "unit": "$/MWh"},
        "dt_cont": {"value": 1, "unit": "degC"},
        "htc": {"value": 1, "unit": "kW/m^2/degC"},
    }


def test_a_reject_left_to_a_utility_below_ambient_warns():
    problem = PinchProblem(
        source={
            "streams": [
                _stream("Warm product", 20, 5, 600),
                _stream("Freezer", -18, -25, 400),
                _stream("Wash water", 40, 70, 300),
            ],
            "utilities": [
                _utility("Steam", "Hot", 150, 149.9, 40),
                _utility("Brine", "Cold", -35, -30, 60),
            ],
        },
        project_name="brine",
    )

    with pytest.warns(UserWarning, match="Brine.*below ambient"):
        problem.target.carnot_refrigeration(
            load_fraction=0.6,
            condensers=1,
            evaporators=1,
            maximum_restarts=0,
            maximum_evaluations=1,
        )
