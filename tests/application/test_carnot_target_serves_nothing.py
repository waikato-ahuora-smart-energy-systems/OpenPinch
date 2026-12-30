"""A target with no machine that pays is the case without one, and says why.

A threshold problem (one cold stream, no heat source) with ambient air off
leaves a heat pump nothing to draw on. The Carnot target came back as a
success of 0 kW of work, and later as an error, which ended a call for many
zones or periods.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem


def _quantity(value, unit="degC"):
    return {"value": value, "unit": unit}


def _threshold_problem() -> PinchProblem:
    return PinchProblem(
        source={
            "streams": [
                {
                    "zone": "Plant",
                    "name": "Water heating",
                    "t_supply": _quantity(60.0),
                    "t_target": _quantity(90.0),
                    "heat_flow": _quantity(500.0, "kW"),
                    "dt_cont": _quantity(5.0),
                    "htc": _quantity(1.0, "kW/m^2/degC"),
                }
            ],
            "utilities": [
                {
                    "name": name,
                    "type": kind,
                    "t_supply": _quantity(supply),
                    "t_target": _quantity(target),
                    "dt_cont": _quantity(1.0),
                    "price": _quantity(price, "$/MWh"),
                    "htc": _quantity(1.0, "kW/m^2/degC"),
                    "heat_flow": None,
                }
                for name, kind, supply, target, price in (
                    ("Steam", "Hot", 150.0, 149.9, 40.0),
                    ("CW", "Cold", 20.0, 25.0, 5.0),
                )
            ],
            "options": {"HPR_AMBIENT_AIR_ENABLED": False},
        },
        project_name="threshold",
    )


def test_a_carnot_heat_pump_with_nothing_to_draw_on_has_no_machine():
    with pytest.warns(UserWarning, match="improves on the baseline"):
        target = _threshold_problem().target.carnot_heat_pump(
            load_fraction=1.0,
            condensers=1,
            evaporators=1,
            maximum_restarts=0,
            maximum_evaluations=50,
        )

    assert target.no_machine_reason.startswith(
        "threshold, with 500 kW of heating to serve: "
    )
    assert not target.hpr_success
    assert target.hpr_work == 0.0
    # The steam it still buys, at 40 $/MWh.
    assert target.hot_utility_target == pytest.approx(500.0)
    assert target.utility_cost == pytest.approx(20.0)
