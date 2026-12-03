"""A site honours a utility's ``maximum_heat_flow``.

Two sink processes each drew 100 kW of LPS capped at 100 kW site-wide, so
the Total Site target reported LPS at 200 kW where the pooled direct
target gave 100 (review finding 18, G-SITE/t18_caps_debug.py).
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem


def _value(value, unit):
    return {"value": value, "unit": unit}


def _stream(zone, name, supply, target, heat_flow):
    return {
        "zone": zone,
        "name": name,
        "t_supply": _value(supply, "degC"),
        "t_target": _value(target, "degC"),
        "heat_flow": _value(heat_flow, "kW"),
        "dt_cont": _value(5.0, "degC"),
        "htc": _value(1.0, "kW/m^2/degC"),
    }


def _utility(name, kind, supply, target, price, **extra):
    return {
        "name": name,
        "type": kind,
        "t_supply": _value(supply, "degC"),
        "t_target": _value(target, "degC"),
        "dt_cont": _value(5.0, "degC"),
        "price": _value(price, "$/MWh"),
        "htc": _value(1.0, "kW/m^2/degC"),
        **extra,
    }


def _site():
    return PinchProblem(
        {
            "streams": [
                _stream("B1", "C1", 50, 90, 300),
                _stream("B2", "C2", 40, 95, 300),
            ],
            "utilities": [
                _utility("HPS", "Hot", 250, 249.9, 40.0),
                _utility("MPS", "Both", 150, 149.9, 30.0),
                _utility(
                    "LPS",
                    "Both",
                    110,
                    109.9,
                    25.0,
                    maximum_heat_flow=_value(100.0, "kW"),
                ),
                _utility("CW", "Cold", 20, 25, 5.0),
            ],
        },
        project_name="Site",
    )


def _duties(utilities):
    return {u.name: float(u.heat_flow[0]) for u in utilities}


def test_the_total_site_target_holds_a_capped_utility_to_its_cap():
    problem = _site()
    problem.target.all_heat_integration()
    site = problem.master_zone.targets["Indirect"]

    hot = _duties(site.hot_utilities)
    assert hot["LPS"] == pytest.approx(100.0)
    assert hot["MPS"] == pytest.approx(500.0)
