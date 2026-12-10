"""Exergy targets un-shift each interval by the zone's own streams'
contributions (review finding 4)."""

import math

import pytest

from OpenPinch import PinchProblem

T0 = 288.15


def _tex(t_c: float) -> float:
    """Exergetic temperature (K) at ``t_c`` (degC) for a 15 degC ambient."""
    ratio = (t_c + 273.15) / T0
    return T0 * (ratio - 1.0 - math.log(ratio))


def _q(value, unit):
    return {"value": value, "unit": unit}


def _stream(name, supply, target, heat_flow, dt_cont):
    return {
        "zone": "P",
        "name": name,
        "t_supply": _q(supply, "degC"),
        "t_target": _q(target, "degC"),
        "heat_flow": _q(heat_flow, "kW"),
        "dt_cont": _q(dt_cont, "delta_degC"),
        "htc": _q(1.0, "kW/m^2/degC"),
    }


def _utility(name, kind, supply, target):
    return {
        "name": name,
        "type": kind,
        "t_supply": _q(supply, "degC"),
        "t_target": _q(target, "degC"),
        "dt_cont": _q(1.0, "delta_degC"),
        "price": _q(10.0, "$/MWh"),
        "htc": _q(1.0, "kW/m^2/degC"),
        "heat_flow": None,
    }


def test_exergy_targets_unshift_with_the_zone_streams_own_contributions():
    # Hot 200 -> 100 degC (1,000 kW, contribution 20 K), cold 50 -> 150 degC
    # (1,500 kW, 2 K). Shifted, the net deficit below the pinch is 96 -> 80 at
    # CP 5 and 80 -> 52 at CP 15, all on the cold stream: real 94 -> 78 and
    # 78 -> 50 degC. Un-shifting by THERMAL_DT_CONT (5 K) gives 72.87 kW.
    problem = PinchProblem(
        {
            "streams": [
                _stream("H", 200.0, 100.0, 1000.0, 20.0),
                _stream("C", 50.0, 150.0, 1500.0, 2.0),
            ],
            "utilities": [
                _utility("HU", "Hot", 300.0, 299.0),
                _utility("CU", "Cold", 5.0, 6.0),
            ],
        },
        project_name="exergy",
    )
    base = problem.target.direct_heat_integration()

    target = problem.target.exergy(base_target=base)

    hand = 5.0 * (_tex(94.0) - _tex(78.0)) + 15.0 * (_tex(78.0) - _tex(50.0))
    assert target.exergy_req_min == pytest.approx(hand, rel=1e-9)
