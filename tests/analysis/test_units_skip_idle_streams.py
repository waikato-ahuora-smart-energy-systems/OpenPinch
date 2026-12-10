"""A stream that carries no duty is not counted in the minimum number of units.

A stream at 0 kW in a period, or ``"active": false``, added a unit: 3
against 2, capital +17.6 %, total cost +8.5 % (review finding 15,
G-CORE/s21_units_zero_duty_and_balanced.py).
"""

from __future__ import annotations

from OpenPinch import PinchProblem


def _quantity(value, unit):
    return {"value": value, "unit": unit}


def _stream(name, supply, target, heat_flow, **extra):
    return {
        "zone": "P",
        "name": name,
        "t_supply": _quantity(supply, "degC"),
        "t_target": _quantity(target, "degC"),
        "heat_flow": _quantity(heat_flow, "kW"),
        "dt_cont": _quantity(5.0, "delta_degC"),
        "htc": _quantity(1.0, "kW/m^2/delta_degC"),
        **extra,
    }


def _utility(name, kind, supply, target):
    return {
        "name": name,
        "type": kind,
        "t_supply": _quantity(supply, "degC"),
        "t_target": _quantity(target, "degC"),
        "dt_cont": _quantity(1.0, "delta_degC"),
        "price": _quantity(10.0, "$/MWh"),
        "htc": _quantity(1.0, "kW/m^2/delta_degC"),
    }


def _units(streams):
    target = PinchProblem(
        {
            "streams": streams,
            "utilities": [
                _utility("HU", "Hot", 300, 299),
                _utility("CU", "Cold", -20, -19),
            ],
        }
    ).target.heat_exchanger_area_and_cost()
    return target.num_units


def _base():
    return [_stream("H1", 150, 40, 1100), _stream("C1", 30, 120, 900)]


def test_a_stream_at_zero_duty_adds_no_unit():
    # H1, C1 and the cold utility in one region: 3 - 1 = 2 units.
    assert _units([_stream("H2", 200, 100, 0.0), *_base()]) == _units(_base()) == 2


def test_an_inactive_stream_adds_no_unit():
    assert _units([_stream("H2", 200, 100, 500, active=False), *_base()]) == 2
