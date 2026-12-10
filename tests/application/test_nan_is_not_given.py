"""A NaN input value is "not given" all the way through.

A pandas frame with one blank cell gives a stream ``dt_cont`` of NaN. The
input contract maps NaN to "not given", but the targets' input fingerprint
hashed the raw input with ``allow_nan=False``, so the case validated and
built and every target call then failed with "Out of range float values
are not JSON compliant" (review finding 55, G-APP/s03_nan_dtcont.py).
"""

from __future__ import annotations

import copy

import pytest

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


def _targets(case):
    target = PinchProblem(case).target.direct_heat_integration()
    return float(target.hot_utility_target), float(target.cold_utility_target)


def test_a_nan_stream_dt_cont_targets_as_one_not_given():
    with_nan = _case()
    with_nan["streams"][0]["dt_cont"] = float("nan")
    left_out = copy.deepcopy(_case())
    del left_out["streams"][0]["dt_cont"]

    assert _targets(with_nan) == pytest.approx(_targets(left_out))


def test_a_nan_htc_in_a_value_object_targets_as_one_not_given():
    with_nan = _case()
    with_nan["streams"][2]["htc"] = _vu(float("nan"), "kW/m^2/delta_degC")
    left_out = copy.deepcopy(_case())
    del left_out["streams"][2]["htc"]

    assert _targets(with_nan) == pytest.approx(_targets(left_out))
