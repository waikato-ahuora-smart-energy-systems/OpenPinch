"""Placement by price may put utilities in series on a stream (finding 46).

Under ``HENS_UTILITY_PLACEMENT: "price"`` a stream end got one heater or
cooler; only ``"temperature"`` offered utilities in series. On the review's
case (``E-HEN/n05_one_cooler_on_refrigeration.py``) H2 (60 to 2 degC,
58 kW) then went wholly to chilled water under price, 38,847 $/y at width 0
and depth 0, against 23,307 $/y under temperature, which cools it with
cooling water and then chilled water. Placing by price cannot cost more
than placing by temperature on one process.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem

pytestmark = pytest.mark.solver


def _q(value, unit="degC"):
    return {"value": value, "unit": unit}


def _stream(name, supply, target, load):
    return {
        "zone": "P",
        "name": name,
        "t_supply": _q(supply),
        "t_target": _q(target),
        "heat_flow": _q(load, "kW"),
        "dt_cont": _q(5.0, "delta_degC"),
        "htc": _q(1.0, "kW/m^2/degC"),
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": _q(supply),
        "t_target": _q(target),
        "dt_cont": _q(1.0, "delta_degC"),
        "price": _q(price, "$/MWh"),
        "htc": _q(1.0, "kW/m^2/degC"),
        "heat_flow": None,
    }


CASE = {
    "streams": [
        _stream("H1", 200.0, 160.0, 60.0),
        _stream("H2", 60.0, 2.0, 58.0),
        _stream("C1", 30.0, 100.0, 20.0),
    ],
    "utilities": [
        _utility("HPS", "Hot", 250.0, 249.9, 40.0),
        _utility("LPS", "Both", 140.0, 139.9, 30.0),
        _utility("CW", "Cold", 20.0, 25.0, 5.0),
        _utility("ChW", "Cold", -5.0, -4.0, 60.0),
    ],
}


def _design(placement: str):
    return (
        PinchProblem(source=CASE, project_name="n05")
        .design.heat_exchanger_network(
            width=0, depth=0, options={"HENS_UTILITY_PLACEMENT": placement}
        )
        .selected_network
    )


def test_a_price_design_is_no_dearer_than_a_temperature_design():
    price = _design("price")
    temperature = _design("temperature")

    assert price.total_annual_cost <= temperature.total_annual_cost
