"""Report results refuse infinite values instead of losing them in JSON."""

import math

import pytest
from pydantic import ValidationError

from OpenPinch.contracts.reporting import HeatUtility, PinchTemp, TargetResults
from OpenPinch.domain.value import Value


def _target(**values):
    fields = {
        "scope": "Site/Direct",
        "zone_type": "Site",
        "integration_type": "Direct",
        "target_method": "Direct",
        "Qh": 100.0,
        "Qc": 50.0,
        "Qr": 25.0,
        "pinch_temp": PinchTemp(),
    }
    return TargetResults(**(fields | values))


@pytest.mark.parametrize(
    "value",
    [
        math.inf,
        -math.inf,
        {"value": math.inf, "unit": "kW"},
        {"values": [10.0, math.inf], "unit": "kW"},
        Value(math.inf, "kW"),
    ],
)
def test_an_infinite_report_value_is_refused(value):
    # JSON has no infinity: it was written as null and reloaded as NaN.
    with pytest.raises(ValidationError):
        _target(Qh=value)
    with pytest.raises(ValidationError):
        HeatUtility(name="HU", heat_flow=value)
    target = _target()
    with pytest.raises(ValidationError):
        target.Qr = value


def test_a_missing_report_value_is_still_allowed():
    target = _target(utility_cost=math.nan, area={"value": None, "unit": "m^2"})

    assert math.isnan(target.utility_cost.value)
    assert math.isnan(target.area.value)
