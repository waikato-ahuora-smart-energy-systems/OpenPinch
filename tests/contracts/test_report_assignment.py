"""Report results validate a value assigned to one of their fields."""

import pytest
from pydantic import ValidationError

from OpenPinch.contracts.output import TargetOutput
from OpenPinch.contracts.reporting import HeatUtility, PinchTemp, TargetResults
from OpenPinch.domain.value import Value


def _target():
    return TargetResults(
        scope="Site/Direct",
        zone_type="Site",
        integration_type="Direct",
        target_method="Direct",
        Qh=100.0,
        Qc=50.0,
        Qr=25.0,
        pinch_temp=PinchTemp(),
    )


def test_assigning_to_a_report_result_validates_the_value():
    target = _target()
    output = TargetOutput(targets=[target])

    # Accepted silently before, leaving a str where a Value belongs.
    with pytest.raises(ValidationError):
        target.Qh = "abc"
    with pytest.raises(ValidationError):
        output.targets = "abc"
    with pytest.raises(ValidationError):
        target.hot_utilities = [HeatUtility(name="HU", heat_flow=1.0), "abc"]

    # A plain number takes the metric's display unit, as on construction.
    target.Qh = 120.0
    assert isinstance(target.Qh, Value)
    assert target.Qh.unit == _target().Qh.unit
