"""A cooler's or heater's segment is shifted by its own period's contribution."""

from __future__ import annotations

import json

import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit.heat_pump_targets import (
    as_piped_profiles,
)
from OpenPinch.application.problem import PinchProblem
from OpenPinch.resources import read_sample_case
from tests.analysis.heat_exchanger_networks import (
    test_retrofit_as_piped_period_profiles as case,
)


def test_the_peaks_heater_is_shifted_by_the_peaks_contribution():
    source = json.loads(read_sample_case(case.CASE))
    source["options"] |= {
        "PROBLEM_PERIOD_IDS": list(case.PERIODS),
        "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
    }
    for stream in source["streams"]:
        stream["dt_cont"] = {"values": [5.0, 8.0], "unit": "delta_degC"}
    problem = PinchProblem(source)

    # C2 leaves its heater at 265 degC: the hottest shifted temperature is
    # 5 K above that in the base period and 8 K in the peak.
    hottest = [
        as_piped_profiles(problem, case.two_period_network(), period=period)[0][0]
        for period in (0, 1)
    ]
    assert hottest == pytest.approx([270.0, 273.0], abs=1e-9)
