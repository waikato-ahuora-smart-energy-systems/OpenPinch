"""Heat pump targets of a network whose supply temperatures vary by period.

Such a case holds each stream's temperature contribution by period too, and
a cooler's or heater's segment is one period wide: it takes that period's.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit import heat_pump_targets
from OpenPinch.application.problem import PinchProblem
from OpenPinch.resources import read_sample_case
from tests.analysis.heat_exchanger_networks import (
    test_retrofit_as_piped_period_profiles as case,
)


def _supply_temperatures_by_period() -> PinchProblem:
    """The two-period case with each stream's supply temperature given by
    period, 1 K nearer its target in the peak."""

    source = json.loads(read_sample_case(case.CASE))
    source["options"] |= {
        "PROBLEM_PERIOD_IDS": list(case.PERIODS),
        "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
    }
    for stream in source["streams"]:
        # The duty follows from the heat capacity flowrate in each period.
        del stream["heat_flow"]
        supply = stream["t_supply"]["value"]
        nearer = -1.0 if supply > stream["t_target"]["value"] else 1.0
        stream["t_supply"] = {"values": [supply, supply + nearer], "unit": "degC"}
    return PinchProblem(source)


def test_heat_pump_targets_take_supply_temperatures_given_by_period(monkeypatch):
    # One machine of 1,000 kW that runs in both periods, in place of the
    # target solves.
    output = {
        "Q_cond": np.array([1000.0]),
        "Q_evap": np.array([800.0]),
        "Q_amb_hot": 0.0,
        "w_net": 200.0,
        "cop_h": 5.0,
        "T_cond": np.array([200.0]),
        "T_evap": np.array([70.0]),
        "obj": 1.0,
    }
    monkeypatch.setattr(
        heat_pump_targets,
        "compute_shared_profile_heat_pump_target",
        lambda **kwargs: SimpleNamespace(
            period_outputs=dict.fromkeys(case.PERIODS, output)
        ),
    )

    targets = _supply_temperatures_by_period().design.retrofit_heat_pumps(
        case.two_period_network()
    )

    # The year and two periods, ideal and as piped; each period starts from
    # its own heater's duty and the year from their mean.
    frame = targets.frame()
    as_piped = frame[frame["target"] == "as_piped"].set_index("period")
    assert len(frame) == 6
    assert as_piped["hot_utility_before_kW"].to_dict() == pytest.approx(
        {"year": 18759.35, "base": 17518.7, "peak": 20000.0}, abs=1e-6
    )
