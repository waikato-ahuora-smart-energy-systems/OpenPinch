"""A performance map made from a target keeps the target's motor efficiency.

The request's ``motor_efficiency`` defaulted to 1.0, so a map made from a
target with ``HPR_ETA_MOTOR`` 0.95 reported shaft power as electric power:
the target said 62.09 kW electrical and the map 58.98 kW at its design point
(review finding 36).
"""

from __future__ import annotations

import pytest

import OpenPinch.application._problem.accessors.target as target_accessor
from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps.performance_maps.generation import (
    generate_hpr_performance_map,
)
from OpenPinch.contracts.hpr_performance_map import HprPerformanceMapRequest
from tests.analysis.heat_pumps.hpr_map_fakes import FakeHprPointSimulator
from tests.analysis.heat_pumps.test_hpr_target_basis import _target
from tests.contracts.test_hpr_target_simulation_record import _record


def _map(monkeypatch, request):
    monkeypatch.setattr(
        target_accessor,
        "generate_hpr_performance_map",
        lambda basis, received: generate_hpr_performance_map(
            basis,
            received,
            simulator_factory=lambda _backend: FakeHprPointSimulator(),
        ),
    )
    record = _record(
        assumptions={"anchor": "dew_bubble", "motor_efficiency": 0.95},
    )
    return PinchProblem().target.hpr_performance_map(
        target=_target(record), request=request
    )


def test_a_map_takes_its_targets_motor_efficiency_unless_asked(monkeypatch) -> None:
    grid = {
        "map_id": "m",
        "source_temperatures": [10.0],
        "sink_temperatures": [45.0],
        "load_fractions": [1.0],
    }

    inherited = _map(monkeypatch, HprPerformanceMapRequest(**grid))
    asked = _map(monkeypatch, HprPerformanceMapRequest(**grid, motor_efficiency=1.0))

    assert inherited.motor_efficiency == pytest.approx(0.95)
    assert asked.motor_efficiency == pytest.approx(1.0)
    assert inherited.points[0].electric_power == pytest.approx(
        asked.points[0].electric_power / 0.95
    )
