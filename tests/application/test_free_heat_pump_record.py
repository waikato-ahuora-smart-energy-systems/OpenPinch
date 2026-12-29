"""A machine the free heat pump moved is recorded as it now runs.

The network keeps the machine's record: its work and heat in each period, its
COP, its load and what it costs at the point the loop moved it to.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.application.workflows.heat_pump_free import _record_at
from OpenPinch.domain.heat_exchanger_network import NetworkHeatPump


def _side(duty: float) -> tuple:
    return (SimpleNamespace(duty=duty),)


def _performance(condenser: float, evaporator: float) -> SimpleNamespace:
    return SimpleNamespace(
        condensers=_side(condenser),
        evaporators=_side(evaporator),
        work=condenser - evaporator,
    )


def test_a_moved_machine_keeps_its_work_and_heat_in_each_period():
    # Moved from 300 and 600 kW of heat to 400 and 500: a call at other
    # weights prices the work of the new point, not of the target's.
    record = NetworkHeatPump(
        machine="HP",
        cycle="carnot",
        condenser_duty=600.0,
        evaporator_duty=450.0,
        work=112.5,
        cop=4.0,
        electricity_cost=100.0,
        capital_cost=1000.0,
        annual_capital_cost=100.0,
        period_ids=("a", "b"),
        work_by_period=(75.0, 150.0),
        duty_by_period=(300.0, 600.0),
    )

    moved = _record_at(
        record, [_performance(400.0, 300.0), _performance(500.0, 380.0)], (), (0.5, 0.5)
    )

    assert moved.work_by_period == pytest.approx((100.0, 120.0))
    assert moved.duty_by_period == pytest.approx((400.0, 500.0))
