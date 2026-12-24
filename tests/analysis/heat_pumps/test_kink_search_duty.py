"""The duty at which a machine runs out of source or fills its sink."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.cycles.linear_segments import LinearSegments
from OpenPinch.analysis.heat_pumps.kink_search.duty import DutyLimits


def _streams(condenser_heat, evaporator_heat):
    streams = LinearSegments()
    streams.add_profile(
        profile=[[condenser_heat, 90.0], [0.0, 89.9]], is_hot_stream=True
    )
    streams.add_profile(
        profile=[[0.0, 40.0], [evaporator_heat, 40.1]], is_hot_stream=False
    )
    return streams


def _site():
    # 300 kW of source above 40.1 degC and 1000 kW of sink below 89.9 degC.
    return SimpleNamespace(
        T_hot=np.array([60.0, 50.0, 20.0]),
        H_hot=np.array([0.0, -300.0, -300.0]),
        T_cold=np.array([80.0, 70.0]),
        H_cold=np.array([1000.0, 0.0]),
        ambient_air_enabled=False,
        period_idx=0,
    )


def test_a_duty_factor_uses_up_the_source_above_each_upper_evaporator():
    # 150 kW of source lies above the upper evaporator, at 55 degC, and the
    # machine takes 60 kW: past 2.5 times its duty the lower one starts.
    limits = DutyLimits(_site(), lambda x: _streams(500.0 * x[0], 300.0 * x[0]))

    factors = limits.evaporator_starts(
        np.array([0.2]), slice(0, 1), (55.0, 40.0), below=5.0
    )

    assert factors == pytest.approx([2.5], rel=1e-5)


def test_a_duty_with_a_fixed_part_is_probed_twice():
    # The first 30 kW of its evaporator's heat goes to another level.
    limits = DutyLimits(_site(), lambda x: _streams(100.0 * x[0], 90.0 * x[0] - 30.0))

    source, sink = limits.factors(np.array([1.0]), slice(0, 1), proportional=False)

    assert source == pytest.approx(330.0 / 90.0)
    assert sink == pytest.approx(1000.0 / 100.0)


def test_a_duty_factor_reaches_the_end_of_the_source_and_of_the_sink():
    # A machine that takes 60 % of its 100 kW from the source.
    limits = DutyLimits(_site(), lambda x: _streams(100.0 * x[0], 60.0 * x[0]))

    source, sink = limits.factors(np.array([1.0]), slice(0, 1), proportional=True)

    assert source == pytest.approx(300.0 / 60.0)
    assert sink == pytest.approx(1000.0 / 100.0)
