"""Over several periods too, the as-piped target takes the recorded multiplier.

One period's is in ``test_retrofit_heat_pump_recorded_multiplier.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit import heat_pump_targets
from tests.analysis.heat_exchanger_networks import (
    test_retrofit_as_piped_period_profiles as case,
)
from tests.analysis.heat_exchanger_networks import (
    test_retrofit_heat_pump_supply_temperatures_by_period as by_period,
)
from tests.analysis.heat_exchanger_networks import (
    test_retrofit_heat_pump_targets as single,
)


def test_the_shared_as_piped_target_shifts_by_the_recorded_multiplier(monkeypatch):
    shifted = []

    def fake_target(*, profiles, **_settings):
        shifted.append(profiles["base"][0])
        return SimpleNamespace(period_outputs={})

    monkeypatch.setattr(
        heat_pump_targets, "compute_shared_profile_heat_pump_target", fake_target
    )
    network = case.two_period_network()
    network = network.model_copy(
        update={"summary_metrics": {"dt_cont_multiplier": 0.25}}
    )

    by_period._supply_temperatures_by_period().design.retrofit_heat_pumps(network)

    _ideal, as_piped = shifted
    # The hottest heater outlet of any period, raised by a quarter of the
    # contribution.
    hottest = max(
        state.sink_outlet_temperature
        for exchanger in network.exchangers
        if exchanger.kind.value == "hot_utility"
        for state in exchanger.period_states
    )
    assert as_piped[0] == pytest.approx(hottest - single.KELVIN + 0.25 * single.DT_CONT)
