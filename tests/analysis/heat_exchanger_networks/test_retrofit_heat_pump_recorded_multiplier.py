"""The heat pump targets take a designed network's recorded multiplier.

A network designed at a ``dt_cont`` multiplier records it, and its retrofit
holds every contribution at it. The as-piped target shifted the network's
coolers and heaters by the whole contributions: at 0.25 its machine ran at
a COP of 3.09 where the retrofit's own heat pump step gave 3.41.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit import heat_pump_targets
from tests.analysis.heat_exchanger_networks import (
    test_retrofit_heat_pump_targets as case,
)


def _designed_network(multiplier: float):
    network = case._solved_network()
    return network.model_copy(
        update={"summary_metrics": {"dt_cont_multiplier": multiplier}}
    )


def test_the_as_piped_target_shifts_by_the_recorded_multiplier(monkeypatch):
    shifted = []

    def fake_target(*, T_vals, **_settings):
        shifted.append(T_vals)

    monkeypatch.setattr(
        heat_pump_targets, "compute_profile_heat_pump_target", fake_target
    )

    case._problem().design.retrofit_heat_pumps(_designed_network(0.25))

    _ideal, as_piped = shifted
    # The heater's outlet raised and H1's cooler outlet, the coldest,
    # lowered by a quarter of the contribution.
    assert (as_piped[0], as_piped[-1]) == pytest.approx(
        (
            538.15 - case.KELVIN + 0.25 * case.DT_CONT,
            350.15 - case.KELVIN - 0.25 * case.DT_CONT,
        )
    )


def test_the_as_piped_target_relieves_the_heaters_it_was_shifted_for(monkeypatch):
    # What the machine relieves is read off the coolers and heaters shifted
    # as its target saw them.
    multipliers = []

    def fake_relieved(*_arguments, dt_cont_multiplier=1.0, **_shifts):
        multipliers.append(dt_cont_multiplier)
        return {}

    monkeypatch.setattr(heat_pump_targets, "_relieved_prices", fake_relieved)
    monkeypatch.setattr(
        heat_pump_targets, "compute_profile_heat_pump_target", lambda **_settings: None
    )

    case._problem().design.retrofit_heat_pumps(_designed_network(0.25))

    assert multipliers == [0.25]
