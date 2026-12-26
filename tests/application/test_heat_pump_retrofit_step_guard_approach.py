"""A hand-written network's guard does not reach the heat pump target.

A network written by hand records no design rule, so the retrofit holds
its installed units only to the 0.1 K guard and lets their areas decide.
That guard is not an approach the user gave: the as-piped heat pump
target keeps the streams' contributions and ``HPR_DT_CONT``, so a longer
search cannot stand the evaporator 0.1 K under the air.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.application.workflows import heat_pump_retrofit
from tests.application.test_heat_pump_retrofit_air_periods_solve import (
    _existing,
    _short_of_heat_in_two_periods,
)


class _Targeted(Exception):
    """Raised by the stubbed target once it has seen its arguments."""


def test_a_hand_written_networks_guard_is_not_the_targets_approach(monkeypatch):
    seen = {}

    def base_search(problem, existing, settings, **_kwargs):
        return SimpleNamespace(frontier=(SimpleNamespace(network=existing),))

    def target(problem, network, **kwargs):
        seen.update(kwargs)
        raise _Targeted

    monkeypatch.setattr(heat_pump_retrofit, "run_retrofit_search", base_search)
    monkeypatch.setattr(heat_pump_retrofit, "as_piped_heat_pump", target)

    with pytest.raises(_Targeted):
        _short_of_heat_in_two_periods().design.retrofit(
            _existing(),
            heat_pump_cycle="carnot",
            heat_pump_cost=100.0,
            max_modifications=1,
        )

    assert seen["approach"] is None
    assert seen["dt_cont_multiplier"] == 1.0


def test_a_retrofit_of_a_guard_held_design_keeps_the_guard_off_the_target(
    monkeypatch,
):
    # A retrofit design of a hand-written network records the 0.1 K it was
    # solved at, marked as the guard: retrofitting it again holds its units
    # to the guard and keeps the guard off the heat pump target.
    seen = {}

    def base_search(problem, existing, settings, **_kwargs):
        return SimpleNamespace(frontier=(SimpleNamespace(network=existing),))

    def target(problem, network, **kwargs):
        seen.update(kwargs)
        raise _Targeted

    monkeypatch.setattr(heat_pump_retrofit, "run_retrofit_search", base_search)
    monkeypatch.setattr(heat_pump_retrofit, "as_piped_heat_pump", target)
    designed = _existing().model_copy(
        update={
            "method": "NetworkEvolution",
            "summary_metrics": {
                "approach_temperature": 0.1,
                "approach_is_guard": True,
                "area_tolerance": 0.02,
            },
        }
    )

    with pytest.raises(_Targeted):
        _short_of_heat_in_two_periods().design.retrofit(
            designed,
            heat_pump_cycle="carnot",
            heat_pump_cost=100.0,
            max_modifications=1,
        )

    assert seen["approach"] is None
    assert seen["dt_cont_multiplier"] == 1.0
