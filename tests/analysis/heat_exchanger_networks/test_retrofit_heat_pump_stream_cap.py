"""A retrofit's heat pump step keeps to HENS_HEAT_PUMP_STREAM_EXCHANGERS.

Review finding 76 (row 6.6, still open): a design leaves out a heat pump
network that serves one of the machine's streams through more than the cap
of exchangers, but the retrofit never read the cap, so its heat pump step
could pipe a condenser to any number of heaters. A step whose matches
break the cap is refused before any solve; ``retrofit_with_heat_pump``
leaves it out with a warning.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit import search
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from OpenPinch.domain.stream import Stream
from tests.analysis.heat_exchanger_networks.test_retrofit_search import (
    _existing_network,
    _problem,
)


def test_a_step_that_pipes_a_condenser_to_two_heaters_breaks_a_cap_of_one(
    monkeypatch,
):
    existing = _existing_network()
    # The step's matches: HP_H1 heats C1 and C2.
    piped = HeatExchangerNetwork.from_structure(
        recovery=[("HP_H1", "C1", 1), ("HP_H1", "C2", 1)],
        hot_utility="HU",
        cold_utility="CU",
    )
    root = search._State(
        existing.model_copy(
            update={"exchangers": existing.exchangers + piped.exchangers}
        ),
        frozenset(),
        (),
    )
    monkeypatch.setattr(search, "_heat_pump_root", lambda *_args, **_kwargs: root)
    step = SimpleNamespace(
        condensers=(Stream("HP_H1", 120.0, 119.99, heat_flow=50.0),),
        evaporators=(),
        ambient_sources=(),
        record=SimpleNamespace(machine="HP"),
        base=SimpleNamespace(utility_cost=0.0),
    )

    with pytest.raises(
        ValueError, match="2 exchangers on its stream HP_H1.*HENS_HEAT_PUMP"
    ):
        search.run_retrofit_search(
            _problem(),
            existing,
            search.RetrofitSettings(heat_pump_stream_exchangers=1),
            heat_pump=step,
        )


def test_design_retrofit_gives_the_search_the_configured_cap(monkeypatch):
    from OpenPinch.application.workflows import heat_pump_retrofit
    from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
        EXISTING,
        levels_problem,
    )
    from tests.support.retrofit import empty_retrofit_result

    caps = []

    def streams(problem, existing, settings, **arguments):
        caps.append(settings.heat_pump_stream_exchangers)
        return empty_retrofit_result()

    monkeypatch.setattr(heat_pump_retrofit, "retrofit_with_heat_pump", streams)

    levels_problem().design.retrofit(
        EXISTING,
        heat_pump_cycle="carnot",
        heat_pump_cost=100.0,
        options={"HENS_HEAT_PUMP_STREAM_EXCHANGERS": 3},
    )

    assert caps == [3]
