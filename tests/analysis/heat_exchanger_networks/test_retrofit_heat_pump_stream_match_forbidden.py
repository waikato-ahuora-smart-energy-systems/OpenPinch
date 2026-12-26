"""A heat pump step puts no match on a forbidden pair.

``HENS_FORBIDDEN_MATCHES`` rules pairs out for layout or safety. The step
that adds a heat pump's matches to an existing network did not read them
(review finding C-83).
"""

from __future__ import annotations

from OpenPinch.analysis.heat_exchanger_networks.retrofit.heat_pump_streams import (
    with_heat_pump_matches,
)
from OpenPinch.domain.stream import Stream
from tests.analysis.heat_exchanger_networks.test_retrofit_heat_pump_targets import (
    _solved_network,
)


def test_a_heat_pump_is_not_matched_on_a_forbidden_pair():
    def pairs(**settings):
        _network, added = with_heat_pump_matches(
            _solved_network(),
            condensers=[],
            evaporators=[
                Stream(
                    name="HP_C1",
                    supply_temperature=99.99,
                    target_temperature=100.0,
                    heat_flow=1.0,
                )
            ],
            approach=10.0,
            **settings,
        )
        return {(placed.match.hot, placed.match.cold) for placed in added}

    assert pairs() == {("H1", "HP_C1"), ("H2", "HP_C1")}
    assert pairs(forbidden={("H1", "HP_C1")}) == {("H2", "HP_C1")}
