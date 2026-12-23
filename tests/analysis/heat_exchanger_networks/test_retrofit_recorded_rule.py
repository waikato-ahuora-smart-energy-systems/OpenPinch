"""What a retrofit design records of the rule it was solved at.

A later rating or retrofit of the design reads it back. A design of a
network written by hand was solved at the 0.1 K guard, which holds its
installed units only: it records that approach marked as the guard, so a
second retrofit does not read 0.1 K as an approach the user gave and pass
it to the heat pump target.
"""

from __future__ import annotations

from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
    RetrofitSettings,
    _with_recorded_rule,
)
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork


def _solved_at(approach: float) -> HeatExchangerNetwork:
    network = HeatExchangerNetwork.from_structure(
        recovery=[],
        heaters=["C1"],
        coolers=["H1"],
        hot_utility="Steam",
        cold_utility="CW",
    )
    return network.model_copy(
        update={"summary_metrics": {"approach_temperature": approach}}
    )


def test_a_design_solved_at_the_guard_records_it_as_the_guard():
    recorded = _with_recorded_rule(
        _solved_at(0.1), RetrofitSettings(approach=0.1, approach_is_guard=True)
    )

    assert recorded.summary_metrics["approach_temperature"] == 0.1
    assert recorded.summary_metrics["approach_is_guard"] is True
