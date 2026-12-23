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


def test_a_one_sided_hand_written_networks_base_records_the_guard():
    # A one-sided process has nothing to recover, so its retrofit's base is
    # the network checked at the guard, which records the 0.1 K as well.
    from tests.analysis.heat_exchanger_networks.test_utility_only_rating import (
        _coolers_only,
    )

    designed = _coolers_only().design.heat_exchanger_network().selected_network
    by_hand = designed.model_copy(
        update={"method": None, "summary_metrics": {}, "source_metadata": {}}
    )

    base = _coolers_only().design.retrofit(by_hand).frontier[0].network

    assert base.summary_metrics["approach_temperature"] == 0.1
    assert base.summary_metrics["approach_is_guard"] is True


def test_a_given_approach_clears_a_one_sided_bases_guard_mark():
    # Codex on #833: the check keeps the network's metrics and replaces its
    # approach, so a given approach must drop the mark the guard left, or a
    # later retrofit reads the user's approach as the guard.
    from tests.analysis.heat_exchanger_networks.test_utility_only_rating import (
        _coolers_only,
    )

    designed = _coolers_only().design.heat_exchanger_network().selected_network
    marked = designed.model_copy(
        update={
            "method": None,
            "summary_metrics": {"approach_temperature": 0.1, "approach_is_guard": True},
            "source_metadata": {},
        }
    )

    base = (
        _coolers_only()
        .design.retrofit(marked, min_approach_temperature=5.0)
        .frontier[0]
        .network
    )

    assert base.summary_metrics["approach_temperature"] == 5.0
    assert not base.summary_metrics.get("approach_is_guard")


def test_a_rating_at_the_guard_keeps_the_guard_mark():
    # Codex on #833: a rating with no given approach holds a guard-marked
    # network to the 0.1 K it records, which is still only the guard: the
    # rated network keeps the mark, so a later retrofit keeps the guard off
    # its heat pump.
    from tests.analysis.heat_exchanger_networks.test_utility_only_rating import (
        _coolers_only,
    )

    designed = _coolers_only().design.heat_exchanger_network().selected_network
    marked = designed.model_copy(
        update={
            "method": None,
            "summary_metrics": {"approach_temperature": 0.1, "approach_is_guard": True},
            "source_metadata": {},
        }
    )

    rated = (
        _coolers_only()
        .design.optimise_duties(marked, objective="rating")
        .selected_network
    )

    assert rated.summary_metrics["approach_temperature"] == 0.1
    assert rated.summary_metrics["approach_is_guard"] is True
