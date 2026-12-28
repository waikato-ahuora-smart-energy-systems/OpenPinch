"""A fit to every period sets a given utility beside a default that stands
alone on a stream.

Steam at 165 degC cannot finish C1 at 180, so the fit gave its end to the
default hot utility, and with no given utility on C1 nothing held it: it took
940 kW in the period H1 runs low, where the steam leaves 149.
"""

from __future__ import annotations

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks import period_fit
from OpenPinch.analysis.heat_exchanger_networks.period_fit import (
    with_given_utilities_beside_defaults,
)
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

STEAM, HU = "Hot Utility.ST", "Hot Utility.HU"


def _stream(name, supply, target, duties):
    return {
        "zone": "P",
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": {"values": duties, "unit": "kW"},
        "dt_cont": 5.0,
        "htc": 1.0,
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": supply,
        "t_target": target,
        "price": price,
        "dt_cont": 5.0,
        "htc": 1.0,
    }


def _problem(*utilities) -> PinchProblem:
    return PinchProblem(
        {
            "streams": [
                _stream("H1", 230.0, 60.0, [2000.0, 2000.0, 500.0]),
                _stream("C1", 50.0, 180.0, [1300.0] * 3),
                _stream("C2", 150.0, 164.0, [140.0] * 3),
            ],
            "utilities": [
                *(utilities or [_utility("ST", "Hot", 165.0, 164.0, 30.0)]),
                _utility("CW", "Cold", 20.0, 30.0, 5.0),
            ],
            "options": {"PROBLEM_PERIOD_IDS": ["a", "b", "c"]},
        },
        project_name="P",
    )


def _units(network, kind):
    return sorted(
        (e.source_stream, e.sink_stream, e.stage)
        for e in network.exchangers
        if e.kind.value == kind
    )


def test_a_network_without_a_default_is_not_measured_against_its_limits(monkeypatch):
    # The limits take the case's solver arrays, 30 ms for each network fitted.
    def arrays(*_args, **_kwargs):
        raise AssertionError("no default to hold, so no limits to read")

    monkeypatch.setattr(period_fit, "problem_to_solver_arrays", arrays)
    network = HeatExchangerNetwork.from_structure(
        recovery=[("P.H1", "P.C1", 1)], heaters=[("P.C1", STEAM)], stage_count=1
    )

    assert not period_fit.exceeds_default_limits(_problem(), network)


def test_steam_short_of_a_streams_end_splits_its_last_match():
    # H1 at 230 degC takes C1 past the steam's 155, so the steam comes before
    # that match, and a second match before the steam keeps the heat H1 can
    # give C1's cold part.
    network = HeatExchangerNetwork.from_structure(
        recovery=[("P.H1", "P.C1", 1)], heaters=[("P.C1", HU)], stage_count=1
    )

    beside = with_given_utilities_beside_defaults(_problem(), network)

    assert beside.stage_count == 2
    assert _units(beside, "recovery") == [("P.H1", "P.C1", 1), ("P.H1", "P.C1", 2)]
    assert (STEAM, "P.C1", 2) in _units(beside, "hot_utility")
    assert (HU, "P.C1", None) in _units(beside, "hot_utility")


def test_the_cheapest_steam_that_goes_as_far_serves_a_stream():
    # The 190 degC steam finishes C1. LP goes less far and costs less, so it
    # comes first; MP goes no farther than LP and costs more, so it would only
    # keep C1 below its own reach.
    problem = _problem(
        _utility("HP", "Hot", 190.0, 189.0, 60.0),
        _utility("LP", "Hot", 150.0, 149.0, 20.0),
        _utility("MP", "Hot", 145.0, 144.0, 30.0),
    )
    network = HeatExchangerNetwork.from_structure(
        recovery=[("P.H1", "P.C1", 1)], stage_count=1
    )

    beside = with_given_utilities_beside_defaults(problem, network)

    assert [u for u in _units(beside, "hot_utility") if u[1] == "P.C1"] == [
        ("Hot Utility.HP", "P.C1", None),
        ("Hot Utility.LP", "P.C1", 2),
    ]


def test_water_short_of_a_streams_end_splits_its_last_match_too():
    # The mirror of the steam: C1 at 10 degC takes H1 past the water's 30, so
    # the water comes after H1's first match with it. H2's cooler stays where
    # H2 leaves that stage.
    problem = PinchProblem(
        {
            "streams": [
                _stream("H1", 120.0, 15.0, [1050.0, 1050.0]),
                _stream("H2", 150.0, 40.0, [550.0, 550.0]),
                _stream("C1", 5.0, 90.0, [1700.0, 400.0]),
            ],
            "utilities": [
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
                _utility("LP", "Hot", 200.0, 199.0, 30.0),
            ],
            "options": {"PROBLEM_PERIOD_IDS": ["a", "b"]},
        },
        project_name="P",
    )
    network = HeatExchangerNetwork.from_structure(
        recovery=[("P.H1", "P.C1", 1), ("P.H2", "P.C1", 2)],
        coolers=[("P.H1", "Cold Utility.CU"), ("P.H2", "Cold Utility.CW", 1)],
        heaters=[("P.C1", "Hot Utility.LP")],
        stage_count=2,
    )

    beside = with_given_utilities_beside_defaults(problem, network)

    assert beside.stage_count == 3
    assert _units(beside, "recovery") == [
        ("P.H1", "P.C1", 1),
        ("P.H1", "P.C1", 2),
        ("P.H2", "P.C1", 3),
    ]
    assert _units(beside, "cold_utility") == [
        ("P.H1", "Cold Utility.CU", None),
        ("P.H1", "Cold Utility.CW", 1),
        ("P.H2", "Cold Utility.CW", 2),
    ]
