"""A retrofit proposes nothing on a pair ``HENS_FORBIDDEN_MATCHES`` names.

The search warned that it did not read the list, then spent its steps on
the pairs it names: with H1 to C2 forbidden on Ciric and Floudas' plant,
both steps of the frontier were new H1 to C2 matches (review finding C-83).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.context import ensure_target_results
from OpenPinch.analysis.heat_exchanger_networks.retrofit import search
from OpenPinch.application.problem import PinchProblem
from tests.analysis.heat_exchanger_networks import test_retrofit_moves as moves
from tests.analysis.heat_exchanger_networks import test_retrofit_periods as case

# One pair of each kind: a match, a heater and a cooler.
FORBIDDEN = [["H1", "C2"], ["LP", "C2"], ["H2", "AIR"]]


def _solved_network():
    """The network the screens' tests solve by hand, each unit of 100 m2 and
    its temperatures in K, as a solved network has them."""

    def installed(exchanger):
        (state,) = exchanger.period_states
        ends = (
            "source_inlet_temperature",
            "source_outlet_temperature",
            "sink_inlet_temperature",
            "sink_outlet_temperature",
        )
        kelvin = state.model_copy(
            update={end: getattr(state, end) + 273.15 for end in ends}
        )
        return exchanger.model_copy(update={"period_states": (kelvin,), "area": 100.0})

    network = moves._solved_network()
    return network.model_copy(
        update={"exchangers": tuple(installed(e) for e in network.exchangers)}
    )


def _proposed(strategy: str, forbidden: list) -> set:
    """The pairs of the units each step from the plant adds or moves."""
    problem = PinchProblem(
        {
            "streams": [
                case._stream(name, supply, target, capacity * abs(supply - target))
                for name, (supply, target, capacity) in moves.ENDS.items()
            ],
            "utilities": [
                case._utility("HU", "Hot", 250.0, 249.0, 40.0),
                case._utility("LP", "Hot", 220.0, 219.0, 30.0),
                case._utility("CU", "Cold", 20.0, 30.0, 5.0),
                case._utility("AIR", "Cold", 25.0, 35.0, 1.0),
            ],
            "options": {"HENS_FORBIDDEN_MATCHES": forbidden},
        }
    )
    ensure_target_results(problem, {}, None)
    network = _solved_network()
    settings = search.RetrofitSettings(
        strategy=strategy,
        new_match_candidates=100,
        relocation_cost=0.0,
        relocation_candidates=100,
        utility_switch_cost=0.0,
        new_utility_units=True,
    )
    parent = SimpleNamespace(
        state=search._State(network, frozenset(), ()), solved=network, binding=()
    )
    evaluator = search._Evaluator(problem, network, settings)
    children = search._children(parent, settings, evaluator)

    def units(exchangers):
        return {(e.exchanger_id, e.source_stream, e.sink_stream) for e in exchangers}

    return {
        # A utility the plant does not use yet goes by its full key.
        tuple(name.rsplit(".", 1)[-1] for name in (source, sink))
        for child in children
        for _id, source, sink in units(child.network.exchangers)
        - units(network.exchangers)
    }


@pytest.mark.parametrize("strategy", search.STRATEGIES)
def test_no_step_of_a_retrofit_uses_a_forbidden_pair(strategy):
    named = {tuple(pair) for pair in FORBIDDEN}

    free = _proposed(strategy, [])
    held = _proposed(strategy, FORBIDDEN)

    assert named <= free
    assert held == free - named
