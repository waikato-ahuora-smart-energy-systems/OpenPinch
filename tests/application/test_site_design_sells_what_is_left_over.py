"""A site design buys no steam to sell its heat (the user, 2026-12-27).

Zone A cools 500 kW from 220 to 200 degC, hot enough for the main at 180,
and zone B needs 1,000 kW at 150 to 160 degC and cools 50 kW from 100 degC.
District heating pays 45 $/MWh, more than the steam costs (20). The design
sold all 550 kW, bought 1,020 kW of steam, and called it a gain of
36,105 $/y; what its processes have left over is 50 kW.
"""

from __future__ import annotations

import pytest

from OpenPinch.application.problem import PinchProblem
from tests.analysis.heat_exchanger_networks.test_heat_left_to_sell import (
    _site,
    _stream,
)
from tests.application import test_site_heat_exchanger_network as site

pytestmark = [
    pytest.mark.solver,
    pytest.mark.skipif(not site._solvers_available(), reason="needs highspy and ipopt"),
]


def test_every_network_of_a_site_design_sells_only_what_is_left_over():
    view = _site().design.total_site_heat_exchanger_network(width=0, depth=0)

    for outcome in view.result.ranked_networks:
        balance = outcome.network.source_metadata["site_utility_balance"]
        outlet = balance.level("DH")
        assert outlet.dump - outlet.unsold == pytest.approx(50.0, abs=0.1)
    assert view.selected_network.utility_cost == pytest.approx(67_645.0, rel=1e-3)


def test_the_evolution_raises_steam_rather_than_sell_the_heat_for_it():
    # A gives off 1,000 kW at 200 to 220 degC, 300 of which heat its own
    # stream, and B needs 250 at 150 to 160: 450 kW and B's 100 are left over.
    # The evolution put all of it on district heating and bought B's steam.
    problem = PinchProblem(
        {
            **_site().problem_data,
            "streams": [
                _stream("A", "H1", 220.0, 200.0, 1000.0),
                _stream("A", "C1", 50.0, 150.0, 300.0),
                _stream("B", "H2", 120.0, 90.0, 100.0),
                _stream("B", "C2", 150.0, 160.0, 250.0),
            ],
        },
        project_name="Site",
    )

    view = problem.design.total_site_heat_exchanger_network(width=0, depth=0)

    network = view.selected_network
    balance = network.source_metadata["site_utility_balance"]
    assert sum(row.imported for row in balance.balances) == pytest.approx(0.0, abs=0.5)
    assert balance.level("DH").dump == pytest.approx(550.0, abs=0.5)
    assert network.utility_cost == pytest.approx(-205_425.0, rel=1e-3)
