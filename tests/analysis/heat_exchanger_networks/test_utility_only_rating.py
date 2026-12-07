"""A one-sided process's design can be rated and retrofitted.

Review finding 76 (E-HEN-16): a process with only hot (or only cold)
streams designs its utility-only network without a solver, but a rating or
a retrofit of that network built solver arrays, which need both sides, and
failed with "prepared PinchProblem must contain hot and cold streams". With
nothing to recover, its duties are its streams': a rating returns the
network as it stands, checked against its installed areas, and a retrofit
has the network alone as its base.
"""

from __future__ import annotations

from tests.analysis.heat_exchanger_networks.test_utility_only_design import (
    _problem,
    _stream,
)


def _coolers_only():
    return _problem(
        [_stream("H1", 120.0, 40.0, 400.0), _stream("H2", 90.0, 30.0, 300.0)]
    )


def test_a_coolers_only_design_rates_to_itself():
    network = _coolers_only().design.heat_exchanger_network().selected_network

    rated = (
        _coolers_only()
        .design.optimise_duties(network, objective="rating")
        .selected_network
    )

    assert rated.total_annual_cost == network.total_annual_cost


def test_a_coolers_only_design_is_its_own_retrofit_base():
    network = _coolers_only().design.heat_exchanger_network().selected_network

    result = _coolers_only().design.retrofit(network, max_modifications=2)

    assert len(result.frontier) == 1
    assert result.frontier[0].network.utility_cost == network.utility_cost
