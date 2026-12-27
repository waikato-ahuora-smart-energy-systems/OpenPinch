"""The units a network already has on pairs ``HENS_FORBIDDEN_MATCHES`` names."""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.forbidden_units import (
    forbidden_units,
)
from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
    EXISTING,
    levels_problem,
)


@pytest.mark.parametrize(
    ("pair", "unit"),
    [
        (["H1", "C1"], "E1"),
        (["HPS", "C1"], "E2"),
        (["H1", "CW"], "E3"),
        # By its full key, where the network names the stream alone.
        (["P.H1", "P.C1"], "E1"),
    ],
)
def test_a_listed_pair_names_the_unit_installed_on_it(pair, unit):
    problem = levels_problem()
    network = problem.design._network_from_structure(EXISTING)

    found = forbidden_units(problem, network, [pair])

    assert [exchanger.exchanger_id for exchanger in found] == [unit]
