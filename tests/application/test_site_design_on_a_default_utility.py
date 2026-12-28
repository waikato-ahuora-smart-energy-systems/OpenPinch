"""A site design runs on the default utility that one of its processes needs.

Steam at 366.85 degC cannot take Mi to 376.85, so process A's design uses a
default hot utility at the end. K1 (440 degC, process B) would heat Mi
if the site's streams were pooled, so the site's own target puts nothing on
the default and the site step did not know the utility its seed ran on.
"""

from __future__ import annotations

import warnings
from functools import cache

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
    require_solver_binary,
)
from OpenPinch.domain.enums import HeatExchangerKind


def _solvers_available() -> bool:
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend

    try:
        backend.require_solver_backend("highs")
        require_solver_binary("ipopt", purpose="site design")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


pytestmark = [
    pytest.mark.solver,
    pytest.mark.skipif("not _solvers_available()", reason="needs highspy and ipopt"),
]


def _stream(zone, name, supply, target, cp):
    return {
        "zone": f"Site/{zone}",
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_capacity_flowrate": cp,
        "dt_cont": 5.0,
        "htc": 1.0,
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": supply,
        "t_target": target,
        "dt_cont": 5.0,
        "price": price,
        "htc": 1.0,
    }


def _site() -> PinchProblem:
    return PinchProblem(
        {
            "streams": [
                _stream("A", "Raw", 376.85, 96.85, 10.0),
                _stream("A", "Mi", 136.85, 376.85, 15.0),
                _stream("B", "K1", 440.0, 60.0, 12.0),
                _stream("B", "L1", 60.0, 300.0, 8.0),
            ],
            "utilities": [
                _utility("HPS", "Hot", 366.85, 365.85, 80.0),
                _utility("CW", "Cold", 26.85, 46.85, 15.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {"name": "A", "type": "Process Zone"},
                    {"name": "B", "type": "Process Zone"},
                ],
            },
        },
        project_name="Site",
    )


def _heaters(network) -> set[str]:
    return {
        exchanger.source_stream
        for exchanger in network.exchangers
        if exchanger.kind is HeatExchangerKind.HOT_UTILITY
    }


@cache
def _site_network():
    return (
        _site()
        .design.total_site_heat_exchanger_network(width=0, depth=1)
        .selected_network
    )


def test_a_site_design_runs_on_the_default_one_process_needs():
    assert "Hot Utility.HU" in _heaters(_site_network())


def test_evolution_from_that_site_network_knows_the_default_too():
    # The evolution's own target needs no default either: it found no
    # network, since the seed's matches leave Mi's end to one. It may end
    # without the default, so the test asks only that the seed is ranked (a
    # seed that is not is warned of) and that nothing dearer comes back.
    seed = _site_network()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*not a design of this problem")
        evolved = _site().design.network_evolution([seed]).selected_network

    assert evolved.total_annual_cost <= seed.total_annual_cost * (1.0 + 1e-6)
