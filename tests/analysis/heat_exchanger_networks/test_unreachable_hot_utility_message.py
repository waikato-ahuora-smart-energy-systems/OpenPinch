"""A design that fails because no given utility is hot enough says so.

Review finding 76 (G-HENS-10d): with HPS at 640 K and a cold stream to
650 K, the target put the top 200 kW on the default hot utility and the
design failed with "Pinch Decomposition failed: Above 0 Below 1 dTmin
10.0", with no mention of the utility.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.errors import WorkflowContractError
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting import open_hens_method


def _highs_available() -> bool:
    try:
        backend.require_solver_backend("highs")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


pytestmark = [
    pytest.mark.synthesis,
    pytest.mark.skipif(not _highs_available(), reason="needs highspy"),
]


def _stream(name, supply, target, cp):
    return {
        "zone": "Site/Process A",
        "name": name,
        "t_supply": {"value": supply, "unit": "K"},
        "t_target": {"value": target, "unit": "K"},
        "heat_capacity_flowrate": {"value": cp, "unit": "kW/delta_degC"},
        "htc": {"value": 1.0, "unit": "kW/m^2/K"},
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": {"value": supply, "unit": "K"},
        "t_target": {"value": target, "unit": "K"},
        "price": {"value": price, "unit": "$/MWh"},
        "htc": {"value": 1.0, "unit": "kW/m^2/K"},
    }


@pytest.mark.parametrize("steam", [640.0, 655.0])
def test_a_hot_utility_too_cold_for_a_cold_target_is_named(monkeypatch, steam):
    # 655 K is above the 650 K target, but not by the 10 K approach. A design
    # puts what is left on the default utility now, so the failure is made
    # here: a case that still has no network names the utility.
    def no_network(*_args):
        raise WorkflowContractError("no network was found.")

    monkeypatch.setattr(open_hens_method, "_execute_stages", no_network)
    problem = PinchProblem(
        source={
            "streams": [
                _stream("Raw Milk", 650.0, 370.0, 10.0),
                _stream("HT Flash", 590.0, 370.0, 20.0),
                _stream("Milk Concentrate", 410.0, 650.0, 15.0),
                _stream("CIP Water", 350.0, 500.0, 13.0),
            ],
            "utilities": [
                _utility("HPS", "Hot", steam, steam, 80.0),
                _utility("CW", "Cold", 300.0, 320.0, 15.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [{"name": "Process A", "type": "Process Zone"}],
            },
        },
        project_name="too cold",
    )

    with pytest.raises(
        WorkflowContractError,
        match="HPS.*Milk Concentrate.*a default utility, and no network",
    ):
        problem.design.heat_exchanger_network(width=0, depth=0)
