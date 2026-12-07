"""A pinch design side gets more stages when its automatic count fails.

A side's automatic stage count is its larger number of active hot or cold
streams. A heat pump's evaporators, set against the grand composite curve,
each make a pinch of their own below the process pinch; the side then needs
more stages than streams to place them.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
    verify_network_feasibility,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.application.problem import PinchProblem


def _highs_available() -> bool:
    try:
        backend.require_solver_backend("highs")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


pytestmark = pytest.mark.skipif(
    "not _highs_available()", reason="needs highspy and pyomo"
)


def _quantity(value, unit):
    return {"value": value, "unit": unit}


def _stream(name, supply, target, heat_flow, dt_cont=5.0):
    return {
        "zone": "Site/Plant",
        "name": name,
        "t_supply": _quantity(supply, "degC"),
        "t_target": _quantity(target, "degC"),
        "heat_flow": _quantity(heat_flow, "kW"),
        "dt_cont": _quantity(dt_cont, "delta_degC"),
        "htc": _quantity(1.0, "kW/m^2/delta_degC"),
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": _quantity(supply, "degC"),
        "t_target": _quantity(target, "degC"),
        "dt_cont": _quantity(1.0, "delta_degC"),
        "price": _quantity(price, "$/MWh"),
        "htc": _quantity(1.0, "kW/m^2/delta_degC"),
    }


def _evaporator_case() -> PinchProblem:
    """The side below the pinch of ``basic_pinch`` with a full-load Carnot
    heat pump at steam 100 $/MWh: three hot streams heat C1 and two
    evaporators, E1 and E2, each at a pinch of its own.

    It needs no hot utility. Its automatic stage count is 3, and at 3 stages
    the side has no solution; at 4 it has.
    """
    return PinchProblem(
        source={
            "streams": [
                _stream("H1", 150.0, 104.0, 1150.0),
                _stream("H2", 150.0, 40.0, 1650.0),
                _stream("H3", 104.0, 80.0, 600.0),
                _stream("C1", 20.0, 140.0, 2400.0),
                _stream("E1", 130.448, 130.458, 270.836, dt_cont=1.0),
                _stream("E2", 117.339, 117.349, 262.177, dt_cont=1.0),
            ],
            "utilities": [
                _utility("HU", "Hot", 260.0, 259.9, 100.0),
                _utility("CU", "Cold", 10.0, 10.1, 10.0),
            ],
        },
        project_name="evaporators",
    )


def test_a_side_with_no_solution_at_its_automatic_stages_gets_more():
    view = _evaporator_case().design.heat_exchanger_network(
        depth=0,
        dt_cont_multipliers=[1.0],
        options={"HENS_HEURISTIC_PDM_NETWORKS": 0},
    )

    network = view.result.network
    assert network is not None
    assert verify_network_feasibility(network) == ()
