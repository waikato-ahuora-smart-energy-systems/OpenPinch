"""A fouled exchanger, or one with inserts, reaches its limit at its factor.

``enhancement_factor`` 0.7 says that a unit works at 70 % of its clean
coefficient, so 30 m2 carries what 21 clean m2 does. The stepwise search
asked for 99 % of the bare 30 m2, took the unit to be below its limit and
offered it neither area nor an insert (review finding D-09).
"""

from __future__ import annotations

import warnings

import pytest

from OpenPinch.application.problem import PinchProblem
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
    solvers_available,
)
from tests.analysis.heat_exchanger_networks.test_retrofit_periods import (
    _stream,
    _utility,
)

pytestmark = [
    pytest.mark.synthesis,
    pytest.mark.solver,
    pytest.mark.skipif(not solvers_available(), reason="needs ipopt"),
]


def _best_step(area: float, factor: float, **settings):
    """The best single step for a plant whose one exchanger has ``area`` m2."""
    problem = PinchProblem(
        {
            "streams": [
                _stream("H1", 180.0, 60.0, 1200.0),
                _stream("C1", 30.0, 150.0, 960.0),
            ],
            "utilities": [
                _utility("HU", "Hot", 200.0, 199.0, 40.0),
                _utility("CU", "Cold", 15.0, 25.0, 2.0),
            ],
            "options": {"COSTING_HX_AREA_COEFF": 300.0, "COSTING_HX_AREA_EXP": 1.0},
        }
    )
    structure = HeatExchangerNetwork.from_structure(
        recovery=[("H1", "C1", 1)],
        heaters=["C1"],
        coolers=["H1"],
        hot_utility="HU",
        cold_utility="CU",
    )
    updates = {
        "recovery": {"area": area, "enhancement_factor": factor, "exchanger_id": "E1"},
        "hot_utility": {"area": 12.0},
        "cold_utility": {"area": 25.0},
    }
    existing = structure.model_copy(
        update={
            "exchangers": tuple(
                e.model_copy(update=updates[e.kind.value]) for e in structure.exchangers
            )
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = problem.design.retrofit(
            existing,
            max_modifications=1,
            area_tolerance=0.0,
            strategy="stepwise",
            new_unit_cost=2_000_000.0,
            **settings,
        )
    return max(result.frontier, key=lambda design: design.net_annual_benefit)


def test_a_fouled_exchanger_is_offered_area_as_a_smaller_clean_one_is():
    clean = _best_step(21.0, 1.0, area_addition_cost=1000.0)
    fouled = _best_step(30.0, 0.7, area_addition_cost=1000.0)

    assert [step.kind for step in clean.modifications] == ["area_addition"]
    assert [step.kind for step in fouled.modifications] == ["area_addition"]
    assert fouled.annual_savings == pytest.approx(clean.annual_savings, rel=1e-4)
    # The area it adds is fouled too: 1 m2 does the work of 0.7.
    assert 0.7 * fouled.modifications[0].added_area == pytest.approx(
        clean.modifications[0].added_area, rel=1e-3
    )
