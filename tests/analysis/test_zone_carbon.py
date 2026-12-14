"""The carbon price in zone utility targets (decided 2026-12-14).

A utility's cost per kWh is its price plus the carbon price times its
emission factor; each zone target reports its utilities' emissions beside
its utility cost.
"""

from __future__ import annotations

import json

import pytest

from OpenPinch import PinchProblem

_BASIC = "OpenPinch/tutorials/sample_cases/basic_pinch.json"


def _basic(**options):
    with open(_BASIC) as handle:
        data = json.load(handle)
    data["utilities"][0]["emission_factor"] = 0.2
    data.setdefault("options", {}).update(options)
    return PinchProblem(data)


def test_a_direct_targets_utility_cost_prices_its_carbon():
    # HU draws 750 kW at 0.2 kg/kWh: at 100 $/t its carbon is 20 $/MWh,
    # 15 $/h more.
    base = _basic().target.direct_heat_integration().utility_cost

    priced = (
        _basic(COSTING_CARBON_PRICE=100.0).target.direct_heat_integration().utility_cost
    )

    assert priced - base == pytest.approx(15.0, rel=1e-6)


def test_an_area_targets_total_cost_prices_its_carbon():
    # 15 $/h of carbon over the operating year.
    def total(problem):
        return float(problem.target.heat_exchanger_area_and_cost().total_cost)

    base = total(_basic())
    priced = total(_basic(COSTING_CARBON_PRICE=100.0))

    assert priced - base == pytest.approx(15.0 * 8300.0, rel=1e-6)
