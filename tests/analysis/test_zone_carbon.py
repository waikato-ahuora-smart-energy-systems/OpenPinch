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


def test_a_total_site_targets_utility_cost_prices_its_carbon():
    # Every zonal site utility costs 30 $/MWh; at 0.1 kg/kWh and 100 $/t
    # each MWh drawn costs 10 $ more, a third of its price.
    def cost(**options):
        with open("OpenPinch/tutorials/sample_cases/zonal_site.json") as handle:
            data = json.load(handle)
        for utility in data["utilities"]:
            utility["emission_factor"] = 0.1
        data.setdefault("options", {}).update(options)
        return PinchProblem(data).target.total_site_heat_integration().utility_cost

    base = cost()

    assert base > 0.0
    assert cost(COSTING_CARBON_PRICE=100.0) == pytest.approx(base * 4.0 / 3.0)


def test_a_heat_pump_targets_residual_utility_cost_prices_its_carbon():
    # The cooling utility alone emits, so the heat pump's own prices, and so
    # its design, do not change; its residual cooling costs 10 $/MWh more.
    def target(**options):
        with open(_BASIC) as handle:
            data = json.load(handle)
        data["utilities"][1]["emission_factor"] = 0.1
        data.setdefault("options", {}).update(options)
        return PinchProblem(data).target.carnot_heat_pump(
            # No lift limit, so a one-evaluation search finds a heat pump.
            options={"HPR_MAX_CARNOT_LIFT": None},
            condensers=1,
            evaporators=1,
            maximum_restarts=0,
            maximum_evaluations=1,
        )

    base = target()
    priced = target(COSTING_CARBON_PRICE=100.0)
    cooling = sum(float(u.heat_flow.to("kW").value) for u in base.cold_utilities)

    assert cooling > 0.0
    assert priced.utility_cost - base.utility_cost == pytest.approx(
        10.0 * cooling / 1000.0
    )


def test_a_residual_utility_targets_cost_prices_its_carbon():
    # Every utility at 0.1 kg/kWh by default: at 100 $/t each MWh the
    # residual case draws costs 10 $ more.
    with open(_BASIC) as handle:
        data = json.load(handle)
    data["options"] = {
        "COSTING_UTILITY_EMISSION_FACTOR": 0.1,
        "COSTING_CARBON_PRICE": 100.0,
    }
    problem = PinchProblem(data)
    hp = problem.target.carnot_heat_pump(
        # No lift limit, so a one-evaluation search finds a heat pump.
        options={"HPR_MAX_CARNOT_LIFT": None},
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=1,
    )
    residual = problem.residual_utility(base_target=hp)

    target = residual.target.direct_heat_integration()
    utilities = [*target.hot_utilities, *target.cold_utilities]
    drawn = sum(float(u.heat_flow.to("kW").value) for u in utilities)
    at_price = sum(float(u.utility_cost[0]) for u in utilities)

    assert drawn > 0.0
    assert target.utility_cost - at_price == pytest.approx(10.0 * drawn / 1000.0)
