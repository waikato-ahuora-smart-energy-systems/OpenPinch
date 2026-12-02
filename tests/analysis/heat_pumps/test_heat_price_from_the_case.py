"""A heat pump target prices the heat it displaces at the case's own prices.

``COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE`` set heat at the electricity price by
default (1.0), whatever the case's steam cost, so a Carnot target on cheap
steam still found a heat pump worth its lift (review finding 28, answer 2).
Unset, the ratio is the zone's drawn hot utility price over electricity's;
a value the user sets overrides it.
"""

from __future__ import annotations

from OpenPinch.domain.configuration_fields import USER_CONFIG_FIELD_SPECS


def test_the_heat_price_ratio_is_not_set_by_default():
    spec = USER_CONFIG_FIELD_SPECS["COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE"]

    assert spec.default is None


class _Captured(Exception):
    pass


def test_a_carnot_target_prices_heat_at_the_zones_drawn_hot_utility(monkeypatch):
    # basic_pinch buys steam at 30 $/MWh and electricity at 100 $/MWh.
    import pytest

    from OpenPinch import PinchProblem
    from OpenPinch.analysis.heat_pumps import service

    construct = service.construct_HPRTargetInputs
    ratios = []

    def capture(*args, **kwargs):
        ratios.append(construct(*args, **kwargs).heat_to_power_ratio)
        raise _Captured

    monkeypatch.setattr(service, "construct_HPRTargetInputs", capture)

    with pytest.raises(_Captured):
        PinchProblem("basic_pinch.json").target.carnot_heat_pump(
            maximum_restarts=0, maximum_evaluations=1
        )

    assert ratios == [pytest.approx(0.3)]


def test_each_period_of_a_shared_target_prices_heat_at_its_own_draw(monkeypatch):
    import pytest

    from OpenPinch import PinchProblem
    from OpenPinch.analysis.heat_pumps._multiperiod import preparation

    construct = preparation.construct_HPRTargetInputs
    ratios = []

    def capture(*args, **kwargs):
        ratios.append(construct(*args, **kwargs).heat_to_power_ratio)
        raise _Captured

    monkeypatch.setattr(preparation, "construct_HPRTargetInputs", capture)
    problem = PinchProblem("crude_preheat_train_multiperiod.json", project_name="x")
    electricity = problem.master_zone.config.costing.hpr_ele_price
    steam = problem.hot_utilities[0].price.to("$/MWh").value

    with pytest.raises(_Captured):
        problem.target.carnot_heat_pump(
            options={"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True},
            maximum_restarts=0,
            maximum_evaluations=1,
        )

    assert ratios[0] == pytest.approx(float(steam) / electricity)


def test_a_test_module_marked_for_it_prices_heat_at_electricity():
    # Tests of heat pump mechanics on cheap-steam cases with a one-evaluation
    # search mark their module heat_at_electricity_price (decided
    # 2026-12-03); this module is unmarked, so the default stays unset.
    from OpenPinch import PinchProblem

    costing = PinchProblem("basic_pinch.json").master_zone.config.costing

    assert costing.hpr_price_ratio_heat_to_ele is None


def test_a_period_that_draws_no_steam_takes_its_own_cheapest_price():
    # With no duty drawn the price fell back to the cheapest of every
    # period, so a period of dear steam took another's cheaper price (raised
    # by the review of #603).
    import pytest

    from OpenPinch.analysis.heat_pumps.common.prices import drawn_price
    from OpenPinch.domain.value import Value

    class _Utility:
        price = Value([50.0, 10.0], "$/MWh")
        heat_flow = Value([0.0, 100.0], "kW")

    assert drawn_price([_Utility()], weights=(1.0, 0.0)) == pytest.approx(50.0)
