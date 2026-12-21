"""The carbon price in heat pump targeting (decided 2026-12-14).

A utility's cost per kWh is its price plus the carbon price times its
emission factor; heat pump prices are ratios to electricity, so electricity
takes its effective price and each ratio becomes an effective price over it.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.common import preprocessing as hp_pre
from OpenPinch.domain.configuration import Configuration


def _target_inputs(options, **kwargs):
    return hp_pre.construct_HPRTargetInputs(
        Q_hpr_target=50.0,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -50.0, -100.0]),
        H_cold=np.array([100.0, 50.0, 0.0]),
        config=Configuration(options=options),
        **kwargs,
    )


def test_heat_pump_electricity_takes_its_carbon_cost():
    # 100 $/MWh + 50 $/t x 0.4 kg/kWh.
    args = _target_inputs(
        {"COSTING_CARBON_PRICE": 50.0, "COSTING_ELE_EMISSION_FACTOR": 0.4}
    )

    assert args.ele_price == 120.0


def test_cooling_water_is_priced_with_its_carbon_against_electricity():
    # Cooling water at 0.025 x 100 = 2.5 $/MWh plus 50 x 0.1 = 7.5 $/MWh,
    # over electricity's 100 + 50 x 0.4 = 120 $/MWh. The ratio is named:
    # unset, it is now the case's cooling water's (review finding 22), and
    # these inputs carry no case.
    args = _target_inputs(
        {
            "COSTING_CARBON_PRICE": 50.0,
            "COSTING_ELE_EMISSION_FACTOR": 0.4,
            "COSTING_HPR_PRICE_RATIO_COOLING_WATER_TO_ELE": 0.025,
            "COSTING_HPR_COOLING_WATER_EMISSION_FACTOR": 0.1,
        }
    )

    assert args.cooling_water_to_power_ratio == pytest.approx(7.5 / 120.0)


def test_the_drawn_hot_utility_price_carries_each_utilitys_carbon():
    # 100 $/MWh + 50 x 0.2 and 80 $/MWh with no factor, 50 kW each.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.common.prices import drawn_price
    from OpenPinch.domain.value import Value

    utilities = [
        SimpleNamespace(
            price=Value(100.0, "$/MWh"),
            heat_flow=Value(50.0, "kW"),
            emission_factor=0.2,
        ),
        SimpleNamespace(
            price=Value(80.0, "$/MWh"),
            heat_flow=Value(50.0, "kW"),
            emission_factor=0.0,
        ),
    ]

    assert drawn_price(utilities, carbon_price=50.0) == pytest.approx(95.0)


def test_a_periods_heat_price_carries_the_carbon_price():
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.common.prices import period_heat_price
    from OpenPinch.domain.value import Value

    base_target = SimpleNamespace(
        hot_utilities=[
            SimpleNamespace(
                price=Value(100.0, "$/MWh"),
                heat_flow=Value(50.0, "kW"),
                emission_factor=0.2,
            )
        ]
    )

    assert period_heat_price(base_target, 0, 1, carbon_price=50.0) == 110.0


def test_a_target_prices_the_heat_it_displaces_with_its_carbon(monkeypatch):
    # The case's hot utility at 0.2 kg/kWh and 50 $/t: its heat costs 10
    # $/MWh more, 0.1 of electricity's 100 $/MWh.
    import json

    from OpenPinch import PinchProblem
    from OpenPinch.analysis.heat_pumps import service

    class Stop(Exception):
        pass

    seen = []

    def handler(args, **_kwargs):
        seen.append(args.heat_to_power_ratio)
        raise Stop

    monkeypatch.setattr(service, "_placement_handler", lambda _cycle: handler)
    for carbon in (0.0, 50.0):
        with open("OpenPinch/tutorials/sample_cases/basic_pinch.json") as handle:
            data = json.load(handle)
        data["utilities"][0]["emission_factor"] = 0.2
        # The carbon price is a load-time option.
        data.setdefault("options", {})["COSTING_CARBON_PRICE"] = carbon
        with pytest.raises(Stop):
            PinchProblem(data).target.carnot_heat_pump()

    assert seen[1] - seen[0] == pytest.approx(0.1)


def test_a_shared_design_prices_the_heat_it_displaces_with_its_carbon(monkeypatch):
    import json

    from OpenPinch import PinchProblem
    from OpenPinch.analysis.heat_pumps import service

    class Stop(Exception):
        pass

    seen = []

    def capture(*, period_cases, **_kwargs):
        seen.append(
            [case.solver_case.args.heat_to_power_ratio for case in period_cases]
        )
        raise Stop

    monkeypatch.setattr(service, "get_multiperiod_hpr_targets", capture)
    case = "OpenPinch/tutorials/sample_cases/crude_preheat_train_multiperiod.json"
    for carbon in (0.0, 50.0):
        with open(case) as handle:
            data = json.load(handle)
        for utility in data["utilities"]:
            utility["emission_factor"] = 0.2
        # The carbon price is a load-time option.
        data.setdefault("options", {})["COSTING_CARBON_PRICE"] = carbon
        with pytest.raises(Stop):
            PinchProblem(data).target.carnot_heat_pump(
                period_id="base",
                options={"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True},
            )

    assert seen[1][0] - seen[0][0] == pytest.approx(0.1)


def test_the_heat_ratio_is_over_electricitys_effective_price():
    # The drawn heat price, 110 $/MWh with its carbon, over electricity's
    # 100 + 50 x 0.4 = 120 $/MWh.
    args = _target_inputs(
        {"COSTING_CARBON_PRICE": 50.0, "COSTING_ELE_EMISSION_FACTOR": 0.4},
        heat_price=110.0,
    )

    assert args.heat_to_power_ratio == pytest.approx(110.0 / 120.0)


def test_default_refrigeration_is_priced_with_its_own_carbon():
    # Its electricity per kW removed, at 100 $/MWh, plus 50 x 0.3 $/MWh, over
    # electricity's 120 $/MWh.
    base = _target_inputs({}).refrigeration_to_power_ratio
    args = _target_inputs(
        {
            "COSTING_CARBON_PRICE": 50.0,
            "COSTING_ELE_EMISSION_FACTOR": 0.4,
            "COSTING_HPR_REFRIGERATION_EMISSION_FACTOR": 0.3,
        }
    )

    assert args.refrigeration_to_power_ratio == pytest.approx(
        (base * 100.0 + 50.0 * 0.3) / 120.0
    )
