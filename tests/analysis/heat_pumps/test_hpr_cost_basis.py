"""One cost basis for a heat pump target (review findings 29 and 30).

A heat pump searches over the coldest ``Q_hpr_target`` of the heating, so
``hpr_operating_cost`` covered all of the cooling but only that slice of the
heating: on basic_pinch 28,286 $/y at load 0.05 against 304,969 at 1.0,
where the whole process costs 619,661 and 304,969. The heating the heat pump
does not target is now priced too, so totals compare across load fractions.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.common import preprocessing as hp_pre
from OpenPinch.analysis.heat_pumps.common.shared import (
    calc_simulated_hpr_annualized_costs,
)
from OpenPinch.domain.configuration import Configuration


def test_operating_cost_prices_the_heating_outside_the_target() -> None:
    args = hp_pre.construct_HPRTargetInputs(
        Q_hpr_target=30.0,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -50.0, -100.0]),
        H_cold=np.array([100.0, 50.0, 0.0]),
        config=Configuration(options={"HPR_N_COND": 1, "HPR_N_EVAP": 1}),
    )
    heat_price = args.ele_price * args.heat_to_power_ratio

    costs = calc_simulated_hpr_annualized_costs(
        work=0.0,
        Q_ext_heat=0.0,
        Q_cooling_water=0.0,
        Q_refrigeration=0.0,
        machine_capital=(),
        penalty_weight=0.0,
        args=args,
    )

    # 70 of the 100 kW of heating is outside the 30 kW target.
    assert costs.hpr_operating_cost.to("$/y").value == pytest.approx(
        70.0 * heat_price * args.annual_op_time / 1000.0
    )


def test_a_targets_utility_cost_includes_the_machines_electricity() -> None:
    # A network's utility_cost includes its heat pumps' electricity; a target
    # left it out (basic_pinch: 5.13 $/h with 26.3 $/h of electricity apart).
    from OpenPinch.analysis.heat_pumps.service import _with_machine_electricity

    config = Configuration(options={"COSTING_HPR_ELE_PRICE": 120.0})

    results = _with_machine_electricity(
        {"utility_cost": 5.0}, {"hpr_work": 200.0}, config=config
    )

    assert results["utility_cost"] == pytest.approx(5.0 + 200.0 * 120.0 / 1000.0)


def test_a_targets_machine_electricity_carries_its_carbon() -> None:
    # Electricity at 100 $/MWh and 0.4 kg/kWh costs 140 at 100 $/t, as a
    # network's heat pump electricity is priced.
    from OpenPinch.analysis.heat_pumps.service import _with_machine_electricity

    config = Configuration(
        options={
            "COSTING_HPR_ELE_PRICE": 100.0,
            "COSTING_CARBON_PRICE": 100.0,
            "COSTING_ELE_EMISSION_FACTOR": 0.4,
        }
    )

    results = _with_machine_electricity(
        {"utility_cost": 5.0}, {"hpr_work": 200.0}, config=config
    )

    assert results["utility_cost"] == pytest.approx(5.0 + 200.0 * 140.0 / 1000.0)


def test_a_targets_utility_emissions_include_the_machines_electricity() -> None:
    # As its utility_cost includes the machine's electricity, so do its
    # emissions: 200 kW at 0.4 kg/kWh over 1000 h is 80 t/y.
    from OpenPinch.analysis.heat_pumps.service import _with_machine_electricity

    config = Configuration(
        options={"COSTING_ELE_EMISSION_FACTOR": 0.4, "COSTING_ANNUAL_OP_TIME": 1000.0}
    )

    from OpenPinch.domain.value import Value

    results = _with_machine_electricity(
        {"utility_cost": 5.0, "utility_emissions": Value(2.0, "t/y")},
        {"hpr_work": 200.0},
        config=config,
    )

    assert results["utility_emissions"].to("t/y").value == pytest.approx(2.0 + 80.0)
