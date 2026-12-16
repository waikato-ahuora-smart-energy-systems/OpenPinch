"""A retrofit heat pump target names the objective that ranked it and its
unit (adoption plan row 15, gap 19)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from OpenPinch.analysis.heat_exchanger_networks.retrofit import heat_pump_targets


def test_a_retrofit_heat_pump_target_reports_its_objective_name_and_unit():
    # A payback-ranked machine: its objective is 4.2 years.
    result = SimpleNamespace(
        Q_cond=np.array([100.0]),
        Q_evap=np.array([70.0]),
        Q_amb_hot=0.0,
        w_net=30.0,
        cop_h=100.0 / 30.0,
        T_cond=np.array([90.0]),
        T_evap=np.array([20.0]),
        hpr_total_annualized_cost=None,
        obj=4.2,
        objective="payback",
        objective_unit="y",
    )
    prices = {
        "hot_utility_price": 300.0,
        "cold_utility_price": 20.0,
        "electricity_price": 800.0,
    }

    summary = heat_pump_targets._summary(
        result, np.array([0.0, -120.0]), np.array([150.0, 0.0]), prices
    )

    assert (summary.objective, summary.objective_name, summary.objective_unit) == (
        4.2,
        "payback",
        "y",
    )
