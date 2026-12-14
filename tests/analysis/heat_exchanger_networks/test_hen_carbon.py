"""The carbon price in network synthesis (decided 2026-12-14).

A utility's cost per kWh is its price plus the carbon price times its
emission factor; networks are ranked on that effective price.
"""

from __future__ import annotations

import json

import numpy as np

from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.application.problem import PinchProblem
from tests.support.paths import FIXTURES_ROOT

_YEE = FIXTURES_ROOT / "openhens" / "Four-stream-Yee-and-Grossmann-1990-1.json"


def _yee(**options):
    source = json.loads(_YEE.read_text())
    for utility in source["utilities"]:
        if utility["name"] == "HPS":
            utility["emission_factor"] = 0.2
    source["options"].update(options)
    return PinchProblem(source=source)


def test_a_networks_utility_cost_prices_its_carbon():
    # HPS at 80 $/MWh and 0.2 kg/kWh costs 100 at 100 $/t; CW emits nothing.
    arrays = problem_to_solver_arrays(_yee(COSTING_CARBON_PRICE=100.0), 14.0).arrays

    np.testing.assert_allclose(arrays["hu_cost_period"], [[100.0]])
    np.testing.assert_allclose(arrays["cu_cost_period"], [[15.0]])


def test_a_segmented_utilitys_segment_prices_carry_its_carbon():
    # Each HPS segment at 80 $/MWh and 0.2 kg/kWh costs 100 at 100 $/t.
    source = json.loads(_YEE.read_text())
    (steam,) = [u for u in source["utilities"] if u["name"] == "HPS"]
    for key in ("t_supply", "t_target", "heat_flow"):
        steam.pop(key, None)

    def kelvin(value):
        return {"value": value, "unit": "K"}

    steam["segments"] = [
        {"t_supply": kelvin(680.0), "t_target": kelvin(679.9), "heat_flow": 1.0},
        {"t_supply": kelvin(679.9), "t_target": kelvin(679.8), "heat_flow": 1.0},
    ]
    steam["emission_factor"] = 0.2
    source["options"]["COSTING_CARBON_PRICE"] = 100.0

    arrays = problem_to_solver_arrays(PinchProblem(source=source), 14.0).arrays

    prices = np.asarray(arrays["hot_utility_segment_price_period"])
    assert prices[prices > 0.0].tolist() == [100.0, 100.0]
