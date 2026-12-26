"""The sizing of a retrofit's machine charges it for the steam it uses up.

The plant condenses a vapour at 150 degC against steam it raises at 130 degC
and sells. A heat pump from the vapour to the 160 degC reboiler saves boiler
steam at 40 $/MWh and gives up the credit of the steam not raised. By hand it
breaks even near a credit of 22 $/MWh; at 26 $/MWh every machine loses.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.contracts.hpr import HPRTargetingError


def _stream(name: str, supply: float, target: float, duty: float) -> dict:
    return {
        "zone": "P",
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": duty,
        "dt_cont": 5,
        "htc": 1,
    }


def _utility(name: str, kind: str, supply: float, target: float, price: float) -> dict:
    return {
        "name": name,
        "type": kind,
        "t_supply": supply,
        "t_target": target,
        "dt_cont": 5,
        "price": price,
        "htc": 1,
        "heat_flow": None,
    }


@pytest.mark.solver
def test_no_machine_is_sized_where_the_sold_steam_is_worth_more():
    # The credit counted as nothing, so the sizing returned a machine of
    # 1,200 kW that loses 36,971 $/y (R-PAY-2).
    problem = PinchProblem(
        {
            "streams": [
                _stream("Vapour", 150, 149, 2000),
                _stream("Reboiler", 160, 161, 1200),
                _stream("Rinse", 20, 60, 300),
            ],
            "utilities": [
                _utility("HPS", "Hot", 250, 249, 40),
                _utility("LPS", "Cold", 130, 131, -26),
                _utility("CW", "Cold", 15, 25, 3),
            ],
            "options": {
                "COSTING_ANNUAL_OP_TIME": 8000,
                "COSTING_HPR_ELE_PRICE": 100,
            },
        },
        project_name="P",
    )
    existing = {
        "recovery": [
            {"hot": "Vapour", "cold": "Rinse", "stage": 1, "area": 20.0, "id": "E1"}
        ],
        "heaters": [{"stream": "Reboiler", "utility": "HPS", "area": 60.0, "id": "S1"}],
        "coolers": [{"stream": "Vapour", "utility": "LPS", "area": 300.0, "id": "W1"}],
    }

    with pytest.raises(HPRTargetingError, match="no heat pump design that improves"):
        problem.design.retrofit_heat_pumps(
            existing,
            cycle="vapour_compression",
            options={"HPR_N_COND": 1, "HPR_N_EVAP": 1},
        )
