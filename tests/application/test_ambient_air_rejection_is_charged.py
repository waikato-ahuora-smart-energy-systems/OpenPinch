"""Heat a heat pump target rejects to ambient air is charged.

Every rejected heat ends at ambient and is charged at the ambient price
(decided 2026-11-27, review finding 20). The heat pump objectives charged
cooling water at its price ratio but left heat rejected to free ambient air
free, so a target could reject any surplus to air at no cost. Ambient air
as a source of heat stays free.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from tests.support.search import give_heat_pump_design

# A refrigerator rejecting to air lifts further than HPR_MAX_CARNOT_LIFT
# (140 K); these check how that heat is charged.
pytestmark = pytest.mark.carnot_lift_unlimited

_WHOLE = {"load_fraction": 1.0, "condensers": 1, "evaporators": 1}


def _chiller() -> PinchProblem:
    """1,000 kW of chilling and 500 of heating by steam, at 40 % of
    electricity's 100 $/MWh; cooling water costs 2.5 % of it."""

    def stream(name, supply, target, duty):
        ends = {"t_supply": supply, "t_target": target}
        return {"zone": "Plant", "name": name, "heat_flow": duty, "dt_cont": 2} | ends

    def utility(name, kind, supply, target, price):
        ends = {"t_supply": supply, "t_target": target}
        return {"name": name, "type": kind, "price": price, "dt_cont": 1} | ends

    return PinchProblem(
        source={
            "streams": [
                stream("Chilled load", 12, 7, 1000),
                stream("Hot load", 60, 90, 500),
            ],
            "utilities": [
                utility("Steam", "Hot", 200, 199.9, 40),
                utility("CW", "Cold", 20, 30, 5),
            ],
            "options": {
                "HPR_AMBIENT_AIR_ENABLED": True,
                "COSTING_HPR_CAPITAL_RECOVERY_ENABLED": False,
                "COSTING_HPR_ELE_PRICE": 100.0,
                "COSTING_ANNUAL_OP_TIME": 8000.0,
                "COSTING_HPR_PRICE_RATIO_COOLING_WATER_TO_ELE": 0.025,
            },
        },
        project_name="chiller",
    )


def _bought(target) -> float:
    """Its work, heat to air or water and steam, in kW of electricity."""
    details, steam = target.hpr_details, target.hot_utility_target
    rejected = details.Q_amb_cold + details.Q_water_condenser
    assert rejected > 1000.0
    return target.hpr_work + 0.025 * rejected + 0.4 * steam


def test_the_objective_charges_heat_rejected_to_air_as_cooling_water(monkeypatch):
    """The objective (power-equivalent per kW targeted) priced the work and
    left the heat this design rejects to air free; it is charged at the
    cooling water's price ratio, as rejection to ambient is."""
    give_heat_pump_design(monkeypatch, (0.88, 0.28, 0.61))

    target = _chiller().target.carnot_refrigeration(**_WHOLE)

    assert target.hpr_details.obj == pytest.approx(_bought(target) / 1000.0, rel=1e-6)


def test_a_vapour_compression_target_pays_to_reject_heat(monkeypatch):
    """A vapour compression target's operating cost was its electricity
    alone with heat rejected to air; that heat, and what the cooling water
    takes before air, is charged at the cooling water's price, the
    electricity price times its ratio."""
    give_heat_pump_design(monkeypatch, (0.77, 0.4, 0.31, 1.0, 0.0))

    target = _chiller().target.vapour_compression_refrigeration(
        refrigerants=["Ammonia"], **_WHOLE
    )

    assert float(target.hpr_operating_cost.to("$/y").value) == pytest.approx(
        _bought(target) * 100.0 * 8000.0 / 1000.0, rel=1e-6
    )
