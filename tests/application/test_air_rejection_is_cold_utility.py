"""Heat a heat pump target rejects to ambient air is cooling duty.

Every rejected heat ends at ambient and is charged at the ambient price
(decided 2026-11-27, review finding 20). With free ambient air enabled, the
air took the process cooling the evaporator left: on ``basic_pinch`` the
target reported 0 kW of cold utility with 513 kW of process cooling left,
and its heat recovery above its own limit. Ambient air as a source of heat
stays free.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem

_SHORT = {"maximum_restarts": 0, "maximum_evaluations": 1}


pytestmark = pytest.mark.carnot_lift_unlimited


def test_a_refrigerators_heat_to_air_stays_in_a_later_heat_pumps_bill():
    # A refrigerator in the case rejects 100 kW to air at the case's cooling
    # price. A heat pump put beside it leaves that heat where it was, so it
    # stays in the bill with the utilities left and the new electricity.
    source = PinchProblem("basic_pinch.json").to_problem_json()
    zone = source["streams"][0]["zone"]
    for name, supply, target, role in (
        ("R_H1", 30.0, 29.99, "condenser"),
        ("R_AIR", 15.0, 15.01, "ambient_sink"),
    ):
        source["streams"].append(
            {
                "zone": zone,
                "name": name,
                "t_supply": {"value": supply, "unit": "degC"},
                "t_target": {"value": target, "unit": "degC"},
                "heat_flow": {"value": 100.0, "unit": "kW"},
                "dt_cont": {"value": 1.0, "unit": "delta_degC"},
                "heat_pump": {"machine": "R1", "role": role, "duty": "refrigeration"},
            }
        )
    problem = PinchProblem(source, project_name="Two machines")
    price = next(u["price"] for u in source["utilities"] if u["type"] == "Cold")
    price = price["value"] if isinstance(price, dict) else price

    target = problem.target.carnot_heat_pump(
        load_fraction=1.0, condensers=1, evaporators=1, **_SHORT
    )

    left = sum(
        float(utility.utility_cost.to("$/h").value)
        for utility in target.utility_streams
    )
    assert target.utility_cost == pytest.approx(
        left + target.machine_electricity_cost + 100.0 * price / 1000.0, rel=1e-9
    )


def test_the_cooling_left_after_the_evaporator_is_cold_utility():
    problem = PinchProblem("basic_pinch.json")
    base = problem.target.direct_heat_integration()

    target = problem.target.carnot_heat_pump(
        load_fraction=1.0,
        condensers=1,
        evaporators=1,
        options={"HPR_AMBIENT_AIR_ENABLED": True},
        **_SHORT,
    )

    left = base.cold_utility_target - float(sum(target.hpr_details.Q_evap))
    assert target.cold_utility_target == pytest.approx(left, abs=1e-3)
