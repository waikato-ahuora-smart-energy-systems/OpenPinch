"""A refrigeration target's streams join a design case.

with_heat_pump_streams took heat pump targets only (review finding 38, row
10.9). A refrigerator's condenser and evaporator streams are marked with
the machine's refrigeration duty, so a condenser may reject to cold
utility (row 10.8), and the heat its condensers reject to air is the
machine's ambient sink (row 10.7).
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem

pytestmark = [
    pytest.mark.heat_at_electricity_price,
    pytest.mark.carnot_lift_unlimited,
]


def test_a_refrigerators_streams_and_the_air_it_rejects_to_join_the_case():
    # With ambient at 60 C, air is a sink for heat the refrigerator rejects.
    problem = PinchProblem(
        "OpenPinch/tutorials/sample_cases/basic_pinch.json", project_name="Air"
    )
    problem.update_options({"HPR_AMBIENT_AIR_ENABLED": True, "ENV_TEMPERATURE": 60.0})
    target = problem.target.carnot_refrigeration(
        condensers=1,
        evaporators=1,
        maximum_restarts=1,
        maximum_iterations=20,
        maximum_evaluations=50,
    )

    case = problem.with_heat_pump_streams(target, machine="R1")

    marks = {
        record["name"]: record
        for record in case.to_problem_json()["streams"]
        if record.get("heat_pump")
    }
    roles = sorted(record["heat_pump"]["role"] for record in marks.values())
    assert roles == ["ambient_sink", "condenser", "evaporator"]
    assert {record["heat_pump"]["duty"] for record in marks.values()} == {
        "refrigeration"
    }
    (sink,) = [r for r in marks.values() if r["heat_pump"]["role"] == "ambient_sink"]
    assert sink["heat_flow"]["value"] == pytest.approx(
        target.hpr_details.Q_amb_cold_condenser
    )
