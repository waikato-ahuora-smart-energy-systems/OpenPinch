"""A target reports the heat its condensers reject to air on its own.

Its ambient cold duty lumps two airs: the process heat cooled to air beside
the machine, and the condenser heat the machine rejects to air. Only the
second belongs to the machine, and a design case writes it as the
machine's ambient sink (review finding 38, rows 10.7 and 10.9).
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from tests.support.sample_cases import without_cooling_water

pytestmark = [
    pytest.mark.heat_at_electricity_price,
    pytest.mark.carnot_lift_unlimited,
]


def _problem() -> PinchProblem:
    problem = PinchProblem(without_cooling_water(), project_name="Air")
    problem.update_options({"HPR_AMBIENT_AIR_ENABLED": True, "ENV_TEMPERATURE": 60.0})
    return problem


_SMALL = dict(
    condensers=1,
    evaporators=1,
    maximum_restarts=1,
    maximum_iterations=20,
    maximum_evaluations=50,
)


def test_a_refrigerator_reports_the_heat_its_condenser_rejects_to_air():
    target = _problem().target.carnot_refrigeration(**_SMALL)

    rejected = target.hpr_details.Q_amb_cold_condenser

    assert rejected > 0.0
    assert rejected <= target.hpr_ambient_cold + 1e-9


def test_process_heat_beside_a_heat_pump_goes_to_the_cold_utilities():
    # basic_pinch's heat pump leaves over 500 kW of process heat, which the
    # case's cooler takes, not air; all its condenser heat goes to the process.
    problem = PinchProblem(
        "OpenPinch/tutorials/sample_cases/basic_pinch.json", project_name="Air"
    )
    problem.update_options({"HPR_AMBIENT_AIR_ENABLED": True})
    target = problem.target.carnot_heat_pump(**_SMALL)

    assert target.cold_utility_target > 500.0
    assert target.hpr_ambient_cold == pytest.approx(0.0, abs=1e-9)
    assert target.hpr_details.Q_amb_cold_condenser == pytest.approx(0.0, abs=1e-9)
