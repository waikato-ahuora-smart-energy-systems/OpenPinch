"""Calls on a whole site that is shut in one of its periods (join review J3)."""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.domain.enums import TargetType


def _site_shut_at_night() -> PinchProblem:
    """Two processes that use and make steam by day, and nothing by night."""

    def level(t_supply, t_target):
        return {
            "t_supply": {"value": t_supply, "unit": "degC"},
            "t_target": {"value": t_target, "unit": "degC"},
            "dt_cont": {"value": 10, "unit": "delta_degC"},
            "htc": {"value": 1, "unit": "kW/m^2/degC"},
        }

    return PinchProblem(
        {
            "streams": [
                {
                    "zone": zone,
                    "name": name,
                    "heat_flow": {"values": [heat_flow, 0.0], "unit": "kW"},
                    **level(t_supply, t_target),
                }
                for zone, name, t_supply, t_target, heat_flow in (
                    ("P1", "C1", 60, 200, 2800.0),
                    ("P1", "H1", 120, 50, 700.0),
                    ("P2", "C2", 40, 130, 900.0),
                    ("P2", "H2", 180, 60, 2400.0),
                )
            ],
            "utilities": [
                {"name": "HPS", "type": "Hot", **level(250, 249)},
                {"name": "CW", "type": "Cold", **level(20, 30)},
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {"name": name, "type": "Process Zone"} for name in ("P1", "P2")
                ],
            },
            "options": {"PROBLEM_PERIOD_IDS": ["day", "night"]},
        },
        project_name="Site",
    )


def test_exergy_of_a_site_covers_the_period_it_is_shut_in():
    # No heat means no Total Site target: a bare KeyError 'Indirect'.
    problem = _site_shut_at_night()

    night = problem.target.exergy(period_id="night")
    problem.target.all_periods.exergy()
    year = problem.summary_frame(include_weighted_average=True)

    assert night.type == TargetType.II.value
    assert night.exergy_sinks == pytest.approx(0.0, abs=1e-9)
    assert night.exergy_sources == pytest.approx(0.0, abs=1e-9)
    assert list(year["Integration Type"]) == ["Process", "Utility"]


def test_cogeneration_of_a_site_has_no_work_in_the_period_it_is_shut_in():
    # RuntimeError "Cogeneration could not produce target 'Indirect'".
    problem = _site_shut_at_night()

    with pytest.warns(UserWarning, match="1 of 1 targets have no machine"):
        night = problem.target.isentropic_cogeneration(
            efficiency=0.8, period_id="night"
        )

    assert night.type == TargetType.II.value
    assert night.work_target is None
    assert night.no_machine_reason.endswith(
        "for period_id 'night' has no turbine work: no hot utility has a heat flow."
    )


def test_the_year_of_a_turbine_counts_a_period_without_work_as_zero(tmp_path):
    # The periods ran and their year did not: "Cannot aggregate partially
    # missing field 'work_target'" (repairs review K1).
    problem = _site_shut_at_night()
    periods = problem.target.all_periods.isentropic_cogeneration(efficiency=0.8)
    (day,) = (row for row in periods["day"].targets if row.work_target is not None)

    year = problem.summary_frame(include_weighted_average=True, detailed=True)
    problem.export_excel(tmp_path)

    (site,) = year[year["Integration Type"] == "Utility"].to_dict("records")
    assert site["Work Target (value)"] == pytest.approx(day.work_target.value / 2)
    assert site["Turbine Eff Target (value)"] == pytest.approx(
        day.turbine_efficiency_target.value
    )
    assert site["Power Value Change (value)"] == pytest.approx(
        day.power_value_change.value / 2
    )
