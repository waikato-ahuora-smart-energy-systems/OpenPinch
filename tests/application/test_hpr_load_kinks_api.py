"""Closed public signatures for HPR load kinks."""

from __future__ import annotations

import inspect

import pytest

from OpenPinch import PinchProblem, PinchWorkspace
from OpenPinch.application.workspace import (
    CaseBatchAllPeriodsTargetAccessor,
    CaseBatchTargetAccessor,
)

_SELECTED = ("zone", "period_id", "is_refrigeration", "steepening")
_ALL_PERIODS = ("zone", "is_refrigeration", "steepening", "workers")
_DEFAULTS = {
    "zone": None,
    "period_id": None,
    "is_refrigeration": False,
    "steepening": 2.0,
    "workers": 1,
}


@pytest.mark.parametrize(
    "method,names",
    [
        (PinchProblem().target.hpr_load_kinks, _SELECTED),
        (PinchProblem().target.all_periods.hpr_load_kinks, _ALL_PERIODS),
        (CaseBatchTargetAccessor.hpr_load_kinks, ("self",) + _SELECTED),
        (CaseBatchAllPeriodsTargetAccessor.hpr_load_kinks, ("self",) + _ALL_PERIODS),
    ],
)
def test_signatures_are_keyword_only_with_documented_defaults(method, names) -> None:
    parameters = inspect.signature(method).parameters

    assert tuple(parameters) == names
    for name, parameter in parameters.items():
        if name == "self":
            continue
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default == _DEFAULTS[name]


def _winter_and_summer(cold_duties, hot_duties=(200.0, 200.0)) -> PinchProblem:
    """C1 40 -> 120 degC and H1 90 -> 30 degC at the kW of each period."""

    def stream(name, supply, target, duties):
        return {
            "zone": "Plant",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": {"values": list(duties), "unit": "kW"},
            "dt_cont": 5.0,
            "htc": 1.0,
        }

    return PinchProblem(
        {
            "streams": [
                stream("C1", 40.0, 120.0, cold_duties),
                stream("H1", 90.0, 30.0, hot_duties),
            ],
            "utilities": [],
            "options": {"PROBLEM_PERIOD_IDS": ["winter", "summer"]},
        }
    )


def test_a_period_without_heating_has_empty_load_kinks() -> None:
    problem = _winter_and_summer([400.0, 0.0])

    kinks = problem.target.all_periods.hpr_load_kinks()

    assert list(kinks) == ["winter", "summer"]
    assert kinks["winter"].logical_load_fractions[-1] == 1.0
    summer = kinks["summer"]
    assert summer.maximum_duty.value == 0.0
    assert summer.vertices == ()
    assert summer.logical_load_fractions == ()
    assert summer.frame().empty


def test_load_kinks_need_the_duty_in_some_period() -> None:
    problem = _winter_and_summer([0.0, 0.0])

    with pytest.raises(ValueError, match="no heat pump sink duty in any period.*load="):
        problem.target.all_periods.hpr_load_kinks()


def test_workspace_delegates_the_exact_active_case_signatures() -> None:
    workspace = PinchWorkspace("basic_pinch.json", project_name="Site")

    assert inspect.signature(workspace.target.hpr_load_kinks) == inspect.signature(
        workspace.case().target.hpr_load_kinks
    )
    assert inspect.signature(
        workspace.target.all_periods.hpr_load_kinks
    ) == inspect.signature(workspace.case().target.all_periods.hpr_load_kinks)
