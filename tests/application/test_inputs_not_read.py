"""An input that is accepted is used, or said to be left out, or refused."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy

import pytest

from OpenPinch import PinchProblem

HOT = {
    "zone": "Plant",
    "name": "H1",
    "t_supply": 200.0,
    "t_target": 100.0,
    "heat_flow": 1000.0,
    "dt_cont": 5.0,
    "htc": 1.0,
}
STEAM = {
    "name": "Steam",
    "type": "Hot",
    "t_supply": 250.0,
    "t_target": 249.0,
    "price": 10.0,
}


def _case(
    stream: dict | None = None, utility: dict | None = None, **options
) -> PinchProblem:
    return PinchProblem(
        {
            "streams": [deepcopy(HOT) | (stream or {})],
            "utilities": [deepcopy(STEAM) | (utility or {})],
            "options": options,
        }
    )


def test_a_utility_s_heat_flow_is_said_not_to_limit_it():
    """It changed nothing, without a word. A workbook of an older version may
    hold it, so it is not refused."""
    with pytest.warns(UserWarning, match="'Steam'.*heat_flow.*maximum_heat_flow"):
        _case(utility={"heat_flow": 300.0})


@pytest.mark.parametrize(
    ("declared", "weights", "taken"),
    [
        ({}, [0.5, 0.5], True),
        ({"PROBLEM_PERIOD_WEIGHTS": [1.0, 3.0]}, [0.25, 0.75], True),
        ({}, [0.9, 0.1], False),
        ({"PROBLEM_PERIOD_WEIGHTS": [1.0, 3.0]}, [0.5, 0.5], False),
        ({"PROBLEM_PERIOD_WEIGHTS": [1.0]}, [0.9, 0.1], False),
    ],
)
def test_weights_beside_a_value_are_those_of_the_periods(declared, weights, taken):
    """They were dropped without a word: the year has one set of weights."""
    duty = {"values": [1000.0, 2000.0], "unit": "kW", "weights": weights}
    options = {"PROBLEM_PERIOD_IDS": ["low", "high"], **declared}

    with (
        nullcontext()
        if taken
        else pytest.raises(ValueError, match="'H1'.*heat_flow.*PROBLEM_PERIOD_WEIGHTS")
    ):
        _case({"heat_flow": duty}, **options)


@pytest.mark.parametrize(
    ("case", "warned"),
    [
        ({}, True),
        ({"stream": {"heat_flow": {"values": [1000.0, 1000.0], "unit": "kW"}}}, True),
        ({"stream": {"heat_flow": {"values": [1000.0, 800.0], "unit": "kW"}}}, False),
        ({"utility": {"price": {"values": [10.0, 30.0], "unit": "$/MWh"}}}, False),
        (
            {
                "HPR_LOAD_MODE": "period_values",
                "HPR_LOAD_PERIOD_VALUES": {"day": 0.5, "night": 0.2},
            },
            False,
        ),
        ({"PROBLEM_PERIOD_IDS": ["day"]}, False),
    ],
)
def test_periods_that_do_not_differ_are_reported(case, warned):
    """Each gives the answer of one period: their values were left out."""
    expected = (
        pytest.warns(UserWarning, match="day, night.*differs.*'values'.*Duty \\[day\\]")
        if warned
        else nullcontext()
    )

    with expected:
        _case(**{"PROBLEM_PERIOD_IDS": ["day", "night"]} | case)


@pytest.mark.parametrize(
    ("field", "unit"),
    [("htc", "kW/m^2/(deg K)"), ("heat_capacity_flowrate", "kW/(deg K)")],
)
def test_a_unit_that_holds_an_angle_is_refused(field, unit):
    """``deg`` alone is pi/180: a CP of 10 kW/(deg K) was read as 573. A table's
    units row refuses it too."""
    with pytest.raises(ValueError, match=rf"'H1'.*{field}.*angle or a ratio"):
        _case({field: {"value": 10.0, "unit": unit}})
