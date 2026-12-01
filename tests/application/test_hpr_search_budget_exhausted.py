"""A heat pump search stopped by its evaluation budget says so (review
finding 27): it returned success with no warning and no public trace, and
the guide's own example at 50 evaluations was 1.94 times the optimum."""

import json

import pytest

from OpenPinch import PinchProblem
from OpenPinch.resources import read_sample_case


def test_a_heat_pump_search_stopped_by_its_budget_says_so():
    problem = PinchProblem(
        json.loads(read_sample_case("basic_pinch.json")), project_name="basic"
    )

    with pytest.warns(UserWarning, match="evaluation budget"):
        target = problem.target.carnot_heat_pump(
            maximum_restarts=0, maximum_evaluations=3
        )

    assert target.hpr_details.search_budget_exhausted is True
