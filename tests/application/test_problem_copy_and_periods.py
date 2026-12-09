"""problem.copy() and problem.with_periods(): fresh problems from one case."""

from __future__ import annotations

from OpenPinch import PinchProblem


def test_a_copy_is_a_fresh_unsolved_problem_of_the_same_inputs():
    problem = PinchProblem("basic_pinch.json", project_name="Basic")
    problem.target.direct_heat_integration()

    copy = problem.copy()

    assert copy is not problem
    assert copy.results is None
    assert copy.project_name == "Basic"
    assert copy.to_problem_json() == problem.to_problem_json()


def _by_hand(source: str, scales: list[float], weights: list[float]) -> PinchProblem:
    """Notebook 06's conversion of a one-period case into periods."""
    inputs = PinchProblem(source).to_problem_json()
    inputs["options"]["PROBLEM_PERIOD_IDS"] = ["base", "turndown"]
    inputs["options"]["PROBLEM_PERIOD_WEIGHTS"] = weights
    for stream in inputs["streams"]:
        duty = stream["heat_flow"]
        stream["heat_flow"] = {
            "values": [scale * duty["value"] for scale in scales],
            "unit": duty["unit"],
        }
        stream["heat_capacity_flowrate"] = None
    return PinchProblem(inputs, project_name="Periods")


def test_with_periods_scales_each_stream_per_period():
    source = "Four-stream-Yee-and-Grossmann-1990-1.json"

    periods = PinchProblem(source).with_periods(
        {"base": 1.0, "turndown": 0.8},
        weights={"base": 0.7, "turndown": 0.3},
        project_name="Periods",
    )

    assert list(periods.period_ids) == ["base", "turndown"]
    assert periods.project_name == "Periods"
    assert (
        periods.to_problem_json()
        == _by_hand(source, [1.0, 0.8], [0.7, 0.3]).to_problem_json()
    )
