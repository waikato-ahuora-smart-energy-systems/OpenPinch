"""problem.copy() and problem.with_periods(): fresh problems from one case."""

from __future__ import annotations

import math

import pytest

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


def test_periods_without_weights_weigh_the_same():
    periods = PinchProblem("basic_pinch.json").with_periods({"a": 1.0, "b": 0.5})

    assert periods.config["PROBLEM_PERIOD_WEIGHTS"] == [1.0, 1.0]


@pytest.mark.parametrize("scale", [0.0, -0.5, math.inf, math.nan])
def test_a_scale_that_is_not_finite_and_positive_is_refused(scale):
    with pytest.raises(ValueError, match="finite and positive"):
        PinchProblem("basic_pinch.json").with_periods({"a": 1.0, "b": scale})


def test_a_problem_of_several_periods_is_refused():
    problem = PinchProblem("dairy_chilling_multiperiod.json")

    with pytest.raises(ValueError, match="already has periods"):
        problem.with_periods({"a": 1.0, "b": 0.5})


def test_a_problem_with_process_components_is_refused():
    pytest.importorskip("CoolProp")
    problem = PinchProblem("process_mvr.json")
    problem.components.add_process_mvr("Evaporator vapour", liquid_injection=False)

    with pytest.raises(ValueError, match="process components"):
        problem.with_periods({"a": 1.0, "b": 0.5})


def test_a_problem_given_without_options_takes_periods():
    streams = [
        {
            "zone": "Site",
            "name": "Hot",
            "t_supply": 200.0,
            "t_target": 100.0,
            "heat_flow": 150.0,
        },
        {
            "zone": "Site",
            "name": "Cold",
            "t_supply": 40.0,
            "t_target": 170.0,
            "heat_flow": 130.0,
        },
    ]
    problem = PinchProblem({"streams": streams, "utilities": []})

    periods = problem.with_periods({"a": 1.0, "b": 0.5})

    assert list(periods.period_ids) == ["a", "b"]


def test_a_stream_given_by_its_heat_capacity_flowrate_is_scaled():
    hot = {
        "zone": "Site",
        "name": "Hot",
        "t_supply": 200.0,
        "t_target": 100.0,
        "heat_capacity_flowrate": 1.5,
    }
    cold = {
        "zone": "Site",
        "name": "Cold",
        "t_supply": 40.0,
        "t_target": 170.0,
        "heat_flow": 130.0,
    }
    problem = PinchProblem({"streams": [hot, cold], "utilities": []})

    periods = problem.with_periods({"a": 1.0, "b": 0.5})

    stream = periods.to_problem_json()["streams"][0]
    assert stream["heat_flow"] is None
    assert stream["heat_capacity_flowrate"]["values"] == pytest.approx([1.5, 0.75])


@pytest.mark.parametrize(
    "thermal",
    [
        {
            "segments": [
                {"t_supply": 200.0, "t_target": 150.0, "heat_flow": 50.0},
                {"t_supply": 150.0, "t_target": 100.0, "heat_flow": 100.0},
            ]
        },
        {
            "profile": {
                "points": [
                    {"temperature": 200.0, "cumulative_heat": 0.0},
                    {"temperature": 100.0, "cumulative_heat": 150.0},
                ]
            }
        },
    ],
    ids=["segments", "profile"],
)
def test_a_segmented_or_profile_stream_is_refused(thermal):
    segmented = {"zone": "Site", "name": "Segmented", **thermal}
    cold = {
        "zone": "Site",
        "name": "Cold",
        "t_supply": 40.0,
        "t_target": 170.0,
        "heat_flow": 130.0,
    }
    problem = PinchProblem({"streams": [segmented, cold], "utilities": []})

    with pytest.raises(ValueError, match="'Segmented'"):
        problem.with_periods({"a": 1.0, "b": 0.5})


@pytest.mark.parametrize("key", ["heat_flow", "heat_capacity_flowrate"])
def test_a_one_period_quantity_given_as_values_is_scaled(key):
    # A one-period source may give a quantity as {"values": [x], "unit": u}.
    hot = {
        "zone": "Site",
        "name": "Hot",
        "t_supply": 200.0,
        "t_target": 100.0,
        key: {"values": [150.0 if key == "heat_flow" else 1.5], "unit": None},
    }
    cold = {
        "zone": "Site",
        "name": "Cold",
        "t_supply": 40.0,
        "t_target": 170.0,
        "heat_flow": 130.0,
    }
    problem = PinchProblem({"streams": [hot, cold], "utilities": []})

    periods = problem.with_periods({"a": 1.0, "b": 0.5})

    stream = periods.to_problem_json()["streams"][0]
    given = 150.0 if key == "heat_flow" else 1.5
    assert stream[key]["values"] == pytest.approx([given, 0.5 * given])
