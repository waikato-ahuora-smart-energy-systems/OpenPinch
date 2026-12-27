"""Templates inferred from a case's own utilities (review finding 22).

Inferred templates placed the levels by name rather than temperature, took
their bounds at a Site from where the existing utilities sat rather than
from the process, and counted a utility as isothermal only at a span of
0.01 K or less, while the sample cases give steam 0.1 or 1 K.
"""

from __future__ import annotations

import OpenPinch.application.workflows.utility_placement as placement_application
from OpenPinch import PinchProblem
from OpenPinch.contracts.utility_placement import (
    DecisionField,
    UtilityLevelKind,
    UtilityPlacementBaseTarget,
    UtilitySide,
)
from tests.application.test_utility_placement import (
    _problem_with_utilities,
    _tiny_options,
)


def _inferred_request(utilities):
    problem = _problem_with_utilities(utilities)
    return placement_application._build_problem_placement_request(
        problem,
        selected_zone=placement_application._resolve_placement_zone(problem, None),
        isothermal=None,
        sensible=None,
        period_ids=("0",),
        options=_tiny_options(),
    )


def test_steam_given_a_small_span_is_an_isothermal_level() -> None:
    request = _inferred_request(
        [
            {"name": "HPS", "type": "Hot", "t_supply": 250.0, "t_target": 249.0},
            {"name": "LPS", "type": "Hot", "t_supply": 150.0, "t_target": 149.9},
            {"name": "CW", "type": "Cold", "t_supply": 20.0, "t_target": 20.1},
            {"name": "ChW", "type": "Cold", "t_supply": 5.0, "t_target": 6.0},
        ]
    )

    assert {
        template.name: template.kind
        for template in request.hot_templates + request.cold_templates
    } == {
        "HPS": UtilityLevelKind.ISOTHERMAL,
        "LPS": UtilityLevelKind.ISOTHERMAL,
        "CW": UtilityLevelKind.ISOTHERMAL,
        "ChW": UtilityLevelKind.ISOTHERMAL,
    }


def test_inferred_levels_are_ranked_by_temperature_not_name() -> None:
    # Hot supplies descend and cold supplies ascend in template order, so the
    # order fixes which named level (and so which price) sits hottest.
    request = _inferred_request(
        [
            {"name": "VHPS", "type": "Hot", "t_supply": 300.0},
            {"name": "HPS", "type": "Hot", "t_supply": 250.0},
            {"name": "MPS", "type": "Hot", "t_supply": 200.0},
            {"name": "LPS", "type": "Hot", "t_supply": 150.0},
            {"name": "Cooling", "type": "Cold", "t_supply": 20.0},
            {"name": "Ice", "type": "Cold", "t_supply": 0.0},
        ]
    )

    assert [template.name for template in request.hot_templates] == [
        "VHPS",
        "HPS",
        "MPS",
        "LPS",
    ]
    assert [template.name for template in request.cold_templates][:2] == [
        "Ice",
        "Cooling",
    ]


def test_a_level_without_a_utility_behind_it_takes_the_cases_film_coefficient():
    """It was written with 1.0 kW/m2/K whatever THERMAL_HTC says, and a placed
    case's area came out 18 % low."""
    source = PinchProblem("basic_pinch.json").to_problem_json()
    source["utilities"] = []
    source["options"] = dict(source.get("options") or {}) | {"THERMAL_HTC": 0.4}

    placed = PinchProblem(source).target.utility_placement(
        isothermal=2, options=_tiny_options()
    )

    utilities = (*placed.hot_utilities, *placed.cold_utilities)
    assert {float(u.heat_transfer_coefficient.value) for u in utilities} == {0.4}


def test_site_bounds_come_from_the_process_not_the_existing_levels() -> None:
    # basic_pinch's process needs cooling from 140 down to 90 degC (shifted).
    # At a Site the residual profile is the existing utilities' own picture,
    # cooling only at CW 20 and ChW 5 degC, so the cold levels were held to
    # 19.96-20.01 degC and could not move into the process.
    source = PinchProblem("basic_pinch.json").to_problem_json()
    source["utilities"] = [
        {"name": "VHPS", "type": "Hot", "t_supply": 300.0},
        {"name": "HPS", "type": "Hot", "t_supply": 250.0},
        {"name": "MPS", "type": "Hot", "t_supply": 200.0},
        {"name": "LPS", "type": "Hot", "t_supply": 150.0},
        {"name": "CW", "type": "Cold", "t_supply": 20.0},
        {"name": "ChW", "type": "Cold", "t_supply": 5.0},
    ]
    problem = PinchProblem(source)
    zone = placement_application._resolve_placement_zone(problem, None)
    request = placement_application._build_problem_placement_request(
        problem, selected_zone=zone, isothermal=None, sensible=None, period_ids=None
    )

    _, context = placement_application.build_problem_placement_context(problem, request)

    bounds = {
        bound.coordinate.template_key: bound.bounds
        for bound in context.periods[0].coordinate_bounds
        if bound.coordinate.field is DecisionField.SUPPLY_TEMPERATURE
    }
    cold = [
        interval for key, interval in bounds.items() if key.side is UtilitySide.COLD
    ]
    assert context.scope is UtilityPlacementBaseTarget.TOTAL_SITE
    assert all(interval.lower < 91.0 and interval.upper > 139.0 for interval in cold)
