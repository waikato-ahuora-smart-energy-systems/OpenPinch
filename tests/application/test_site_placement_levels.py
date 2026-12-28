"""Placement on a site tries each set of levels by the site's own target."""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.utility_placement.codec import (
    build_utility_placement_model,
    decode_placement,
)
from OpenPinch.application.workflows import utility_placement as placement


def _value(value, unit="degC"):
    return {"value": value, "unit": unit}


def _stream(zone, supply, target, duty):
    return {
        "zone": zone,
        "name": f"{zone} {supply:g}",
        "t_supply": _value(supply),
        "t_target": _value(target),
        "heat_flow": _value(duty, "kW"),
        "dt_cont": _value(5.0, "delta_degC"),
    }


def _utility(name, side, supply, target, price, approach=5.0):
    return {
        "name": name,
        "type": side,
        "t_supply": _value(supply),
        "t_target": _value(target),
        "dt_cont": _value(approach, "delta_degC"),
        "price": _value(price, "$/MWh"),
    }


def _three_processes() -> PinchProblem:
    """A gives 1,000 kW at 205 to 195 degC, B takes 400 kW at 160 to 165 and C
    1,500 kW at 80 to 100."""
    return PinchProblem(
        {
            "streams": [
                _stream("A", 205.0, 195.0, 1000.0),
                _stream("B", 160.0, 165.0, 400.0),
                _stream("C", 80.0, 100.0, 1500.0),
            ],
            "utilities": [
                _utility("Steam", "Hot", 250.0, 249.0, 30.0),
                _utility("Water", "Cold", 15.0, 20.0, 2.0),
            ],
        },
        project_name="Site",
    )


def _tried(problem, supplies, maximum_duties=None, zone=None):
    """The duties that the search gives isothermal levels at ``supplies``."""
    request = placement._build_problem_placement_request(
        problem,
        selected_zone=placement._resolve_placement_zone(problem, zone),
        isothermal=len(supplies),
        sensible=None,
        period_ids=("0",),
        maximum_duties=maximum_duties,
    )
    blueprints, context = placement.build_problem_placement_context(problem, request)
    request = request.model_copy(
        update={"base_target": context.scope, "period_ids": ("0",)}
    )
    model = build_utility_placement_model(request, blueprints, context.envelope)
    adapter = placement._ExactTargetReplayAdapter(
        source=problem.to_problem_json(),
        project_name="Site",
        request=request,
        problem_type=PinchProblem,
    )
    return adapter.allocate(context.periods[0], decode_placement(model, supplies))


def test_steam_raised_on_a_hot_level_is_let_down_to_a_colder_one():
    # A raises 1,000 kW at 185 degC, B takes 400 of it and the other 600 kW go
    # down to the 1,500 that C needs at 110. The site target buys 900 kW there;
    # the search left the 600 kW on both sides and called the levels infeasible.
    tried = _tried(_three_processes(), (185.0, 110.0))

    assert tried.hot_duties == pytest.approx((0.0, 900.0))
    assert tried.cold_duties == pytest.approx((0.0, 0.0))
    assert tried.required_hot_duty == pytest.approx(900.0)


def test_the_limit_of_a_tried_level_holds_for_the_site_not_for_each_process():
    # D takes 500 kW at 80 to 100 degC and E gives 100 kW at 130 to 125. E's
    # heat goes to D through the level at 110, which then gives the other 400
    # kW, within its limit. The search held the limit on D alone, before E's
    # heat was counted, and bought 100 kW at 140 degC.
    problem = PinchProblem(
        {
            "streams": [
                _stream("D", 80.0, 100.0, 500.0),
                _stream("E", 130.0, 125.0, 100.0),
            ],
            "utilities": _three_processes().to_problem_json()["utilities"],
        },
        project_name="Site",
    )

    tried = _tried(problem, (140.0, 110.0), maximum_duties={"hot_iso_2": 400.0})

    assert tried.hot_duties == pytest.approx((0.0, 400.0))


def _with_b_counted_twice() -> PinchProblem:
    """The three processes, with a dt_cont multiplier of 2 on B."""
    source = _three_processes().to_problem_json()
    for stream in source["streams"]:
        stream["zone"] = stream["name"][0]
    source["zone_tree"] = {
        "name": "Site",
        "type": "Site",
        "children": [
            {"name": name, "type": "Process Zone", "dt_cont_multiplier": multiplier}
            for name, multiplier in (("A", 1.0), ("B", 2.0), ("C", 1.0))
        ],
    }
    return PinchProblem(source, project_name="Site")


def test_a_tried_level_is_shifted_by_each_processs_own_multiplier():
    # B's 165 degC is met from 185 degC up, 10 K for the stream and 10 K for
    # the level. A level at 180 serves A's 1,000 kW but not B, whose 400 kW the
    # fallback gives; C takes A's heat at 110 degC and buys the other 500 kW.
    tried = _tried(_with_b_counted_twice(), (180.0, 110.0))

    assert tried.hot_fallback_duty == pytest.approx(400.0)
    assert tried.hot_duties == pytest.approx((0.0, 500.0))


def test_a_sites_curve_draws_each_process_with_its_own_multiplier():
    # The curve checks each trial against the second law. The site's target
    # draws B's 400 kW from 180 to 185 degC, where a level may serve it; the
    # trials drew it 5 K colder.
    tried = _tried(_with_b_counted_twice(), (186.0, 110.0))

    curve = tried.target_snapshot
    drawn = dict(zip(curve.real_temperatures, curve.real_cold_composite, strict=True))
    assert drawn[185.0] - drawn[180.0] == pytest.approx(400.0)


def test_a_level_tried_on_a_process_is_shifted_by_its_own_multiplier():
    # The site's multiplier of 1 put B's 165 degC within reach of 180 degC.
    tried = _tried(_with_b_counted_twice(), (180.0, 110.0), zone="B")

    assert tried.hot_fallback_duty == pytest.approx(400.0)


@pytest.mark.parametrize("zone", [None, "B"], ids=["site", "process"])
def test_a_level_may_sit_where_the_most_demanding_process_needs_it(zone):
    # The given steam reaches B's 165 degC at 176, with no approach of its own.
    # A placed level, whose approach counts twice there, needs 185 degC.
    source = _with_b_counted_twice().to_problem_json()
    source["utilities"][0] = _utility("Steam", "Hot", 176.0, 175.5, 30.0, approach=0.0)
    for stream in source["streams"]:
        stream["zone"] = stream["name"][0]
    problem = PinchProblem(source, project_name="Site")
    request = placement._build_problem_placement_request(
        problem,
        selected_zone=placement._resolve_placement_zone(problem, zone),
        isothermal=2,
        sensible=None,
        period_ids=("0",),
    )

    _, context = placement.build_problem_placement_context(problem, request)

    assert context.periods[0].coordinate_bounds[0].bounds.upper >= 185.01
