"""Placement on a site tries each set of levels by the site's own target."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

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


def test_a_default_utility_stands_beyond_every_level():
    # With a multiplier of 6 the 45 degC of B is cooled from -15 degC down, 30 K
    # for the stream and 30 for the level. CU stood 50 K below the process, at
    # -5: it took 347 of the 613 kW that a level at -15 degC can serve.
    problem = PinchProblem(
        {
            "streams": [_stream("B", 90.0, 45.0, 1200.0)],
            "utilities": _three_processes().to_problem_json()["utilities"],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {"name": "B", "type": "Process Zone", "dt_cont_multiplier": 6.0}
                ],
            },
        },
        project_name="Site",
    )

    tried = _tried(problem, (8.01, -15.0), zone="B")

    assert tried.cold_fallback_duty == pytest.approx(0.0)
    assert tried.cold_duties == pytest.approx((586.67, 613.33), abs=0.5)


def test_the_given_utilities_do_not_move_the_default_ones():
    # The processes end at 205 degC, so HU stands at 255. The levels of a site
    # may be tried up to the steam it is given at 250 degC, but none needs to
    # be hotter than 175 to serve B, and HU went to 280 degC with them.
    problem = _three_processes()
    request = placement._build_problem_placement_request(
        problem,
        selected_zone=placement._resolve_placement_zone(problem, None),
        isothermal=2,
        sensible=None,
        period_ids=("0",),
    )

    _, context = placement.build_problem_placement_context(problem, request)

    (period,) = context.periods
    assert period.fallback_hot_target_temperature == pytest.approx(254.99)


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


def _region(sites: dict[str, list[dict]]) -> PinchProblem:
    """A region of ``sites``, each with a process zone for every zone its
    streams name."""
    streams = []
    for site, own in sites.items():
        for stream in own:
            streams.append(stream | {"zone": f"{site}/{stream['zone']}"})
    tree = {
        "name": "Site",
        "type": "Region",
        "children": [
            {
                "name": site,
                "type": "Site",
                "children": [
                    {"name": name, "type": "Process Zone"}
                    for name in dict.fromkeys(stream["zone"] for stream in own)
                ],
            }
            for site, own in sites.items()
        ],
    }
    utilities = _three_processes().to_problem_json()["utilities"]
    return PinchProblem(
        {"streams": streams, "utilities": utilities, "zone_tree": tree},
        project_name="Site",
    )


def test_a_region_tries_its_levels_by_what_its_sites_buy_and_raise():
    # The processes of a site meet through its levels only. With levels at 240
    # and 40 degC A1's 1,000 kW cannot reach A2 at 100, so the region buys
    # heat for A2 and B1; the search passed A1's heat straight to A2. At 200
    # and 118 SA lets its own steam down to A2, so it is not there for SB.
    problem = _region(
        {
            "SA": [
                _stream("A1", 230.0, 215.0, 1000.0),
                _stream("A2", 60.0, 100.0, 1000.0),
            ],
            "SB": [
                _stream("B1", 150.0, 185.0, 1000.0),
                _stream("B2", 150.0, 135.0, 1000.0),
            ],
        }
    )

    apart, together = (_tried(problem, at) for at in ((240.0, 40.0), (200.0, 118.0)))

    assert apart.hot_duties == pytest.approx((2000.0, 0.0))
    assert apart.cold_duties == pytest.approx((0.0, 2000.0))
    assert together.hot_duties == pytest.approx((1000.0, 0.0))
    assert together.cold_duties == pytest.approx((0.0, 1000.0))


def test_levels_on_a_region_are_tried_by_the_regions_own_target(monkeypatch):
    # Also where each site is one process: only the target of a region says
    # whether its sites share heat, so no trial may pool them by itself.
    problem = _region(
        {
            "SA": [_stream("A1", 230.0, 215.0, 1000.0)],
            "SB": [_stream("B1", 150.0, 185.0, 1000.0)],
        }
    )
    ran = []
    target = placement.indirect_heat_integration_service

    def spy(zone, *args, **kwargs):
        ran.append(zone.name)
        return target(zone, *args, **kwargs)

    monkeypatch.setattr(placement, "indirect_heat_integration_service", spy)

    _tried(problem, (200.0, 118.0))

    assert ran == ["Site"]


def test_a_regions_curve_draws_what_the_processes_of_its_sites_need():
    # The curve checks each trial against the second law. The region's target
    # draws what its sites buy, 1,000 kW at 240 degC here, so nearly every
    # trial seemed to break it. A2 needs that heat from 60 to 100 degC, served
    # from 70 to 110.
    problem = _region(
        {
            "SA": [
                _stream("A1", 230.0, 215.0, 1000.0),
                _stream("A2", 60.0, 100.0, 1000.0),
            ],
            "SB": [_stream("B1", 80.0, 60.0, 500.0)],
        }
    )

    curve = _tried(problem, (240.0, 40.0)).target_snapshot

    drawn = dict(zip(curve.real_temperatures, curve.real_cold_composite, strict=True))
    assert drawn.get(110.0, 0.0) - drawn.get(70.0, 0.0) == pytest.approx(1000.0)


def test_a_regions_levels_may_sit_where_a_site_that_serves_itself_needs_them():
    # SA's processes meet through the given main at 200 degC and buy nothing,
    # so SA does not show in the region's own target: that held the levels to
    # SB's, at most 105 degC. A2's 170 degC needs a level from 180 up.
    source = _region(
        {
            "SA": [
                _stream("A1", 230.0, 215.0, 1000.0),
                _stream("A2", 150.0, 170.0, 1000.0),
            ],
            "SB": [
                _stream("B1", 40.0, 80.0, 500.0),
                _stream("B2", 60.0, 50.0, 100.0),
            ],
        }
    ).to_problem_json()
    source["utilities"] += [
        _utility("Main", "Both", 200.0, 199.5, 30.0),
        _utility("Low", "Hot", 100.0, 99.5, 10.0),
    ]
    problem = PinchProblem(source, project_name="Site")
    request = placement._build_problem_placement_request(
        problem,
        selected_zone=problem.master_zone,
        isothermal=2,
        sensible=None,
        period_ids=("0",),
    )

    _, context = placement.build_problem_placement_context(problem, request)

    assert context.periods[0].coordinate_bounds[0].bounds.upper >= 180.01


@pytest.mark.parametrize(
    ("processes", "options", "limit"),
    [(2, None, 1000), (2, {"evaluation_limit": 5000}, 5000), (1, None, 1000)],
)
def test_a_region_of_sites_searches_with_a_smaller_budget(processes, options, limit):
    # A trial there runs the target of every site, about 0.1 s against 0.005.
    own = [_stream("A1", 190.0, 80.0, 2200.0), _stream("A2", 70.0, 165.0, 1900.0)]
    problem = _region({"SA": own[:processes], "SB": own[1:]})

    request = placement._build_problem_placement_request(
        problem,
        selected_zone=problem.master_zone,
        isothermal=2,
        sensible=None,
        period_ids=("0",),
        options=options,
    )

    assert request.options.evaluation_limit == limit


def _with_only_these_levels_tried(monkeypatch, supplies) -> None:
    """Stub the search: placement tries isothermal levels at ``supplies``."""
    from OpenPinch.analysis.utility_placement import service

    build = service.build_utility_placement_model
    monkeypatch.setattr(
        service,
        "build_utility_placement_model",
        lambda *args: build(*args).model_copy(update={"initial_points": (supplies,)}),
    )
    search = partial(
        service.optimise_utility_placement,
        runner=lambda *_, **__: SimpleNamespace(candidates=()),
    )
    monkeypatch.setattr(placement, "optimise_utility_placement", search)


@pytest.mark.parametrize("top", ["Region", "Community", "Site"])
def test_a_zone_of_sites_is_placed_at_its_own_targets_duties(monkeypatch, top):
    # The ordinary target of these sites is 4,050 kW hot and 2,900 kW cold.
    # Placement searched, then raised "Final utility allocation differs from
    # the winning placement."
    source = _region(
        {
            "SA": [
                _stream("A1", 190.0, 80.0, 2200.0),
                _stream("A1", 40.0, 90.0, 500.0),
                _stream("A2", 70.0, 165.0, 1900.0),
                _stream("A2", 95.0, 50.0, 450.0),
            ],
            "SB": [
                _stream("B1", 170.0, 60.0, 1100.0),
                _stream("B1", 50.0, 100.0, 400.0),
                _stream("B2", 60.0, 200.0, 2800.0),
                _stream("B2", 120.0, 50.0, 700.0),
            ],
        }
    ).to_problem_json()
    source["zone_tree"]["type"] = top
    _with_only_these_levels_tried(monkeypatch, (240.0, 20.0))

    placed = PinchProblem(source, project_name="Site").target.utility_placement(
        isothermal=2, options={"candidate_limit": 1}
    )

    target = placed.target.indirect_heat_integration()
    assert target.hot_utility_target == pytest.approx(4050.0)
    assert target.cold_utility_target == pytest.approx(2900.0)


@pytest.mark.parametrize("zone", [None, "P"], ids=["site", "process"])
def test_heat_beyond_a_levels_limit_goes_to_one_default_cooler(monkeypatch, zone):
    # P gives 900 kW at 95 to 35 degC. The level at 45 degC takes 600 of them
    # and the one at 25 its limit of 150; CU, 50 K below the process, takes the
    # rest. The rule that a chiller does not take over from a limited cooler
    # held CU too, so preparing the case added a second default cooler, CU_1 at
    # 25 degC, which no trial on a site knew of: the placed site raised "Final
    # utility allocation differs from the winning placement."
    problem = PinchProblem(
        {
            "streams": [_stream("P", 95.0, 35.0, 900.0)],
            "utilities": [
                _utility("Steam", "Hot", 250.0, 249.0, 30.0),
                _utility("Water", "Cold", 15.0, 20.0, 2.0),
            ],
        },
        project_name="Site",
    )
    _with_only_these_levels_tried(monkeypatch, (45.0, 25.0))

    placed = problem.target.utility_placement(
        isothermal=2,
        zone=zone,
        maximum_duties={"cold_iso_2": 150.0},
        options={"candidate_limit": 1},
    )

    (period,) = placed.utility_placement_result.best.period_results
    assert {
        level.template_key.name: level.allocated_duty.value
        for level in period.cold_levels
    } == pytest.approx({"cold_iso_1": 600.0, "cold_iso_2": 150.0, "CU": 150.0}, abs=0.5)
