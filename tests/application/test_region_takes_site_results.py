"""A Region takes each child Site's Total Site result.

A Region, Community or outer Site built its indirect target from each child
Site's pooled Direct Integration target, as if the processes of a site could
exchange heat directly, so it reported less utility than one flat Total
Site over the same processes: 50 and 300 kW against 100 and 350 (review
finding 19, answer 9). Each child Site's own result now takes part, so a
Region reports no less than the flat site. A Process zone with sub-zones
stays directly integrated.
"""

from __future__ import annotations

import warnings

import pytest

from OpenPinch import PinchProblem
from OpenPinch.domain.enums import TargetType


def _quantity(value, unit):
    return {"value": value, "unit": unit}


def _stream(zone, name, supply, target, heat_flow):
    return {
        "zone": zone,
        "name": name,
        "t_supply": _quantity(supply, "degC"),
        "t_target": _quantity(target, "degC"),
        "heat_flow": _quantity(heat_flow, "kW"),
        "dt_cont": _quantity(5.0, "degC"),
        "htc": _quantity(1.0, "kW/m^2/degC"),
    }


def _utility(name, kind, supply, target):
    return {
        "name": name,
        "type": kind,
        "t_supply": _quantity(supply, "degC"),
        "t_target": _quantity(target, "degC"),
        "dt_cont": _quantity(0.0, "degC"),
        "price": _quantity(30.0, "$/MWh"),
        "htc": _quantity(1.0, "kW/m^2/degC"),
        "heat_flow": None,
    }


_UTILITIES = [
    _utility("HPS", "Hot", 250.0, 249.9),
    _utility("MPS", "Both", 150.0, 149.9),
    _utility("LPS", "Both", 110.0, 109.9),
    _utility("CW", "Cold", 20.0, 20.1),
]
# S1: A's 400 kW hot 140 to 125 C, B's 200 kW cold 120 to 140 C: pooled,
# 100 kW recovers directly; through utilities, none.
_SITES = {
    "S1": [("A", "H1", 140.0, 125.0, 400.0), ("B", "C1", 120.0, 140.0, 200.0)],
    "S2": [("C", "H2", 200.0, 160.0, 100.0), ("D", "C2", 60.0, 100.0, 50.0)],
}


def _utility_targets(target):
    return float(target.hot_utility_target), float(target.cold_utility_target)


def _region() -> PinchProblem:
    return PinchProblem(
        {
            "streams": [
                _stream(f"{site}/{zone}", name, a, b, q)
                for site, streams in _SITES.items()
                for zone, name, a, b, q in streams
            ],
            "utilities": _UTILITIES,
            "zone_tree": {
                "name": "Top",
                "type": "Region",
                "children": [
                    {
                        "name": site,
                        "type": "Site",
                        "children": [
                            {"name": zone, "type": "Process Zone"}
                            for zone, *_ in streams
                        ],
                    }
                    for site, streams in _SITES.items()
                ],
            },
        },
        project_name="Top",
    )


def test_a_region_reports_no_less_utility_than_one_flat_site():
    region = _region()
    flat = PinchProblem(
        {
            "streams": [
                _stream(zone, name, a, b, q)
                for streams in _SITES.values()
                for zone, name, a, b, q in streams
            ],
            "utilities": _UTILITIES,
        },
        project_name="Top",
    )
    region.target.all_heat_integration()
    flat.target.all_heat_integration()

    top = region.master_zone.targets[TargetType.II.value]
    one_site = flat.master_zone.targets[TargetType.II.value]

    # One flat site: C's 100 kW of MP steam heats B, which needs 200 kW of
    # it; A's 400 kW of LP steam meets D's 50 kW.
    assert _utility_targets(one_site) == pytest.approx((100.0, 350.0), abs=1e-3)
    # Each site's own result first: S1 needs 200 kW of MP steam and raises
    # 400 kW of LP steam it cannot use; S2 lets half its 100 kW of MP steam
    # down to its own LP need and has 50 kW over, which S1 takes. Never less
    # than the flat site.
    assert _utility_targets(top) == pytest.approx((150.0, 400.0), abs=1e-3)


def _priced(name, kind, supply, target, price, **limit):
    return _utility(name, kind, supply, target) | {
        "price": _quantity(price, "$/MWh"),
        **limit,
    }


def _two_sites_with_a_limit(kind="Region") -> PinchProblem:
    """Two sites that each buy 110 kW of LPS, limited to 130, and cool 45 kW."""
    return PinchProblem(
        {
            "streams": [
                _stream(f"{site}/{zone}", f"{name}{zone}", supply, target, heat)
                for site, zone in (("S1", "A"), ("S2", "B"))
                for name, supply, target, heat in (
                    ("C", 100.0, 140.0, 110.0),
                    ("H", 60.0, 40.0, 45.0),
                )
            ],
            "utilities": [
                _priced("HPS", "Hot", 250.0, 249.9, 40.0),
                _priced(
                    "LPS",
                    "Both",
                    150.0,
                    149.9,
                    25.0,
                    maximum_heat_flow=_quantity(130.0, "kW"),
                ),
                _priced("CW", "Cold", 20.0, 25.0, 5.0),
            ],
            "zone_tree": {
                "name": "Top",
                "type": kind,
                "children": [
                    {
                        "name": site,
                        "type": "Site",
                        "children": [{"name": zone, "type": "Process Zone"}],
                    }
                    for site, zone in (("S1", "A"), ("S2", "B"))
                ],
            },
        },
        project_name="Top",
    )


@pytest.mark.parametrize("kind", ["Region", "Community", "Site"])
def test_a_region_leaves_a_limit_to_each_of_its_sites(kind):
    # Row S2.2 (C-27), the user's answer of 2026-12-27: maximum_heat_flow is
    # the limit of one site. The region held it once more on the sites' sum,
    # 90 kW moved to HPS and 7.30 $/h, and warned that the zones share it.
    problem = _two_sites_with_a_limit(kind)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        problem.target.all_heat_integration()

    for row in (TargetType.SA.value, TargetType.II.value):
        target = problem.master_zone.targets[row]
        bought = {u.name: float(u.heat_flow[0]) for u in target.hot_utilities}
        assert bought == pytest.approx({"HPS": 0.0, "LPS": 220.0}, abs=1e-6)
        assert float(target.utility_cost) == pytest.approx(5.95)


def test_a_region_buys_what_each_site_may_have_and_not_a_third_share():
    # Each site needs 200 kW, 130 of it from the steam at 20 $/MWh. The region
    # has 260 kW of it: the limit is not there once more for the region, and by
    # temperature it would buy LP steam at 30 alone.
    source = _two_sites_with_a_limit().to_problem_json()
    for stream in source["streams"]:
        cools = stream["name"].startswith("H")
        ends = (60.0, 50.0, 20.0) if cools else (80.0, 120.0, 200.0)
        stream |= _stream(stream["zone"], stream["name"], *ends)
    limit = _quantity(130.0, "kW")
    source["utilities"] = [
        _priced("HPS", "Hot", 250.0, 249.9, 20.0, maximum_heat_flow=limit),
        _priced("LPS", "Hot", 145.0, 144.9, 30.0),
        _priced("CW", "Cold", 20.0, 25.0, 5.0),
    ]
    region = PinchProblem(source, project_name="Top")

    region.target.all_heat_integration()

    target = region.master_zone.targets[TargetType.II.value]
    bought = {u.name: float(u.heat_flow) for u in target.hot_utilities}
    assert bought == pytest.approx({"HPS": 260.0, "LPS": 140.0})
    assert float(target.utility_cost) == pytest.approx(9.6)


def test_the_focused_call_on_a_fresh_region_takes_each_sites_result():
    # indirect_heat_integration() prepares only each child's Direct target,
    # so with no child Site target the region fell back to the pooled
    # Direct result (raised by the review of #608).
    region = _region()

    top = region.target.indirect_heat_integration()

    assert _utility_targets(top) == pytest.approx((150.0, 400.0), abs=1e-3)


def test_each_period_of_a_shared_heat_pump_takes_that_periods_site_results():
    # A multiperiod utility heat pump refreshed only the Direct targets for
    # each period, so every period reused the child Sites' Total Site
    # targets from the one first built (raised by the review of #608).
    from OpenPinch.analysis.heat_pumps._multiperiod.preparation import (
        _compute_hpr_base_target_for_period,
    )
    from OpenPinch.application.targeting import _indirect_heat_integration

    def two_periods():
        source = _region().to_problem_json()
        for record in source["streams"]:
            duty = record["heat_flow"]["value"]
            record["heat_flow"] = {"values": [duty, 2.0 * duty], "unit": "kW"}
        source["options"] = {
            "PROBLEM_PERIOD_IDS": ["low", "high"],
            "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
        }
        return PinchProblem(source, project_name="Top")

    fresh = two_periods().target.indirect_heat_integration(period_id="high")
    root = two_periods()._require_prepared_root_zone()
    _indirect_heat_integration(root, {"period_id": "low", "period_idx": 0})

    high = _compute_hpr_base_target_for_period(
        zone=root,
        period_args={"period_id": "high", "period_idx": 1},
        is_direct=False,
    )

    assert _utility_targets(high) == pytest.approx(_utility_targets(fresh), abs=1e-3)
