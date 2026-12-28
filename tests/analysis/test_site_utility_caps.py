"""A site honours a utility's ``maximum_heat_flow``.

Two sink processes each drew 100 kW of LPS capped at 100 kW site-wide, so
the Total Site target reported LPS at 200 kW where the pooled direct
target gave 100 (review finding 18, G-SITE/t18_caps_debug.py).
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem


def _value(value, unit):
    return {"value": value, "unit": unit}


def _stream(zone, name, supply, target, heat_flow):
    return {
        "zone": zone,
        "name": name,
        "t_supply": _value(supply, "degC"),
        "t_target": _value(target, "degC"),
        "heat_flow": _value(heat_flow, "kW"),
        "dt_cont": _value(5.0, "degC"),
        "htc": _value(1.0, "kW/m^2/degC"),
    }


def _utility(name, kind, supply, target, price, **extra):
    return {
        "name": name,
        "type": kind,
        "t_supply": _value(supply, "degC"),
        "t_target": _value(target, "degC"),
        "dt_cont": _value(5.0, "degC"),
        "price": _value(price, "$/MWh"),
        "htc": _value(1.0, "kW/m^2/degC"),
        **extra,
    }


def _site():
    return PinchProblem(
        {
            "streams": [
                _stream("B1", "C1", 50, 90, 300),
                _stream("B2", "C2", 40, 95, 300),
            ],
            "utilities": [
                _utility("HPS", "Hot", 250, 249.9, 40.0),
                _utility("MPS", "Both", 150, 149.9, 30.0),
                _utility(
                    "LPS",
                    "Both",
                    110,
                    109.9,
                    25.0,
                    maximum_heat_flow=_value(100.0, "kW"),
                ),
                _utility("CW", "Cold", 20, 25, 5.0),
            ],
        },
        project_name="Site",
    )


def _duties(utilities):
    return {u.name: float(u.heat_flow[0]) for u in utilities}


def test_the_total_site_target_holds_a_capped_utility_to_its_cap():
    problem = _site()
    problem.target.all_heat_integration()
    site = problem.master_zone.targets["Indirect"]

    hot = _duties(site.hot_utilities)
    assert hot["LPS"] == pytest.approx(100.0)
    assert hot["MPS"] == pytest.approx(500.0)


def test_a_cooling_limit_no_process_can_reach_leaves_the_bill_as_it_is():
    # One process raises 500 kW of LPS, which is all the other needs, and
    # rejects 900 kW to cooling water: 4.50 $/h. With the water limited to
    # 10,000 kW, any heat but the water's was priced at the default cooler's
    # 100 $/MWh, so no steam was raised and the site paid 22.00 $/h (package
    # review of 0.13.0).
    problem = PinchProblem(
        {
            "streams": [
                _stream("Cooling", "H1", 180, 40, 1400),
                _stream("Heating", "C1", 60, 110, 500),
            ],
            "utilities": [
                _utility("HPS", "Hot", 250, 249.9, 40.0),
                _utility("LPS", "Both", 120, 119.9, 30.0),
                _utility(
                    "CW", "Cold", 15, 20, 5.0, maximum_heat_flow=_value(1.0e4, "kW")
                ),
            ],
        },
        project_name="Site",
    )
    problem.target.all_heat_integration()

    site = problem.master_zone.targets["Indirect"]
    assert float(site.utility_cost) == pytest.approx(4.5)


def test_overflow_beyond_the_hottest_utilitys_cap_goes_to_the_backup():
    # HPS (250 degC) is the only hot utility hot enough for streams to 230
    # degC, so a default HU is added as the backup, placed just above the
    # process and so colder than HPS. A temperature-only order put the
    # backup first and left HPS's overflow above its cap (raised by the
    # review of #623).
    problem = PinchProblem(
        {
            "streams": [
                _stream("B1", "C1", 200, 230, 150),
                _stream("B2", "C2", 200, 230, 150),
            ],
            "utilities": [
                _utility(
                    "HPS",
                    "Hot",
                    250,
                    249.9,
                    40.0,
                    maximum_heat_flow=_value(200.0, "kW"),
                ),
                _utility("CW", "Cold", 20, 25, 5.0),
            ],
        },
        project_name="Site",
    )
    problem.target.all_heat_integration()

    hot = _duties(problem.master_zone.targets["Indirect"].hot_utilities)
    assert hot["HPS"] == pytest.approx(200.0)
    assert sum(hot.values()) == pytest.approx(300.0)


def test_overflow_goes_only_to_a_utility_that_can_serve_its_temperatures():
    # A utility from 200 to 100 degC served demand up to 200 degC; one at 160
    # to 159 degC, though its mean temperature is higher, takes only the 60 kW
    # of its 100 kW overflow that is wanted below 160 (review of #623).
    from OpenPinch.analysis.targeting.indirect import _target_site_utilities
    from OpenPinch.domain.stream import Stream
    from OpenPinch.domain.stream_collection import StreamCollection

    sensible = Stream(
        name="Hot oil",
        supply_temperature=200.0,
        target_temperature=100.0,
        heat_flow=300.0,
        maximum_heat_flow=200.0,
        price=10.0,
        is_process_stream=False,
    )
    level = Stream(
        name="Steam",
        supply_temperature=160.0,
        target_temperature=159.0,
        heat_flow=0.0,
        price=20.0,
        is_process_stream=False,
    )
    utilities = StreamCollection()
    utilities.add(sensible)
    utilities.add(level)

    bought, _ = _target_site_utilities(utilities, StreamCollection(), by_price=True)

    assert [float(u.heat_flow) for u in bought] == pytest.approx([240.0, 60.0])


def test_overflow_goes_to_a_utility_with_the_same_profile():
    # Two levels at 150 to 149.9 degC, one capped: the other replaces it
    # exactly, but the rule wanted its lowest temperature at or above the
    # capped one's highest (raised by the review of #623).
    from OpenPinch.analysis.targeting.indirect import _target_site_utilities
    from OpenPinch.domain.stream import Stream
    from OpenPinch.domain.stream_collection import StreamCollection

    capped = Stream(
        name="MPS1",
        supply_temperature=150.0,
        target_temperature=149.9,
        heat_flow=200.0,
        maximum_heat_flow=100.0,
        price=10.0,
        is_process_stream=False,
    )
    twin = Stream(
        name="MPS2",
        supply_temperature=150.0,
        target_temperature=149.9,
        heat_flow=100.0,
        price=20.0,
        is_process_stream=False,
    )
    utilities = StreamCollection()
    utilities.add(capped)
    utilities.add(twin)

    bought, _ = _target_site_utilities(utilities, StreamCollection(), by_price=True)

    assert [float(u.heat_flow) for u in bought] == pytest.approx([100.0, 200.0])


def test_segmented_utilities_with_the_same_ends_are_not_twins():
    # Both run 300 to 200 to 100 degC, but one gives 90 % of its heat above
    # 200 degC and the other 10 %: of the 90 and 10 kW beyond the first's
    # limit, the second takes the lower 10 with a ninth of it above (raised
    # by the review of #623).
    from OpenPinch.analysis.targeting.indirect import _target_site_utilities
    from OpenPinch.domain.stream import Stream
    from OpenPinch.domain.stream_collection import StreamCollection
    from OpenPinch.domain.stream_segment import StreamSegment

    def oil(name, upper, lower, price, **extra):
        return Stream(
            name=name,
            segments=[
                StreamSegment(
                    supply_temperature=300.0,
                    target_temperature=200.0,
                    heat_flow=upper,
                    price=price,
                ),
                StreamSegment(
                    supply_temperature=200.0,
                    target_temperature=100.0,
                    heat_flow=lower,
                    price=price,
                ),
            ],
            is_process_stream=False,
            **extra,
        )

    utilities = StreamCollection()
    utilities.add(oil("Oil1", 180.0, 20.0, 10.0, maximum_heat_flow=100.0))
    idle = oil("Oil2", 10.0, 90.0, 20.0)
    idle._set_segmented_total_heat_flow_at_idx(0.0, idx=0)
    utilities.add(idle)

    bought, _ = _target_site_utilities(utilities, StreamCollection(), by_price=True)

    assert [float(u.heat_flow) for u in bought] == pytest.approx([1700 / 9, 100 / 9])


def test_an_idle_segmented_twin_takes_the_overflow():
    # A segmented utility set to no duty keeps its shares; reading them from
    # its zero segment duties rejected an identical twin (raised by the
    # review of #623).
    from OpenPinch.analysis.targeting.indirect import _target_site_utilities
    from OpenPinch.domain.stream import Stream
    from OpenPinch.domain.stream_collection import StreamCollection
    from OpenPinch.domain.stream_segment import StreamSegment

    def oil(name, price, **extra):
        return Stream(
            name=name,
            segments=[
                StreamSegment(
                    supply_temperature=300.0,
                    target_temperature=200.0,
                    heat_flow=90.0,
                    price=price,
                ),
                StreamSegment(
                    supply_temperature=200.0,
                    target_temperature=100.0,
                    heat_flow=10.0,
                    price=price,
                ),
            ],
            is_process_stream=False,
            **extra,
        )

    idle = oil("Oil2", price=20.0)
    idle._set_segmented_total_heat_flow_at_idx(0.0, idx=0)
    utilities = StreamCollection()
    limited = oil("Oil1", maximum_heat_flow=100.0, price=10.0)
    limited._set_segmented_total_heat_flow_at_idx(200.0, idx=0)
    utilities.add(limited)
    utilities.add(idle)

    bought, _ = _target_site_utilities(utilities, StreamCollection(), by_price=True)

    assert [float(u.heat_flow) for u in bought] == pytest.approx([100.0, 100.0])


def _capped_two_process_site():
    """P1 raises 85 kW of LPS; P2 needs 115 kW at LPS temperature. LPS is
    imported (Hot, capped at 10 kW) and raised (Cold, uncapped) under one
    name; HPS is uncapped (G-SITE/scripts/t09_capped_hot_level_total_site.py).
    """

    def stream(zone, name, supply, target, heat_flow):
        return {
            "zone": zone,
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": heat_flow,
            "dt_cont": 5.0,
            "htc": 1.0,
        }

    def utility(name, kind, supply, target, price, **extra):
        return {
            "name": name,
            "type": kind,
            "t_supply": supply,
            "t_target": target,
            "dt_cont": 0.0,
            "price": _value(price, "$/MWh"),
            "htc": 1.0,
            **extra,
        }

    return PinchProblem(
        {
            "streams": [
                stream("P1", "H1", 220.0, 160.0, 120.0),
                stream("P1", "C1", 80.0, 120.0, 40.0),
                stream("P1", "H3", 100.0, 40.0, 30.0),
                stream("P2", "C2", 100.0, 140.0, 120.0),
                stream("P2", "H2", 120.0, 40.0, 40.0),
                stream("P2", "C3", 30.0, 60.0, 15.0),
            ],
            "utilities": [
                utility("HPS", "Hot", 250.0, 249.9, 40.0),
                utility("LPS", "Hot", 150.0, 149.9, 25.0, maximum_heat_flow=10.0),
                utility("LPS", "Cold", 149.9, 150.0, 25.0),
                utility("CW", "Cold", 20.0, 25.0, 5.0),
            ],
        },
        project_name="capped site",
    )


def test_the_total_site_applies_a_cap_after_pooling_the_processes():
    # The user's answer 4 of 2026-12-17 (finding 5): maximum_heat_flow is a
    # site-wide limit. Each process's Direct target capped its own LPS
    # before the site cascade, so P2 bought 105 kW of HPS though P1's raised
    # LPS serves it: 105 kW of hot utility where 30 kW is enough (P1's 85
    # raised, 10 imported, 20 of HPS).
    problem = _capped_two_process_site()
    problem.target.all_heat_integration()
    site = problem.master_zone.targets["Indirect"]

    assert site.hot_utility_target == pytest.approx(30.0, abs=1e-6)
    hot = _duties(site.hot_utilities)
    assert hot["LPS"] == pytest.approx(10.0, abs=1e-6)
    assert hot["HPS"] == pytest.approx(20.0, abs=1e-6)


def test_a_site_takes_the_order_that_holds_its_caps():
    # Package review of 0.13.0 (V-70): cheapest first, both processes put all
    # their 600 kW on HPS (10 $/MWh). It is the hottest utility, so nothing
    # could take what is beyond its cap, and the site reported 600 kW of it
    # at 6.00 $/h. By temperature LPS can serve them all, 18.00 $/h; settled
    # as one, HPS gives its 100 kW and LPS the other 500, 16.00 $/h.
    problem = PinchProblem(
        {
            "streams": [
                _stream("B1", "C1", 50, 90, 300),
                _stream("B2", "C2", 40, 95, 300),
            ],
            "utilities": [
                _utility(
                    "HPS",
                    "Hot",
                    200,
                    199.9,
                    10.0,
                    maximum_heat_flow=_value(100.0, "kW"),
                ),
                _utility("LPS", "Hot", 150, 149.9, 30.0),
                _utility("CW", "Cold", 15, 20, 1.0),
            ],
        },
        project_name="Site",
    )
    problem.target.all_heat_integration()
    site = problem.master_zone.targets["Indirect"]

    assert _duties(site.hot_utilities)["HPS"] <= 100.0 + 1e-6
    assert float(site.utility_cost) == pytest.approx(16.0)


def test_a_site_costs_no_more_than_its_processes_apart():
    # The site reported 9.10 $/h where its processes apart cost 7.10. HPS at
    # 10 $/MWh is capped at 100 kW and LPS costs 30, so B1 alone takes 100 of
    # the one and 200 of the other (7.00), and B2's 100 kW go to CW (0.10).
    # B1 is the only user of heat, so the site can do the same. Pooled without
    # the cap B1 takes 300 kW of HPS, and by temperature 300 of LPS.
    problem = PinchProblem(
        {
            "streams": [
                _stream("B1", "C1", 50, 90, 300),
                _stream("B2", "H2", 60, 30, 100),
            ],
            "utilities": [
                _utility(
                    "HPS",
                    "Hot",
                    200,
                    199.9,
                    10.0,
                    maximum_heat_flow=_value(100.0, "kW"),
                ),
                _utility("LPS", "Hot", 150, 149.9, 30.0),
                _utility("CW", "Cold", 15, 20, 1.0),
            ],
        },
        project_name="Site",
    )
    problem.target.all_heat_integration()

    targets = problem.master_zone.targets
    assert float(targets["Subzone Aggregate"].utility_cost) == pytest.approx(7.1)
    assert float(targets["Indirect"].utility_cost) == pytest.approx(7.1)


def test_a_site_by_temperature_keeps_that_order_whatever_it_costs():
    # DIRECT_UTILITY_ORDER "temperature", as in a case utility placement
    # writes: the 500 kW of LPS one process raises serve the other, and of
    # the 900 kW left DH takes 500 at -40 $/MWh and CW 400 at 5. The site
    # took each process's own duties within LPS's cap instead, 400 kW more
    # to DH and 400 kW of HOT, because that costs -26 $/h.
    problem = PinchProblem(
        {
            "streams": [
                _stream("Gives", "H1", 180, 40, 1400),
                _stream("Takes", "C1", 60, 110, 500),
            ],
            "utilities": [
                _utility("HOT", "Hot", 250, 249, 20.0),
                _utility(
                    "LPS",
                    "Both",
                    120,
                    119.99,
                    30.0,
                    maximum_heat_flow=_value(100.0, "kW"),
                ),
                _utility("DH", "Cold", 70, 70.01, -40.0),
                _utility("CW", "Cold", 15, 20, 5.0),
            ],
            "options": {"DIRECT_UTILITY_ORDER": "temperature"},
        },
        project_name="Site",
    )
    problem.target.all_heat_integration()

    site = problem.master_zone.targets["Indirect"]
    assert float(site.utility_cost) == pytest.approx(-18.0, abs=0.02)


def test_the_subzone_aggregate_shares_a_cap():
    # Answer 4: aggregates share a site-wide cap. Each process drew its own
    # 100 kW of LPS, so the aggregate reported 200 kW under a 100 kW cap
    # (Low G-UTIL-7: 103.8 MW across pulp_mill's zones under a 20 MW cap).
    problem = _site()
    problem.target.all_heat_integration()
    aggregate = problem.master_zone.targets["Subzone Aggregate"]

    hot = _duties(aggregate.hot_utilities)
    assert hot["LPS"] == pytest.approx(100.0)
    assert hot["MPS"] == pytest.approx(500.0)


def test_the_subzone_aggregate_holds_a_cap_on_its_cheapest_cooling():
    # Package review of 0.13.0 (V-70, the aggregate's half). Cheapest first,
    # each process puts 100 kW on the river, 200 kW under a site-wide cap of
    # 100. The river is the coldest utility, so nothing could take what is
    # beyond the cap, and the aggregate reported all 200 kW at 1.20 $/h. The
    # tower can serve both processes, so the river keeps its 100 kW and the
    # tower takes the other 300 (100 kW x 1 + 300 kW x 5 $/MWh).
    problem = PinchProblem(
        {
            "streams": [
                _stream("A", "H1", 120, 60, 200),
                _stream("B", "H2", 130, 65, 200),
            ],
            "utilities": [
                _utility("HPS", "Hot", 200, 199.9, 30.0),
                _utility(
                    "River",
                    "Cold",
                    15,
                    20,
                    1.0,
                    maximum_heat_flow=_value(100.0, "kW"),
                ),
                _utility("Tower", "Cold", 25, 30, 5.0),
            ],
        },
        project_name="Site",
    )
    with pytest.warns(UserWarning, match=r"200 kW of River.*maximum_heat_flow of 100"):
        problem.target.all_heat_integration()
    aggregate = problem.master_zone.targets["Subzone Aggregate"]

    assert _duties(aggregate.cold_utilities)["River"] <= 100.0 + 1e-6
    assert float(aggregate.utility_cost) == pytest.approx(1.6)


def test_a_limit_two_zones_share_sends_the_rest_to_the_cheapest_supply():
    # Row S2.1: two zones need 110 kW each and LPS is limited to 130 kW. The
    # 90 kW beyond it went to the nearest hotter steam, MPS at 45 $/MWh, 6.65
    # $/h in both rows, though HPS is hotter still and costs 40.
    problem = PinchProblem(
        {
            "streams": [
                _stream("A", "C1", 100, 130, 110),
                _stream("B", "C2", 100, 130, 110),
            ],
            "utilities": [
                _utility("HPS", "Hot", 250, 249, 40.0),
                _utility("MPS", "Hot", 200, 199, 45.0),
                _utility(
                    "LPS",
                    "Hot",
                    150,
                    149,
                    20.0,
                    maximum_heat_flow=_value(130.0, "kW"),
                ),
                _utility("CW", "Cold", 20, 25, 3.0),
            ],
        },
        project_name="Site",
    )
    problem.target.all_heat_integration()

    for row in ("Indirect", "Subzone Aggregate"):
        target = problem.master_zone.targets[row]
        assert _duties(target.hot_utilities) == pytest.approx(
            {"HPS": 90.0, "MPS": 0.0, "LPS": 130.0}, abs=1e-6
        )
        assert float(target.utility_cost) == pytest.approx(6.2)


def test_a_cap_moves_the_subzone_aggregates_emissions_with_its_duty():
    # Both processes heat 300 kW with LPS at 0.10 kg/kWh, capped at 400 kW
    # for the site; the 200 kW beyond the cap go to HPS at 0.25. That is
    # 40 + 50 = 90 kg/h, 747 t/y over 8,300 h, and 10 + 8 = 18 $/h.
    problem = PinchProblem(
        {
            "streams": [
                _stream("B1", "C1", 50, 90, 300),
                _stream("B2", "C2", 40, 95, 300),
            ],
            "utilities": [
                _utility("HPS", "Hot", 250, 249.9, 40.0, emission_factor=0.25),
                _utility(
                    "LPS",
                    "Hot",
                    110,
                    109.9,
                    25.0,
                    emission_factor=0.10,
                    maximum_heat_flow=_value(400.0, "kW"),
                ),
                _utility("CW", "Cold", 20, 25, 5.0),
            ],
            "options": {"COSTING_ANNUAL_OP_TIME": 8300.0},
        },
        project_name="Site",
    )
    with pytest.warns(UserWarning, match=r"600 kW of LPS.*maximum_heat_flow of 400"):
        problem.target.all_heat_integration()
    aggregate = problem.master_zone.targets["Subzone Aggregate"]

    duties = _duties(aggregate.hot_utilities)
    assert (duties["HPS"], duties["LPS"]) == pytest.approx((200.0, 400.0))
    assert float(aggregate.utility_cost) == pytest.approx(18.0)
    assert aggregate.utility_emissions.to("t/y").value == pytest.approx(747.0)


def test_the_subzone_aggregate_of_sites_keeps_what_each_site_uses():
    # Package review of 0.13.0 (V-70, the aggregate's half). Sites S and T each
    # put 100 kW on an HPS capped at 100, which is the limit of one site (the
    # user, 2026-12-27). The community held them to 100 together, and once by
    # temperature, where T would heat C2 with 50 kW of the LPS that H1 raises:
    # it reported 550 kW of hot utility beside duties that add up to 500.
    problem = PinchProblem(
        {
            "streams": [
                _stream("Town/S/Sa", "C1", 130, 160, 300),
                _stream("Town/T/Ta", "C2", 110, 160, 250),
                _stream("Town/T/Tb", "H1", 180, 140, 1000),
            ],
            "utilities": [
                _utility(
                    "HPS",
                    "Hot",
                    250,
                    249.9,
                    10.0,
                    maximum_heat_flow=_value(100.0, "kW"),
                ),
                _utility("MPS", "Hot", 180, 179.9, 30.0),
                _utility("LPS", "Both", 130, 129.9, 50.0),
                _utility("Tower", "Cold", 15, 20, 1.0),
            ],
            "zone_tree": {
                "name": "Town",
                "type": "Community",
                "children": [
                    {
                        "name": "S",
                        "type": "Site",
                        "children": [{"name": "Sa", "type": "Process Zone"}],
                    },
                    {
                        "name": "T",
                        "type": "Site",
                        "children": [
                            {"name": "Ta", "type": "Process Zone"},
                            {"name": "Tb", "type": "Process Zone"},
                        ],
                    },
                ],
            },
        },
    )
    problem.target.all_heat_integration()
    aggregate = problem.master_zone.targets["Subzone Aggregate"]

    hot = _duties(aggregate.hot_utilities)
    assert sum(hot.values()) == pytest.approx(float(aggregate.hot_utility_target))
    assert hot["HPS"] == pytest.approx(200.0)


def test_a_cap_that_never_binds_leaves_an_assisted_site_as_it_is():
    # Codex review of #818: the site pooled each child's uncapped utilities,
    # rebuilt from the assisted curve without the assisted netting, so a
    # cap of 1,000 MW on basic_pinch's HU raised the site's HU from 3,150 to
    # 3,510 kW.
    import copy
    import json

    with open("OpenPinch/tutorials/sample_cases/basic_pinch.json") as f:
        data = json.load(f)
    for stream in data["streams"]:
        stream["zone"] = "A"
    other = copy.deepcopy(data["streams"][0]) | {"zone": "B", "name": "B1"}
    data["streams"].append(other)
    data["options"] = {"DIRECT_ASSISTED_HT_ENABLED": True}

    def site_hot_utility(source):
        problem = PinchProblem(source, project_name="assisted site")
        target = problem.target.total_site_heat_integration()
        return float(target.hot_utilities[0].heat_flow[0])

    capped = copy.deepcopy(data)
    capped["utilities"][0]["maximum_heat_flow"] = _value(1e6, "kW")

    assert site_hot_utility(capped) == pytest.approx(site_hot_utility(data))


def test_a_site_with_a_limit_ranks_its_utilities_with_their_carbon():
    # Package review of 0.13.0 (V-09): with a limit on any utility the site
    # layer targets each process again without it. That ranked utilities on
    # their price alone, though they are charged with their carbon: MPS costs
    # 70 $/MWh (30, and 0.4 kg/kWh at 100 $/t) and HPS 40.
    problem = PinchProblem(
        {
            "streams": [
                _stream("B1", "C1", 50, 90, 300),
                _stream("B2", "C2", 40, 95, 300),
            ],
            "utilities": [
                _utility("HPS", "Hot", 250, 249.9, 40.0),
                _utility("MPS", "Hot", 150, 149.9, 30.0, emission_factor=0.4),
                _utility(
                    "CW", "Cold", 20, 25, 5.0, maximum_heat_flow=_value(100.0, "kW")
                ),
            ],
            "options": {"COSTING_CARBON_PRICE": 100.0},
        },
        project_name="Site",
    )
    problem.target.all_heat_integration()

    hot = _duties(problem.master_zone.targets["Indirect"].hot_utilities)
    assert hot["HPS"] == pytest.approx(600.0)


def test_a_chiller_does_not_take_over_from_cooling_water_at_its_limit():
    # Row S2.1, the user's answer of 2026-12-27: 1,400 kW to cool, cooling
    # water limited to 700 kW. The rest goes to the other coolers and then to
    # the default utility; a brine the process does not need at its
    # temperature took 190 kW of it, buying refrigeration unasked, 14.98 $/h.
    problem = PinchProblem(
        {
            "streams": [_stream("A", "H", 180, 40, 1400)],
            "utilities": [
                _utility("HPS", "Hot", 250, 249, 40.0),
                _utility("LPS", "Both", 120, 119, 30.0),
                _utility(
                    "CW", "Cold", 15, 20, 5.0, maximum_heat_flow=_value(700.0, "kW")
                ),
                _utility("Brine", "Cold", -5, 0, 40.0),
            ],
        },
        project_name="Site",
    )
    problem.target.all_heat_integration()

    for row in ("Direct Integration", "Subzone Aggregate", "Indirect"):
        target = problem.master_zone.targets[row]
        duties = _duties(target.cold_utilities)
        assert (duties["CW"], duties["Brine"]) == pytest.approx((700.0, 0.0))
        assert float(target.utility_cost) == pytest.approx(73.5)


def test_the_default_cooler_is_not_held_back_as_a_chiller():
    # Air is too warm for the 40 degC heat and the water has room for 400 kW,
    # so the default CU takes 600. It starts below ambient, as the 12 degC heat
    # wants, and was held as a chiller to the 0 kW it has beside water without
    # a limit: 600 kW stayed unmet, at 14.96 $/h.
    problem = PinchProblem(
        {
            "streams": [
                _stream("A", "H1", 40, 39, 1000),
                _stream("A", "H2", 12, 11.9, 200),
            ],
            "utilities": [
                _utility("Air", "Cold", 25, 60, 3.0),
                _utility(
                    "CW", "Cold", 20, 25, 5.0, maximum_heat_flow=_value(400.0, "kW")
                ),
                _utility("CHW", "Cold", 0, 1, 60.0),
            ],
        },
        project_name="Site",
    )

    target = problem.target.direct_heat_integration()

    duties = _duties(target.cold_utilities)
    assert (duties["CW"], duties["CU"], duties["CHW"]) == pytest.approx(
        (400.0, 600.0, 200.0)
    )


def test_the_default_cooler_is_warned_of_beside_the_chiller_it_stands_in_for():
    # As above: the warning says why the brine does not serve the 190 kW and
    # what it would cost, its work and the heat and work it rejects at the
    # cooling price of 100 $/MWh: 40 + 100 x (1 + 40 / 100).
    problem = PinchProblem(
        {
            "streams": [_stream("A", "H", 180, 40, 1400)],
            "utilities": [
                _utility("HPS", "Hot", 250, 249, 40.0),
                _utility("LPS", "Both", 120, 119, 30.0),
                _utility(
                    "CW", "Cold", 15, 20, 5.0, maximum_heat_flow=_value(700.0, "kW")
                ),
                _utility("Brine", "Cold", -5, 0, 40.0),
            ],
            "options": {"COSTING_HPR_ELE_PRICE": 100.0},
        },
        project_name="Site",
    )

    with pytest.warns(
        UserWarning,
        match=r"CU carries 190 kW at 100 \$/MWh.*CW is at its maximum_heat_flow, "
        r"700 kW; Brine is refrigeration at 180 \$/MWh, which does not take over "
        r"from a cooler at its limit in a target \(a network design may\)",
    ):
        problem.target.direct_heat_integration()


def test_an_assisted_site_with_a_limit_nets_in_the_order_with_carbon():
    # As above for the netting of assisted heat transfer: HPS costs 130
    # $/MWh with its carbon and LPS 60, so LPS serves the 1,300 kW it can
    # reach in Plant, and Other's 10. Netted against duties ranked without
    # carbon, Plant kept 400 of it.
    problem = PinchProblem(
        {
            "streams": [
                _stream("Plant", "H0", 260, 180, 1600),
                _stream("Plant", "C0", 100, 160, 1200),
                _stream("Plant", "C1", 250, 300, 1000),
                _stream("Plant", "C2", 30, 110, 1700),
                _stream("Other", "C3", 30, 60, 10),
            ],
            "utilities": [
                _utility("HPS", "Hot", 350, 349, 30.0, emission_factor=1.0),
                _utility("LPS", "Hot", 125, 124, 60.0),
                _utility("LPgen", "Cold", 145, 146, 0.0),
                _utility(
                    "CW", "Cold", 10, 15, 5.0, maximum_heat_flow=_value(1e6, "kW")
                ),
            ],
            "options": {
                "COSTING_CARBON_PRICE": 100.0,
                "DIRECT_ASSISTED_HT_ENABLED": True,
            },
        },
        project_name="Site",
    )
    problem.target.all_heat_integration()

    plant = problem.master_zone.subzones["Plant"].targets["Direct Integration"]
    hot = _duties(problem.master_zone.targets["Indirect"].hot_utilities)
    assert hot["LPS"] == pytest.approx(_duties(plant.hot_utilities)["LPS"] + 10.0)


def test_zones_that_together_exceed_a_cap_warn():
    # Answer 4: each zone's own target holds the cap as if alone, and says
    # so when the zones together use more than the site-wide limit.
    problem = _site()

    with pytest.warns(UserWarning, match=r"200 kW of LPS.*maximum_heat_flow of 100"):
        problem.target.all_heat_integration()
