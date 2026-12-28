"""Hot oil and other sloping mains on a site, an aggregate and a region.

Hot oil heats over its whole range, so which main each process uses decides
what the site must buy (review of 0.14.0, site-1 to site-5 and gliding-2).
Every bill here is worked by hand.
"""

from __future__ import annotations

import warnings

import pytest

from OpenPinch import PinchProblem
from OpenPinch.domain.enums import ProblemTableLabel, TargetType


def _stream(zone, name, supply, target, heat):
    ends = {"t_supply": supply, "t_target": target}
    return {"zone": zone, "name": name, "heat_flow": heat, "dt_cont": 0.0} | ends


def _utility(name, kind, supply, target, price, **fields):
    ends = {"t_supply": supply, "t_target": target}
    rest = {"dt_cont": 0.0, "htc": 1.0} | fields
    return {"name": name, "type": kind, "price": price} | ends | rest


def _targeted(streams, utilities, **case) -> PinchProblem:
    problem = PinchProblem(
        {"streams": streams, "utilities": utilities} | case, project_name="Works"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        problem.target.all_heat_integration()
    return problem


def _bill_and_duties(target):
    duties = {
        utility.name: round(float(utility.heat_flow), 2)
        for side in (target.hot_utilities, target.cold_utilities)
        for utility in side
        if float(utility.heat_flow) > 0.0
    }
    return round(float(target.utility_cost), 3), duties


_STEAM = _utility("HPS", "Hot", 250.0, 249.9, 60.0)
_WATER = _utility("CW", "Cold", 20.0, 20.1, 5.0)


@pytest.mark.parametrize("price", [25.0, 50.0])
def test_no_oil_is_bought_for_what_is_booked_on_the_default_heater(price):
    # Oil gives a twelfth of its heat below 130 degC, where A has no use for
    # it, so A takes the 100 kW of steam there is and the default for 400 kW.
    # The default's 205 degC is made up: oil bought to serve it there came to
    # 1,371 kW, most of it into the water, and 80.91 $/h at 50 $/MWh.
    site = _targeted(
        [
            _stream("A", "C1", 130.0, 200.0, 500.0),
            _stream("B", "H1", 80.0, 50.0, 300.0),
        ],
        [
            _STEAM | {"maximum_heat_flow": 100.0},
            _utility("Oil", "Hot", 240.0, 120.0, price),
            _WATER,
        ],
    ).master_zone

    assert _bill_and_duties(site.targets[TargetType.II.value]) == (
        47.5,
        {"HPS": 100.0, "HU": 400.0, "CW": 300.0},
    )


def test_steam_too_cold_for_a_process_is_not_bought_for_it_by_the_site():
    # Steam at 250 degC with an approach of 40 K cannot heat A to 220 degC, so
    # A is left with the default. Its made-up 225 degC is below the steam's own
    # 250, where the site took the steam for it: 500 kW, and 86.00 $/h.
    site = _targeted(
        [
            _stream("A", "C1", 215.0, 220.0, 500.0),
            _stream("B", "C2", 100.0, 110.0, 2000.0),
        ],
        [
            _STEAM | {"dt_cont": 40.0},
            _utility("LPS", "Hot", 130.0, 129.9, 28.0),
            _WATER,
        ],
    ).master_zone

    assert _bill_and_duties(site.targets[TargetType.II.value]) == (
        106.0,
        {"LPS": 2000.0, "HU": 500.0},
    )


def test_an_aggregate_shares_a_limit_on_steam_and_still_heats_with_oil():
    # Each zone needs 500 kW above 130 degC, so 550 kW of oil, whose tail takes
    # up all but 100 of its 150 kW at 100 to 110. Sharing the 100 kW of LP
    # steam they take 50 more kW of oil each. The aggregate cost 74.00 $/h: it
    # took each zone by temperature, where oil has no use for its tail.
    zones = [
        stream
        for zone in ("A", "B")
        for stream in (
            _stream(zone, f"{zone}1", 130.0, 200.0, 500.0),
            _stream(zone, f"{zone}2", 100.0, 110.0, 150.0),
        )
    ]
    site = _targeted(
        zones,
        [
            _STEAM,
            _utility("Oil", "Hot", 240.0, 120.0, 25.0),
            _utility("LPS", "Both", 130.0, 129.9, 20.0, maximum_heat_flow=100.0),
            _WATER,
        ],
    ).master_zone

    aggregate = site.targets[TargetType.SA.value]
    assert _bill_and_duties(aggregate) == (32.0, {"Oil": 1200.0, "LPS": 100.0})


def test_no_chiller_takes_over_from_water_that_zones_share_in_an_aggregate():
    # Together the zones have 1,000 kW for water limited to 600. The rest goes
    # to the default cooler, not to the brine, which no zone needs.
    site = _targeted(
        [
            _stream("A", "H1", 80.0, 50.0, 500.0),
            _stream("B", "H2", 80.0, 50.0, 500.0),
        ],
        [
            _utility("CW", "Cold", 20.0, 28.0, 5.0, maximum_heat_flow=600.0),
            _utility("Brine", "Cold", -5.0, -4.9, 20.0),
        ],
    ).master_zone

    _bill, duties = _bill_and_duties(site.targets[TargetType.SA.value])
    assert duties == {"CW": 600.0, "CU": 400.0}


def test_a_region_with_oil_takes_its_sites_as_they_stand():
    # S1 buys 545.45 kW of oil, whose tail leaves 4.55 kW for LP steam, and S2
    # sends 200 kW of that steam out: 14.73 $/h together. The region saves the
    # 4.55 kW. It paid 30.75 $/h, as it gave the oil's tail to S2's steam and
    # then found no use for oil.
    sites = [
        {
            "name": site,
            "type": "Site",
            "children": [{"name": zone, "type": "Process Zone"}],
        }
        for site, zone in (("S1", "A"), ("S2", "B"))
    ]
    region = _targeted(
        [
            _stream("S1/A", "C1", 130.0, 200.0, 500.0),
            _stream("S1/A", "C2", 100.0, 110.0, 50.0),
            _stream("S2/B", "H1", 200.0, 150.0, 200.0),
        ],
        [
            _STEAM,
            _utility("Oil", "Hot", 240.0, 120.0, 25.0),
            _utility("LPS", "Both", 130.0, 129.9, 20.0),
            _WATER,
        ],
        zone_tree={"name": "Works", "type": "Region", "children": sites},
    ).master_zone

    row = region.targets[TargetType.II.value]
    assert _bill_and_duties(row) == (14.614, {"Oil": 545.45, "LPS": 195.45})


def test_processes_beside_a_site_share_the_water_that_one_site_may_have():
    # The site and the two processes beside it have 900 kW for water each. One
    # site may have 1,000 kW: S1 uses its 900, and B and C share the other
    # limit, so 800 kW are left for air. The region took 2,700 kW of water for
    # 8.10 $/h: B and C each had the limit for itself.
    process = {"type": "Process Zone"}
    region = _targeted(
        [
            _stream("S1/A", "H1", 80.0, 50.0, 900.0),
            _stream("B", "H2", 80.0, 50.0, 900.0),
            _stream("C", "H3", 80.0, 50.0, 900.0),
        ],
        [
            _utility("CW", "Cold", 20.0, 20.1, 3.0, maximum_heat_flow=1000.0),
            _utility("Air", "Cold", 30.0, 30.1, 9.0),
        ],
        zone_tree={
            "name": "Works",
            "type": "Region",
            "children": [
                {"name": "S1", "type": "Site", "children": [process | {"name": "A"}]},
                process | {"name": "B"},
                process | {"name": "C"},
            ],
        },
    ).master_zone

    row = region.targets[TargetType.II.value]
    assert _bill_and_duties(row) == (12.9, {"CW": 1900.0, "Air": 800.0})


def test_a_site_does_not_spend_more_to_spare_the_default_heater():
    # The oil's tail can take the place of 83.33 kW of hot water, and so spare
    # 20.83 kW of the default at 100 $/MWh for 104.17 kW more LP steam at 60:
    # 163.50 $/h, where the zones apart pay 161.00.
    site = _targeted(
        [
            _stream("A", "C1", 50.0, 150.0, 2500.0),
            _stream("B", "C2", 150.0, 200.0, 500.0),
            _stream("B", "C3", 50.0, 150.0, 2000.0),
        ],
        [
            _utility("HPS", "Hot", 250.0, 249.9, 40.0, maximum_heat_flow=500.0),
            _utility("Oil", "Hot", 250.0, 100.0, 40.0, maximum_heat_flow=1000.0),
            _utility("LPS", "Hot", 130.0, 129.9, 60.0, dt_cont=5.0),
            _utility("HW", "Hot", 120.0, 50.0, 20.0),
            _WATER,
        ],
    ).master_zone

    bill, _duties = _bill_and_duties(site.targets[TargetType.II.value])
    assert bill == 161.0


def test_a_site_that_a_programme_saves_nothing_keeps_the_duties_of_its_fill():
    # Hot water slopes at the pulp mill, but the steam bought cheapest first is
    # already the least there: a programme made 0.0002 $/h of rounding, and
    # moved the boiler's 2,456.84338 kW of LP steam to 2,456.83941.
    mill = PinchProblem("pulp_mill.json", project_name="Site")
    mill.target.all_heat_integration()

    row = mill.master_zone.subzones["Recovery Boiler"].targets[TargetType.II.value]
    (steam,) = (u for u in row.hot_utilities if u.name == "LPS")
    assert float(steam.heat_flow) == pytest.approx(2456.84338, abs=1e-4)


def _row_of_a_site_with_an_oil_tail():
    """A needs 700 kW above 130 degC, eleven twelfths of 763.64 kW of oil. The
    tail heats 63.64 of its 100 kW at 100 to 110 degC and B's steam the other
    36.36, which leaves 163.64 of B's 200 kW."""
    site = _targeted(
        [
            _stream("A", "C1", 130.0, 200.0, 700.0),
            _stream("A", "C2", 100.0, 110.0, 100.0),
            _stream("B", "H1", 200.0, 150.0, 200.0),
        ],
        [
            _STEAM,
            _utility("Oil", "Hot", 240.0, 120.0, 25.0),
            _utility("LPS", "Both", 130.0, 129.9, 28.0),
            _WATER,
        ],
    ).master_zone
    return site.targets[TargetType.II.value]


def test_the_row_of_a_site_with_oil_adds_up_to_the_utilities_on_it():
    # The row gave the 700, 100 and 100 kW of a site whose steam could replace
    # the oil's tail.
    row = _row_of_a_site_with_an_oil_tail()

    assert _bill_and_duties(row)[1] == {"Oil": 763.64, "LPS": 163.64}
    assert float(row.hot_utility_target) == pytest.approx(763.636, abs=1e-3)
    assert float(row.cold_utility_target) == pytest.approx(163.636, abs=1e-3)
    assert float(row.heat_recovery_target) == pytest.approx(36.364, abs=1e-3)


def test_the_curve_of_a_site_with_oil_ends_on_its_row():
    # The oil's tail crosses the pinch, so the site's grand composite curve
    # stands that much off the axis there, and the pinch stays where it is.
    row = _row_of_a_site_with_an_oil_tail()

    curve = row.pt[ProblemTableLabel.H_NET_UT]
    assert (curve[0], curve[-1]) == pytest.approx((763.636, 163.636), abs=1e-3)
    assert (row.hot_pinch, row.cold_pinch) == pytest.approx((130.0, 130.0), abs=0.2)
