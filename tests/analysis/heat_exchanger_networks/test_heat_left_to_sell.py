"""What a site may sell to an outlet that pays more than steam costs.

A site buys no steam to sell its heat (the user, 2026-12-27): the heat its
processes give off first replaces bought heat wherever it is hot enough, and
only the rest earns the outlet's credit. Zone A cools 500 kW from 220 to
200 degC, hot enough for the main at 180, and zone B needs 1,000 kW at 150
to 160 degC and cools 50 kW from 100 degC. District heating pays 45 $/MWh.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.site.levels import (
    priced_by_site_balance,
    site_utility_system,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.application.problem import PinchProblem
from OpenPinch.domain.enums import HeatExchangerKind, StreamID
from OpenPinch.domain.heat_exchanger import HeatExchanger
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState


def _stream(zone, name, supply, target, heat):
    return {
        "zone": f"Site/{zone}",
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": heat,
        "dt_cont": 5.0,
        "htc": 1.0,
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": supply,
        "t_target": target,
        "price": price,
        "dt_cont": 5.0,
        "htc": 1.0,
    }


def _site(cooled_to=200.0, heated_to=160.0, more=(), **options) -> PinchProblem:
    return PinchProblem(
        {
            "streams": [
                _stream("A", "Ha", 220.0, cooled_to, 500.0),
                _stream("A", "Ca", 30.0, 40.0, 20.0),
                _stream("B", "Hb", 100.0, 90.0, 50.0),
                _stream("B", "Cb", 150.0, heated_to, 1000.0),
            ],
            "utilities": [
                _utility("MPS", "Both", 180.0, 179.9, 30.0),
                _utility("HPS", "Hot", 230.0, 229.9, 20.0),
                _utility("DH", "Cold", 60.0, 80.0, -45.0),
                _utility("CW", "Cold", 20.0, 25.0, 5.0),
                *more,
            ],
            "options": {"HENS_DT_CONT_MULTIPLIERS": [1.0], **options},
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {"name": zone, "type": "Process Zone"} for zone in ("A", "B")
                ],
            },
        },
        project_name="Site",
    )


def _load(kind, utility, stream, heat, enters, leaves):
    side = "Hot" if kind == "heater" else "Cold"
    return {
        "kind": kind,
        "utility": f"{side} Utility.{utility}",
        "stream": stream,
        "periods": [[0, heat, enters + 273.15, leaves + 273.15]],
    }


def _left(loads, *, processes=("A", "B"), approach=10.0, **options):
    """What the loads leave to sell to district heating, kW."""
    from OpenPinch.analysis.heat_exchanger_networks.site.sales import with_sale_limits

    arrays = problem_to_solver_arrays(_site(**options), approach)
    system = with_sale_limits(site_utility_system(arrays), loads, arrays, processes)
    capacity = system.levels.level("DH").credit_capacity
    return None if capacity is None else capacity[0]


HOT = _load("cooler", "DH", "A.Ha", 500.0, 220.0, 200.0)
WARM = _load("cooler", "DH", "B.Hb", 50.0, 100.0, 90.0)
STEAM = _load("heater", "HPS", "B.Cb", 1000.0, 150.0, 160.0)


def test_heat_on_cooling_water_serves_the_site_before_heat_that_is_sold():
    # Either cooler could raise the 200 kW of steam. The one on the water
    # does, so all on district heating is left over; with 100 kW on the
    # water, 100 of the outlet's 300 have to serve too.
    small = _load("heater", "HPS", "B.Cb", 200.0, 150.0, 160.0)
    sold = _load("cooler", "DH", "A.Ha", 300.0, 220.0, 208.0)

    for on_water, left in ((200.0, 300.0), (100.0, 200.0)):
        wasted = _load("cooler", "CW", "A.Ha", on_water, 208.0, 200.0)
        assert _left([sold, wasted, small]) == pytest.approx(left, abs=1e-3)
    # Heat below 190 degC raises no steam.
    assert _left([WARM, STEAM]) == pytest.approx(50.0, abs=1e-3)


def test_heat_serves_only_the_heaters_it_can_reach():
    # The main leaves its heaters at 179.9, so it can heat up to 169.9 degC:
    # 497.5 of the 1,000 kW from 150 to 190 degC, whatever else is on offer.
    above = _load("heater", "HPS", "B.Cb", 1000.0, 150.0, 190.0)
    more = _load("cooler", "DH", "A.Ha", 300.0, 220.0, 200.0)
    left = _left([HOT, more, above], heated_to=190.0)
    assert left == pytest.approx(302.5, abs=1e-3)
    # Of 500 kW from 220 to 120 degC the 150 above 190 raise steam.
    long = _load("cooler", "DH", "A.Ha", 500.0, 220.0, 120.0)
    left = _left([long, STEAM], cooled_to=120.0)
    assert left == pytest.approx(350.0, abs=1e-3)
    # Below 190 degC it can still heat A's own 20 kW at 30 to 40 degC, not B's.
    own = _load("heater", "HPS", "A.Ca", 20.0, 30.0, 40.0)
    mild = _load("cooler", "DH", "A.Ha", 500.0, 170.0, 120.0)
    left = _left([mild, own, STEAM], cooled_to=120.0)
    assert left == pytest.approx(480.0, abs=1e-3)
    assert _left([WARM, own]) == pytest.approx(50.0, abs=1e-3)


def test_heat_raised_on_one_level_serves_and_sells_on_a_lower_one():
    # Steam raised at 110 degC is let down to the 90 degC steam that the site
    # only buys, and what is left of it to the district heating.
    raised = _utility("WHB", "Cold", 110.0, 110.1, 5.0)
    bought = _utility("LPS", "Hot", 90.0, 89.9, 25.0)
    cooler = _load("cooler", "WHB", "A.Ha", 500.0, 140.0, 120.0)
    heater = _load("heater", "LPS", "A.Ca", 20.0, 30.0, 40.0)

    left = _left([cooler, heater], processes=(), cooled_to=120.0, more=(raised, bought))

    assert left == pytest.approx(480.0, abs=1e-3)


def test_streams_that_may_not_meet_do_not_serve_each_other():
    cold = _load("heater", "HPS", "A.Ca", 20.0, 30.0, 40.0)
    long = _load("cooler", "DH", "A.Ha", 500.0, 170.0, 120.0)

    left = _left([long, cold], cooled_to=120.0, HENS_FORBIDDEN_MATCHES=[["Ha", "Ca"]])

    assert left == pytest.approx(500.0, abs=1e-3)


def test_heat_does_not_serve_through_a_level_its_stream_may_not_meet():
    # All 500 kW could replace bought steam through the main, but the hot
    # stream may not raise it, or the cold stream may not be heated by it.
    for pair in (["Ha", "MPS"], ["MPS", "Cb"]):
        left = _left([HOT, STEAM], HENS_FORBIDDEN_MATCHES=[pair])
        assert left == pytest.approx(500.0, abs=1e-3), pair


def test_a_larger_multiplier_leaves_no_more_to_sell():
    # At 30 K the 220 to 200 degC would no longer raise the main at 180.
    assert _left([HOT, STEAM], approach=30.0) == pytest.approx(0.0, abs=1e-3)


def _network(loads) -> HeatExchangerNetwork:
    """The heaters and coolers of ``loads`` as the site's joined network."""
    units = []
    for load in loads:
        heater = load["kind"] == "heater"
        ((period, heat, enters, leaves),) = load["periods"]
        ends = [
            (load["utility"], StreamID.Utility),
            (load["stream"], StreamID.Process),
        ]
        source, sink = ends if heater else ends[::-1]
        side = "sink" if heater else "source"
        units.append(
            HeatExchanger(
                exchanger_id=f"{source[0]}->{sink[0]}",
                kind=HeatExchangerKind.HOT_UTILITY
                if heater
                else HeatExchangerKind.COLD_UTILITY,
                source_stream=source[0],
                sink_stream=sink[0],
                source_stream_role=source[1],
                sink_stream_role=sink[1],
                period_states=(
                    HeatExchangerPeriodState(
                        period_id=str(period),
                        period_idx=period,
                        duty=heat,
                        **{
                            f"{side}_inlet_temperature": enters,
                            f"{side}_outlet_temperature": leaves,
                        },
                    ),
                ),
            )
        )
    return HeatExchangerNetwork(
        exchangers=tuple(units),
        run_id="site-seed",
        method="site_pinch_design",
        capital_cost=1000.0,
        source_metadata={"site_processes": {"A": {}, "B": {}}},
    )


def test_a_joined_network_is_paid_for_the_heat_it_has_left_over():
    # It puts 550 kW on district heating and buys 1,000 kW of steam, 500 of
    # which A's heat could have raised.
    arrays = problem_to_solver_arrays(_site(), 10.0)
    system = site_utility_system(arrays)

    priced = priced_by_site_balance(_network([HOT, WARM, STEAM]), system, arrays)

    outlet = priced.source_metadata["site_utility_balance"].level("DH")
    assert (outlet.dump, outlet.unsold) == pytest.approx((550.0, 500.0), abs=1e-3)
    bought = 1000.0 * system.levels.level("HPS").import_price[0]
    earned = 50.0 * system.levels.level("DH").dump_price[0]
    assert priced.utility_cost == pytest.approx(bought + earned, abs=1.0)


def test_only_the_heat_that_is_sold_avoids_emissions():
    from OpenPinch.analysis.heat_exchanger_networks.reporting.emissions import (
        NetworkEmissions,
    )

    # District heating replaces 0.2 kg/kWh of a boiler's; 50 of the 550 kW
    # are sold, so over 1,000 h they avoid 10 t/y, not 110.
    arrays = problem_to_solver_arrays(_site(), 10.0)
    priced = priced_by_site_balance(
        _network([HOT, WARM, STEAM]), site_utility_system(arrays), arrays
    )

    emissions = NetworkEmissions(
        emission_factors={"Cold Utility.DH": (-0.2,)}, annual_op_time=1000.0
    )

    assert emissions.of(priced) == pytest.approx(-10.0, abs=1e-3)
