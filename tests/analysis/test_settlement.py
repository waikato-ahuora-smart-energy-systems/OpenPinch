"""The site programme on arrays alone (``OpenPinch/analysis/settlement.py``)."""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.settlement import (
    Demand,
    Main,
    Side,
    cheapest_first,
    given_on_the_pinch_side,
    least_cost,
    least_site_cost,
    net_heat,
)

_NOTHING = Demand(np.zeros((1, 1)), np.zeros(1), 0.0)
_WATER = Main([(20.1, 20.0, 1.0)], 5.0, np.inf)


def test_each_utility_in_turn_takes_the_most_that_fits():
    # 800 of 1,600 kW are wanted below 100 degC, where the low steam gives its
    # heat. It comes first, up to its limit, and the high steam serves the rest.
    share_below = np.array([[0.0], [1.0]])
    process = Demand(share_below, np.array([800.0]), 1600.0)

    alone = cheapest_first(process, [1, 0], [np.inf, np.inf])
    limited = cheapest_first(process, [1, 0], [np.inf, 500.0])

    assert alone == pytest.approx([800.0, 800.0])
    assert limited == pytest.approx([1100.0, 500.0])


def test_a_sides_utility_serves_no_more_than_is_wanted_below_its_level():
    # The demand rises evenly from none at 100 degC to 100 kW at 200, with no
    # row at the low steam's 150: half of it lies below, the rest above.
    pieces = [((150.0, 149.9, 1.0),), ((250.0, 249.9, 1.0),)]
    no_limits, no_chillers = np.full(2, np.inf), np.zeros(2, dtype=bool)
    side = Side(True, pieces, [0, 1], no_limits, no_chillers, None)

    duties = side.duties(np.array([200.0, 100.0]), np.array([100.0, 0.0]))

    assert duties == pytest.approx([50.0, 50.0])


@pytest.mark.parametrize("is_hot", [True, False])
def test_a_utility_at_one_temperature_gives_all_its_heat_beyond_it(is_hot):
    # Steam, or outside air, given at exactly one temperature: 25 degC.
    given = given_on_the_pinch_side(
        np.array([35.0, 25.0, 15.0]), ((25.0, 25.0, 1.0),), is_hot, 1.0
    )

    assert given == pytest.approx([1.0, 0.0, 0.0] if is_hot else [0.0, 0.0, 1.0])


def test_a_side_gives_up_some_of_its_cheapest_utility_for_a_sloping_one():
    # Steam at 105 degC is the cheapest and could serve all of the 150 kW wanted
    # below 130, but oil gives a twelfth of its heat there: each kW of steam less
    # makes room for 12 of oil at 25 $/MWh in place of high steam at 60.
    pieces = [((105.0, 104.9, 1.0),), ((240.0, 120.0, 1.0),), ((260.0, 259.9, 1.0),)]
    no_limits, no_chillers = np.full(3, np.inf), np.zeros(3, dtype=bool)
    costs = np.array([20.0, 25.0, 60.0])
    side = Side(True, pieces, [0, 1, 2], no_limits, no_chillers, costs)
    temperatures = np.array([240.0, 130.0, 105.0, 100.0])

    duties = side.duties(temperatures, np.array([650.0, 150.0, 150.0, 0.0]))

    # oil / 12 + steam = 150 and oil + steam = 650
    assert duties == pytest.approx([1150.0 / 11.0, 6000.0 / 11.0, 0.0], abs=1e-6)


def test_no_programme_is_solved_where_the_plain_order_must_cost_the_least(monkeypatch):
    # Oil that cools from 120 to 80 degC gives half its heat above 100, where
    # 200 kW are wanted: 400 kW, all it could give with nothing beside it. The
    # one steam gives the rest, so no other order costs less. A search asks
    # this of thousands of candidates.
    def solved(*_args):
        raise AssertionError("a programme was solved")

    monkeypatch.setattr("OpenPinch.analysis.settlement.least_cost", solved)
    side = Side(
        is_hot=True,
        pieces=[((120.0, 80.0, 1.0),), ((160.0, 159.9, 1.0),)],
        order=[0, 1],
        limits=np.full(2, np.inf),
        chillers=np.zeros(2, dtype=bool),
        costs=np.array([10.0, 50.0]),
    )

    duties = side.duties([150.0, 100.0, 60.0], [1000.0, 200.0, 0.0])

    assert duties == pytest.approx([400.0, 600.0])


def test_a_chiller_leaves_a_limited_coolers_rest_to_the_default():
    # 85 kW are wanted above 15 degC and 10 below 5. Water takes 40 at its
    # limit. Brine, at 30, takes the 15 that no water could, and not a share of
    # the 40 that water without a limit would have taken.
    water, brine = ((20.0, 25.0, 1.0),), ((-5.0, 0.0, 1.0),)
    default = ((-300.0, -299.9, 1.0),)
    limits, chillers = np.array([40.0, 30.0, np.inf]), np.array([False, True, False])
    side = Side(False, [water, brine, default], [0, 1, 2], limits, chillers, None)
    temperatures = np.array([100.0, 15.0, 5.0])

    duties = side.duties(temperatures, np.array([0.0, 85.0, 95.0]))

    assert duties == pytest.approx([40.0, 15.0, 40.0])


def test_processes_that_exchange_no_heat_share_a_limit_at_the_least_cost():
    # Each process wants 650 kW, 150 of them below 130 degC, where the steam
    # gives all of its heat, the oil a twelfth and the hot steam none.
    share_below = np.array([[0.0], [1.0 / 12.0], [1.0]])
    process = Demand(share_below, np.array([150.0]), 650.0)

    duties = least_cost([process, process], [60.0, 25.0, 20.0], [np.inf, np.inf, 100.0])

    assert duties == pytest.approx([0.0, 1200.0, 100.0], abs=1e-6)


def test_steam_is_not_bought_to_be_sold_at_an_outlet_that_pays_more():
    # One process raises 500 kW of steam and the other uses 300. The outlet pays
    # 45 $/MWh, more than the 20 that steam costs, and gets the 200 kW left. Up
    # to 300 kW more was within the heat that the processes use.
    steam = Main([(180.1, 180.0, 1.0)], 20.0, np.inf)
    outlet = Main([(80.0, 60.0, 1.0)], -45.0, np.inf)
    whole = np.array([[0.0]]), np.zeros(1)
    wants = Demand(*whole, 300.0), Demand(np.zeros((2, 1)), np.zeros(1), 0.0)
    gives = (
        Demand(*whole, 0.0),
        Demand(np.array([[0.0], [1.0]]), np.zeros(1), 500.0),
    )

    *_, (bought, sent_out) = least_site_cost([wants, gives], [steam], [steam, outlet])

    assert bought == pytest.approx([0.0], abs=1e-5)
    assert sent_out == pytest.approx([0.0, 200.0], abs=1e-5)


def test_raised_steam_serves_a_use_from_the_nearest_level():
    # The use at 100 degC takes the steam at 120 and leaves that at 200 for an
    # outlet at 150, which the other could not reach.
    grid, wanted, offered = net_heat(
        uses=[(100.1, 100.0, 50.0)],
        raises=[(200.1, 200.0, 50.0), (120.1, 120.0, 50.0)],
    )

    assert not wanted.any()
    assert np.interp(-150.0, -grid, offered) == pytest.approx(50.0)


def test_the_site_buys_from_a_default_main_just_what_is_booked_on_it():
    # The process has no room for the tail of the oil and books its 500 kW on
    # the default heater, whose level is made up: cheap oil is hot enough for
    # it and must still not take it over.
    oil = Main([(240.0, 120.0, 1.0)], 10.0, np.inf)
    heater = Main([(205.1, 205.0, 1.0)], 100.0, np.inf, default=True)
    wanted = Demand(np.array([[1.0], [0.0]]), np.zeros(1), 500.0)

    *_, (bought, sent_out) = least_site_cost(
        [(wanted, _NOTHING)], [oil, heater], [_WATER]
    )

    assert bought == pytest.approx([0.0, 500.0], abs=1e-6)
    assert sent_out == pytest.approx([0.0], abs=1e-6)


def test_what_sites_buy_and_send_out_is_settled_as_it_stands():
    # One site buys 100 kW of steam and another sends 60 kW of it out: the
    # region buys the other 40. The first site's default heat stays its own.
    steam = Main([(130.1, 130.0, 1.0)], 20.0, np.inf)
    heater = Main([(205.1, 205.0, 1.0)], 100.0, np.inf, default=True)
    sites = [([100.0, 30.0], [0.0, 0.0]), ([0.0, 0.0], [60.0, 0.0])]

    ((bought, sent_out),) = least_site_cost(
        [], [steam, heater], [steam, _WATER], fixed=sites
    )

    assert bought == pytest.approx([40.0, 30.0], abs=1e-6)
    assert sent_out == pytest.approx([0.0, 0.0], abs=1e-6)


def test_the_site_buys_no_more_heat_than_its_processes_use():
    # Half the oil's heat is above the steam's level: 1,000 kW of it would do
    # for the process's 500 kW of steam and cost less, with the rest sent into
    # the water. Its recovery would then be 500 kW below nothing.
    oil = Main([(240.0, 120.0, 1.0)], 10.0, np.inf)
    steam = Main([(180.1, 180.0, 1.0)], 60.0, np.inf)
    wanted = Demand(np.array([[1.0], [0.0]]), np.zeros(1), 500.0)

    *_, (bought, sent_out) = least_site_cost(
        [(wanted, _NOTHING)], [oil, steam], [_WATER]
    )

    assert bought == pytest.approx([0.0, 500.0], abs=1e-6)
    assert sent_out == pytest.approx([0.0], abs=1e-6)
