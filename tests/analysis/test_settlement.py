"""The site programme on arrays alone (``OpenPinch/analysis/settlement.py``)."""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.settlement import (
    Demand,
    Main,
    least_cost,
    least_site_cost,
    net_heat,
)

_NOTHING = Demand(np.zeros((1, 1)), np.zeros(1), 0.0)
_WATER = Main([(20.1, 20.0, 1.0)], 5.0, np.inf)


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
