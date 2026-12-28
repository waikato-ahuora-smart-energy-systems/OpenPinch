"""A level move's seed tells what the site has left to sell.

A seed drops the heaters and coolers at a stream's ends, so it records every
load of its network (``site_loads``), as a site seed does. Without them the
moved site's evolution sells heat that its own steam mains could use.
"""

from __future__ import annotations

from OpenPinch.application.workflows import site_level_moves as moves
from tests.analysis.heat_exchanger_networks.test_site_design import (
    CW,
    IP,
    LP,
    _raising_network,
)
from tests.application.test_site_heat_exchanger_network import _site


def test_a_level_move_seed_records_every_heater_and_cooler():
    seed = moves.move_seed(_site(), _raising_network())

    loads = seed.source_metadata.get("site_loads", [])
    assert {(load["utility"], load["periods"][0][1]) for load in loads} == {
        (IP, 20.0),
        (LP, 10.0),
        (CW, 4.0),
    }
