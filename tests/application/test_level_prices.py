"""A placed level costs what the given utility that can serve it costs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.application.workflows.utility_placement import (
    _source_utility,
    _utility_sources,
)
from OpenPinch.contracts.utility_placement import QuantityValue


def _given(name, side, supply, target, price, **fields) -> dict:
    prices = {"values": price} if isinstance(price, list) else {"value": price}
    return {
        "name": name,
        "type": side,
        "t_supply": {"value": supply, "unit": "degC"},
        "t_target": {"value": target, "unit": "degC"},
        "price": {**prices, "unit": "$/MWh"},
        **fields,
    }


def _cost(utilities, side, supply, target, *, name="iso_1", options=None) -> dict:
    """The cost fields of a placed level on a case with ``utilities``."""
    streams = [
        {
            "zone": "Unit",
            "name": stream,
            "t_supply": {"value": start, "unit": "degC"},
            "t_target": {"value": end, "unit": "degC"},
            "heat_flow": {"value": 100.0, "unit": "kW"},
        }
        for stream, start, end in (("H", 90.0, 40.0), ("C", 100.0, 120.0))
    ]
    problem = PinchProblem(
        {"streams": streams, "utilities": utilities, "options": options or {}},
        project_name="Site",
    )
    zone = problem.master_zone
    sources = _utility_sources(problem, zone, problem.to_problem_json()["utilities"])
    level = SimpleNamespace(
        template_key=SimpleNamespace(name=name),
        supply_temperature=QuantityValue(value=supply, unit="degC"),
        target_temperature=QuantityValue(value=target, unit="degC"),
        allocated_duty=QuantityValue(value=100.0, unit="kW"),
        is_fallback=False,
    )
    return _source_utility(sources[side], level, side, zone.config).given


_WATER = _given("Water", "Cold", 15.0, 20.0, 2.0)
_MAINS = [
    _given("HP", "Hot", 250.0, 249.0, 40.0),
    _given("LP", "Hot", 150.0, 149.0, 20.0),
    _WATER,
]


def test_a_level_hotter_than_every_main_costs_what_the_hottest_costs():
    # Nothing given can supply 260 degC, so the price is a guess and says so.
    with pytest.warns(UserWarning, match="iso_1.*260.*HP"):
        cost = _cost(_MAINS, "Hot", 260.0, 259.99)

    assert cost["price"]["value"] == 40.0


def test_a_main_serves_a_level_at_its_own_supply():
    # Steam given from 150 to 149 degC condenses at 150. A level that heats to
    # 140 degC stands there, but for what its own 0.01 K and the search leave,
    # and took the price of the steam at 250 without a word.
    cost = _cost(_MAINS, "Hot", 150.008, 149.998)

    assert cost["price"]["value"] == 20.0


def test_a_few_hundredths_of_a_kelvin_do_not_change_the_price():
    # A search stops that far beyond the main that a level belongs on, and the
    # level took the price of the next one.
    cost = _cost(_MAINS, "Hot", 150.06, 150.05)

    assert cost["price"]["value"] == 20.0


def test_a_level_heated_by_an_export_main_pays_for_its_steam():
    # Steam that could be sold at 15 $/MWh costs that much to use. The level
    # took the credit of -15 as given, and was paid for the heat it bought.
    export = _given("MP", "Both", 180.0, 179.0, -15.0, emission_factor=-0.2)

    cost = _cost([*_MAINS, export], "Hot", 170.0, 169.99)

    assert cost["price"]["value"] == 15.0
    assert cost["emission_factor"] == 0.2


def test_the_prices_of_a_utilitys_segments_reach_the_level_it_serves():
    # Hot oil priced on its two segments has no price of its own, so the level
    # was written with none and cost COSTING_UTILITY_PRICE, 100 $/MWh.
    oil = {
        "name": "Oil",
        "type": "Hot",
        "segments": [
            {
                "t_supply": {"value": supply, "unit": "degC"},
                "t_target": {"value": target, "unit": "degC"},
                "heat_flow": {"value": 50.0, "unit": "kW"},
                "price": {"value": price, "unit": "$/MWh"},
            }
            for supply, target, price in ((290.0, 240.0, 26.0), (240.0, 190.0, 24.0))
        ],
    }

    cost = _cost([_MAINS[0], oil, _WATER], "Hot", 180.0, 179.99)

    assert cost["price"]["value"] == pytest.approx(25.0)


def test_a_main_with_a_limit_sets_no_price():
    # 100 kW of the cheap steam cannot feed all that the level may draw.
    limit = {"value": 100.0, "unit": "kW"}
    limited = _given("MP", "Hot", 200.0, 199.0, 10.0, maximum_heat_flow=limit)

    cost = _cost([*_MAINS, limited], "Hot", 190.0, 189.99)

    assert cost["price"]["value"] == 40.0


def test_a_limited_main_of_both_sides_prices_the_level_placed_for_it():
    # Counts left out, the level placed for LP's heating is named "LP (hot)".
    # LP was not known by that name, so its level took the price of HP.
    limit = {"value": 5000.0, "unit": "kW"}
    both = _given("LP", "Both", 160.0, 159.0, 20.0, maximum_heat_flow=limit)

    cost = _cost([_MAINS[0], both, _WATER], "Hot", 120.0, 119.99, name="LP (hot)")

    assert cost["price"]["value"] == 20.0


def test_a_level_keeps_the_film_coefficient_of_the_both_main_it_is_placed_for():
    # The level "LP (hot)" at 220 degC lies nearer to HP than to LP.
    htc = {"value": 5.0, "unit": "kW/m^2/delta_degC"}
    both = _given("LP", "Both", 160.0, 159.0, 20.0, htc=htc)

    taken = _cost([_MAINS[0], both, _WATER], "Hot", 220.0, 219.99, name="LP (hot)")

    assert taken["htc"] == htc


def test_a_level_costs_what_the_cheapest_main_costs_in_each_period():
    # The cheaper main of two hot enough ones changes with the period.
    mains = [
        _given("HP", "Hot", 250.0, 249.0, [40.0, 15.0]),
        _given("LP", "Hot", 150.0, 149.0, [20.0, 30.0]),
        _WATER,
    ]

    periods = {"PROBLEM_PERIOD_IDS": ["summer", "winter"]}

    cost = _cost(mains, "Hot", 140.0, 139.99, options=periods)

    assert cost["price"] == {"values": [20.0, 15.0], "unit": "$/MWh"}


def test_an_ambient_cooler_serves_any_level_warmer_than_its_supply():
    # The water may leave cooler than its 25 degC when more of it is used, so
    # a level at 20 degC needs no chilled water.
    water = _given("Water", "Cold", 15.0, 25.0, 2.0)
    chilled = _given("Chilled", "Cold", 5.0, 10.0, 30.0)

    cost = _cost([*_MAINS[:2], water, chilled], "Cold", 20.0, 20.01)

    assert cost["price"]["value"] == 2.0


def test_the_hottest_steam_costs_what_the_turbines_inlet_steam_costs():
    # The placed case makes its power from its hottest steam. At the 20 $/MWh
    # of the steam let down for it, that steam would earn power it never made.
    cogeneration = {"POWER_TURBINE_WORK_ENABLED": True, "POWER_ELE_PRICE": 100.0}

    cost = _cost(_MAINS, "Hot", 140.0, 139.99, options=cogeneration)

    assert cost["price"]["value"] == 40.0
