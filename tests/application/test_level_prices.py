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


def test_a_main_with_a_limit_sets_no_price():
    # 100 kW of the cheap steam cannot feed all that the level may draw.
    limit = {"value": 100.0, "unit": "kW"}
    limited = _given("MP", "Hot", 200.0, 199.0, 10.0, maximum_heat_flow=limit)

    cost = _cost([*_MAINS, limited], "Hot", 190.0, 189.99)

    assert cost["price"]["value"] == 40.0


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
