"""What a placed level costs: the price of a given utility that can serve it.

Steam is let down for free but never raised to a hotter level, so a placed
level costs what the cheapest given utility that is hot enough for it costs
(for cooling: cold enough), in each period.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import NamedTuple

from ...analysis.power.steam_price import (
    SteamMain,
    given_steam_main,
    turbine_inlet_steam,
)
from ...domain.configuration import Configuration
from ...domain.stream import Stream
from ...domain.value_resolution import get_scalar_value
from .._problem.input.utilities import (
    _at,
    _capped,
    ambient_coolers,
    input_price,
)

# A utility within this span (K) gives its heat at one temperature, as steam
# does (``analysis/power/steam_price.py:given_steam_main``).
_STEAM_SPAN = 1.0
_ROUNDING = 1e-6
# How far (K) a utility may fall short of a level: what the level's own span
# and the search leave of the place where it belongs.
_NEAR = 0.1


class GivenUtility(NamedTuple):
    """A utility of the case: as prepared, and as its input gives it."""

    prepared: Stream
    given: dict


def level_cost(
    utilities: list[GivenUtility],
    name: str,
    side: str,
    supply: float,
    target: float,
    config: Configuration,
    others: Iterable[tuple[float, float]] = (),
    *,
    warn: bool = True,
) -> dict:
    """The ``price`` and ``emission_factor`` input fields of a placed level: in
    each period those of its ``serving_utility``. An emission factor is one
    number, so where that utility changes it is the highest of theirs.

    With ``POWER_TURBINE_WORK_ENABLED`` the case takes its turbine steam from
    its hottest level that a turbine can feed (``others`` holds the ends of its
    other hot levels). That one costs no less than the steam that enters the
    turbine of the given case, or its power would be made for nothing."""
    turbine = config.power.turbine_work_enabled and side == "Hot"
    enters = turbine and _is_turbine_inlet((supply, target), others, config)
    serving = []
    for n in range(max(1, len(config.problem.period_ids))):
        utility = serving_utility(
            utilities, name, side, supply, target, n, config, warn=warn
        )
        inlet = _turbine_inlet(utilities, n, config) if enters else None
        serving.append(
            utility
            if inlet is None
            else max(utility, inlet, key=lambda one: _cost(one, n, config))
        )
    # As prepared, not as given: the heating side of an export costs what the
    # export earns, and a price given on the segments is on the whole.
    prices = [
        _at(input_price(utility.prepared), "$/MWh", n)
        for n, utility in enumerate(serving)
    ]
    same = all(price == prices[0] for price in prices)
    return {
        "price": {
            **({"value": prices[0]} if same else {"values": prices}),
            "unit": "$/MWh",
        },
        "emission_factor": max(float(u.prepared.emission_factor) for u in serving),
    }


def serving_utility(
    utilities: list[GivenUtility],
    name: str,
    side: str,
    supply: float,
    target: float,
    period_idx: int,
    config: Configuration,
    *,
    warn: bool = True,
) -> GivenUtility:
    """The cheapest of ``utilities``, carbon included, that can serve the
    ``side`` ("Hot" or "Cold") level ``name`` from ``supply`` to ``target``
    (degC) in one period, the nearest of several as cheap. Of an ambient cooler
    only the supply counts: more of it warms less.

    One with a limit counts only for the level of its own name, or as the
    dearest where all have one. Where none can serve the level, it is the hottest
    (coldest) of them, with a warning (unless ``warn`` is off) if that one does
    not reach ``supply``."""
    wanted = _ends(supply, target)
    streams = [utility.prepared for utility in utilities]
    coolers = [] if side == "Hot" else ambient_coolers(streams, config, period_idx)

    def beyond(has: float, wants: float) -> bool:
        return (has - wants if side == "Hot" else wants - has) >= -_NEAR

    def serves(utility: Stream) -> bool:
        first, last = _utility_ends(utility, side, period_idx)
        if any(utility is cooler for cooler in coolers):
            return beyond(first, supply)
        return beyond(first, wanted[0]) and beyond(last, wanted[1])

    def cost(utility: GivenUtility) -> tuple[float, float]:
        away = abs(supply_temperature(utility.prepared, period_idx) - supply)
        return _cost(utility, period_idx, config), away

    able = [utility for utility in utilities if serves(utility.prepared)]
    # As a case prices its own steam: a main with a limit cannot feed all that a
    # level may draw, so it prices only the level placed for it.
    enough = [
        utility
        for utility in able
        if not _capped(utility.prepared, period_idx)
        or is_placed_for(utility.prepared, name, side)
    ]
    if enough:
        return min(enough, key=cost)
    if able:
        # The heat beyond the cheaper ones' limits comes from the dearest.
        return max(able, key=cost)
    furthest = (max if side == "Hot" else min)(
        utilities,
        key=lambda utility: supply_temperature(utility.prepared, period_idx),
    )
    if warn and not beyond(supply_temperature(furthest.prepared, period_idx), supply):
        reach, most = ("hot", "hottest") if side == "Hot" else ("cold", "coldest")
        warnings.warn(
            f"No given {side.lower()} utility is {reach} enough for the placed "
            f"level {name} at {supply:.1f} degC, so it takes the price of "
            f"{furthest.prepared.name}, the {most}; "
            "give a utility that can supply it, or price the level yourself.",
            stacklevel=2,
        )
    return furthest


def is_placed_for(utility: Stream, name: str, side: str) -> bool:
    """Whether the ``side`` level ``name`` is ``utility``'s own: it has its
    name, with the side behind it where the utility serves both."""
    return name in (utility.name, f"{utility.name} ({side.lower()})")


def _cost(utility: GivenUtility, period_idx: int, config: Configuration) -> float:
    """What the heat of ``utility`` costs as given ($/MWh), carbon included."""
    price = _at(input_price(utility.prepared), "$/MWh", period_idx)
    return price + config.costing.carbon_price * float(utility.prepared.emission_factor)


def _is_turbine_inlet(
    level: tuple[float, float],
    others: Iterable[tuple[float, float]],
    config: Configuration,
) -> bool:
    """Whether ``level`` is the steam a turbine takes from hot levels with these
    ends (degC)."""
    steam = [
        SteamMain(ends[1], 0.0, 0.0)
        for ends in (_ends(*level), *(_ends(*other) for other in others))
        if ends[0] == ends[1]
    ]
    inlet = turbine_inlet_steam(steam, config)
    return inlet is not None and inlet.temperature == _ends(*level)[0]


def _turbine_inlet(
    utilities: list[GivenUtility], period_idx: int, config: Configuration
) -> GivenUtility | None:
    """The given steam that enters the turbine, as ``steam_level_price`` takes
    it: one with a limit feeds no other level."""
    mains = {}
    for utility in utilities:
        main = given_steam_main(utility.prepared, period_idx)
        if main is not None and not _capped(utility.prepared, period_idx):
            price = _at(input_price(utility.prepared), "$/MWh", period_idx)
            factor = float(utility.prepared.emission_factor)
            mains[main._replace(price=price, factor=factor)] = utility
    return mains.get(turbine_inlet_steam(list(mains), config))


def supply_temperature(utility: Stream, period_idx: int = 0) -> float:
    """A prepared utility's supply temperature (degC) in one period."""
    return _temperature(utility.supply_temperature, period_idx)


def _utility_ends(utility: Stream, side: str, period_idx: int) -> tuple[float, float]:
    main = given_steam_main(utility, period_idx) if side == "Hot" else None
    if main is not None:
        # Steam given from 150 to 149 degC serves up to 150: the span only
        # draws its line. Any superheat above it does not count.
        supplies = [
            supply_temperature(part, period_idx)
            for part in utility.segments or (utility,)
        ]
        most = main.temperature + _STEAM_SPAN + _ROUNDING
        hottest = max(supply for supply in supplies if supply <= most)
        return hottest, hottest
    return _ends(
        supply_temperature(utility, period_idx),
        _temperature(utility.target_temperature, period_idx),
    )


def _temperature(value, period_idx: int) -> float:
    return float(get_scalar_value(value, period_idx=period_idx))


def _ends(supply: float, target: float) -> tuple[float, float]:
    """The temperatures heat is given at, first and last: one for steam."""
    if abs(supply - target) <= _STEAM_SPAN + _ROUNDING:
        coldest = min(supply, target)
        return coldest, coldest
    return supply, target
