"""Utility normalization and default-completion helpers."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from ....analysis.power.steam_price import (
    given_steam_main,
    steam_level_price,
    turbine_inlet_steam,
)
from ....analysis.targeting.utilities import (
    ACCOUNTED_EMISSION_FACTOR,
    AMBIENT_MARGIN,
    AMBIENT_ORDER,
    AMBIENT_SINK,
    CHILLER,
    TURBINE_INLET,
    AmbientMargin,
    is_default_utility,
    mark_default_utility,
)
from ....contracts.input import UtilitySchema
from ....contracts.units import filled_input_value, standardise_input_value
from ....domain.configuration import Configuration
from ....domain.enums import StreamLoc, StreamType
from ....domain.stream import Stream
from ....domain.stream_collection import StreamCollection
from ....domain.stream_value_state import resolve_period_weights
from ....domain.value import Value
from ....domain.zone import Zone
from .segments import _create_segmented_utility_stream

__all__ = [
    "_get_hot_and_cold_utilities",
    "_set_utilities_for_zone_and_subzones",
]

_TEMPERATURE_EQUAL_TOL = 1e-12


def _standardise_maximum_heat_flow(value, config: Configuration) -> Value | None:
    """Resolve identity-aware caps to the problem's canonical period vector."""
    if value is None:
        return None
    raw = value.model_dump(mode="python") if hasattr(value, "model_dump") else value
    if not isinstance(raw, Mapping) or raw.get("period_ids") is None:
        return standardise_input_value(value, field_name="heat_flow", config=config)

    period_ids = tuple(str(period_id) for period_id in raw["period_ids"])
    values = tuple(float(item) for item in raw["values"])
    by_period = dict(zip(period_ids, values, strict=True))
    canonical_period_ids = tuple(str(item) for item in config.problem.period_ids)
    unknown = tuple(
        period_id for period_id in period_ids if period_id not in canonical_period_ids
    )
    if unknown:
        raise ValueError(
            f"Unknown maximum_heat_flow period id(s): {', '.join(unknown)}."
        )

    canonical = [by_period.get(period_id, np.nan) for period_id in canonical_period_ids]
    return standardise_input_value(
        {"values": canonical, "unit": raw.get("unit")},
        field_name="heat_flow",
        config=config,
    )


def _get_hot_and_cold_utilities(
    utilities: List[UtilitySchema],
    hu_t_min: float,
    cu_t_max: float,
    config: Configuration,
    dt_cont_multiplier: float = 1.0,
    placement_multiplier: float | None = None,
    cooling_need: Callable[[int], float] | None = None,
) -> StreamCollection:
    """Extract all utility data into class instances.

    ``hu_t_min`` and ``cu_t_max`` are shifted process temperatures.
    ``placement_multiplier`` (default ``dt_cont_multiplier``) is the largest
    multiplier any zone applies to the utilities: the default utilities are
    placed so that, shifted by it, they still reach those temperatures, and a
    user utility replaces a default only if it does too. ``cooling_need``
    gives the cooling (kW) the case needs in a period, which says whether a
    limit on cooling water binds (``_price_rejection_at_ambient``).
    """
    placement = (
        dt_cont_multiplier if placement_multiplier is None else placement_multiplier
    )
    utilities_filled, add_default_hu, add_default_cu = _complete_utility_data(
        deepcopy(list(utilities)),
        config=config,
        hu_t_min=hu_t_min,
        cu_t_max=cu_t_max,
        dt_cont_multiplier=placement,
    )
    utilities_with_defaults, defaults = _add_default_utilities(
        utilities=utilities_filled,
        config=config,
        add_default_hu=add_default_hu,
        add_default_cu=add_default_cu,
        hu_t_min=hu_t_min,
        cu_t_max=cu_t_max,
        dt_cont_multiplier=placement,
    )
    # The streams built from the defaults this preparation added are marked
    # (by identity, never by name: a given utility may be called HU or CU, and
    # the collection may rename either), so targeting uses them only as a backup.
    hot_utilities, utilities_left = _create_utilities_list(
        utilities=utilities_with_defaults,
        utility_type=StreamType.Hot.value,
        dt_cont_multiplier=dt_cont_multiplier,
        config=config,
        defaults=defaults,
    )
    cold_utilities, _ = _create_utilities_list(
        utilities=utilities_left,
        utility_type=StreamType.Cold.value,
        dt_cont_multiplier=dt_cont_multiplier,
        config=config,
        defaults=defaults,
    )
    _price_steam_at_its_power(hot_utilities, config)
    _price_rejection_at_ambient(cold_utilities, config, cooling_need)
    prepared = hot_utilities + cold_utilities
    period_ids = {
        str(period_id): index
        for index, period_id in enumerate(config.problem.period_ids)
    }
    weights = resolve_period_weights(period_ids, config.problem.period_weights)
    prepared.set_period_context(
        period_ids=period_ids,
        weights=weights,
        num_periods=len(period_ids),
    )
    return prepared


@dataclass(frozen=True)
class UtilityInputs:
    """What the utilities of a case are prepared from, as the case gives it.

    The top zone keeps it, so that a call can have its utilities prepared
    again for its own options and answer as a case that stores them does."""

    utilities: tuple[UtilitySchema, ...]
    hu_t_min: float
    cu_t_max: float
    dt_cont_multiplier: float
    placement_multiplier: float
    cooling_need: tuple[float, ...]

    def __deepcopy__(self, _memo) -> UtilityInputs:
        # Nothing changes it, and every call copies the zone tree it is on.
        return self

    def prepare(self, config: Configuration) -> StreamCollection:
        """The case's utilities, prepared for ``config``."""
        return _get_hot_and_cold_utilities(
            utilities=list(self.utilities),
            hu_t_min=self.hu_t_min,
            cu_t_max=self.cu_t_max,
            config=config,
            dt_cont_multiplier=self.dt_cont_multiplier,
            placement_multiplier=self.placement_multiplier,
            cooling_need=self.cooling_need.__getitem__,
        )


def _price_steam_at_its_power(
    hot_utilities: StreamCollection, config: Configuration
) -> None:
    """With ``POWER_TURBINE_WORK_ENABLED``, price each given steam main at
    what its steam costs once the power made on the way to it is sold
    (``steam_level_price``), in each period. A hot water loop, hot oil and
    the default HU keep their own price."""
    if not config.power.turbine_work_enabled:
        return
    periods = max(1, len(config.problem.period_ids))
    given = [u for u in hot_utilities if not is_default_utility(u)]
    costs = {id(u): [_at(u.price, "$/MW/h", n) for n in range(periods)] for u in given}
    factors = {id(u): [float(u.emission_factor)] * periods for u in given}
    for n in range(periods):
        mains = {id(u): main for u in given if (main := given_steam_main(u, n))}
        # A main with a limit cannot feed all that the other levels may draw,
        # so it sets no price but its own; one with a limit of 0 is not there.
        unlimited = {id(u) for u in given if not _capped(u, n)}
        for u in given:
            if id(u) not in mains or _cap(u, n) <= 0.0:
                continue
            feeding = [mains[key] for key in mains if key in unlimited | {id(u)}]
            costs[id(u)][n], factors[id(u)][n] = steam_level_price(
                mains[id(u)].temperature, feeding, config
            )
            inlet = turbine_inlet_steam(feeding, config)
            if inlet is not None:
                entered = getattr(u, TURBINE_INLET, {})
                setattr(u, TURBINE_INLET, entered | {n: (inlet.price, inlet.factor)})
    for u in given:
        setattr(u, ACCOUNTED_EMISSION_FACTOR, tuple(factors[id(u)]))
        priced = costs[id(u)]
        own = [_at(u.price, "$/MW/h", n) for n in range(periods)]
        if np.allclose(priced, own, rtol=0.0, atol=1e-12):
            # Its own price stands, segment by segment.
            continue
        _reprice(u, priced)


# An ambient cooler (cooling water, air) starts within this (K) above
# ENV_TEMPERATURE, counted from _COOLING_WATER_START (degC) in colder weather;
# a hotter cold utility is a steam or hot water main.
_AMBIENT_BAND = 30.0
_COOLING_WATER_START = 15.0


def ambient_coolers(cold_utilities, config: Configuration, n: int) -> list[Stream]:
    """The given cold utilities that can reject heat to ambient in period
    ``n``. The first sets the ambient price: the cheapest, carbon included,
    the coldest on a tie. They start within ``_AMBIENT_BAND`` and their price
    is no credit. One that starts below ``_COOLING_WATER_START`` and is colder
    and dearer than the first is a chiller and left out. With none, the
    warmest one that starts below ambient is assumed (cooling water colder
    than the ambient given). A main never is one, so the list may be empty."""
    ambient = float(config.environment.temperature)
    carbon = float(config.costing.carbon_price)
    given = [u for u in cold_utilities if not is_default_utility(u)]
    start = {id(u): _at(u.supply_temperature, "degC", n) for u in given}
    cost = {
        id(u): _at(input_price(u), "$/MW/h", n) + carbon * float(u.emission_factor)
        for u in given
    }
    hottest = max(ambient, _COOLING_WATER_START) + _AMBIENT_BAND
    coolers = [
        u for u in given if ambient <= start[id(u)] <= hottest and cost[id(u)] >= 0.0
    ]
    if coolers:
        first, *others = sorted(coolers, key=lambda u: (cost[id(u)], start[id(u)]))
        water = min(start[id(first)], _COOLING_WATER_START)
        return [first, *(u for u in others if start[id(u)] >= water)]
    colder = [u for u in given if start[id(u)] < ambient]
    return sorted(colder, key=lambda u: -start[id(u)])[:1]


def _at(value, unit: str, n: int) -> float:
    if value is None:
        return 0.0
    converted = value.to(unit)
    if getattr(converted, "num_periods", 1) > 1:
        return float(converted[n].value)
    return float(converted.value)


def _price_rejection_at_ambient(
    cold_utilities: StreamCollection,
    config: Configuration,
    cooling_need: Callable[[int], float] | None = None,
) -> None:
    """Price each cold utility for the heat it rejects to ambient.

    Only net heating and cooling are charged: every rejected heat ends at
    ambient, through the first of the ``ambient_coolers``: cooling water or
    air, never a steam or hot water main. Its price is the ambient price,
    unless there is none or the case needs more cooling than its cap allows,
    when heat beyond it leaves through the cheapest uncapped one near ambient
    (with none, the default CU) and that one's price is the ambient price at
    the margin; they keep their own price. ``cooling_need`` gives
    the cooling (kW) the case needs in a period, before the work of any heat
    pump or refrigerator; where it is not known, every cap counts as reached.
    A cap that is not reached changes no other price, and the default CU
    added for the heat beyond it keeps its own. Any other cold utility above
    ambient, steam raising included, costs the ambient price, unless its
    price is a credit (negative): steam raised for export earns it, as a
    neighbour is taken to buy it (user, 2026-12-08; row 10.3). Refrigeration
    (a supply below ambient) costs its own price for the work, plus the
    ambient price on the heat it takes and that work, the work per unit of
    heat being its price over ``COSTING_HPR_ELE_PRICE``. Each period is
    priced on its own; the input prices are left as given.
    """
    utilities = list(cold_utilities)
    if not utilities:
        return
    periods = max(1, len(config.problem.period_ids))
    t_env = float(config.environment.temperature)
    electricity = float(config.costing.hpr_ele_price)
    by_price = config.direct.utility_order == "price"

    at = _at

    priced: dict[int, list[float]] = {id(u): [] for u in utilities}
    factors: dict[int, list[float]] = {id(u): [] for u in utilities}
    notes: list[str] = []
    for u in utilities:
        setattr(u, _AMBIENT_SINK, {})
        setattr(u, AMBIENT_ORDER, {})
        setattr(u, CHILLER, set())
        setattr(u, AMBIENT_MARGIN, {})

    def price(n: int, overflows: bool | None, notes: list[str]):
        """Each utility's price and factor in period ``n``, and the one that
        sets the ambient price; ``overflows``: whether the case needs more
        than a capped rejector gives."""
        rates: dict[int, tuple[float, float]] = {}
        supply = {id(u): at(u.supply_temperature, "degC", n) for u in utilities}
        own = {id(u): at(u.price, "$/MW/h", n) for u in utilities}
        coolers = ambient_coolers(utilities, config, n)
        rejector = coolers[0] if coolers else None
        # Heat beyond a capped rejector leaves through the cheapest uncapped
        # one near ambient, whose price is then the ambient price at the
        # margin; with none, or with no rejector, through the default CU (the
        # other coolers, then the default; the user, 2026-12-27).
        default = next((u for u in utilities if is_default_utility(u)), None)
        backup = next((u for u in coolers if not _capped(u, n)), default)
        capped = rejector is not None and _capped(rejector, n)
        overflows = capped and overflows
        marginal = (
            backup
            if backup is not None and (rejector is None or overflows)
            else rejector
        )
        if marginal is None:
            # Mains only, and they take all the cooling: nothing tells what
            # their heat costs to reject, so each keeps its own price.
            return {
                id(u): (own[id(u)], float(u.emission_factor)) for u in utilities
            }, None
        # Every cooler costs what it is given at.
        own_priced = {id(marginal), *map(id, coolers)}
        if overflows and default is not None:
            own_priced.add(id(default))
        # A default CU that cools no lower than a capped rejector is there
        # only for the heat beyond the cap, at its own price, also where the
        # case is not taken to need that much.
        own_priced |= {
            id(u)
            for u in utilities
            if capped
            and is_default_utility(u)
            and at(u.shifted_maximum_temperature, "degC", n)
            >= at(rejector.shifted_maximum_temperature, "degC", n)
            - _TEMPERATURE_EQUAL_TOL
        }
        # Only where the assumed one sets the price and prices another.
        if (
            rejector is not None
            and supply[id(rejector)] < t_env
            and marginal is rejector
            and any(id(u) not in own_priced for u in utilities)
        ):
            notes.append(
                "No cooling water or air is at or above ENV_TEMPERATURE "
                f"({t_env:g} C), so {rejector.name} ({supply[id(rejector)]:g} C), "
                "the warmest below it, is taken to reject heat to ambient and "
                "sets the cooling price; set ENV_TEMPERATURE if it is refrigeration."
            )
        ambient = own[id(marginal)]
        ambient_factor = float(marginal.emission_factor)
        # Colder than the cooler and than cooling water is: a chiller, also in
        # weather colder than what it gives.
        cooler = marginal if rejector is None else rejector
        chilled = min(supply[id(cooler)], _COOLING_WATER_START)
        for place, u in enumerate(coolers):
            getattr(u, AMBIENT_ORDER).update({n: place})
        if rejector is not None and marginal is not rejector:
            notes.append(
                f"{rejector.name} rejects heat to ambient but is capped, so heat "
                f"beyond its cap leaves through {marginal.name}, "
                f"whose price ({ambient:g} $/MWh) is the cooling price at the "
                "margin."
            )
        for u in utilities:
            factor = float(u.emission_factor)
            if id(u) in own_priced:
                rates[id(u)] = (own[id(u)], factor)
            elif supply[id(u)] < max(t_env, chilled):
                # Refrigeration: its work, then its heat and work rejected.
                if by_price and not is_default_utility(u):
                    # The default takes what no other cooler can; by
                    # temperature the next colder one does.
                    getattr(u, CHILLER).add(n)
                work = own[id(u)] / electricity if electricity > 0.0 else 0.0
                rates[id(u)] = (
                    own[id(u)] + ambient * (1.0 + work),
                    factor + ambient_factor * (1.0 + work),
                )
            elif own[id(u)] < 0.0:
                # An export: a neighbour pays its price for the steam raised
                # (user, 2026-12-08). Alone at its level all of it is
                # exported; the site balance credits only dumps of raised
                # steam, net of the level's use.
                rates[id(u)] = (own[id(u)], factor)
            else:
                # Its heat leaves through the ambient sink, and emits as it.
                rates[id(u)] = (ambient, ambient_factor)
        return rates, marginal

    for n in range(periods):
        rejector = next(iter(ambient_coolers(utilities, config, n)), None)
        cap = np.inf if rejector is None else _cap(rejector, n)
        need = np.inf if cooling_need is None else cooling_need(n)
        rates, marginal = price(n, need > cap, notes)
        for u in utilities:
            priced[id(u)].append(rates[id(u)][0])
            factors[id(u)].append(rates[id(u)][1])
        if marginal is not None:
            getattr(marginal, _AMBIENT_SINK).update({n: rates[id(marginal)][0]})
        if np.isfinite(cap) and np.isfinite(need):
            # A machine moves the need: the prices on either side of the cap.
            sides = [price(n, beyond, []) for beyond in (False, True)]
            for u in utilities:
                within, beyond = ((*side[id(u)], at_ is u) for side, at_ in sides)
                margin = AmbientMargin(float(need), float(cap), within, beyond)
                getattr(u, AMBIENT_MARGIN).update({n: margin})
    for note in dict.fromkeys(notes):
        warnings.warn(note, UserWarning, stacklevel=2)
    for u in utilities:
        if not np.allclose(factors[id(u)], float(u.emission_factor), rtol=0.0):
            setattr(u, ACCOUNTED_EMISSION_FACTOR, tuple(factors[id(u)]))
        costs = priced[id(u)]
        own = [at(u.price, "$/MW/h", n) for n in range(periods)]
        if np.allclose(costs, own, rtol=0.0, atol=1e-12):
            # Its own price stands, segment by segment.
            continue
        _reprice(u, costs)


def _reprice(utility: Stream, prices: list[float]) -> None:
    """Charge ``utility`` at ``prices`` ($/MWh, one per period), and keep its
    own and its segments' prices as given (``input_price``)."""
    for part in (utility, *utility.segments):
        setattr(part, _INPUT_PRICE, part.price)
    utility.price = Value(prices if len(prices) > 1 else prices[0], unit="$/MW/h")


_INPUT_PRICE = "_input_price"
_AMBIENT_SINK = AMBIENT_SINK


def ambient_sinks(cold_utilities) -> dict[int, dict]:
    """The prepared cold utility whose price is the ambient price in each
    period (by period index), with that price ($/MWh)."""
    found: dict[int, dict] = {}
    for utility in cold_utilities:
        for n, price in getattr(utility, _AMBIENT_SINK, {}).items():
            found[n] = {"utility": utility.name, "price": float(price)}
    return found


def input_price(utility: Stream) -> Value | None:
    """A prepared utility's price as given, before any rejection charge."""
    return getattr(utility, _INPUT_PRICE, utility.price)


def _cap(utility: Stream, n: int) -> float:
    """``utility``'s maximum heat flow (kW) in period ``n``, not finite with
    none."""
    if utility.maximum_heat_flow is None:
        return np.inf
    return float(StreamCollection._value_at_idx(utility._maximum_heat_flow, n))


def _capped(utility: Stream, n: int) -> bool:
    """Whether ``utility`` has a finite maximum heat flow in period ``n``."""
    return bool(np.isfinite(_cap(utility, n)))


def _set_utilities_for_zone_and_subzones(
    zone: Zone,
    hot_utilities: StreamCollection,
    cold_utilities: StreamCollection,
) -> Zone:
    """Add utilities to a zone and its subzones using effective multipliers."""
    zone.hot_utilities = hot_utilities.copy(deep=True)
    zone.cold_utilities = cold_utilities.copy(deep=True)
    for subzone in zone.subzones.values():
        _set_utilities_for_zone_and_subzones(
            zone=subzone,
            hot_utilities=hot_utilities,
            cold_utilities=cold_utilities,
        )
    return zone


def _value_is_missing(value: Value | None) -> bool:
    if value is None:
        return True
    return bool(np.all(np.isnan(value.period_values.astype(float))))


def _emission_factor(utility: UtilitySchema, config: Configuration) -> float:
    """A utility's emission factor in kg/kWh, or COSTING_UTILITY_EMISSION_FACTOR
    where it gives none (an empty workbook cell included)."""
    factor = standardise_input_value(
        utility.emission_factor, field_name="emission_factor", config=config
    )
    if _value_is_missing(factor):
        return float(config.costing.utility_emission_factor)
    return float(factor.value)


def _import_off_an_export(price: Value, factor: float) -> tuple[Value, float]:
    """The price and emission factor of the hot side of a ``Both`` main
    whose price is an export credit (negative): the credit's size in each
    such period, and a negative factor's size. Steam a scope draws from the
    main is steam it could have sold, so it costs the sale and the buyer's
    CO2 (review finding 23; the user, 2026-12-21: "export earns money,
    import costs money"). A scope then pays the credit on what it uses
    beyond what it raises at that level and earns it on what it raises
    beyond what it uses; steam used up to what it raises nets to nothing.
    A main with no credit keeps both."""
    prices = price.period_values.astype(float)
    if np.all(prices >= 0.0):
        return price, factor
    sized = np.abs(prices)
    return (
        Value(sized if sized.size > 1 else float(sized[0]), unit=str(price.unit)),
        abs(float(factor)),
    )


def _refuse_a_credit_off_an_export(utility: Stream) -> None:
    """Refuse a negative emission factor on ``utility`` unless its price is a
    credit (negative) in every period: only an export, steam a neighbour
    buys, earns a carbon credit (decision 5)."""
    if utility.emission_factor >= 0.0:
        return
    prices = utility.price.period_values.astype(float)
    if np.all(prices < 0.0):
        return
    raise ValueError(
        f"Utility {utility.name} has a negative emission factor "
        f"({utility.emission_factor:g} kg/kWh), but its price is not a credit "
        "in every period. Only an export (a negative price) earns a carbon "
        "credit; give it a factor of 0 or more."
    )


def _shift_temperature_value(value: Value, delta: float) -> Value:
    return value + Value(delta, unit="delta_degC")


def _utility_temperature_arrays(
    utility: UtilitySchema,
    config: Configuration,
    *,
    allow_missing_target: bool = False,
) -> tuple[Value, Value]:
    if utility.segments is not None:
        authoritative_supply = utility.segments[0].t_supply
        authoritative_target = utility.segments[-1].t_target
    elif utility.profile is not None:
        authoritative_supply = utility.profile.points[0].temperature
        authoritative_target = utility.profile.points[-1].temperature
    else:
        authoritative_supply = utility.t_supply
        authoritative_target = utility.t_target
    t_supply = standardise_input_value(
        authoritative_supply,
        field_name="t_supply",
        config=config,
    )
    t_target = standardise_input_value(
        authoritative_target,
        field_name="t_target",
        config=config,
    )
    is_nested = utility.segments is not None or utility.profile is not None
    if t_supply is None or (
        t_target is None and (is_nested or not allow_missing_target)
    ):
        raise ValueError(
            f"Utility '{utility.name}' is missing supply or target temperature."
        )
    if is_nested:
        for field_name, supplied, authoritative in (
            ("t_supply", utility.t_supply, t_supply),
            ("t_target", utility.t_target, t_target),
        ):
            if supplied is None:
                continue
            supplied_value = standardise_input_value(
                supplied,
                field_name=field_name,
                config=config,
            ).to(authoritative.unit)
            supplied_values = supplied_value.period_values
            authoritative_values = authoritative.period_values
            if supplied_values.size == 1 and authoritative_values.size > 1:
                supplied_values = np.full(
                    authoritative_values.size,
                    supplied_values[0],
                )
            if authoritative_values.size == 1 and supplied_values.size > 1:
                authoritative_values = np.full(
                    supplied_values.size,
                    authoritative_values[0],
                )
            if not np.allclose(
                supplied_values,
                authoritative_values,
                atol=_TEMPERATURE_EQUAL_TOL,
                rtol=0.0,
            ):
                raise ValueError(
                    f"Segmented utility {utility.name!r} supplied {field_name} "
                    "does not match the authoritative profile."
                )
    return t_supply, t_target


def _orient_utility_temperatures(
    utility: UtilitySchema,
    utility_type: str,
    config: Configuration,
) -> tuple[Value, Value, bool]:
    t_supply, t_target = _utility_temperature_arrays(utility, config)
    t_supply_arr = t_supply.period_values
    t_target_arr = t_target.period_values

    if utility_type == StreamType.Hot.value:
        if np.all(t_supply_arr >= t_target_arr - _TEMPERATURE_EQUAL_TOL):
            return t_supply, t_target, False
        if np.all(t_supply_arr <= t_target_arr + _TEMPERATURE_EQUAL_TOL):
            return t_target, t_supply, True
    elif utility_type == StreamType.Cold.value:
        if np.all(t_supply_arr <= t_target_arr + _TEMPERATURE_EQUAL_TOL):
            return t_supply, t_target, False
        if np.all(t_supply_arr >= t_target_arr - _TEMPERATURE_EQUAL_TOL):
            return t_target, t_supply, True

    raise ValueError(
        f"Utility '{utility.name}' temperatures cannot be oriented consistently as "
        f"'{utility_type}' across all states."
    )


def _complete_utility_data(
    utilities: List[UtilitySchema],
    config: Configuration,
    hu_t_min: float,
    cu_t_max: float,
    dt_cont_multiplier: float = 1.0,
) -> Tuple[List[UtilitySchema], bool, bool]:
    """Complete utility data and add default utilities where needed."""
    add_default_hu = True
    add_default_cu = True
    thermal = config.thermal

    for utility in utilities:
        t_supply, t_target = _utility_temperature_arrays(
            utility,
            config,
            allow_missing_target=True,
        )
        if _value_is_missing(t_target):
            delta = (
                -thermal.dt_phase_change
                if utility.type in [StreamType.Hot.value, StreamType.Both.value]
                else thermal.dt_phase_change
            )
            utility.t_target = _shift_temperature_value(t_supply, delta).to_dict()
            t_target = standardise_input_value(
                utility.t_target,
                field_name="t_target",
                config=config,
            )
        else:
            if np.allclose(
                t_supply.period_values,
                t_target.period_values,
                atol=_TEMPERATURE_EQUAL_TOL,
                rtol=0.0,
            ):
                delta = (
                    -thermal.dt_phase_change
                    if utility.type in [StreamType.Hot.value, StreamType.Both.value]
                    else thermal.dt_phase_change
                )
                utility.t_target = _shift_temperature_value(
                    t_supply,
                    delta,
                ).to_dict()
                t_target = standardise_input_value(
                    utility.t_target,
                    field_name="t_target",
                    config=config,
                )

        dt_cont = standardise_input_value(
            utility.dt_cont,
            field_name="dt_cont",
            config=config,
        )
        if _value_is_missing(dt_cont):
            utility.dt_cont = filled_input_value(thermal.dt_cont, field_name="dt_cont")
            dt_cont = standardise_input_value(
                utility.dt_cont,
                field_name="dt_cont",
                config=config,
            )

        price_value = standardise_input_value(
            utility.price,
            field_name="price",
            config=config,
        )
        if _value_is_missing(price_value):
            # Same as the default utilities: a price in $/MWh, not $/y.
            utility.price = filled_input_value(
                config.costing.utility_price, field_name="price"
            )
            # Once per utility as a problem is prepared (review answer 6). One
            # whose every segment has a price is charged at those.
            if not utility.segments or any(
                _value_is_missing(
                    standardise_input_value(
                        segment.price, field_name="price", config=config
                    )
                )
                for segment in utility.segments
            ):
                warnings.warn(
                    f"Utility {utility.name} has no price, so it is priced at "
                    f"COSTING_UTILITY_PRICE ({config.costing.utility_price:g} "
                    "$/MWh); give it a price to cost it otherwise.",
                    UserWarning,
                    stacklevel=2,
                )

        htc_value = standardise_input_value(
            utility.htc,
            field_name="htc",
            config=config,
        )
        if _value_is_missing(htc_value):
            utility.htc = filled_input_value(thermal.htc, field_name="htc")

        t_supply_arr = t_supply.period_values
        t_target_arr = t_target.period_values
        dt_cont_arr = dt_cont.period_values

        effective_dt_cont_arr = dt_cont_arr * float(dt_cont_multiplier)
        # A capped utility may not cover the whole duty, so it never replaces
        # the default; any shortfall then goes to the default HU/CU.
        uncapped = not _has_finite_heat_flow_cap(utility, config)

        if (
            utility.type in [StreamType.Hot.value, StreamType.Both.value]
            and utility.active
            and uncapped
            and (
                np.min(np.minimum(t_supply_arr, t_target_arr) - effective_dt_cont_arr)
                >= hu_t_min - thermal.dt_phase_change
            )
        ):
            add_default_hu = False
        if (
            utility.type in [StreamType.Cold.value, StreamType.Both.value]
            and utility.active
            and uncapped
            and (
                np.max(np.maximum(t_supply_arr, t_target_arr) + effective_dt_cont_arr)
                <= cu_t_max + thermal.dt_phase_change
            )
            and not _is_chiller_beside_a_limited_cooler(utility, utilities, config)
        ):
            add_default_cu = False
    return utilities, add_default_hu, add_default_cu


def _has_finite_heat_flow_cap(utility: UtilitySchema, config: Configuration) -> bool:
    """Return whether ``maximum_heat_flow`` caps the utility in any period."""
    cap = _standardise_maximum_heat_flow(utility.maximum_heat_flow, config)
    if cap is None:
        return False
    return bool(np.isfinite(np.asarray(cap.period_values, dtype=float)).any())


def _is_chiller_beside_a_limited_cooler(
    utility: UtilitySchema, utilities: List[UtilitySchema], config: Configuration
) -> bool:
    """Whether the cold ``utility`` starts colder than cooling water does and
    than another cooler (no steam or hot water main) that has a limit. Heat
    beyond that limit goes to the default CU, not to a chiller (the user,
    2026-12-27), so such a chiller does not replace the default. Where the
    utilities serve by temperature alone, as in a placed case, the next colder
    one takes that heat, whatever it is."""
    if config.direct.utility_order == "temperature":
        return False

    def start(cooler: UtilitySchema) -> float:
        supply, _target = _utility_temperature_arrays(
            cooler, config, allow_missing_target=True
        )
        return float(np.max(supply.period_values))

    ambient = float(config.environment.temperature)
    hottest = max(ambient, _COOLING_WATER_START) + _AMBIENT_BAND
    return start(utility) < min(ambient, _COOLING_WATER_START) and any(
        other.type in [StreamType.Cold.value, StreamType.Both.value]
        and other.active
        and _has_finite_heat_flow_cap(other, config)
        and start(utility) < start(other) <= hottest
        for other in utilities
    )


def _add_default_utilities(
    utilities: List[UtilitySchema],
    config: Configuration,
    add_default_hu: bool,
    add_default_cu: bool,
    hu_t_min: float,
    cu_t_max: float,
    dt_cont_multiplier: float = 1.0,
) -> Tuple[List[UtilitySchema], List[UtilitySchema]]:
    """Add default hot and cold utilities to the list; also return the defaults.

    A default is named HU or CU, or HU_1, CU_1, ... when a given utility
    already has that name, so the given one keeps its name.
    """
    taken = {utility.name for utility in utilities}

    def free(name: str) -> str:
        chosen, counter = name, 1
        while chosen in taken:
            chosen, counter = f"{name}_{counter}", counter + 1
        taken.add(chosen)
        return chosen

    defaults: List[UtilitySchema] = []
    if add_default_hu:
        defaults.append(
            _create_default_utility(
                free("HU"),
                StreamType.Hot.value,
                hu_t_min,
                config,
                dt_cont_multiplier=dt_cont_multiplier,
            )
        )
    if add_default_cu:
        defaults.append(
            _create_default_utility(
                free("CU"),
                StreamType.Cold.value,
                cu_t_max,
                config,
                dt_cont_multiplier=dt_cont_multiplier,
            )
        )
    _warn_defaults_behind_given(
        utilities,
        defaults,
        config,
        limits={StreamType.Hot.value: hu_t_min, StreamType.Cold.value: cu_t_max},
        dt_cont_multiplier=dt_cont_multiplier,
    )
    utilities.extend(defaults)
    return utilities, defaults


def _warn_defaults_behind_given(
    utilities: List[UtilitySchema],
    defaults: List[UtilitySchema],
    config: Configuration,
    *,
    limits: dict[str, float],
    dt_cont_multiplier: float,
) -> None:
    """Warn when a default utility is added although the case gives an active,
    uncapped utility of that kind: it cannot reach the process, so the default
    serves the rest at ``COSTING_UTILITY_PRICE`` (review finding 73). A capped
    given utility needing a default for its shortfall is the intended case
    and is not warned. Nor is a given utility whose near end reaches the
    process's limit: the default is only a backup beside it, and takes
    nothing when the given one's sloped line fits under the curve (review
    G-APP-4)."""
    for default in defaults:
        kinds = (
            [StreamType.Hot.value, StreamType.Both.value]
            if default.type == StreamType.Hot.value
            else [StreamType.Cold.value, StreamType.Both.value]
        )
        given = [
            utility
            for utility in utilities
            if utility.type in kinds
            and utility.active
            and not _has_finite_heat_flow_cap(utility, config)
        ]
        if not given or any(
            _near_end_reaches(
                utility,
                config,
                side=default.type,
                limit=limits[default.type],
                dt_cont_multiplier=dt_cont_multiplier,
            )
            for utility in given
        ):
            continue
        given = [utility.name for utility in given]
        side = "hot" if default.type == StreamType.Hot.value else "cold"
        need = "heat to" if side == "hot" else "cool to"
        supply = standardise_input_value(
            default.t_supply, field_name="t_supply", config=config
        )
        warnings.warn(
            f"No given {side} utility ({', '.join(given)}) can {need} the "
            f"process's limit, so the default {side} utility {default.name} "
            f"(supply {supply.value:.2f} {supply.unit}) is added at "
            "COSTING_UTILITY_PRICE for the rest; give a utility that reaches "
            "it, or set its price.",
            UserWarning,
            stacklevel=3,
        )


def _near_end_reaches(
    utility: UtilitySchema,
    config: Configuration,
    *,
    side: str,
    limit: float,
    dt_cont_multiplier: float,
) -> bool:
    """Whether a utility's end nearest the process, shifted, reaches the
    process's limit (a hot utility's colder end, a cold utility's warmer
    one is the far end)."""
    t_supply, t_target = _utility_temperature_arrays(
        utility, config, allow_missing_target=True
    )
    dt_cont = standardise_input_value(
        utility.dt_cont, field_name="dt_cont", config=config
    )
    shift = dt_cont.period_values * float(dt_cont_multiplier)
    tolerance = config.thermal.dt_phase_change
    if side == StreamType.Hot.value:
        near = np.maximum(t_supply.period_values, t_target.period_values) - shift
        return bool(np.min(near) >= limit - tolerance)
    near = np.minimum(t_supply.period_values, t_target.period_values) + shift
    return bool(np.max(near) <= limit + tolerance)


def _create_default_utility(
    name: str,
    utility_type: str,
    temperature: float,
    config: Configuration,
    dt_cont_multiplier: float = 1.0,
) -> UtilitySchema:
    """Construct a default utility entry anchored to the process temperature."""
    direction = 1 if utility_type == StreamType.Hot.value else -1
    dt_cont = config.thermal.dt_cont
    dt_cont_act = dt_cont * dt_cont_multiplier
    return UtilitySchema.model_validate(
        {
            "name": name,
            "type": utility_type,
            "t_supply": filled_input_value(
                temperature + dt_cont_act * direction, field_name="t_supply"
            ),
            "t_target": filled_input_value(
                temperature
                + (dt_cont_act - config.thermal.dt_phase_change) * direction,
                field_name="t_target",
            ),
            "heat_flow": 0,
            "dt_cont": filled_input_value(dt_cont, field_name="dt_cont"),
            "price": filled_input_value(
                config.costing.utility_price, field_name="price"
            ),
            "htc": filled_input_value(config.thermal.htc, field_name="htc"),
        }
    )


def _create_utilities_list(
    utilities: List[UtilitySchema],
    utility_type: str,
    dt_cont_multiplier: float = 1.0,
    config: Configuration = Configuration(),
    defaults: Sequence[UtilitySchema] = (),
) -> Tuple[StreamCollection, List[UtilitySchema]]:
    """Create a sorted list of hot or cold Stream objects based on type.

    The stream built from each utility in ``defaults`` (the default HU and CU
    added by preparation) is marked as a default utility.
    """
    created_utilities = StreamCollection()
    unassigned_utilities = utilities

    candidates: list[tuple[UtilitySchema, Value, Value, bool]] = []
    for selected in unassigned_utilities:
        if not (selected.active and selected.type in ["Both", utility_type]):
            continue

        supply_value, target_value, endpoints_swapped = _orient_utility_temperatures(
            selected,
            utility_type,
            config,
        )
        candidates.append((selected, supply_value, target_value, endpoints_swapped))

    for selected, supply_value, target_value, endpoints_swapped in candidates:
        key = (
            ".".join([StreamLoc.HotU.value, selected.name])
            if utility_type == StreamType.Hot.value
            else ".".join([StreamLoc.ColdU.value, selected.name])
        )

        p_supply = selected.p_target if endpoints_swapped else selected.p_supply
        p_target = selected.p_supply if endpoints_swapped else selected.p_target
        h_supply = selected.h_target if endpoints_swapped else selected.h_supply
        h_target = selected.h_supply if endpoints_swapped else selected.h_target
        maximum_heat_flow = _standardise_maximum_heat_flow(
            selected.maximum_heat_flow,
            config,
        )
        if selected.segments is not None or selected.profile is not None:
            created = _create_segmented_utility_stream(
                selected,
                utility_type=utility_type,
                config=config,
                dt_cont_multiplier=dt_cont_multiplier,
                maximum_heat_flow=maximum_heat_flow,
                emission_factor=_emission_factor(selected, config),
            )
        else:
            price = standardise_input_value(
                selected.price, field_name="price", config=config
            )
            factor = _emission_factor(selected, config)
            if (
                selected.type == StreamType.Both.value
                and utility_type == StreamType.Hot.value
            ):
                price, factor = _import_off_an_export(price, factor)
            created = Stream(
                name=selected.name,
                supply_temperature=supply_value,
                target_temperature=target_value,
                supply_pressure=standardise_input_value(
                    p_supply,
                    field_name="p_supply",
                    config=config,
                ),
                target_pressure=standardise_input_value(
                    p_target,
                    field_name="p_target",
                    config=config,
                ),
                supply_enthalpy=standardise_input_value(
                    h_supply,
                    field_name="h_supply",
                    config=config,
                ),
                target_enthalpy=standardise_input_value(
                    h_target,
                    field_name="h_target",
                    config=config,
                ),
                delta_t_contribution=standardise_input_value(
                    selected.dt_cont,
                    field_name="dt_cont",
                    config=config,
                ),
                heat_transfer_coefficient=standardise_input_value(
                    selected.htc,
                    field_name="htc",
                    config=config,
                ),
                maximum_heat_flow=maximum_heat_flow,
                price=price,
                is_process_stream=False,
                fluid_name=selected.fluid_name,
                fluid_phase=selected.fluid_phase,
                emission_factor=factor,
            )
        _refuse_a_credit_off_an_export(created)
        if any(selected is default for default in defaults):
            mark_default_utility(created)
        created_utilities.add(created, key)
        created.delta_t_contribution_multiplier = dt_cont_multiplier
        if selected.type == utility_type:
            selected.active = False

    return created_utilities, unassigned_utilities
