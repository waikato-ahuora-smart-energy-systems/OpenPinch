"""The case's own utilities, as a search bills what a machine leaves them.

Every candidate is charged as its finished target is: the heating and cooling
left go to the case's levels by the same fill (``settlement.Side``), and what
the condensers reject to the ambient coolers by duty.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ....analysis.economics import effective_electricity_price
from ....domain.configuration import Configuration
from ....domain.emission_accounting import accounted_emission_factor
from ...settlement import Side, over_their_ranges
from ...targeting.context import wanted_of_the_mains
from ...targeting.utilities import (
    AMBIENT_ORDER,
    ambient_sink,
    chillers_at_their_duty,
    cooling_margin,
    is_default_utility,
    price_at,
    priced_at_need,
    utility_side,
    with_ambient_sink,
    without_a_machine,
)
from .air import CascadeWithAir

__all__ = ["CaseBill", "UtilityCharge", "case_bill"]


class UtilityCharge(NamedTuple):
    """What a design's utilities cost ($/h) and emit (kg CO2/h), its
    electricity left out."""

    cost: float
    emissions: float


class Water(NamedTuple):
    """The case's cooler that a refrigerator's condensers may reject to: the
    temperatures (degC) it runs between and its own approach (K)."""

    supply: float
    target: float
    approach: float

    @property
    def level(self) -> float:
        """The lowest temperature (degC), before the machine's own approach,
        of heat it takes: it returns at its given temperature."""
        return max(self.supply, self.target) + self.approach


class Cooling(NamedTuple):
    """The cold utilities of a ``CaseBill``: their levels, a row a utility of
    its price ($/MWh, carbon in) and emission factor (kg/kWh), the ambient
    ``coolers`` in price order, and what is ``beyond`` their limits."""

    side: Side
    rates: np.ndarray
    coolers: tuple[int, ...]
    beyond: np.ndarray

    def charge(self, T, offered, rejected: float) -> np.ndarray:
        """The cost and emissions of the heat on offer above each of ``T`` and
        of the ``rejected`` heat (kW), which goes to ambient by duty."""
        sent = np.zeros(len(self.rates))
        if offered[-1] > 0.0:
            sent = self.side.duties(T, offered)
        left = max(float(offered[-1]) - float(sent.sum()), 0.0) + rejected
        for i in self.coolers:
            more = min(left, max(float(self.side.limits[i] - sent[i]), 0.0))
            sent[i] += more
            left -= more
        return sent @ self.rates + left * self.beyond


@dataclass(frozen=True)
class CaseBill:
    """One period's utilities on the scale of a search.

    ``hot`` holds the hot side's levels and ``hot_rates`` what they cost.
    ``cold`` charges the cooling, and ``tight`` does where it comes to more than
    ``room`` (kW), at which a limited cooler no longer sets the ambient price.
    ``ambient`` holds the levels at which water and air take heat, and last one
    for what is too cold for them; ``untargeted`` the temperatures and heating
    (kW) of the process that is not the machine's load. ``uses`` holds, for a
    site's hot mains and for its cold ones, what ``over_their_ranges`` asks of
    them with no machine.
    """

    hot: Side
    hot_rates: np.ndarray
    cold: Cooling
    tight: Cooling
    room: float
    ambient: Side
    water: Water | None = None
    untargeted: tuple[np.ndarray, np.ndarray] | None = None
    uses: tuple[dict, dict] | None = None

    @property
    def dearest(self) -> tuple[float, float]:
        """The highest price ($/MWh) of heat and of cooling, 0 without any."""
        cold = np.concatenate([self.cold.rates[:, 0], self.tight.rates[:, 0]])
        beyond = max(float(self.cold.beyond[0]), 0.0)
        return (
            float(np.max(self.hot_rates[:, 0], initial=0.0)),
            float(np.max(cold, initial=beyond)),
        )

    def too_cold(self, cooling: CascadeWithAir) -> float:
        """The cooling (kW) that neither water nor air can take, whatever its
        limit: a limit is no reason to refrigerate, as the refrigerator's heat
        needs the same water."""
        T, offered = _without_pockets(cooling, is_hot=False)
        if offered[-1] <= 0.0:
            return 0.0
        return float(self.ambient.duties(T, offered)[-1])

    def charge(self, heating: CascadeWithAir, cooling: CascadeWithAir) -> UtilityCharge:
        """What the ``heating`` a condenser cascade leaves and the ``cooling``
        an evaporator cascade leaves cost, with the heat the condensers reject
        to ambient."""
        cost = np.zeros(2)
        T, wanted = _without_pockets(heating, is_hot=True, more=self.untargeted)
        # The reject serves the heating that is not the machine's load, too.
        served = float(wanted[-1])
        wanted = wanted - served
        if self.uses is not None:
            T, wanted = over_their_ranges(T, wanted, **self.uses[0], is_hot=True)
        if wanted[0] > 0.0:
            bought = self.hot.duties(T, wanted)
            cost += bought @ self.hot_rates
            # What no level is hot enough for costs what the dearest does.
            unserved = max(float(wanted[0]) - float(bought.sum()), 0.0)
            cost += unserved * self.hot_rates[np.argmax(self.hot_rates[:, 0])]
        T, offered = _without_pockets(cooling, is_hot=False)
        if self.uses is not None:
            T, offered = over_their_ranges(T, offered, **self.uses[1], is_hot=False)
        rejected = float(heating.Q_air_sink + heating.Q_cooling_water)
        rejected = max(rejected - served, 0.0)
        over = float(offered[-1]) + rejected > self.room
        cost += (self.tight if over else self.cold).charge(T, offered, rejected)
        return UtilityCharge(float(cost[0]) / 1000.0, float(cost[1]))


def case_bill(
    base_target,
    config: Configuration,
    period_idx: int,
    *,
    is_direct: bool,
    to_water: bool = True,
) -> CaseBill:
    """The bill of ``base_target``'s utilities in a period. A search keeps
    ``HPR_DT_CONT`` between the machine and the process, or between it and the
    utilities where it works on those (not ``is_direct``)."""
    costing, hpr = config.costing, config.hpr
    carbon_price = float(costing.carbon_price)

    def side(utilities, is_hot: bool) -> Side:
        away = float(hpr.dt_cont) * (1.0 if is_hot else -1.0)
        shifted, own = (
            utility_side(
                utilities,
                period_idx,
                is_hot=is_hot,
                is_real_temperatures=real,
                by_price=config.direct.utility_order == "price",
                carbon_price=carbon_price,
            )
            for real in (False, True)
        )
        pieces = shifted.pieces
        if not is_direct:
            # There the utilities are the process: a hot one is a cold stream.
            pieces = [
                tuple(
                    (2.0 * a - c, 2.0 * b - d, share)
                    for (a, b, share), (c, d, _) in zip(real, moved, strict=True)
                )
                for real, moved in zip(own.pieces, shifted.pieces, strict=True)
            ]
        return shifted._replace(
            pieces=[
                tuple((a + away, b + away, share) for a, b, share in each)
                for each in pieces
            ]
        )

    def rates(utilities) -> np.ndarray:
        return np.array(
            [
                (
                    price_at(utility, period_idx, carbon_price),
                    accounted_emission_factor(utility, period_idx),
                )
                for utility in utilities
            ]
        ).reshape(-1, 2)

    def cooling(need: float) -> Cooling:
        cold = base_target.cold_utilities
        if not is_direct:
            wanted = wanted_of_the_mains(base_target)[1]
            cold = chillers_at_their_duty(cold, wanted, period_idx)
        cold = with_ambient_sink(cold, config, period_idx)
        cold = tuple(priced_at_need(cold, need, period_idx))
        places = [(getattr(u, AMBIENT_ORDER, None) or {}) for u in cold]
        coolers = sorted(
            (i for i, place in enumerate(places) if period_idx in place),
            key=lambda i: places[i][period_idx],
        )
        factor = float(costing.utility_emission_factor)
        beyond = np.array(
            [float(costing.utility_price) + carbon_price * factor, factor]
        )
        costs, levels = rates(cold), side(cold, False)
        sink = ambient_sink(cold, period_idx)
        if sink is not None:
            at = next(i for i, utility in enumerate(cold) if utility is sink)
            for i in {at, *coolers}:
                costs[i] = _cooler_rate(costs[i], costing)
            if np.isinf(levels.limits[at]):
                beyond = costs[at]
        return Cooling(levels, costs, tuple(coolers), beyond)

    hot = tuple(base_target.hot_utilities)
    hot_rates = rates(hot)
    if costing.hpr_price_ratio_heat_to_ele is not None:
        electricity = effective_electricity_price(costing)
        hot_rates[:, 0] = float(costing.hpr_price_ratio_heat_to_ele) * electricity
    cold = cooling(0.0)
    levels = [cold.side.pieces[i] for i in cold.coolers]
    if hpr.ambient_air_enabled:
        air = float(config.environment.temperature) + float(hpr.dt_env_cont)
        levels.append(((air, air + 0.01, 1.0),))
    if not levels:
        water = (
            float(costing.hpr_cooling_water_temperature)
            + float(costing.hpr_cooling_water_dt_min)
            - float(hpr.dt_cont)
        )
        levels.append(((water, water + 0.01, 1.0),))
    margin = cooling_margin(base_target.cold_utilities, period_idx)
    uses = None
    if not is_direct:
        bought = base_target.hot_utilities, base_target.cold_utilities
        uses = tuple(
            without_a_machine(mains, settled, side(mains, is_hot), period_idx)
            for mains, settled, is_hot in zip(
                wanted_of_the_mains(base_target), bought, (True, False), strict=True
            )
        )
    return CaseBill(
        hot=side(hot, True),
        uses=uses,
        hot_rates=hot_rates,
        cold=cold,
        tight=cold if margin is None else cooling(np.inf),
        room=np.inf
        if margin is None
        else margin.room + float(base_target.cold_utility_target),
        ambient=_ambient_side(levels),
        water=_water(
            base_target.cold_utilities,
            cold.coolers,
            period_idx,
            coldest=min(float(config.environment.temperature), 0.0),
        )
        if to_water
        else None,
    )


def _water(cold_utilities, coolers, period_idx: int, *, coldest: float) -> Water | None:
    """The first of the ``coolers``, where the case itself gives one and it is
    no brine, which starts below the ``coldest`` (degC) water or air."""
    given = tuple(cold_utilities)
    if not coolers or coolers[0] >= len(given) or is_default_utility(given[coolers[0]]):
        return None
    cooler = given[coolers[0]]
    supply = float(cooler.supply_temperature[period_idx])
    if supply < coldest:
        return None
    return Water(
        supply,
        float(cooler.target_temperature[period_idx]),
        float(cooler.effective_delta_t_contribution[period_idx]),
    )


def _ambient_side(levels) -> Side:
    """The ``levels`` at which water and air take heat, the coldest first as it
    can take the most, and one that takes at a cost what they cannot."""
    count = len(levels)
    return Side(
        is_hot=False,
        pieces=[*levels, ((-1000.0, -999.99, 1.0),)],
        order=[*np.argsort([_coldest(level) for level in levels]), count],
        limits=np.full(count + 1, np.inf),
        chillers=np.zeros(count + 1, dtype=bool),
        costs=np.append(np.zeros(count), 1.0),
    )


def _coldest(pieces) -> float:
    """The lowest temperature of a level's ``pieces``."""
    return min(end for piece in pieces for end in piece[:2])


def _cooler_rate(rate: np.ndarray, costing) -> np.ndarray:
    """An ambient cooler's price and emission factor as
    ``COSTING_HPR_PRICE_RATIO_COOLING_WATER_TO_ELE`` and
    ``COSTING_HPR_COOLING_WATER_EMISSION_FACTOR`` set them, else its own."""
    carbon_price = float(costing.carbon_price)
    price, factor = rate[0] - carbon_price * rate[1], rate[1]
    ratio = costing.hpr_price_ratio_cooling_water_to_ele
    if ratio is not None:
        price = float(ratio) * float(costing.hpr_ele_price)
    if costing.hpr_cooling_water_emission_factor is not None:
        factor = float(costing.hpr_cooling_water_emission_factor)
    return np.array([price + carbon_price * factor, factor])


def _without_pockets(cascade: CascadeWithAir, *, is_hot: bool, more=None):
    """The falling temperatures of a cascade and the heat (kW) still wanted
    below each (``is_hot``), or still on offer above each, with ``more`` heat
    wanted besides."""
    T, H = cascade.temperatures, cascade.flows
    if T is None:
        T, H = np.array([1.0, 0.0]), np.zeros(2)
    if more is not None:
        rising = np.union1d(T, more[0])
        H = np.interp(rising, T[::-1], H[::-1])
        H = (H + np.interp(rising, more[0][::-1], more[1][::-1]))[::-1]
        T = rising[::-1]
    if not is_hot:
        T, H = T[::-1], H[::-1]
    least = np.minimum.accumulate(H)
    # Where the flow falls back below its least, the curve is flat to there.
    into = np.flatnonzero((H[1:] < least[:-1]) & (least[:-1] < H[:-1]))
    if into.size:
        part = (H[into] - least[into]) / (H[into] - H[into + 1])
        T = np.insert(T, into + 1, T[into] + part * (T[into + 1] - T[into]))
        least = np.insert(least, into + 1, least[into])
    if not is_hot:
        return T[::-1], least[::-1]
    return T, least
