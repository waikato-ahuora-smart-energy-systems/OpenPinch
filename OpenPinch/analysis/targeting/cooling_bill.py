"""What the cooling that a machine leaves costs on the case's own utilities.

The searches of the heat pump and ORC targets charge each candidate here, by the
fill their finished targets use (``settlement.Side``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from ...domain.configuration import Configuration
from ...domain.emission_accounting import accounted_emission_factor
from ..settlement import Side
from .utilities import (
    AMBIENT_ORDER,
    ambient_sink,
    price_at,
    priced_at_need,
    with_ambient_sink,
)

__all__ = ["Cooling", "case_cooling", "without_pockets", "utility_rates"]


class Cooling(NamedTuple):
    """The cold utilities of a case in one period: their levels, a row a utility
    of its price ($/MWh, carbon in) and emission factor (kg/kWh), the ambient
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


def case_cooling(
    cold_utilities,
    config: Configuration,
    period_idx: int,
    *,
    need: float,
    side: Callable[..., Side],
    cooler_rate: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Cooling:
    """The ``Cooling`` of ``cold_utilities`` at the prices of a case that needs
    ``need`` kW. ``side`` gives the levels of a collection, and ``cooler_rate``
    what a machine's own settings make of an ambient cooler's rates."""
    costing = config.costing
    carbon_price = float(costing.carbon_price)
    cold = with_ambient_sink(cold_utilities, config, period_idx)
    cold = tuple(priced_at_need(cold, need, period_idx))
    places = [(getattr(u, AMBIENT_ORDER, None) or {}) for u in cold]
    coolers = sorted(
        (i for i, place in enumerate(places) if period_idx in place),
        key=lambda i: places[i][period_idx],
    )
    factor = float(costing.utility_emission_factor)
    beyond = np.array([float(costing.utility_price) + carbon_price * factor, factor])
    rates, levels = utility_rates(cold, period_idx, carbon_price), side(cold)
    sink = ambient_sink(cold, period_idx)
    if sink is not None:
        at = next(i for i, utility in enumerate(cold) if utility is sink)
        if cooler_rate is not None:
            for i in {at, *coolers}:
                rates[i] = cooler_rate(rates[i])
        if np.isinf(levels.limits[at]):
            beyond = rates[at]
    return Cooling(levels, rates, tuple(coolers), beyond)


def utility_rates(utilities, period_idx: int, carbon_price: float) -> np.ndarray:
    """A row a utility of its price ($/MWh, carbon in) and emission factor
    (kg/kWh) in a period."""
    return np.array(
        [
            (
                price_at(utility, period_idx, carbon_price),
                accounted_emission_factor(utility, period_idx),
            )
            for utility in utilities
        ]
    ).reshape(-1, 2)


def without_pockets(T: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The least of the flow ``H`` (kW) up to each of ``T``, both read from the
    end where the utilities serve, with the temperatures where a pocket closes."""
    least = np.minimum.accumulate(H)
    # Where the flow falls back below its least, the curve is flat to there.
    into = np.flatnonzero((H[1:] < least[:-1]) & (least[:-1] < H[:-1]))
    if into.size:
        part = (H[into] - least[into]) / (H[into] - H[into + 1])
        T = np.insert(T, into + 1, T[into] + part * (T[into + 1] - T[into]))
        least = np.insert(least, into + 1, least[into])
    return T, least
