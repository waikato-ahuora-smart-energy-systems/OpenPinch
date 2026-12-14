"""The price of the heat a zone's utilities carry."""

from __future__ import annotations

import numpy as np


def drawn_price(utilities, weights=None, carbon_price: float = 0.0) -> float | None:
    """The price ($/MWh) of the heat ``utilities`` carry: each period's
    price weighted by the duty drawn in it and the period's weight
    (``weights``, equal when ``None``), over every utility and period; with
    no duty drawn, the cheapest in the periods ``weights`` selects; with no
    utility, ``None``. Each price is the utility's effective price, its
    carbon (``carbon_price`` times its emission factor) priced in."""
    cost = drawn = 0.0
    cheapest = None
    for utility in utilities or ():
        prices = np.atleast_1d(np.asarray(utility.price.to("$/MWh").value, float))
        carbon = float(carbon_price) * float(getattr(utility, "emission_factor", 0.0))
        if carbon != 0.0:
            prices = prices + carbon
        duties = np.atleast_1d(np.asarray(utility.heat_flow.value, float))
        periods = max(prices.size, duties.size)
        prices, duties = np.resize(prices, periods), np.resize(duties, periods)
        each = (
            np.full(periods, 1.0 / periods)
            if weights is None or len(weights) != periods
            else np.asarray(weights, float)
        )
        duties = np.maximum(duties, 0.0) * each
        cost += float(np.sum(prices * duties))
        drawn += float(np.sum(duties))
        # The fallback is the cheapest of the periods the weights select.
        selected = prices[each > 0.0] if np.any(each > 0.0) else prices
        lowest = float(np.min(selected))
        cheapest = lowest if cheapest is None else min(cheapest, lowest)
    if cheapest is None:
        return None
    return cost / drawn if drawn > 0.0 else cheapest


def drawn_emission_factor(utilities, weights=None) -> float:
    """The emission factor (kg CO2/kWh) of the heat ``utilities`` carry: each
    utility's factor weighted by the duty it draws in each period, at the
    period's weight (``weights``, equal when ``None``), as ``drawn_price``
    weights prices; with no duty drawn, the cheapest utility's; with no
    utility, 0."""
    emitted = drawn = 0.0
    cheapest = None
    for utility in utilities or ():
        factor = float(getattr(utility, "emission_factor", 0.0))
        duties = np.atleast_1d(np.asarray(utility.heat_flow.value, float))
        each = (
            np.full(duties.size, 1.0 / duties.size)
            if weights is None or len(weights) != duties.size
            else np.asarray(weights, float)
        )
        duty = float(np.sum(np.maximum(duties, 0.0) * each))
        emitted += factor * duty
        drawn += duty
        price = float(np.min(utility.price.to("$/MWh").value))
        if cheapest is None or price < cheapest[0]:
            cheapest = (price, factor)
    if drawn > 0.0:
        return emitted / drawn
    return 0.0 if cheapest is None else cheapest[1]


def period_heat_price(
    base_target, period_idx: int, periods: int, carbon_price: float = 0.0
) -> float | None:
    """The price ($/MWh) of the hot utility ``base_target`` draws in its
    period ``period_idx`` of ``periods``: the heat a heat pump displaces
    (review finding 28), its carbon at ``carbon_price`` priced in."""
    weights = None
    if periods > 1:
        weights = tuple(1.0 if n == period_idx else 0.0 for n in range(periods))
    return drawn_price(
        getattr(base_target, "hot_utilities", None),
        weights=weights,
        carbon_price=carbon_price,
    )


def period_heat_emission_factor(base_target, period_idx: int, periods: int) -> float:
    """The emission factor (kg CO2/kWh) of the hot utility ``base_target``
    draws in its period ``period_idx`` of ``periods``."""
    weights = None
    if periods > 1:
        weights = tuple(1.0 if n == period_idx else 0.0 for n in range(periods))
    return drawn_emission_factor(
        getattr(base_target, "hot_utilities", None), weights=weights
    )


__all__ = [
    "drawn_emission_factor",
    "drawn_price",
    "period_heat_emission_factor",
    "period_heat_price",
]
