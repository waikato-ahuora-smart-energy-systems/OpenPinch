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


__all__ = ["drawn_price", "period_heat_price"]
