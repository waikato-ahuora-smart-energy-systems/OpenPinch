"""The price of the heat a zone's utilities carry."""

from __future__ import annotations

import numpy as np

from ...targeting.utilities import ACCOUNTED_EMISSION_FACTOR


def _accounted_factors(utility) -> np.ndarray:
    """The emission factor (kg/kWh) ``utility``'s duty is accounted at, one
    value or one per period: the factor rejection pricing accounted it at
    where it did (a repriced cold utility emits as the ambient sink it
    leaves through; review finding 24), else its own."""
    accounted = getattr(utility, ACCOUNTED_EMISSION_FACTOR, None)
    if accounted:
        return np.atleast_1d(np.asarray(accounted, float))
    return np.atleast_1d(np.asarray(getattr(utility, "emission_factor", 0.0), float))


def drawn_price(utilities, weights=None, carbon_price: float = 0.0) -> float | None:
    """The price ($/MWh) of the heat ``utilities`` carry: each period's
    price weighted by the duty drawn in it and the period's weight
    (``weights``, equal when ``None``), over every utility and period; with
    no duty drawn, the cheapest in the periods ``weights`` selects; with no
    utility, ``None``. Each price is the utility's effective price, its
    carbon (``carbon_price`` times its emission factor, one value or one per
    period) priced in."""
    cost = drawn = 0.0
    cheapest = None
    for utility in utilities or ():
        prices = np.atleast_1d(np.asarray(utility.price.to("$/MWh").value, float))
        factors = _accounted_factors(utility)
        duties = np.atleast_1d(np.asarray(utility.heat_flow.value, float))
        periods = max(prices.size, duties.size, factors.size)
        prices, duties = np.resize(prices, periods), np.resize(duties, periods)
        carbon = float(carbon_price) * np.resize(factors, periods)
        if np.any(carbon != 0.0):
            prices = prices + carbon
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


def drawn_emission_factor(utilities, weights=None, carbon_price: float = 0.0) -> float:
    """The emission factor (kg CO2/kWh) of the heat ``utilities`` carry: each
    utility's factor weighted by the duty it draws in each period, at the
    period's weight (``weights``, equal when ``None``), as ``drawn_price``
    weights prices; with no duty drawn, the factor of the utility and period
    ``drawn_price`` falls back to (the cheapest effective price, carbon at
    ``carbon_price``, in the periods the weights select); with no utility,
    0. A factor is one value or one per period."""
    emitted = drawn = 0.0
    cheapest = None
    for utility in utilities or ():
        prices = np.atleast_1d(np.asarray(utility.price.to("$/MWh").value, float))
        factors = _accounted_factors(utility)
        duties = np.atleast_1d(np.asarray(utility.heat_flow.value, float))
        periods = max(prices.size, duties.size, factors.size)
        prices, duties = np.resize(prices, periods), np.resize(duties, periods)
        factors = np.resize(factors, periods)
        each = (
            np.full(periods, 1.0 / periods)
            if weights is None or len(weights) != periods
            else np.asarray(weights, float)
        )
        duty = np.maximum(duties, 0.0) * each
        emitted += float(np.sum(factors * duty))
        drawn += float(np.sum(duty))
        # The fallback is drawn_price's: the cheapest effective price of
        # the periods the weights select, and that period's factor.
        effective = prices + float(carbon_price) * factors
        selected = np.flatnonzero(each > 0.0) if np.any(each > 0.0) else None
        candidates = np.arange(periods) if selected is None else selected
        n = int(candidates[np.argmin(effective[candidates])])
        if cheapest is None or effective[n] < cheapest[0]:
            cheapest = (float(effective[n]), float(factors[n]))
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


def period_heat_emission_factor(
    base_target, period_idx: int, periods: int, carbon_price: float = 0.0
) -> float:
    """The emission factor (kg CO2/kWh) of the hot utility ``base_target``
    draws in its period ``period_idx`` of ``periods``, falling back as
    ``period_heat_price`` does at ``carbon_price``."""
    weights = None
    if periods > 1:
        weights = tuple(1.0 if n == period_idx else 0.0 for n in range(periods))
    return drawn_emission_factor(
        getattr(base_target, "hot_utilities", None),
        weights=weights,
        carbon_price=carbon_price,
    )


__all__ = [
    "drawn_emission_factor",
    "drawn_price",
    "period_heat_emission_factor",
    "period_heat_price",
]
