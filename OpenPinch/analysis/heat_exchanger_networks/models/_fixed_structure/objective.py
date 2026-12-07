"""The fixed-structure objectives: operating, capital and retrofit cost."""

from __future__ import annotations

from typing import Any

from .common import (
    _sum,
)
from .preprocessing import (
    utility_profile,
)
from .spec import (
    HEATER,
)


def set_fixed_structure_objective(owner) -> None:
    goal = owner.minimisation_goal
    if goal == "total utility":
        owner.objective_expression = _weighted(
            owner, [_sum(owner.q_u[n]) for n in range(owner.N_periods)]
        )
    elif goal == "total area":
        owner.objective_expression = _sum(list(owner.area_r) + list(owner.area_u))
    elif goal in {"rating", "utility cost"}:
        owner.objective_expression = operating_cost_expression(owner)
    elif goal == "retrofit":
        owner.objective_expression = operating_cost_expression(
            owner
        ) + retrofit_capital_expression(owner)
    else:
        owner.objective_expression = operating_cost_expression(
            owner
        ) + capital_cost_expression(owner)
    owner._minimise(owner.objective_expression)


def operating_cost_expression(owner):
    """Weighted utility cost; segmented utilities pay their segment prices."""

    return _weighted(
        owner,
        [
            _sum(
                [
                    _utility_cost_term(owner, n, e)
                    for e in range(len(owner.spec.utilities))
                ]
            )
            for n in range(owner.N_periods)
        ],
    )


def _utility_cost_term(owner, n: int, e: int):
    match = owner.spec.utilities[e]
    own = utility_profile(owner, n, match)
    if own is None:
        return _utility_price(owner, n, e) * owner.q_u[n][e]
    return owner.utility_fraction[n][e] * own.cost(owner.utility_outlet[n][e])


def capital_cost_expression(owner):
    """Exchanger capital on the common areas (unit costs are constant)."""

    terms = [
        _area_cost(owner.A_coeff[0], owner.A_exp[0], area) for area in owner.area_r
    ]
    for e, area in enumerate(owner.area_u):
        coeff, exponent = _utility_area_cost_parameters(owner, e)
        terms.append(_area_cost(coeff, exponent, area))
    return _sum(terms) + fixed_unit_cost(owner)


def retrofit_capital_expression(owner):
    """Annualised area cost of the area a retrofit adds (fixed costs apart)."""

    return _sum(_added_area_costs(owner, owner.added_area_r, owner.added_area_u))


def _added_area_costs(owner, recovery, utilities) -> list:
    terms = [
        _area_cost(owner.A_coeff[0], owner.A_exp[0], added)
        for added in recovery
        if not _is_zero(added)
    ]
    for e, added in enumerate(utilities):
        if not _is_zero(added):
            coeff, exponent = _utility_area_cost_parameters(owner, e)
            terms.append(_area_cost(coeff, exponent, added))
    return terms


def _is_zero(value: Any) -> bool:
    return isinstance(value, int | float) and value == 0.0


def fixed_unit_cost(owner) -> float:
    unit = float(owner.unit_cost[0]) * len(owner.spec.recovery)
    for match in owner.spec.utilities:
        unit += float(
            owner.hu_unit_cost[0] if match.side == HEATER else owner.cu_unit_cost[0]
        )
    return unit


def _area_cost(coeff, exponent, area):
    coeff = float(coeff)
    exponent = float(exponent)
    if exponent == 1.0:
        return coeff * area
    return coeff * (area + 1e-6) ** exponent


def _utility_area_cost_parameters(owner, e: int) -> tuple[float, float]:
    if owner.spec.utilities[e].side == HEATER:
        return float(owner.hu_coeff[0]), float(owner.hu_exp[0])
    return float(owner.cu_coeff[0]), float(owner.cu_exp[0])


def _utility_price(owner, n: int, e: int) -> float:
    match = owner.spec.utilities[e]
    prices = owner.hu_cost_period if match.side == HEATER else owner.cu_cost_period
    return float(prices[n][match.utility])


def _weighted(owner, values):
    weights = [float(w) for w in owner.period_weights]
    total = sum(weights) or 1.0
    return _sum([weights[n] / total * values[n] for n in range(owner.N_periods)])
