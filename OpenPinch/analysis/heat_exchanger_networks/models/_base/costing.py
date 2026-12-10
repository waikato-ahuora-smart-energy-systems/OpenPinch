"""Period-total and cost roll-ups shared by the PDM and StageWise models."""

from __future__ import annotations

from collections.abc import Sequence

from ...costing import area_cost, weighted_mean


def set_period_totals_and_costs(owner, q_h, q_c, q_r) -> None:
    """Set per-period duty totals and the operating, capital and area costs."""

    # q_h is [period][cold][utility] and q_c [period][hot][utility].
    owner.Q_hu_by_utility_by_period = [
        [sum(q_h[n][j][u] for j in range(owner.J)) for u in range(owner.NHU)]
        for n in range(owner.N_periods)
    ]
    owner.Q_cu_by_utility_by_period = [
        [sum(q_c[n][i][u] for i in range(owner.I)) for u in range(owner.NCU)]
        for n in range(owner.N_periods)
    ]
    owner.Q_hu_total_by_period = [
        sum(owner.Q_hu_by_utility_by_period[n]) for n in range(owner.N_periods)
    ]
    owner.Q_cu_total_by_period = [
        sum(owner.Q_cu_by_utility_by_period[n]) for n in range(owner.N_periods)
    ]
    owner.Q_r_total_by_period = [
        sum(
            q_r[n][i][j][k]
            for k in range(owner.S)
            for j in range(owner.J)
            for i in range(owner.I)
        )
        for n in range(owner.N_periods)
    ]
    owner.Q_hu_total = _weighted_numeric_average(owner, owner.Q_hu_total_by_period)
    owner.Q_cu_total = _weighted_numeric_average(owner, owner.Q_cu_total_by_period)
    owner.Q_r_total = _weighted_numeric_average(owner, owner.Q_r_total_by_period)

    owner.operating_cost_by_period = [
        owner._utilities_cost_value("hot", n, owner.Q_hu_by_utility_by_period[n])
        + owner._utilities_cost_value("cold", n, owner.Q_cu_by_utility_by_period[n])
        for n in range(owner.N_periods)
    ]
    owner.weighted_operating_cost_value = _weighted_numeric_average(
        owner, owner.operating_cost_by_period
    )
    owner.capital_cost_value = (
        owner.unit_cost[0] * owner.n_units
        + _recovery_area_cost(owner)
        + _utility_area_cost(owner, "hot")
        + _utility_area_cost(owner, "cold")
    )
    owner.hu_cost_total = _weighted_numeric_average(
        owner,
        [
            owner._utilities_cost_value("hot", n, owner.Q_hu_by_utility_by_period[n])
            for n in range(owner.N_periods)
        ],
    )
    owner.cu_cost_total = _weighted_numeric_average(
        owner,
        [
            owner._utilities_cost_value("cold", n, owner.Q_cu_by_utility_by_period[n])
            for n in range(owner.N_periods)
        ],
    )
    owner.recovery_area_cost_total = _recovery_area_cost(owner)
    owner.hu_area_cost_total = _utility_area_cost(owner, "hot")
    owner.cu_area_cost_total = _utility_area_cost(owner, "cold")


def _recovery_area_cost(owner) -> float:
    """Return the area cost of every recovery exchanger (``costing.area_cost``)."""
    return area_cost(
        owner.A_coeff[0],
        owner.A_exp[0],
        (
            owner.area_r[i][j][k]
            for k in range(owner.S)
            for j in range(owner.J)
            for i in range(owner.I)
        ),
    )


def _utility_area_cost(owner, side: str) -> float:
    """Return the area cost of every heater or cooler.

    A stream-end unit is one per (stream, utility); a stage-wise model's
    staged units (``area_hs``, ``area_cs``) add one per boundary.
    """
    if side == "hot":
        coefficient, exponent, areas = owner.hu_coeff[0], owner.hu_exp[0], owner.area_hu
        staged = getattr(owner, "area_hs", [])
    else:
        coefficient, exponent, areas = owner.cu_coeff[0], owner.cu_exp[0], owner.area_cu
        staged = getattr(owner, "area_cs", [])
    return area_cost(
        coefficient,
        exponent,
        (area for row in areas for area in row),
        (area for row in staged for by_k in row for area in by_k),
    )


def _weighted_numeric_average(owner, values: Sequence[float]) -> float:
    return weighted_mean(
        [owner.period_weights[n] for n in range(owner.N_periods)],
        [values[n] for n in range(owner.N_periods)],
        total=owner.period_weight_sum,
    )
