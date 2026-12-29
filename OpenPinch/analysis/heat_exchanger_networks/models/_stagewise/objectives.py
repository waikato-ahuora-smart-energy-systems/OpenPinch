"""StageWise objective construction."""

from __future__ import annotations

import math

from ....heat_transfer import chen_lmtd
from ...indexing import build_index_grid
from .._base import approach as _approach
from .._base import end_utilities as _ends
from .._base import piecewise as _piecewise
from .._base import utility_axis as _utility_axis
from . import heat_pump_block as _heat_pumps
from . import site_utilities as _site
from . import staged_utilities as _staged

# m^2 added to a shared area under its cost exponent: a unit with no duty has
# zero area, where the cost's derivative is infinite and stops Ipopt. At
# 1e-8 the slope there was still steep enough that Ipopt's restoration phase
# failed at feasible points. The cost of 1e-4 m^2 per idle unit is negligible.
_SHARED_AREA_OFFSET = 1e-4


def set_obj(owner) -> None:
    """Attach source StageWise objective expressions unchanged."""

    if getattr(owner, "N_periods", 1) > 1:
        if owner.minimisation_goal == "hot utility":
            owner.m.Minimize(
                _approach._weighted_state_average(
                    owner,
                    [
                        owner.m.sum(_side_loads(owner, "hot", n))
                        for n in range(owner.N_periods)
                    ],
                )
            )
        elif owner.minimisation_goal == "cold utility":
            owner.m.Minimize(
                _approach._weighted_state_average(
                    owner,
                    [
                        owner.m.sum(_side_loads(owner, "cold", n))
                        for n in range(owner.N_periods)
                    ],
                )
            )
        elif owner.minimisation_goal == "total utility":
            owner.m.Minimize(
                _approach._weighted_state_average(
                    owner,
                    [
                        owner.m.sum(_side_loads(owner, "hot", n))
                        + owner.m.sum(_side_loads(owner, "cold", n))
                        for n in range(owner.N_periods)
                    ],
                )
            )
        elif owner.minimisation_goal == "utility costs":
            hot_costs = [
                _utilities_cost_expression(
                    owner,
                    "hot",
                    n,
                    _utility_totals(owner, "hot", n),
                )
                for n in range(owner.N_periods)
            ]
            cold_costs = [
                _utilities_cost_expression(
                    owner,
                    "cold",
                    n,
                    _utility_totals(owner, "cold", n),
                )
                for n in range(owner.N_periods)
            ]
            owner.m.Minimize(
                _approach._weighted_state_average(
                    owner,
                    [hot_costs[n] + cold_costs[n] for n in range(owner.N_periods)],
                )
            )
        elif owner.minimisation_goal == "heat recovery":
            owner.m.Maximize(
                _approach._weighted_state_average(
                    owner,
                    [
                        owner.m.sum(
                            [
                                owner.Q_r_by_period[n][i][j][k]
                                for i in range(owner.I)
                                for j in range(owner.J)
                                for k in range(owner.S)
                            ]
                        )
                        for n in range(owner.N_periods)
                    ],
                )
            )
        elif owner.minimisation_goal == "dQ/dA obj":
            owner.m.Minimize(
                _approach._weighted_state_average(
                    owner,
                    [sum(_side_loads(owner, "hot", n)) for n in range(owner.N_periods)],
                )
                - owner.HU_target
            )
        elif owner.minimisation_goal in {"total cost", "variable total cost"}:
            _set_total_cost_objective(owner)
        else:
            _raise_unsupported_goal(owner)
        return

    if owner.minimisation_goal == "hot utility":
        owner.m.Minimize(owner.m.sum(_side_loads(owner, "hot", 0)))
    elif owner.minimisation_goal == "cold utility":
        owner.m.Minimize(owner.m.sum(_side_loads(owner, "cold", 0)))
    elif owner.minimisation_goal == "total utility":
        owner.m.Minimize(
            owner.m.sum(_side_loads(owner, "hot", 0))
            + owner.m.sum(_side_loads(owner, "cold", 0))
        )
    elif owner.minimisation_goal == "utility costs":
        hot_cost = _utilities_cost_expression(
            owner, "hot", 0, _utility_totals(owner, "hot", 0)
        )
        cold_cost = _utilities_cost_expression(
            owner, "cold", 0, _utility_totals(owner, "cold", 0)
        )
        owner.m.Minimize(hot_cost + cold_cost)
    elif owner.minimisation_goal == "heat recovery":
        owner.m.Maximize(
            owner.m.sum(
                [
                    owner.Q_r[i][j][k]
                    for i in range(owner.I)
                    for j in range(owner.J)
                    for k in range(owner.S)
                ]
            )
        )
    elif owner.minimisation_goal == "dQ/dA obj":
        owner.m.Minimize(sum(_side_loads(owner, "hot", 0)) - owner.HU_target)
    elif owner.minimisation_goal in {"total cost", "variable total cost"}:
        _set_total_cost_objective(owner)
    else:
        _raise_unsupported_goal(owner)


def _utility_loads(grid) -> list:
    """Flatten a ``[stream][utility]`` duty grid into one list of loads."""
    return [load for row in grid for load in row]


def _side_loads(owner, side: str, n: int) -> list:
    """Every heater (or cooler) duty in period n, stream-end and staged."""
    grid = owner.Q_h_by_period[n] if side == "hot" else owner.Q_c_by_period[n]
    count = owner.NHU if side == "hot" else owner.NCU
    return _utility_loads(grid) + [
        load
        for u in range(count)
        for load in _staged.staged_utility_loads(owner, side, n, u)
    ]


def _utility_totals(owner, side: str, n: int) -> list:
    """Return each utility's total duty over its heaters or coolers in period n."""
    grid = owner.Q_h_by_period[n] if side == "hot" else owner.Q_c_by_period[n]
    count = owner.NHU if side == "hot" else owner.NCU
    return [
        owner.m.sum(
            [row[u] for row in grid] + _staged.staged_utility_loads(owner, side, n, u)
        )
        for u in range(count)
    ]


def _utilities_cost_expression(owner, side: str, n: int, totals):
    """Return the summed cost expression of each utility's total duty.

    A site model costs the period's site utility balance instead: its
    imports on the hot side, its dumps and letdowns on the cold side
    (``site_utilities.py``).
    """
    if getattr(owner, "site_utilities", None) is not None:
        hot = totals if side == "hot" else _utility_totals(owner, "hot", n)
        cold = totals if side == "cold" else _utility_totals(owner, "cold", n)
        hot_cost, cold_cost = _site.site_costs(owner, n, hot, cold)
        return hot_cost if side == "hot" else cold_cost
    return sum(
        _piecewise._utility_cost_expression(owner, side, n, total, utility=u)
        for u, total in enumerate(totals)
    )


def _heater_terminal_differences(owner, n: int, j: int, u: int):
    """Return a heater's (hot-end, cold-end) temperature differences."""
    enters, leaves = _ends.modelled_ends(owner, "hot", n, j, u)
    return (
        owner.T_hu_in_period[n][u] - leaves,
        owner.T_hu_out_period[n][u] - enters,
    )


def _cooler_terminal_differences(owner, n: int, i: int, u: int):
    """Return a cooler's (hot-end, cold-end) temperature differences."""
    enters, leaves = _ends.modelled_ends(owner, "cold", n, i, u)
    return (
        enters - owner.T_cu_out_period[n][u],
        leaves - owner.T_cu_in_period[n][u],
    )


_CHEN_DELTA_SMOOTHING = 1e-4


def _chen_mean(delta_1, delta_2):
    """Return Chen's approximation of the log-mean temperature difference.

    Each temperature difference goes through a smooth max with zero, so a
    heater or cooler at zero duty, whose approaches are unconstrained, cannot
    take the cube root of a negative number. For an exchanger in use the
    differences are of order 1 to 1e2 K and the smoothing changes nothing
    measurable. Smoothing the base instead squares values of up to about
    1e12 K^6, beyond what Couenne's bound tightening resolves.
    """
    return chen_lmtd(_smooth_positive(delta_1), _smooth_positive(delta_2))


def _written_to_close(owner) -> bool:
    """Whether the model takes the form that Couenne closes: one with a
    utility in segments. In the usual form of the same equations Couenne
    branches without end, or calls the model infeasible, on more than a
    quarter of the small cases tried. Other models keep the usual form, which
    the Couenne tests cover."""
    return getattr(owner, "solver", None) == "couenne" and any(
        _utility_axis._any_utility_segmented(owner, side) for side in ("hot", "cold")
    )


def _unit_mean(owner, differences):
    """``_chen_mean`` of a heater's or cooler's two ``differences``, without
    the smooth max on an end whose bounds keep it above zero in a model
    ``_written_to_close``."""
    if not _written_to_close(owner):
        return _chen_mean(*differences)
    from pyomo.contrib.fbbt.fbbt import compute_bounds_on_expr

    def smooth(delta):
        lowest, _highest = compute_bounds_on_expr(delta)
        above = lowest is not None and lowest > 0.0
        return delta if above else _smooth_positive(delta)

    return chen_lmtd(*map(smooth, differences))


def _smooth_positive(delta):
    return 0.5 * (delta + (delta**2 + _CHEN_DELTA_SMOOTHING**2) ** 0.5)


def _raise_unsupported_goal(owner) -> None:
    raise ValueError(
        f"Unsupported StageWise minimisation goal: {owner.minimisation_goal!r}."
    )


def _set_total_cost_objective(owner) -> None:
    if getattr(owner, "N_periods", 1) == 1:
        _set_source_total_cost_objective(owner)
        return
    _set_multiperiod_total_cost_objective(owner)


def _set_source_total_cost_objective(owner) -> None:
    owner.hu_cost_total = owner.m.Intermediate(
        _utilities_cost_expression(
            owner,
            "hot",
            0,
            _utility_totals(owner, "hot", 0),
        ),
    )
    owner.cu_cost_total = owner.m.Intermediate(
        _utilities_cost_expression(
            owner,
            "cold",
            0,
            _utility_totals(owner, "cold", 0),
        ),
    )
    # Post-processing overwrites hu_cost_total and cu_cost_total with costs
    # recomputed from the duties; verify() checks the solver's own against them.
    owner.hu_cost_solver_by_period = [owner.hu_cost_total]
    owner.cu_cost_solver_by_period = [owner.cu_cost_total]
    owner.recovery_area_cost_filtered = [
        [0 for _j in range(owner.J)] for _k in range(owner.S)
    ]
    for k in range(owner.S):
        for j in range(owner.J):
            allowed_hots = [i for i in range(owner.I) if owner.z_allowed[i][j][k] > 0]
            if sum(owner.z_allowed[i][j][k] for i in range(owner.I)) > 0:
                owner.recovery_area_cost_filtered[k][j] = owner.m.Intermediate(
                    owner.A_coeff[0]
                    * sum(
                        (
                            (
                                owner.Q_r[i][j][k]
                                / (
                                    owner.U_r[i][j]
                                    * (
                                        owner.theta_1[i][j][k]
                                        * owner.theta_2[i][j][k]
                                        * (
                                            owner.theta_1[i][j][k]
                                            + owner.theta_2[i][j][k]
                                        )
                                        / 2
                                        + 1e-3
                                    )
                                    ** (1 / 3)
                                )
                            )
                            + 1e-3
                        )
                        ** owner.A_exp[0]
                        for i in allowed_hots
                    ),
                )

    owner.hu_area_cost_total = owner.m.Intermediate(
        owner.hu_coeff[0]
        * sum(
            (
                (
                    owner.Q_h[j][u]
                    / (
                        owner.U_hu[j][u]
                        * _unit_mean(
                            owner, _heater_terminal_differences(owner, 0, j, u)
                        )
                    )
                )
                + 1e-3
            )
            ** owner.hu_exp[0]
            for j in range(owner.J)
            for u in range(owner.NHU)
            if owner.z_hu_allowed[j][u] > 0
        )
        + _staged_area_cost(owner, "hot"),
    )
    owner.cu_area_cost_total = owner.m.Intermediate(
        owner.cu_coeff[0]
        * sum(
            (
                (
                    owner.Q_c[i][u]
                    / (
                        owner.U_cu[i][u]
                        * _unit_mean(
                            owner, _cooler_terminal_differences(owner, 0, i, u)
                        )
                    )
                )
                + 1e-3
            )
            ** owner.cu_exp[0]
            for i in range(owner.I)
            for u in range(owner.NCU)
            if owner.z_cu_allowed[i][u] > 0
        )
        + _staged_area_cost(owner, "cold"),
    )

    if owner.minimisation_goal == "total cost":
        owner.utility_unit_cost_total = owner.m.Intermediate(
            owner.hu_unit_cost[0] * sum(_utility_loads(owner.z_hu))
            + owner.cu_unit_cost[0] * sum(_utility_loads(owner.z_cu))
            + _staged_unit_cost(owner),
        )
        owner.recovery_unit_cost = [
            [0 for _j in range(owner.J)] for _k in range(owner.S)
        ]
        for k in range(owner.S):
            for j in range(owner.J):
                owner.recovery_unit_cost[k][j] = owner.m.Intermediate(
                    owner.unit_cost[0] * sum(owner.z[i][j][k] for i in range(owner.I)),
                )
        _minimise_cost(
            owner,
            owner.hu_cost_total
            + owner.cu_cost_total
            + _heat_pumps.annual_cost(owner)
            + owner.utility_unit_cost_total
            + sum(
                owner.recovery_unit_cost[k][j]
                for k in range(owner.S)
                for j in range(owner.J)
            )
            + sum(
                owner.recovery_area_cost_filtered[k][j]
                for k in range(owner.S)
                for j in range(owner.J)
            )
            + owner.hu_area_cost_total
            + owner.cu_area_cost_total,
        )
    elif owner.minimisation_goal == "variable total cost":
        owner.m.Minimize(
            owner.hu_cost_total
            + owner.cu_cost_total
            + _heat_pumps.annual_cost(owner)
            + sum(
                owner.recovery_area_cost_filtered[k][j]
                for k in range(owner.S)
                for j in range(owner.J)
            )
            + owner.hu_area_cost_total
            + owner.cu_area_cost_total
        )


def _minimise_cost(owner, cost) -> None:
    """Minimise ``cost``; a model ``_written_to_close`` states it in the power
    of ten of its starting value. Couenne holds it to absolute tolerances, and
    calls models with costs of 1e4 $/y infeasible for them."""
    from pyomo.environ import value

    if _written_to_close(owner):
        unit = 10.0 ** math.floor(math.log10(max(1.0, abs(value(cost)))))
        owner.m.objective_unit = unit
        cost = cost / unit
    owner.m.Minimize(cost)


def _set_multiperiod_total_cost_objective(owner) -> None:
    owner.hu_cost_total_by_period = [
        owner.m.Intermediate(
            _utilities_cost_expression(
                owner,
                "hot",
                n,
                _utility_totals(owner, "hot", n),
            ),
        )
        for n in range(owner.N_periods)
    ]
    owner.cu_cost_total_by_period = [
        owner.m.Intermediate(
            _utilities_cost_expression(
                owner,
                "cold",
                n,
                _utility_totals(owner, "cold", n),
            ),
        )
        for n in range(owner.N_periods)
    ]
    owner.operating_cost_by_state_expr = [
        owner.m.Intermediate(
            owner.hu_cost_total_by_period[n] + owner.cu_cost_total_by_period[n],
        )
        for n in range(owner.N_periods)
    ]
    owner.hu_cost_solver_by_period = owner.hu_cost_total_by_period
    owner.cu_cost_solver_by_period = owner.cu_cost_total_by_period
    owner.hu_cost_total = _approach._weighted_state_average(
        owner, owner.hu_cost_total_by_period
    )
    owner.cu_cost_total = _approach._weighted_state_average(
        owner, owner.cu_cost_total_by_period
    )
    owner.weighted_operating_cost = _approach._weighted_state_average(
        owner, owner.operating_cost_by_state_expr
    )

    owner.area_r_shared = [
        [
            [
                (
                    owner.m.Var(
                        value=0.0,
                        lb=0.0,
                    )
                    if owner.z_allowed[i][j][k] > 0
                    else owner.m.Param(
                        value=0.0,
                    )
                )
                for k in range(owner.S)
            ]
            for j in range(owner.J)
        ]
        for i in range(owner.I)
    ]
    owner.area_hu_shared = build_index_grid(
        lambda j, u: (
            owner.m.Var(value=0.0, lb=0.0)
            if owner.z_hu_allowed[j][u] > 0
            else owner.m.Param(value=0.0)
        ),
        (owner.J, owner.NHU),
    )
    owner.area_cu_shared = build_index_grid(
        lambda i, u: (
            owner.m.Var(value=0.0, lb=0.0)
            if owner.z_cu_allowed[i][u] > 0
            else owner.m.Param(value=0.0)
        ),
        (owner.I, owner.NCU),
    )

    for n in range(owner.N_periods):
        _ = [
            (
                owner.m.Equation(
                    owner.area_r_shared[i][j][k]
                    >= owner.Q_r_by_period[n][i][j][k]
                    / (
                        owner.U_r_period[n][i][j]
                        * (
                            owner.theta_1_by_period[n][i][j][k]
                            * owner.theta_2_by_period[n][i][j][k]
                            * (
                                owner.theta_1_by_period[n][i][j][k]
                                + owner.theta_2_by_period[n][i][j][k]
                            )
                            / 2
                            + 1e-3
                        )
                        ** (1 / 3)
                    )
                )
                if owner.z_allowed[i][j][k] > 0
                else None
            )
            for k in range(owner.S)
            for j in range(owner.J)
            for i in range(owner.I)
        ]
        _ = [
            (
                owner.m.Equation(
                    owner.area_hu_shared[j][u]
                    >= owner.Q_h_by_period[n][j][u]
                    / (
                        owner.U_hu_period[n][j][u]
                        * _chen_mean(*_heater_terminal_differences(owner, n, j, u))
                    )
                )
                if owner.z_hu_allowed[j][u] > 0
                else None
            )
            for j in range(owner.J)
            for u in range(owner.NHU)
        ]
        _ = [
            (
                owner.m.Equation(
                    owner.area_cu_shared[i][u]
                    >= owner.Q_c_by_period[n][i][u]
                    / (
                        owner.U_cu_period[n][i][u]
                        * _chen_mean(*_cooler_terminal_differences(owner, n, i, u))
                    )
                )
                if owner.z_cu_allowed[i][u] > 0
                else None
            )
            for i in range(owner.I)
            for u in range(owner.NCU)
        ]

    owner.recovery_area_cost_total = owner.m.Intermediate(
        owner.A_coeff[0]
        * sum(
            (owner.area_r_shared[i][j][k] + _SHARED_AREA_OFFSET) ** owner.A_exp[0]
            for k in range(owner.S)
            for j in range(owner.J)
            for i in range(owner.I)
        ),
    )
    owner.hu_area_cost_total = owner.m.Intermediate(
        owner.hu_coeff[0]
        * sum(
            (area + _SHARED_AREA_OFFSET) ** owner.hu_exp[0]
            for area in _utility_loads(owner.area_hu_shared)
        )
        + _staged_area_cost(owner, "hot"),
    )
    owner.cu_area_cost_total = owner.m.Intermediate(
        owner.cu_coeff[0]
        * sum(
            (area + _SHARED_AREA_OFFSET) ** owner.cu_exp[0]
            for area in _utility_loads(owner.area_cu_shared)
        )
        + _staged_area_cost(owner, "cold"),
    )
    owner.unit_cost_total = owner.m.Intermediate(
        owner.unit_cost[0]
        * sum(
            owner.z[i][j][k]
            for k in range(owner.S)
            for j in range(owner.J)
            for i in range(owner.I)
        ),
    )
    owner.utility_unit_cost_total = owner.m.Intermediate(
        owner.hu_unit_cost[0] * sum(_utility_loads(owner.z_hu))
        + owner.cu_unit_cost[0] * sum(_utility_loads(owner.z_cu))
        + _staged_unit_cost(owner),
    )
    owner.capital_cost_total = owner.m.Intermediate(
        owner.unit_cost_total
        + owner.utility_unit_cost_total
        + owner.recovery_area_cost_total
        + owner.hu_area_cost_total
        + owner.cu_area_cost_total,
    )
    owner.m.Minimize(
        owner.capital_cost_total
        + owner.weighted_operating_cost
        + _heat_pumps.annual_cost(owner)
    )


def _staged_unit_cost(owner):
    """Fixed cost of the staged heaters and coolers switched on."""
    if not getattr(owner, "staged_utilities", False):
        return 0.0
    return owner.hu_unit_cost[0] * sum(
        _staged_binaries(owner, owner.z_hs, owner.z_hs_allowed)
    ) + owner.cu_unit_cost[0] * sum(
        _staged_binaries(owner, owner.z_cs, owner.z_cs_allowed)
    )


def _staged_binaries(owner, binaries, allowed) -> list:
    return [
        binaries[s][u][k]
        for s, row in enumerate(allowed)
        for u, by_k in enumerate(row)
        for k in _staged.interior_boundaries(owner)
        if by_k[k]
    ]


def _staged_area_cost(owner, side: str):
    """Area cost of the staged heaters (or coolers): one area per unit.

    Each unit's area is a variable at least what every period needs, from
    Chen's mean of its terminal differences, costed with the utility area
    law as the stream-end units are. The variables are kept in
    ``area_hs_shared`` (or ``area_cs_shared``), keyed ``(stream, utility,
    boundary)``, for verification.
    """
    if not getattr(owner, "staged_utilities", False):
        return 0.0
    if side == "hot":
        allowed, duties, coefficient, exponent = (
            owner.z_hs_allowed,
            owner.Q_hs_by_period,
            owner.hu_coeff[0],
            owner.hu_exp[0],
        )
    else:
        allowed, duties, coefficient, exponent = (
            owner.z_cs_allowed,
            owner.Q_cs_by_period,
            owner.cu_coeff[0],
            owner.cu_exp[0],
        )
    shared = {}
    setattr(owner, "area_hs_shared" if side == "hot" else "area_cs_shared", shared)
    total = 0.0
    for s, row in enumerate(allowed):
        for u, by_k in enumerate(row):
            for k in _staged.interior_boundaries(owner):
                if not by_k[k]:
                    continue
                area = owner.m.Var(value=0.0, lb=0.0)
                shared[(s, u, k)] = area
                for n in range(owner.N_periods):
                    owner.m.Equation(
                        area
                        >= duties[n][s][u][k]
                        / (
                            _staged_coefficient(owner, side, n, s, u)
                            * _chen_mean(
                                *_staged.staged_terminal_differences(
                                    owner, side, n, s, u, k
                                )
                            )
                        )
                    )
                total = total + coefficient * (area + _SHARED_AREA_OFFSET) ** exponent
    return total


def _staged_coefficient(owner, side: str, n: int, s: int, u: int) -> float:
    return owner.U_hu_period[n][s][u] if side == "hot" else owner.U_cu_period[n][s][u]
