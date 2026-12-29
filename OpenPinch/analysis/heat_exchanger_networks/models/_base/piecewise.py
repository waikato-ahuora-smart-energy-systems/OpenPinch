"""Piecewise equations and exact segment calculations for base HEN models."""

from __future__ import annotations

import numpy as np

from ...solver import backend
from . import approach as _approach
from . import values as _values


def _register_piecewise_mapping(model, mapping) -> None:
    if mapping is not None:
        model._piecewise_active_mappings.append(mapping)


def _a_utility_pays(model) -> bool:
    """Whether a utility has a negative price, so a cost can be negative."""
    prices = (getattr(model, name, ()) for name in ("hu_cost_period", "cu_cost_period"))
    return any(bool(np.any(np.asarray(values) < 0.0)) for values in prices)


def _utility_cost_expression(
    model,
    side: str,
    period_index: int,
    heat_duty,
    *,
    utility: int,
):
    """One utility's duty at its price; a segmented one's is its mean price,
    for it runs through its whole range."""
    price_attr = "hu_cost_period" if side == "hot" else "cu_cost_period"
    if hasattr(model, price_attr):
        price = getattr(model, price_attr)[period_index][utility]
    else:
        price = getattr(model, "hu_cost" if side == "hot" else "cu_cost")[utility]
    return price * heat_duty


def _utility_cost_value(
    model,
    side: str,
    period_index: int,
    heat_duty: float,
    *,
    utility: int,
) -> float:
    """Return one utility's exact solved cost for reporting and verification
    (``costing.utility_cost``)."""
    from ...costing import utility_cost

    price_attr = "hu_cost_period" if side == "hot" else "cu_cost_period"
    price = float(getattr(model, price_attr)[period_index][utility])
    return utility_cost(heat_duty, price=price)


def _update_piecewise_active_segments(model) -> bool:
    """Move each relaxed mapping to the segment its solved heat lies in.

    A mapping whose heat returns to a segment it has left is cycling:
    each segment's line, extrapolated, puts the optimum in the other, so
    the optimum is at the kink between them. Its heat coordinate is then
    held to the segment it is in and the mapping moves no more. Returns
    whether anything changed, so the caller solves again.
    """

    changed = False
    for mapping in model._piecewise_active_mappings:
        if mapping.get("held"):
            continue
        coordinate = _values._solver_value(model, mapping["heat_coordinate"])
        segment_index_at_heat = mapping["profile"].segment_index_at_heat
        next_segment = segment_index_at_heat(coordinate)
        active_segment = mapping["active_segment"]
        if next_segment == active_segment:
            continue
        left = mapping.setdefault("left_segments", set())
        if next_segment in left:
            heats = mapping["profile"].cumulative_duties
            held_segment = active_segment
            if abs(next_segment - active_segment) == 1:
                # The profile's rule says which segment the kink between the
                # two belongs to.
                held_segment = segment_index_at_heat(
                    float(heats[max(next_segment, active_segment)])
                )
            _hold_within(
                mapping["heat_coordinate"],
                float(heats[held_segment]),
                float(heats[held_segment + 1]),
            )
            mapping["held"] = True
            next_segment = held_segment
        left.add(active_segment)
        for index, selector in enumerate(mapping["selectors"]):
            _values._set_value(model, selector, 1.0 if index == next_segment else 0.0)
        mapping["active_segment"] = next_segment
        changed = True
    return changed


def start_active_segments(model) -> None:
    """Move each relaxed mapping to the segment its heat's value lies in."""
    for mapping in model._piecewise_active_mappings:
        heat = _values._solver_value(model, mapping["heat_coordinate"])
        segment = mapping["profile"].segment_index_at_heat(heat)
        for index, selector in enumerate(mapping["selectors"]):
            _values._set_value(model, selector, 1.0 if index == segment else 0.0)
        mapping["active_segment"] = segment


def _hold_within(coordinate, lower: float, upper: float) -> None:
    """Bound ``coordinate`` to ``[lower, upper]`` within the bounds it has."""
    if coordinate.lb is not None:
        lower = max(lower, float(coordinate.lb))
    if coordinate.ub is not None:
        upper = min(upper, float(coordinate.ub))
    coordinate.setlb(lower)
    coordinate.setub(upper)


def _set_piecewise_stage_heat_coordinates(model) -> None:
    """Add parent cumulative-Q balances and ordered T(Q) mappings by period."""
    if not hasattr(model, "solver_arrays"):
        model._segmented_hot_parents = np.zeros(model.I, dtype=bool)
        model._segmented_cold_parents = np.zeros(model.J, dtype=bool)
        return
    arrays = model.solver_arrays.arrays
    # Imported here: free_streams reads this module's helpers.
    from .._stagewise import free_streams as _free

    model._segmented_hot_parents = (
        np.asarray(arrays.get("hot_segment_count", np.ones(model.I)), dtype=int) > 1
    )
    model._segmented_cold_parents = (
        np.asarray(arrays.get("cold_segment_count", np.ones(model.J)), dtype=int) > 1
    )
    # A free tail runs on past its stream's given profile, so its stream is
    # piecewise in the model even when it was one segment (R12: an
    # evaporator at no superheat is its evaporating segment alone).
    for flags, side in (
        (model._segmented_hot_parents, "hot"),
        (model._segmented_cold_parents, "cold"),
    ):
        for index in range(len(flags)):
            if _free.tail(model, side, index) is not None:
                flags[index] = True
    if not (
        np.any(model._segmented_hot_parents) or np.any(model._segmented_cold_parents)
    ):
        return

    from ...solver.piecewise import (
        add_piecewise_temperature_mapping,
        profile_from_solver_arrays,
    )

    integer_capable = model.solver in backend.INTEGER_SOLVERS
    model.Q_coordinate_h_by_period = [
        [[None for _k in range(model.K)] for _i in range(model.I)]
        for _n in range(model.N_periods)
    ]
    model.Q_coordinate_c_by_period = [
        [[None for _k in range(model.K)] for _j in range(model.J)]
        for _n in range(model.N_periods)
    ]
    for n in range(model.N_periods):
        for i in range(model.I):
            if not _hot_parent_segmented(model, i, n):
                continue
            if (
                hasattr(model, "z_i_active_period")
                and model.z_i_active_period[n][i] <= 0
            ):
                continue
            # A free tail's runs on past its target (R12).
            profile = (
                _free.stream_profile(model, "hot", n, i)
                if _free.tail(model, "hot", i) is not None
                else profile_from_solver_arrays(
                    model.solver_arrays,
                    side="hot",
                    parent_index=i,
                    period_index=n,
                ).clipped(model.T_h_in_period[n][i], model.T_h_out_period[n][i])
            )
            # A free tail starts at its given outlet, not its floor.
            given_total = profile.total_duty - _free.tail_heat(model, "hot", n, i)
            for k in range(model.K):
                initial_q = given_total * k / max(model.S, 1)
                coordinate = (
                    model.m.Param(value=0.0)
                    if k == 0
                    else model.m.Var(
                        value=initial_q,
                        # A free tail's outlet is no warmer than its
                        # condensing end, nor back past its reach: it gives
                        # up its latent heat.
                        lb=(
                            _free.tail_lower_heat(model, "hot", n, i, profile)
                            if k == model.S and _free.tail(model, "hot", i) is not None
                            else 0.0
                        ),
                        ub=profile.total_duty,
                    )
                )
                model.Q_coordinate_h_by_period[n][i][k] = coordinate
                # A free stream that shifts sits at its supply plus the shift
                # at the inlet by definition: no mapping there.
                if k == 0 and _free.shifts(model, "hot", i):
                    continue
                _register_piecewise_mapping(
                    model,
                    add_piecewise_temperature_mapping(
                        model.m,
                        coordinate,
                        _free.unshifted(
                            model, "hot", n, i, model.T_h_by_period[n][i][k]
                        ),
                        profile,
                        integer_capable=integer_capable,
                        initial_segment=profile.segment_index_at_heat(initial_q),
                    ),
                )
            # A free stream's heat coordinates stay in its given profile's
            # units; its scale turns them into the heat it exchanges.
            model.m.Equations(
                [
                    _free.scaled(
                        model,
                        "hot",
                        n,
                        i,
                        model.Q_coordinate_h_by_period[n][i][k + 1]
                        - model.Q_coordinate_h_by_period[n][i][k],
                    )
                    - sum(model.Q_r_by_period[n][i][j][k] for j in range(model.J))
                    == 0.0
                    for k in range(model.S)
                ]
            )

        for j in range(model.J):
            if not _cold_parent_segmented(model, j, n):
                continue
            if (
                hasattr(model, "z_j_active_period")
                and model.z_j_active_period[n][j] <= 0
            ):
                continue
            # A free tail's runs on past its target (R12 step 4).
            profile = (
                _free.stream_profile(model, "cold", n, j)
                if _free.tail(model, "cold", j) is not None
                else profile_from_solver_arrays(
                    model.solver_arrays,
                    side="cold",
                    parent_index=j,
                    period_index=n,
                ).clipped(model.T_c_in_period[n][j], model.T_c_out_period[n][j])
            )
            # A free tail starts at its given outlet, not its end.
            given_total = profile.total_duty - _free.tail_heat(model, "cold", n, j)
            for k in range(model.K):
                initial_q = given_total * (model.S - k) / max(model.S, 1)
                coordinate = (
                    model.m.Param(value=0.0)
                    if k == model.S
                    else model.m.Var(
                        value=initial_q,
                        # A free tail's outlet is no colder than its
                        # evaporating end, its fluid's least superheat on:
                        # it takes up its latent heat.
                        lb=(
                            _free.tail_lower_heat(model, "cold", n, j, profile)
                            if k == 0 and _free.tail(model, "cold", j) is not None
                            else 0.0
                        ),
                        ub=profile.total_duty,
                    )
                )
                model.Q_coordinate_c_by_period[n][j][k] = coordinate
                if k == model.S and _free.shifts(model, "cold", j):
                    continue
                _register_piecewise_mapping(
                    model,
                    add_piecewise_temperature_mapping(
                        model.m,
                        coordinate,
                        _free.unshifted(
                            model, "cold", n, j, model.T_c_by_period[n][j][k]
                        ),
                        profile,
                        integer_capable=integer_capable,
                        initial_segment=profile.segment_index_at_heat(initial_q),
                    ),
                )
            model.m.Equations(
                [
                    _free.scaled(
                        model,
                        "cold",
                        n,
                        j,
                        model.Q_coordinate_c_by_period[n][j][k]
                        - model.Q_coordinate_c_by_period[n][j][k + 1],
                    )
                    - sum(model.Q_r_by_period[n][i][j][k] for i in range(model.I))
                    == 0.0
                    for k in range(model.S)
                ]
            )


def _hot_parent_segmented(model, index: int, period: int | None = None) -> bool:
    """Whether hot stream ``index`` is modelled on its heat curve; in a
    ``period`` it is off in, it has none, as a stream of one line."""
    return bool(
        getattr(model, "_segmented_hot_parents", [False] * model.I)[index]
    ) and not (period is not None and _off(model, "hot", period, index))


def _cold_parent_segmented(model, index: int, period: int | None = None) -> bool:
    """``_hot_parent_segmented`` for a cold stream."""
    return bool(
        getattr(model, "_segmented_cold_parents", [False] * model.J)[index]
    ) and not (period is not None and _off(model, "cold", period, index))


def _off(model, side: str, period: int, index: int) -> bool:
    """Whether a stream carries no heat in ``period``."""
    # Imported here: the solver's piecewise module reads this package.
    from ...solver.piecewise import carries_heat

    arrays = getattr(model, "solver_arrays", None)
    if arrays is None or f"{side}_segment_duty_period" not in arrays.arrays:
        return False
    return not carries_heat(arrays, side, index, period)


def _solver_parent_is_segmented(model, side: str, index: int) -> bool:
    if not hasattr(model, "solver_arrays"):
        return False
    counts = model.solver_arrays.arrays.get(f"{side}_segment_count")
    return counts is not None and int(counts[index]) > 1


def _parent_profile_duty(
    model,
    side: str,
    period_index: int,
    parent_index: int,
    supply_temperature: float,
    target_temperature: float,
    aggregate_cp: float,
) -> float:
    if not _solver_parent_is_segmented(model, side, parent_index):
        return abs(supply_temperature - target_temperature) * aggregate_cp
    if _off(model, side, period_index, parent_index):
        return 0.0
    from ...solver.piecewise import profile_from_solver_arrays

    return (
        profile_from_solver_arrays(
            model.solver_arrays,
            side=side,
            parent_index=parent_index,
            period_index=period_index,
        )
        .clipped(supply_temperature, target_temperature)
        .total_duty
    )


def _recovery_heat_upper_bound(
    model,
    *,
    period_index: int,
    hot_index: int,
    cold_index: int,
    hot_total_duty: float,
    cold_total_duty: float,
    hot_cp: float,
    cold_cp: float,
    hot_supply: float | None = None,
    cold_supply: float | None = None,
) -> float:
    """The most heat a match can carry: the span between its streams' supply
    temperatures less the approach, times the smaller heat capacity
    flowrate; on a segmented stream, the smaller total duty when that span
    is positive. ``hot_supply`` and ``cold_supply`` stand in for the
    streams' own (a free stream's box corner, ``_stagewise/free_streams.py``).
    """
    temperature_span = max(
        (
            model.T_h_in_period[period_index][hot_index]
            if hot_supply is None
            else hot_supply
        )
        - (
            model.T_c_in_period[period_index][cold_index]
            if cold_supply is None
            else cold_supply
        )
        - _approach._recovery_approach_temperature(
            model, hot_index, cold_index, period_index
        ),
        0.0,
    )
    if _solver_parent_is_segmented(
        model, "hot", hot_index
    ) or _solver_parent_is_segmented(model, "cold", cold_index):
        return min(hot_total_duty, cold_total_duty) if temperature_span > 0 else 0.0
    return temperature_span * min(hot_cp, cold_cp)


def _set_piecewise_match_outlet_equations(model) -> None:
    """Map non-isothermal branch outlets through parent heat coordinates."""
    if not hasattr(model, "X_by_period") or not hasattr(model, "Y_by_period"):
        return
    if not (
        np.any(getattr(model, "_segmented_hot_parents", []))
        or np.any(getattr(model, "_segmented_cold_parents", []))
    ):
        return

    from ...solver.piecewise import (
        add_piecewise_temperature_mapping,
        profile_from_solver_arrays,
    )
    from .._stagewise import free_streams as _free

    integer_capable = model.solver in backend.INTEGER_SOLVERS
    model.Q_coordinate_h_out_x_by_period = [
        [
            [[None for _k in range(model.S)] for _j in range(model.J)]
            for _i in range(model.I)
        ]
        for _n in range(model.N_periods)
    ]
    model.Q_coordinate_c_out_y_by_period = [
        [
            [[None for _k in range(model.S)] for _i in range(model.I)]
            for _j in range(model.J)
        ]
        for _n in range(model.N_periods)
    ]
    for n in range(model.N_periods):
        for i in range(model.I):
            hot_profile = (
                # A free tail's runs on past its target (R12).
                _free.stream_profile(model, "hot", n, i)
                if _hot_parent_segmented(model, i, n)
                and _free.tail(model, "hot", i) is not None
                else profile_from_solver_arrays(
                    model.solver_arrays,
                    side="hot",
                    parent_index=i,
                    period_index=n,
                ).clipped(model.T_h_in_period[n][i], model.T_h_out_period[n][i])
                if _hot_parent_segmented(model, i, n)
                else None
            )
            for j in range(model.J):
                cold_profile = (
                    # A free tail's runs on past its target (R12 step 4).
                    _free.stream_profile(model, "cold", n, j)
                    if _cold_parent_segmented(model, j, n)
                    and _free.tail(model, "cold", j) is not None
                    else profile_from_solver_arrays(
                        model.solver_arrays,
                        side="cold",
                        parent_index=j,
                        period_index=n,
                    ).clipped(model.T_c_in_period[n][j], model.T_c_out_period[n][j])
                    if _cold_parent_segmented(model, j, n)
                    else None
                )
                for k in range(model.S):
                    if model.z_allowed[i][j][k] <= 0:
                        continue
                    if hot_profile is not None:
                        # A free tail starts at its given outlet.
                        hot_start = (
                            (
                                hot_profile.total_duty
                                - _free.tail_heat(model, "hot", n, i)
                            )
                            * (k + 1)
                            / max(model.S, 1)
                        )
                        q_in = model.Q_coordinate_h_by_period[n][i][k]
                        q_out = model.m.Var(
                            value=hot_start,
                            lb=0.0,
                            ub=hot_profile.total_duty,
                        )
                        model.Q_coordinate_h_out_x_by_period[n][i][j][k] = q_out
                        model.m.Equation(
                            model.Q_r_by_period[n][i][j][k]
                            == model.X_by_period[n][i][j][k]
                            * _free.scaled(model, "hot", n, i, q_out - q_in)
                        )
                        _register_piecewise_mapping(
                            model,
                            add_piecewise_temperature_mapping(
                                model.m,
                                q_out,
                                _free.unshifted(
                                    model,
                                    "hot",
                                    n,
                                    i,
                                    model.T_h_out_x_by_period[n][i][j][k],
                                ),
                                hot_profile,
                                integer_capable=integer_capable,
                                initial_segment=hot_profile.segment_index_at_heat(
                                    hot_start
                                ),
                            ),
                        )
                    if cold_profile is not None:
                        # A free tail starts at its given outlet.
                        cold_start = (
                            (
                                cold_profile.total_duty
                                - _free.tail_heat(model, "cold", n, j)
                            )
                            * (model.S - k)
                            / max(model.S, 1)
                        )
                        q_in = model.Q_coordinate_c_by_period[n][j][k + 1]
                        q_out = model.m.Var(
                            value=cold_start,
                            lb=0.0,
                            ub=cold_profile.total_duty,
                        )
                        model.Q_coordinate_c_out_y_by_period[n][j][i][k] = q_out
                        model.m.Equation(
                            model.Q_r_by_period[n][i][j][k]
                            == model.Y_by_period[n][j][i][k]
                            * _free.scaled(model, "cold", n, j, q_out - q_in)
                        )
                        _register_piecewise_mapping(
                            model,
                            add_piecewise_temperature_mapping(
                                model.m,
                                q_out,
                                _free.unshifted(
                                    model,
                                    "cold",
                                    n,
                                    j,
                                    model.T_c_out_y_by_period[n][j][i][k],
                                ),
                                cold_profile,
                                integer_capable=integer_capable,
                                initial_segment=cold_profile.segment_index_at_heat(
                                    cold_start
                                ),
                            ),
                        )
