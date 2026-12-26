"""Piecewise equations and exact segment calculations for base HEN models."""

from __future__ import annotations

import numpy as np

from ...solver import backend
from . import approach as _approach
from . import values as _values
from .utility_axis import (
    _utility_count,
    _utility_is_segmented,
)


def _register_piecewise_mapping(model, mapping) -> None:
    if mapping is not None:
        model._piecewise_active_mappings.append(mapping)


def _a_utility_pays(model) -> bool:
    """Whether a utility, or a segment of one, has a negative price, so a
    cost can be negative."""
    arrays = getattr(getattr(model, "solver_arrays", None), "arrays", {})
    prices = [
        *(getattr(model, name, ()) for name in ("hu_cost_period", "cu_cost_period")),
        *(
            arrays.get(f"{side}_utility_segment_price_period", ())
            for side in ("hot", "cold")
        ),
    ]
    return any(bool(np.any(np.asarray(values) < 0.0)) for values in prices)


def _utility_cost_expression(
    model,
    side: str,
    period_index: int,
    heat_duty,
    *,
    utility: int,
):
    """Return the flat or exact piecewise cost expression of one utility."""
    price_attr = "hu_cost_period" if side == "hot" else "cu_cost_period"
    if not _utility_is_segmented(model, side, utility):
        if hasattr(model, price_attr):
            price = getattr(model, price_attr)[period_index][utility]
        else:
            price = getattr(model, "hu_cost" if side == "hot" else "cu_cost")[utility]
        return price * heat_duty

    from ...solver.piecewise import (
        add_piecewise_cost_mapping,
        profile_from_solver_arrays,
    )

    profile = profile_from_solver_arrays(
        model.solver_arrays,
        side=f"{side}_utility",
        parent_index=utility,
        period_index=period_index,
    )
    coordinate = model.m.Var(
        value=0.0,
        lb=0.0,
        ub=profile.total_duty,
    )
    # A credit's cumulative cost falls, so its least need not be the first.
    cost = model.m.Var(
        value=0.0,
        lb=float(min(profile.cumulative_costs)),
        ub=float(max(profile.cumulative_costs)),
    )
    model.m.Equation(coordinate == heat_duty)
    _register_piecewise_mapping(
        model,
        add_piecewise_cost_mapping(
            model.m,
            coordinate,
            cost,
            profile,
            integer_capable=model.solver in backend.INTEGER_SOLVERS,
        ),
    )
    return cost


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
    if not _utility_is_segmented(model, side, utility):
        return utility_cost(heat_duty, price=price)

    from ...solver.piecewise import profile_from_solver_arrays

    profile = profile_from_solver_arrays(
        model.solver_arrays,
        side=f"{side}_utility",
        parent_index=utility,
        period_index=period_index,
    )
    try:
        return utility_cost(
            heat_duty, price=price, profile=profile, tolerance=model.tol
        )
    except ValueError as exc:
        raise ValueError(
            f"Solved {side} utility duty exceeds its segmented profile capacity."
        ) from exc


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
        segment_index_at_heat = mapping.get(
            "segment_index_at_heat",
            mapping["profile"].segment_index_at_heat,
        )
        next_segment = segment_index_at_heat(coordinate)
        active_segment = mapping["active_segment"]
        if next_segment == active_segment:
            continue
        left = mapping.setdefault("left_segments", set())
        if next_segment in left:
            heats = mapping["profile"].cumulative_duties
            held_segment = active_segment
            if abs(next_segment - active_segment) == 1:
                # The mapping's own rule says which segment the kink
                # between the two belongs to.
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


def _hold_within(coordinate, lower: float, upper: float) -> None:
    """Bound ``coordinate`` to ``[lower, upper]`` within the bounds it has.

    A segmented utility's temperature and contribution mappings share one
    heat coordinate, and at a kink each rule may hold it on its own side:
    the intersection, the kink, satisfies both, where the later hold alone
    would undo the earlier (review finding 76, the P1 point on #512).
    """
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
    _set_segmented_utility_capacity_constraints(model)
    _set_piecewise_utility_outlet_states(model)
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
            if not model._segmented_hot_parents[i]:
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
            if not model._segmented_cold_parents[j]:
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


def _set_segmented_utility_capacity_constraints(model) -> None:
    """Bound selected utility load by each explicit ordered profile."""
    from ...solver.piecewise import profile_from_solver_arrays

    for n in range(model.N_periods):
        for side, loads in (
            ("hot", model.Q_h_by_period[n]),
            ("cold", model.Q_c_by_period[n]),
        ):
            for u in range(_utility_count(model, side)):
                if not _utility_is_segmented(model, side, u):
                    continue
                profile = profile_from_solver_arrays(
                    model.solver_arrays,
                    side=f"{side}_utility",
                    parent_index=u,
                    period_index=n,
                )
                model.m.Equation(sum(load[u] for load in loads) <= profile.total_duty)


def _set_piecewise_utility_outlet_states(model) -> None:
    """Map each utility's duty to its outlet temperature and local ``dt_cont``.

    The outlet states are indexed ``[period][utility][match]``: a segmented
    utility's outlet follows the duty of that one heater or cooler.
    """
    from ...solver.piecewise import (
        add_piecewise_temperature_contribution_mapping,
        add_piecewise_temperature_mapping,
        profile_from_solver_arrays,
    )

    for side in ("hot", "cold"):
        prefix = f"T_{side[0]}u"
        setattr(model, f"{prefix}_solved_out_by_period", [])
        setattr(model, f"{prefix}_out_cont_by_period", [])
        setattr(model, f"{prefix}_in_cont_by_period", [])
    for n in range(model.N_periods):
        for side, loads in (
            ("hot", model.Q_h_by_period[n]),
            ("cold", model.Q_c_by_period[n]),
        ):
            prefix = f"T_{side[0]}u"
            solved_by_utility = []
            contributions_by_utility = []
            inlet_by_utility = []
            for u in range(_utility_count(model, side)):
                scalar_contribution = float(
                    model.T_hu_cont_period[n][u]
                    if side == "hot"
                    else model.T_cu_cont_period[n][u]
                )
                solved_outlets = []
                outlet_contributions = []
                solved_by_utility.append(solved_outlets)
                contributions_by_utility.append(outlet_contributions)
                if not _utility_is_segmented(model, side, u):
                    inlet_by_utility.append(scalar_contribution)
                    for _load in loads:
                        solved_outlets.append(
                            model.T_hu_out_period[n][u]
                            if side == "hot"
                            else model.T_cu_out_period[n][u]
                        )
                        outlet_contributions.append(scalar_contribution)
                    continue

                profile = profile_from_solver_arrays(
                    model.solver_arrays,
                    side=f"{side}_utility",
                    parent_index=u,
                    period_index=n,
                )
                inlet_by_utility.append(float(profile.temperature_contributions[0]))
                for match_index, load in enumerate(loads):
                    matched_duty = (
                        model.Qtot_sc_period[n][match_index]
                        if side == "hot"
                        else model.Qtot_sh_period[n][match_index]
                    )
                    initial_duty = min(matched_duty / 2.0, profile.total_duty)
                    coordinate = model.m.Var(
                        value=initial_duty,
                        lb=0.0,
                        ub=profile.total_duty,
                    )
                    model.m.Equation(coordinate == load[u])
                    solved_outlet = model.m.Var(
                        value=profile.temperature_at_heat(initial_duty),
                        lb=float(
                            min(
                                profile.temperatures_in.min(),
                                profile.temperatures_out.min(),
                            )
                        ),
                        ub=float(
                            max(
                                profile.temperatures_in.max(),
                                profile.temperatures_out.max(),
                            )
                        ),
                    )
                    contribution_values = profile.temperature_contributions
                    outlet_contribution = model.m.Var(
                        value=profile.temperature_contribution_at_heat(initial_duty),
                        lb=float(contribution_values.min()),
                        ub=float(contribution_values.max()),
                    )
                    temperature_segment = profile.segment_index_at_heat(initial_duty)
                    contribution_segment = profile.contribution_index_at_heat(
                        initial_duty
                    )
                    _register_piecewise_mapping(
                        model,
                        add_piecewise_temperature_mapping(
                            model.m,
                            coordinate,
                            solved_outlet,
                            profile,
                            integer_capable=model.solver in backend.INTEGER_SOLVERS,
                            initial_segment=temperature_segment,
                        ),
                    )
                    _register_piecewise_mapping(
                        model,
                        add_piecewise_temperature_contribution_mapping(
                            model.m,
                            coordinate,
                            outlet_contribution,
                            profile,
                            integer_capable=model.solver in backend.INTEGER_SOLVERS,
                            initial_segment=contribution_segment,
                        ),
                    )
                    solved_outlets.append(solved_outlet)
                    outlet_contributions.append(outlet_contribution)
            getattr(model, f"{prefix}_solved_out_by_period").append(solved_by_utility)
            getattr(model, f"{prefix}_out_cont_by_period").append(
                contributions_by_utility
            )
            getattr(model, f"{prefix}_in_cont_by_period").append(inlet_by_utility)


def _hot_parent_segmented(model, index: int) -> bool:
    return bool(getattr(model, "_segmented_hot_parents", [False] * model.I)[index])


def _cold_parent_segmented(model, index: int) -> bool:
    return bool(getattr(model, "_segmented_cold_parents", [False] * model.J)[index])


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
                if _hot_parent_segmented(model, i)
                and _free.tail(model, "hot", i) is not None
                else profile_from_solver_arrays(
                    model.solver_arrays,
                    side="hot",
                    parent_index=i,
                    period_index=n,
                ).clipped(model.T_h_in_period[n][i], model.T_h_out_period[n][i])
                if _hot_parent_segmented(model, i)
                else None
            )
            for j in range(model.J):
                cold_profile = (
                    # A free tail's runs on past its target (R12 step 4).
                    _free.stream_profile(model, "cold", n, j)
                    if _cold_parent_segmented(model, j)
                    and _free.tail(model, "cold", j) is not None
                    else profile_from_solver_arrays(
                        model.solver_arrays,
                        side="cold",
                        parent_index=j,
                        period_index=n,
                    ).clipped(model.T_c_in_period[n][j], model.T_c_out_period[n][j])
                    if _cold_parent_segmented(model, j)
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
