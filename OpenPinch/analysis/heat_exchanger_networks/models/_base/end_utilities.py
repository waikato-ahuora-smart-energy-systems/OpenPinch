"""Heaters and coolers at a stream's end, one after another along it.

A stream meets its end utilities in temperature order: the coolest heater
first, the warmest cooler first, as ``.._fixed_structure`` runs them (user
2026-12-27, row S11.5).
"""

from __future__ import annotations


def solved_ends(model, side: str, n: int, stream: int, duties) -> list:
    """Where each heater (``side="hot"``) of cold stream ``stream``, or each
    cooler of a hot one, takes the stream in and lets it go in period ``n``.

    ``duties`` are the solved duties by utility; one with none keeps the
    whole span of the end, as a utility alone there has.
    """
    if side == "hot":
        enters = model.T_c_by_period[n][stream][0]
        leaves = model.T_c_out_period[n][stream]
    else:
        enters = model.T_h_by_period[n][stream][model.S]
        leaves = model.T_h_out_period[n][stream]
    enters = model._active_binary_value(enters)
    used = [u for u in _order(model, side, duties) if duties[u] > model.tol]
    total = sum(duties[u] for u in used)
    ends = [(enters, leaves)] * len(duties)
    at, passed = enters, 0.0
    for u in used:
        passed += duties[u]
        until = (
            leaves
            if u == used[-1]
            else _temperature(model, side, n, stream, (enters, leaves), passed, total)
        )
        ends[u] = (at, until)
        at = until
    return ends


def modelled_ends(model, side: str, n: int, stream: int, u: int) -> tuple:
    """The temperatures at which utility ``u`` takes the stream in and lets it
    go, as expressions of the model. A utility alone at the end has the end's
    own two; between two of them the stream is short of its outlet by the
    heat of those still ahead."""
    if side == "hot":
        allowed, duties = model.z_hu_allowed[stream], model.Q_h_by_period[n][stream]
        enters = model.T_c_by_period[n][stream][0]
        leaves, sign = model.T_c_out_period[n][stream], 1.0
    else:
        allowed, duties = model.z_cu_allowed[stream], model.Q_c_by_period[n][stream]
        enters = model.T_h_by_period[n][stream][model.S]
        leaves, sign = model.T_h_out_period[n][stream], -1.0
    line = [v for v in _order(model, side, allowed) if allowed[v] > 0]
    at = line.index(u)

    def after(passed: int):
        # Imported here: free_streams reads this package, and piecewise
        # reads approach, which reads this module.
        from .._stagewise import free_streams as _free
        from .piecewise import _off, _solver_parent_is_segmented

        kind = "cold" if side == "hot" else "hot"
        if _solver_parent_is_segmented(model, kind, stream):
            if _off(model, kind, n, stream):
                return leaves
            behind = [duties[v] for v in line[:passed]]
            return _point_on_curve(model, kind, n, stream, behind)
        # Read here: only a stream between two utilities needs its flow.
        if not (model.f_c_period if side == "hot" else model.f_h_period)[n][stream]:
            return leaves  # off in this period
        cp = _free.cp(model, kind, n, stream)
        return leaves - sign * sum(duties[v] for v in line[passed:]) / cp

    return (
        enters if at == 0 else after(at),
        leaves if u == line[-1] else after(at + 1),
    )


def _point_on_curve(model, kind: str, n: int, stream: int, behind: list):
    """The temperature of a stream in segments once the utilities ``behind``
    have given or taken their heat: a variable on its heat curve, made once
    for each place between two utilities."""
    points = model.__dict__.setdefault("_points_between_end_utilities", {})
    place = (kind, n, stream, len(behind))
    if place in points:
        return points[place]
    from ...solver import backend
    from ...solver.piecewise import (
        add_piecewise_temperature_mapping,
        profile_from_solver_arrays,
    )
    from .._stagewise import free_streams as _free
    from .piecewise import _register_piecewise_mapping

    if kind == "cold":
        ends = (model.T_c_in_period[n][stream], model.T_c_out_period[n][stream])
        stages_end = model.Q_coordinate_c_by_period[n][stream][0]
    else:
        ends = (model.T_h_in_period[n][stream], model.T_h_out_period[n][stream])
        stages_end = model.Q_coordinate_h_by_period[n][stream][model.S]
    profile = profile_from_solver_arrays(
        model.solver_arrays, side=kind, parent_index=stream, period_index=n
    ).clipped(*ends)
    total = profile.total_duty
    heat = model.m.Var(value=total, lb=0.0, ub=total)
    temperature = model.m.Var(value=float(ends[1]), lb=min(ends), ub=max(ends))
    # The coordinate is in the given profile's units, a free stream's scale
    # turns it into heat.
    model.m.Equation(
        _free.scaled(model, kind, n, stream, heat - stages_end) == sum(behind)
    )
    _register_piecewise_mapping(
        model,
        add_piecewise_temperature_mapping(
            model.m,
            heat,
            temperature,
            profile,
            integer_capable=model.solver in backend.INTEGER_SOLVERS,
            initial_segment=profile.segment_index_at_heat(total),
        ),
    )
    points[place] = temperature
    return temperature


def _temperature(model, side, n, stream, ends, passed: float, total: float) -> float:
    """The stream's temperature after ``passed`` of its end's ``total`` heat."""
    # Imported here: free_streams reads this package, and piecewise reads
    # approach, which reads this module.
    from .._stagewise import free_streams as _free
    from .piecewise import _solver_parent_is_segmented

    kind = "cold" if side == "hot" else "hot"
    if not _solver_parent_is_segmented(model, kind, stream):
        enters, leaves = ends
        return enters + (leaves - enters) * passed / total
    # At a free stream's solved scale, as its duties are.
    profile = _free.profile(model, kind, n, stream)
    return profile.temperature_at_heat(profile.total_duty - total + passed)


def _order(model, side: str, utilities) -> list[int]:
    """The side's utilities in the order a stream meets them."""
    if side == "hot":
        supplies, sign = model.T_hu_in_period[0], 1.0
    else:
        supplies, sign = model.T_cu_in_period[0], -1.0
    return sorted(range(len(utilities)), key=lambda u: sign * float(supplies[u]))
