"""Superstructure builders shared by the PDM and StageWise models."""

from __future__ import annotations

from ...indexing import build_index_grid
from .._stagewise import free_streams as _free


def create_utility_duty_grids(owner) -> None:
    """Create the per-period cold- and hot-utility duty grids.

    Each (stream, utility) pair is its own heater or cooler:
    ``Q_c_by_period[period][hot][utility]`` and
    ``Q_h_by_period[period][cold][utility]``.
    """

    # A unit on a free stream that scales may carry its largest duty
    # (``_stagewise/free_streams.py``).
    owner.Q_c_by_period = build_index_grid(
        lambda n, i, u: (
            owner.m.Var(
                value=0,
                ub=_free.largest_duty(owner, "hot", n, i),
                lb=0.0,
            )
            if owner.z_cu_allowed[i][u] > 0
            else owner.m.Param(value=0)
        ),
        (owner.N_periods, owner.I, owner.NCU),
    )
    owner.Q_h_by_period = build_index_grid(
        lambda n, j, u: (
            owner.m.Var(
                value=0,
                ub=_free.largest_duty(owner, "cold", n, j),
                lb=0.0,
            )
            if owner.z_hu_allowed[j][u] > 0
            else owner.m.Param(value=0)
        ),
        (owner.N_periods, owner.J, owner.NHU),
    )


def create_match_binaries(owner) -> None:
    """Create the recovery and utility match binaries (or relaxed params)."""

    if owner.integers:
        owner.z = [
            [
                [
                    (
                        owner.m.Var(
                            value=1,
                            ub=1,
                            lb=0,
                            integer=True,
                        )
                        if owner.z_allowed[i][j][k] > 0
                        else 0.0
                    )
                    for k in range(owner.S)
                ]
                for j in range(owner.J)
            ]
            for i in range(owner.I)
        ]
        owner.z_cu = build_index_grid(
            lambda i, u: (
                owner.m.Var(
                    value=1,
                    ub=1,
                    lb=0,
                    integer=True,
                )
                if owner.z_cu_allowed[i][u] > 0
                else owner.m.Param(value=0)
            ),
            (owner.I, owner.NCU),
        )
        owner.z_hu = build_index_grid(
            lambda j, u: (
                owner.m.Var(
                    value=1,
                    ub=1,
                    lb=0,
                    integer=True,
                )
                if owner.z_hu_allowed[j][u] > 0
                else owner.m.Param(value=0)
            ),
            (owner.J, owner.NHU),
        )
    else:
        owner.z = [
            [
                [
                    (owner.m.Param(value=1) if owner.z_allowed[i][j][k] > 0 else 0.0)
                    for k in range(owner.S)
                ]
                for j in range(owner.J)
            ]
            for i in range(owner.I)
        ]
        owner.z_hu = build_index_grid(
            lambda j, u: owner.m.Param(
                value=1 if owner.z_hu_allowed[j][u] > 0 else 0,
            ),
            (owner.J, owner.NHU),
        )
        owner.z_cu = build_index_grid(
            lambda i, u: owner.m.Param(
                value=1 if owner.z_cu_allowed[i][u] > 0 else 0,
            ),
            (owner.I, owner.NCU),
        )


def create_stream_temperature_grids(owner, *, hold_inactive: bool) -> None:
    """Create the per-period stage temperature grids of every stream.

    ``T_h_by_period[period][hot][k]`` runs over the stage boundaries ``k =
    0 .. K-1``, the hot inlet at ``k = 0``; ``T_c_by_period[period][cold][k]``
    has the cold inlet at ``k = S``. An inlet is a fixed parameter, the rest
    are variables bounded by the stream's supply and target. With
    ``hold_inactive`` (the pinch design side) a stream absent from the side
    (``z_i_active`` / ``z_j_active`` zero) is fixed at its inlet throughout.
    """

    # A free stream's temperatures range over its box, and its inlet is a
    # variable there (``_stagewise/free_streams.py``).
    owner.T_h_by_period = build_index_grid(
        lambda n, i, k: (
            owner.m.Var(
                value=owner.T_h_in_period[n][i],
                ub=_free.hottest(owner, "hot", n, i),
                lb=_free.coldest(owner, "hot", n, i),
            )
            if k > 0 and (not hold_inactive or owner.z_i_active[i] > 0)
            else _free.inlet(owner, "hot", n, i)
        ),
        (owner.N_periods, owner.I, owner.K),
    )
    owner.T_c_by_period = build_index_grid(
        lambda n, j, k: (
            owner.m.Var(
                value=owner.T_c_in_period[n][j],
                ub=_free.hottest(owner, "cold", n, j),
                lb=_free.coldest(owner, "cold", n, j),
            )
            if k < owner.S and (not hold_inactive or owner.z_j_active[j] > 0)
            else _free.inlet(owner, "cold", n, j)
        ),
        (owner.N_periods, owner.J, owner.K),
    )


def create_recovery_duty_grid(owner, *, disallowed_param: bool) -> None:
    """Create ``Q_r_by_period[period][hot][cold][stage]``, the recovery duties.

    An allowed match's duty is a variable from 0 to its ``Q_max_period``,
    starting at a third of it. A disallowed one is a parameter fixed at 0
    with ``disallowed_param`` (the pinch design side), else the number 0.0
    (the stage-wise model).
    """

    owner.Q_r_by_period = build_index_grid(
        lambda n, i, j, k: (
            owner.m.Var(
                value=owner.Q_max_period[n][i][j] / 3,
                ub=owner.Q_max_period[n][i][j],
                lb=0.0,
            )
            if owner.z_allowed[i][j][k] > 0
            else owner.m.Param(value=0.0)
            if disallowed_param
            else 0.0
        ),
        (owner.N_periods, owner.I, owner.J, owner.S),
    )


def set_match_switch_equations(owner) -> None:
    """Big-M switches between each allowed unit's duty and its binary.

    In every period an allowed match carries at most its ``Q_max_period``
    times ``z``, a cooler its hot stream's total duty times ``z_cu`` and a
    heater its cold stream's times ``z_hu``. With each duty's own upper bound
    as M the model stays linear for unsegmented streams.
    """

    for n in range(owner.N_periods):
        _ = [
            (
                owner.m.Equation(
                    owner.Q_r_by_period[n][i][j][k]
                    <= owner.Q_max_period[n][i][j] * owner.z[i][j][k]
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
                    owner.Q_c_by_period[n][i][u]
                    <= _free.largest_duty(owner, "hot", n, i) * owner.z_cu[i][u]
                )
                if owner.z_cu_allowed[i][u] > 0
                else None
            )
            for i in range(owner.I)
            for u in range(owner.NCU)
        ]
        _ = [
            (
                owner.m.Equation(
                    owner.Q_h_by_period[n][j][u]
                    <= _free.largest_duty(owner, "cold", n, j) * owner.z_hu[j][u]
                )
                if owner.z_hu_allowed[j][u] > 0
                else None
            )
            for j in range(owner.J)
            for u in range(owner.NHU)
        ]
