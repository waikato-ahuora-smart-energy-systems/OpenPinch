"""StageWise warm-start value transfer."""

from __future__ import annotations

from itertools import product

from .._base import approach as _approach
from .._base import piecewise as _piecewise
from .._base import values as _values
from .._base.values import _value
from . import staged_utilities as _staged


def set_initial_values_for_variables(
    owner,
    init_solution,
) -> None:
    """Warm-start this model from a solved parent model."""

    if getattr(owner, "N_periods", 1) > 1 and hasattr(owner, "Q_r_by_period"):
        _set_multiperiod_initial_values(owner, init_solution)
    else:
        _set_single_period_initial_values(owner, init_solution)
    _staged.set_staged_initial_values(owner, init_solution)
    _approach.switch_on_idle_safe_utilities(owner)


def start_heat_positions(owner) -> None:
    """Put each segmented stream's heat positions where the model's starting
    duties have them, and each mapping on the segment its heat lies in.

    A new model spreads a stream's heat evenly over its stages, which can lie
    past a kink from where its seed has it.
    """

    _place_heats(owner, "hot")
    _place_heats(owner, "cold")
    _piecewise.start_active_segments(owner)


def _place_heats(owner, side: str) -> None:
    hot = side == "hot"
    if hot:
        streams, partners = owner.I, owner.J
        shares = getattr(owner, "X_by_period", None)
        positions = owner.Q_coordinate_h_by_period
        outlets = getattr(owner, "Q_coordinate_h_out_x_by_period", None)
    else:
        streams, partners = owner.J, owner.I
        shares = getattr(owner, "Y_by_period", None)
        positions = owner.Q_coordinate_c_by_period
        outlets = getattr(owner, "Q_coordinate_c_out_y_by_period", None)
    for n, s in product(range(owner.N_periods), range(streams)):
        if positions[n][s][owner.S if hot else 0] is None:
            continue  # a stream of one line, or off in this period
        passed = 0.0
        for k in range(owner.S) if hot else reversed(range(owner.S)):
            duties = [
                max(_value(owner.Q_r_by_period[n][i][j][k]), 0.0)
                if owner.z_allowed[i][j][k] > 0
                else 0.0
                for i, j in ((s, p) if hot else (p, s) for p in range(partners))
            ]
            stage = sum(duties)
            for p, duty in enumerate(duties):
                if outlets is None or outlets[n][s][p][k] is None:
                    continue
                share = _value(shares[n][s][p][k])
                own = duty / share if share > 0.0 and duty > 0.0 else stage
                _values._set_value(owner, outlets[n][s][p][k], passed + own)
            passed += stage
            _values._set_value(owner, positions[n][s][k + 1 if hot else k], passed)


def _set_single_period_initial_values(owner, init_solution) -> None:

    for k in range(owner.S):
        for j in range(owner.J):
            for i in range(owner.I):
                if owner.z_allowed[i][j][k] > 0:
                    _values._set_value(
                        owner,
                        owner.Q_r[i][j][k],
                        _value(init_solution.Q_r[i][j][k]),
                    )
                    _values._set_value(
                        owner,
                        owner.z[i][j][k],
                        _value(init_solution.z[i][j][k]),
                    )
                    _values._set_value(
                        owner,
                        owner.theta_1[i][j][k],
                        _value(init_solution.theta_1[i][j][k]),
                    )
                    _values._set_value(
                        owner,
                        owner.theta_2[i][j][k],
                        _value(init_solution.theta_2[i][j][k]),
                    )
                else:
                    _values._set_value(owner, owner.Q_r[i][j][k], 0.0)
                    _values._set_value(owner, owner.z[i][j][k], 0)
                    _values._set_value(
                        owner,
                        owner.theta_1[i][j][k],
                        _approach._recovery_approach_temperature(owner, i, j),
                    )
                    _values._set_value(
                        owner,
                        owner.theta_2[i][j][k],
                        _approach._recovery_approach_temperature(owner, i, j),
                    )

    for i in range(owner.I):
        for k in range(owner.K):
            _values._set_value(
                owner,
                owner.T_h[i][k],
                _value(init_solution.T_h[i][k]),
            )
    for j in range(owner.J):
        for k in range(owner.K):
            _values._set_value(
                owner,
                owner.T_c[j][k],
                _value(init_solution.T_c[j][k]),
            )

    for side in ("cold", "hot"):
        duties, flags, allowed, source_duties, source_flags = (
            (
                owner.Q_c,
                owner.z_cu,
                owner.z_cu_allowed,
                init_solution.Q_c,
                init_solution.z_cu,
            )
            if side == "cold"
            else (
                owner.Q_h,
                owner.z_hu,
                owner.z_hu_allowed,
                init_solution.Q_h,
                init_solution.z_hu,
            )
        )
        for index, row in enumerate(allowed):
            for u, is_allowed in enumerate(row):
                if is_allowed > 0:
                    duty = _value(source_duties[index][u])
                    flag = _value(source_flags[index][u])
                else:
                    duty, flag = 0.0, 0
                _values._set_value(owner, duties[index][u], duty)
                _values._set_value(owner, flags[index][u], flag)

    if owner.non_isothermal_model:
        if init_solution.non_isothermal_model:
            for k in range(owner.S):
                for j in range(owner.J):
                    for i in range(owner.I):
                        if owner.z_allowed[i][j][k] > 0:
                            _values._set_value(
                                owner,
                                owner.X[i][j][k],
                                _value(init_solution.X[i][j][k]),
                            )
                            _values._set_value(
                                owner,
                                owner.Y[j][i][k],
                                _value(init_solution.Y[j][i][k]),
                            )
                            _values._set_value(
                                owner,
                                owner.T_h_out_x[i][j][k],
                                _value(init_solution.T_h_out_x[i][j][k]),
                            )
                            _values._set_value(
                                owner,
                                owner.T_c_out_y[j][i][k],
                                _value(init_solution.T_c_out_y[j][i][k]),
                            )
                        else:
                            _values._set_value(owner, owner.X[i][j][k], 0.0)
                            _values._set_value(owner, owner.Y[j][i][k], 0.0)
                            _values._set_value(
                                owner,
                                owner.T_h_out_x[i][j][k],
                                _value(init_solution.T_h[i][k + 1]),
                            )
                            _values._set_value(
                                owner,
                                owner.T_c_out_y[j][i][k],
                                _value(init_solution.T_c[j][k]),
                            )
        else:
            for k in range(owner.S):
                for i in range(owner.I):
                    sum_Q_r_i = sum(
                        _value(init_solution.Q_r[i][j][k]) for j in range(owner.J)
                    )
                    for j in range(owner.J):
                        sum_Q_r_j = sum(
                            _value(init_solution.Q_r[i][j][k]) for i in range(owner.I)
                        )
                        if owner.z_allowed[i][j][k] > 0:
                            q_val = _value(init_solution.Q_r[i][j][k])
                            if q_val > 0.0:
                                _values._set_value(
                                    owner,
                                    owner.X[i][j][k],
                                    q_val / sum_Q_r_i if sum_Q_r_i else 0.0,
                                )
                                _values._set_value(
                                    owner,
                                    owner.Y[j][i][k],
                                    q_val / sum_Q_r_j if sum_Q_r_j else 0.0,
                                )
                            else:
                                _values._set_value(owner, owner.X[i][j][k], 0.0)
                                _values._set_value(owner, owner.Y[j][i][k], 0.0)
                            _values._set_value(
                                owner,
                                owner.T_h_out_x[i][j][k],
                                _value(init_solution.T_h[i][k + 1]),
                            )
                            _values._set_value(
                                owner,
                                owner.T_c_out_y[j][i][k],
                                _value(init_solution.T_c[j][k]),
                            )
                        else:
                            _values._set_value(owner, owner.X[i][j][k], 0.0)
                            _values._set_value(owner, owner.Y[j][i][k], 0.0)
                            _values._set_value(
                                owner,
                                owner.T_h_out_x[i][j][k],
                                _value(init_solution.T_h[i][k + 1]),
                            )
                            _values._set_value(
                                owner,
                                owner.T_c_out_y[j][i][k],
                                _value(init_solution.T_c[j][k]),
                            )


def _set_multiperiod_initial_values(owner, init_solution) -> None:
    source_q_r = getattr(init_solution, "Q_r_by_period", None)
    source_q_c = getattr(init_solution, "Q_c_by_period", None)
    source_q_h = getattr(init_solution, "Q_h_by_period", None)
    source_t_h = getattr(init_solution, "T_h_by_period", None)
    source_t_c = getattr(init_solution, "T_c_by_period", None)
    source_theta_1 = getattr(init_solution, "theta_1_by_period", None)
    source_theta_2 = getattr(init_solution, "theta_2_by_period", None)
    if source_q_r is None:
        source_q_r = [init_solution.Q_r for _ in range(owner.N_periods)]
        source_q_c = [init_solution.Q_c for _ in range(owner.N_periods)]
        source_q_h = [init_solution.Q_h for _ in range(owner.N_periods)]
        source_t_h = [init_solution.T_h for _ in range(owner.N_periods)]
        source_t_c = [init_solution.T_c for _ in range(owner.N_periods)]
        source_theta_1 = [init_solution.theta_1 for _ in range(owner.N_periods)]
        source_theta_2 = [init_solution.theta_2 for _ in range(owner.N_periods)]

    for n in range(owner.N_periods):
        source_period_idx = min(n, len(source_q_r) - 1)
        for k in range(owner.S):
            for j in range(owner.J):
                for i in range(owner.I):
                    if owner.z_allowed[i][j][k] > 0:
                        _values._set_value(
                            owner,
                            owner.Q_r_by_period[n][i][j][k],
                            owner._active_binary_value(
                                source_q_r[source_period_idx][i][j][k]
                            ),
                        )
                        # A match that cannot run in period n keeps its
                        # approach constants there.
                        for theta, source in (
                            (owner.theta_1_by_period, source_theta_1),
                            (owner.theta_2_by_period, source_theta_2),
                        ):
                            if isinstance(theta[n][i][j][k], float):
                                continue
                            _values._set_value(
                                owner,
                                theta[n][i][j][k],
                                owner._active_binary_value(
                                    source[source_period_idx][i][j][k]
                                ),
                            )
                    else:
                        _values._set_value(
                            owner,
                            owner.Q_r_by_period[n][i][j][k],
                            0.0,
                        )
                        approach = _approach._recovery_approach_temperature(
                            owner,
                            i,
                            j,
                            n,
                        )
                        _values._set_value(
                            owner,
                            owner.theta_1_by_period[n][i][j][k],
                            approach,
                        )
                        _values._set_value(
                            owner,
                            owner.theta_2_by_period[n][i][j][k],
                            approach,
                        )

        for i in range(owner.I):
            for k in range(owner.K):
                _values._set_value(
                    owner,
                    owner.T_h_by_period[n][i][k],
                    owner._active_binary_value(source_t_h[source_period_idx][i][k]),
                )
        for j in range(owner.J):
            for k in range(owner.K):
                _values._set_value(
                    owner,
                    owner.T_c_by_period[n][j][k],
                    owner._active_binary_value(source_t_c[source_period_idx][j][k]),
                )
        for target, source, allowed in (
            (owner.Q_c_by_period[n], source_q_c[source_period_idx], owner.z_cu_allowed),
            (owner.Q_h_by_period[n], source_q_h[source_period_idx], owner.z_hu_allowed),
        ):
            for index, row in enumerate(allowed):
                for u, is_allowed in enumerate(row):
                    value = (
                        owner._active_binary_value(source[index][u])
                        if is_allowed > 0
                        else 0.0
                    )
                    _values._set_value(owner, target[index][u], value)

    for k in range(owner.S):
        for j in range(owner.J):
            for i in range(owner.I):
                # A match the owner disallows (one an evolution move removes)
                # is off, whatever the source had.
                _values._set_value(
                    owner,
                    owner.z[i][j][k],
                    owner._active_binary_value(init_solution.z[i][j][k])
                    if owner.z_allowed[i][j][k] > 0
                    else 0,
                )
    # A heater or cooler the owner disallows (one an evolution move removes)
    # is off, whatever the source had, as on the single-period path.
    for target, source, allowed in (
        (owner.z_cu, init_solution.z_cu, owner.z_cu_allowed),
        (owner.z_hu, init_solution.z_hu, owner.z_hu_allowed),
    ):
        for index, row in enumerate(target):
            for u, flag in enumerate(row):
                _values._set_value(
                    owner,
                    flag,
                    owner._active_binary_value(source[index][u])
                    if allowed[index][u] > 0
                    else 0,
                )

    source_area_r = getattr(init_solution, "area_r_shared", None)
    source_area_hu = getattr(init_solution, "area_hu_shared", None)
    source_area_cu = getattr(init_solution, "area_cu_shared", None)
    if source_area_r is not None and hasattr(owner, "area_r_shared"):
        for k in range(owner.S):
            for j in range(owner.J):
                for i in range(owner.I):
                    _values._set_value(
                        owner,
                        owner.area_r_shared[i][j][k],
                        # As its duty: a unit the owner may not use has none.
                        owner._active_binary_value(source_area_r[i][j][k])
                        if owner.z_allowed[i][j][k] > 0
                        else 0.0,
                    )
    for source, target_name, allowed in (
        (source_area_hu, "area_hu_shared", owner.z_hu_allowed),
        (source_area_cu, "area_cu_shared", owner.z_cu_allowed),
    ):
        if source is None or not hasattr(owner, target_name):
            continue
        for index, row in enumerate(getattr(owner, target_name)):
            for u, area in enumerate(row):
                _values._set_value(
                    owner,
                    area,
                    owner._active_binary_value(source[index][u])
                    if allowed[index][u] > 0
                    else 0.0,
                )

    if owner.non_isothermal_model and hasattr(owner, "X_by_period"):
        source_x = getattr(init_solution, "X_by_period", None)
        source_y = getattr(init_solution, "Y_by_period", None)
        source_thx = getattr(init_solution, "T_h_out_x_by_period", None)
        source_tcy = getattr(init_solution, "T_c_out_y_by_period", None)
        if source_x is None and getattr(init_solution, "non_isothermal_model", False):
            source_x = [init_solution.X for _ in range(owner.N_periods)]
            source_y = [init_solution.Y for _ in range(owner.N_periods)]
            source_thx = [init_solution.T_h_out_x for _ in range(owner.N_periods)]
            source_tcy = [init_solution.T_c_out_y for _ in range(owner.N_periods)]
        if source_x is not None:
            for n in range(owner.N_periods):
                source_period_idx = min(n, len(source_x) - 1)
                for k in range(owner.S):
                    for j in range(owner.J):
                        for i in range(owner.I):
                            if owner.z_allowed[i][j][k] > 0:
                                _values._set_value(
                                    owner,
                                    owner.X_by_period[n][i][j][k],
                                    owner._active_binary_value(
                                        source_x[source_period_idx][i][j][k]
                                    ),
                                )
                                _values._set_value(
                                    owner,
                                    owner.Y_by_period[n][j][i][k],
                                    owner._active_binary_value(
                                        source_y[source_period_idx][j][i][k]
                                    ),
                                )
                                _values._set_value(
                                    owner,
                                    owner.T_h_out_x_by_period[n][i][j][k],
                                    owner._active_binary_value(
                                        source_thx[source_period_idx][i][j][k]
                                    ),
                                )
                                _values._set_value(
                                    owner,
                                    owner.T_c_out_y_by_period[n][j][i][k],
                                    owner._active_binary_value(
                                        source_tcy[source_period_idx][j][i][k]
                                    ),
                                )
        else:
            for n in range(owner.N_periods):
                source_period_idx = min(n, len(source_q_r) - 1)
                for k in range(owner.S):
                    for i in range(owner.I):
                        hot_total = sum(
                            owner._active_binary_value(
                                source_q_r[source_period_idx][i][j][k]
                            )
                            for j in range(owner.J)
                        )
                        for j in range(owner.J):
                            cold_total = sum(
                                owner._active_binary_value(
                                    source_q_r[source_period_idx][row][j][k]
                                )
                                for row in range(owner.I)
                            )
                            duty = owner._active_binary_value(
                                source_q_r[source_period_idx][i][j][k]
                            )
                            active = owner.z_allowed[i][j][k] > 0 and duty > 0.0
                            _values._set_value(
                                owner,
                                owner.X_by_period[n][i][j][k],
                                duty / hot_total if active and hot_total else 0.0,
                            )
                            _values._set_value(
                                owner,
                                owner.Y_by_period[n][j][i][k],
                                duty / cold_total if active and cold_total else 0.0,
                            )
                            _values._set_value(
                                owner,
                                owner.T_h_out_x_by_period[n][i][j][k],
                                owner._active_binary_value(
                                    source_t_h[source_period_idx][i][k + 1]
                                ),
                            )
                            _values._set_value(
                                owner,
                                owner.T_c_out_y_by_period[n][j][i][k],
                                owner._active_binary_value(
                                    source_t_c[source_period_idx][j][k]
                                ),
                            )
