"""Pinch-decomposition target and model preprocessing."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .....domain.configuration import tol
from ...indexing import build_index_grid
from .._base import approach as _approach
from .._base import piecewise as _piecewise


def _overall_heat_transfer_coefficient(left_htc: float, right_htc: float) -> float:
    return 1 / (1 / left_htc + 1 / right_htc)


def _active_period_flag(values: Iterable[float], tolerance: float) -> list[int]:
    return [1 if max(values) > tolerance else 0]


def _lmtd_formula_allowed(
    delta_1: float,
    delta_2: float,
    approach_temperature: float,
    tolerance: float,
    second_approach_temperature: float | None = None,
) -> bool:
    second_approach = (
        approach_temperature
        if second_approach_temperature is None
        else second_approach_temperature
    )
    return (
        abs(delta_1 - delta_2) > tolerance
        and delta_1 - approach_temperature >= tolerance
        and delta_2 - second_approach >= tolerance
    )


def _area_from_heat_load(
    heat_load: float,
    overall_heat_transfer_coefficient: float,
    lmtd: float,
    tolerance: float,
) -> float:
    if lmtd <= tolerance or heat_load <= tolerance:
        return 0.0
    return heat_load / overall_heat_transfer_coefficient / lmtd


def calculate_pinch(owner) -> None:
    """Read target values from the private OpenPinch decomposition."""

    if owner.pinch_decomposition.pinch_location != owner.pinch_loc:
        raise ValueError("pinch decomposition location does not match PDM side.")
    targets = owner.pinch_decomposition.period_targets
    if len(targets) != owner.N_periods:
        raise ValueError("PDM period targets must match the model period count.")
    if tuple(target.period_id for target in targets) != tuple(owner.period_ids):
        raise ValueError("PDM period target identities must match solver arrays.")
    owner.HU_target_by_period = [target.hot_utility_target for target in targets]
    owner.CU_target_by_period = [target.cold_utility_target for target in targets]
    owner.T_pinch_by_period = [target.shifted_pinch_temperature for target in targets]
    if any(value is None for value in owner.T_pinch_by_period):
        raise ValueError(
            "PDM construction requires a shifted pinch temperature in every period."
        )
    # Stream loads, read in preprocessing, can require the side too.
    owner.side_required = any(
        target > owner.tol
        for target in (
            owner.HU_target_by_period
            if owner.pinch_loc == "above"
            else owner.CU_target_by_period
        )
    )


# Excess (kW) of a target over its side's heat balance that a solver's own
# tolerance absorbs. Such a target is held as it is.
_ABSORBED_EXCESS = 5e-7


def _hold_targets_within_the_balance(owner, targets, sign: float) -> None:
    """Lower each target that rounding put above what its side can take.

    The targets rest on a temperature grid rounded to ``tol`` K, the side's
    loads on the streams as given. A target a few 1e-6 kW above the side's own
    heat balance, held as the least utility duty, makes every network
    infeasible, so the balance is held instead. A target below the balance is
    kept. ``sign`` is 1 for the hot utility (cold loads less hot ones) and -1
    for the cold one.
    """

    from ...solver.pinch_design_decomposition import PINCH_CROSSING_TOLERANCE

    arrays = owner.solver_arrays.arrays
    for n, target in enumerate(targets):
        balance = sign * float(
            np.sum(owner.Qtot_sc_period[n]) - np.sum(owner.Qtot_sh_period[n])
        )
        # Each of two temperatures of a stream may move by a grid step.
        steepest = sum(
            float(np.sum(np.max(arrays[f"{side}_segment_cp_period"][n], axis=1)))
            for side in ("hot", "cold")
        )
        excess = target - balance
        if excess <= _ABSORBED_EXCESS:
            continue
        if excess > PINCH_CROSSING_TOLERANCE + 2.0 * tol * steepest:
            raise ValueError(
                f"The utility target of the side {owner.pinch_loc} the pinch in "
                f"period {str(owner.period_ids[n])!r}, {target:g} kW, is above the "
                f"{balance:g} kW its streams can take."
            )
        targets[n] = balance


def set_preprocessing(owner) -> None:
    """Pre-process PDM superstructure parameters."""

    _set_multiperiod_preprocessing(owner)


def _set_multiperiod_preprocessing(owner) -> None:
    owner.I = owner.f_h_period.shape[1]
    owner.J = owner.f_c_period.shape[1]

    decomposition = owner.pinch_decomposition
    owner.T_h_in_period = np.asarray(
        decomposition.clipped_hot_supply_temperatures_by_period,
        dtype=float,
    )
    owner.T_h_out_period = np.asarray(
        decomposition.clipped_hot_target_temperatures_by_period,
        dtype=float,
    )
    owner.T_c_in_period = np.asarray(
        decomposition.clipped_cold_supply_temperatures_by_period,
        dtype=float,
    )
    owner.T_c_out_period = np.asarray(
        decomposition.clipped_cold_target_temperatures_by_period,
        dtype=float,
    )
    owner.z_i_active_period = [list(row) for row in decomposition.z_i_active_by_period]
    owner.z_j_active_period = [list(row) for row in decomposition.z_j_active_by_period]
    owner.z_i_active = list(decomposition.z_i_active)
    owner.z_j_active = list(decomposition.z_j_active)
    if decomposition.manual_stage_selection is None:
        owner.S = max(sum(owner.z_i_active), sum(owner.z_j_active))
        if getattr(owner, "staged_utilities", False):
            # Room for a staged heater (or cooler) at the pinch end, before
            # the first recovery stage, where the lowest level often serves.
            owner.S += 1
    else:
        owner.S = decomposition.S
    owner.K = owner.S + 1
    owner.T_h_in = owner.T_h_in_period[0].copy()
    owner.T_h_out = owner.T_h_out_period[0].copy()
    owner.T_c_in = owner.T_c_in_period[0].copy()
    owner.T_c_out = owner.T_c_out_period[0].copy()

    owner.Qtot_sh_period = np.array(
        build_index_grid(
            lambda n, i: (
                _piecewise._parent_profile_duty(
                    owner,
                    "hot",
                    n,
                    i,
                    owner.T_h_in_period[n][i],
                    owner.T_h_out_period[n][i],
                    owner.f_h_period[n][i],
                )
                if owner.z_i_active_period[n][i]
                else 0.0
            ),
            (owner.N_periods, owner.I),
        ),
        dtype=float,
    )
    owner.Qtot_sc_period = np.array(
        build_index_grid(
            lambda n, j: (
                _piecewise._parent_profile_duty(
                    owner,
                    "cold",
                    n,
                    j,
                    owner.T_c_in_period[n][j],
                    owner.T_c_out_period[n][j],
                    owner.f_c_period[n][j],
                )
                if owner.z_j_active_period[n][j]
                else 0.0
            ),
            (owner.N_periods, owner.J),
        ),
        dtype=float,
    )
    owner.Qtot_sh = np.max(owner.Qtot_sh_period, axis=0)
    owner.Qtot_sc = np.max(owner.Qtot_sc_period, axis=0)
    if owner.minimisation_goal == "hot utility":
        _hold_targets_within_the_balance(owner, owner.HU_target_by_period, 1.0)
    elif owner.minimisation_goal == "cold utility":
        _hold_targets_within_the_balance(owner, owner.CU_target_by_period, -1.0)
    # A side with a load above tol has recovery to do even at zero utility
    # target; a smaller load gets no recovery match, so it cannot require one.
    owner.side_required = bool(
        getattr(owner, "side_required", False)
        or np.any(owner.Qtot_sh_period > owner.tol)
        or np.any(owner.Qtot_sc_period > owner.tol)
    )
    owner.U_r_period = np.array(
        build_index_grid(
            lambda n, i, j: _overall_heat_transfer_coefficient(
                owner.htc_h_period[n][i],
                owner.htc_c_period[n][j],
            ),
            (owner.N_periods, owner.I, owner.J),
        ),
        dtype=float,
    )
    owner.U_hu_period = np.array(
        build_index_grid(
            lambda n, j, u: _overall_heat_transfer_coefficient(
                owner.htc_hu_period[n][u],
                owner.htc_c_period[n][j],
            ),
            (owner.N_periods, owner.J, owner.NHU),
        ),
        dtype=float,
    )
    owner.U_cu_period = np.array(
        build_index_grid(
            lambda n, i, u: _overall_heat_transfer_coefficient(
                owner.htc_h_period[n][i],
                owner.htc_cu_period[n][u],
            ),
            (owner.N_periods, owner.I, owner.NCU),
        ),
        dtype=float,
    )
    owner.U_r = owner.U_r_period[0].copy()
    owner.U_hu = owner.U_hu_period[0].copy()
    owner.U_cu = owner.U_cu_period[0].copy()
    owner.Q_max_period = np.array(
        build_index_grid(
            lambda n, i, j: _piecewise._recovery_heat_upper_bound(
                owner,
                period_index=n,
                hot_index=i,
                cold_index=j,
                hot_total_duty=owner.Qtot_sh_period[n][i],
                cold_total_duty=owner.Qtot_sc_period[n][j],
                hot_cp=(owner.f_h_period[n][i] * owner.z_i_active_period[n][i]),
                cold_cp=(owner.f_c_period[n][j] * owner.z_j_active_period[n][j]),
            ),
            (owner.N_periods, owner.I, owner.J),
        ),
        dtype=float,
    )
    owner.Q_max = np.max(owner.Q_max_period, axis=0)
    owner.z_feasible = build_index_grid(
        lambda i, j, _k: (
            1
            if max(owner.Q_max_period[n][i][j] for n in range(owner.N_periods))
            > owner.tol
            else 0
        ),
        (owner.I, owner.J, owner.S),
    )
    # ``HENS_FORBIDDEN_MATCHES``: hot by cold, present only when the option
    # names a recovery match (``solver/arrays.py``).
    forbidden = getattr(owner, "forbidden_recovery", None)
    if forbidden is not None:
        for i in range(owner.I):
            for j in range(owner.J):
                if forbidden[i][j]:
                    owner.z_feasible[i][j] = [0] * owner.S
    # Heaters only above the pinch and coolers only below, each on a stream
    # this side has and a utility that can meet its approach at the target.
    hot_reachable, cold_reachable = _approach.utility_match_feasibility(owner)
    owner.z_hu_feasible = [
        [
            int(owner.pinch_loc == "above" and owner.z_j_active[j] > 0 and reachable)
            for reachable in hot_reachable[j]
        ]
        for j in range(owner.J)
    ]
    owner.z_cu_feasible = [
        [
            int(owner.pinch_loc == "below" and owner.z_i_active[i] > 0 and reachable)
            for reachable in cold_reachable[i]
        ]
        for i in range(owner.I)
    ]
