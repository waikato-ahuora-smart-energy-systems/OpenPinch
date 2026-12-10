"""Problem Table generation and cascade utilities for pinch analysis.

This module collects the vectorised implementations of the temperature
interval problem table, cascade shifting logic, and helper routines used when
deriving zonal targets and plotting data for composite curves.
"""

from __future__ import annotations

from typing import List

import numpy as np

from ...domain.configuration import INTERVAL_SPAN_TOL, tol
from ...domain.enums import ProblemTableLabel
from ...domain.problem_table import ProblemTable
from ...domain.problem_table_intervals import canonical_temperature_values
from ...domain.problem_table_types import ProblemTableUpdateKwargs
from ...domain.stream_collection import StreamCollection, StreamCollectionNumericView
from ..numerics import (
    linear_interpolation,
)
from .grand_composite import get_additional_GCCs

__all__ = [
    "get_process_heat_cascade",
    "net_heat_cascade",
    "get_utility_heat_cascade",
    "create_problem_table_with_t_int",
    "problem_table_algorithm",
    "get_heat_recovery_target_from_pt",
    "set_zonal_targets",
]


################################################################################
# Public API
################################################################################


def get_process_heat_cascade(
    hot_streams: StreamCollection = None,
    cold_streams: StreamCollection = None,
    all_streams: StreamCollection = None,
    is_shifted: bool = True,
    known_heat_recovery: float = None,
    extra_T_intervals: list = None,
    is_full_analysis: bool = False,
    period_idx: int | None = None,
    insert_constant_heat_intervals: bool = True,
) -> ProblemTable:
    """Prepare, calculate, and analyse the problem table for given streams."""
    if hot_streams is None:
        hot_streams = StreamCollection()
    if cold_streams is None:
        cold_streams = StreamCollection()
    if extra_T_intervals is None:
        extra_T_intervals = []

    # Get all possible temperature intervals, remove duplicates, and order high to low.
    if all_streams is None:
        all_streams = hot_streams + cold_streams

    pt = create_problem_table_with_t_int(
        streams=all_streams,
        is_shifted=is_shifted,
        extra_T_intervals=extra_T_intervals,
        period_idx=period_idx,
    )
    if len(pt) == 0:
        return pt

    # Perform the heat cascade of the problem table
    problem_table_algorithm(
        pt=pt,
        hot_streams=hot_streams,
        cold_streams=cold_streams,
        is_shifted=is_shifted,
        idx=period_idx,
    )

    if isinstance(known_heat_recovery, float):
        # Correct the cold composite curve and limiting GCC at real temperatures.
        _shift_pt_to_set_heat_recovery(
            pt=pt,
            heat_recovery_target=known_heat_recovery,
            current_heat_recovery=get_heat_recovery_target_from_pt(pt),
        )

    heat_recovery_target = get_heat_recovery_target_from_pt(pt)
    if insert_constant_heat_intervals and heat_recovery_target > tol:
        # Add additional temperature intervals for ease in targeting utility etc
        _insert_temperature_interval_into_pt_at_constant_h(pt)

    if is_full_analysis:
        get_additional_GCCs(pt, is_process_stream=True)

    return pt


def net_heat_cascade(
    hot_streams: StreamCollection | StreamCollectionNumericView,
    cold_streams: StreamCollection | StreamCollectionNumericView,
    *,
    period_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The shifted temperature grid of the streams, hottest first, and the net
    heat cascade (``H_NET``) on it, as ``get_process_heat_cascade`` computes
    them, for a caller that reads only these, such as a heat pump search.

    The streams are collections or their numeric views. No problem table is
    built, and no interval is inserted where the composite curves meet: such
    a point lies on a straight segment of the cascade.
    """
    hot = _numeric_view(hot_streams, period_idx)
    cold = _numeric_view(cold_streams, period_idx)
    temperatures = canonical_temperature_values(
        np.concatenate(
            (hot.t_min_star, hot.t_max_star, cold.t_min_star, cold.t_max_star)
        )
    )
    if temperatures.size == 0:
        return temperatures, temperatures
    columns = _cascade_columns(
        temperatures,
        hot,
        cold,
        is_shifted=True,
        idx=period_idx,
        interval_tolerance=INTERVAL_SPAN_TOL,
        delta_tolerance=tol,
    )
    return temperatures, columns[ProblemTableLabel.H_NET]


def _numeric_view(
    streams: StreamCollection | StreamCollectionNumericView, period_idx: int | None
) -> StreamCollectionNumericView:
    if isinstance(streams, StreamCollectionNumericView):
        return streams
    return streams.segment_numeric_view(period_idx)


def _get_precise_process_heat_cascade(
    hot_streams: StreamCollection,
    cold_streams: StreamCollection,
    *,
    period_idx: int,
) -> ProblemTable:
    """Evaluate the process cascade without presentation-grid tolerances.

    This inverse-targeting path preserves exact finite shifted temperatures and
    strict segment overlap. Ordinary targeting deliberately continues to use
    the canonical temperature grid and its established interval tolerance.
    """
    all_streams = hot_streams + cold_streams
    numeric = all_streams.segment_numeric_view(period_idx)
    temperatures = np.concatenate((numeric.t_min_star, numeric.t_max_star))
    temperatures = temperatures[np.isfinite(temperatures)]
    if temperatures.size == 0:
        return ProblemTable({ProblemTableLabel.T: []})
    temperature_grid = np.unique(temperatures)[::-1]
    pt = ProblemTable({ProblemTableLabel.T: temperature_grid})
    return _problem_table_algorithm(
        pt=pt,
        hot_streams=hot_streams,
        cold_streams=cold_streams,
        is_shifted=True,
        idx=period_idx,
        interval_tolerance=0.0,
        delta_tolerance=0.0,
    )


def get_utility_heat_cascade(
    T_int_vals: np.ndarray,
    hot_utilities: StreamCollection = None,
    cold_utilities: StreamCollection = None,
    is_shifted: bool = True,
    period_idx: int | None = None,
) -> ProblemTableUpdateKwargs:
    """Prepare and calculate the utility heat cascade for a utility set."""
    pt_ut = ProblemTable({ProblemTableLabel.T: T_int_vals})
    problem_table_algorithm(
        pt_ut,
        hot_utilities,
        cold_utilities,
        is_shifted,
        idx=period_idx,
    )

    h_net_values = pt_ut[ProblemTableLabel.H_NET]
    H_NET_UT = h_net_values.max() - h_net_values

    h_ut_cc = pt_ut[ProblemTableLabel.H_HOT]
    c_ut_cc = pt_ut[ProblemTableLabel.H_COLD] - pt_ut[ProblemTableLabel.H_COLD].max()

    return {
        "T_col": T_int_vals,
        "updates": {
            ProblemTableLabel.H_NET_UT: H_NET_UT,
            ProblemTableLabel.H_HOT_UT: h_ut_cc,
            ProblemTableLabel.H_COLD_UT: c_ut_cc,
            ProblemTableLabel.RCP_HOT_UT: pt_ut[ProblemTableLabel.RCP_HOT],
            ProblemTableLabel.RCP_COLD_UT: pt_ut[ProblemTableLabel.RCP_COLD],
            ProblemTableLabel.RCP_UT_NET: pt_ut[ProblemTableLabel.RCP_HOT]
            + pt_ut[ProblemTableLabel.RCP_COLD],
        },
    }


def create_problem_table_with_t_int(
    streams: StreamCollection = None,
    is_shifted: bool = True,
    extra_T_intervals: list | float | np.ndarray = None,
    period_idx: int | None = None,
) -> ProblemTable:
    """Return a problem table populated with ordered unique temperature intervals."""
    if streams is None:
        streams = StreamCollection()

    if isinstance(streams, StreamCollection):
        numeric = streams.segment_numeric_view(period_idx)
        if is_shifted:
            T_vals = np.concatenate((numeric.t_min_star, numeric.t_max_star))
        else:
            T_vals = np.concatenate((numeric.t_min, numeric.t_max))
    else:
        if is_shifted:
            T_vals = [
                float(t)
                for s in streams
                for t in (
                    s.shifted_minimum_temperature[period_idx],
                    s.shifted_maximum_temperature[period_idx],
                )
            ]
        else:
            T_vals = [
                float(t)
                for s in streams
                for t in (
                    s.minimum_temperature[period_idx],
                    s.maximum_temperature[period_idx],
                )
            ]
        T_vals = np.asarray(T_vals, dtype=float)

    if extra_T_intervals is not None:
        extra_vals = np.atleast_1d(np.asarray(extra_T_intervals, dtype=float))
        if extra_vals.size:
            T_vals = np.concatenate((T_vals, extra_vals))

    if T_vals.size == 0:
        return ProblemTable({ProblemTableLabel.T: []})

    return ProblemTable({ProblemTableLabel.T: canonical_temperature_values(T_vals)})


def problem_table_algorithm(
    pt: ProblemTable,
    hot_streams: StreamCollection = None,
    cold_streams: StreamCollection = None,
    is_shifted: bool = True,
    idx: int | None = None,
) -> ProblemTable:
    """Fast calculation of the problem table using vectorized cascade formulas."""

    return _problem_table_algorithm(
        pt=pt,
        hot_streams=hot_streams,
        cold_streams=cold_streams,
        is_shifted=is_shifted,
        idx=idx,
        interval_tolerance=INTERVAL_SPAN_TOL,
        delta_tolerance=tol,
    )


def _problem_table_algorithm(
    pt: ProblemTable,
    hot_streams: StreamCollection | None,
    cold_streams: StreamCollection | None,
    is_shifted: bool,
    idx: int | None,
    *,
    interval_tolerance: float,
    delta_tolerance: float,
) -> ProblemTable:
    """Populate one problem table with an explicit interval tolerance."""
    columns = _cascade_columns(
        np.asarray(pt[ProblemTableLabel.T], dtype=float),
        hot_streams,
        cold_streams,
        is_shifted=is_shifted,
        idx=idx,
        interval_tolerance=interval_tolerance,
        delta_tolerance=delta_tolerance,
    )
    for label, column in columns.items():
        pt[label] = column
    return pt


def _cascade_columns(
    temperatures: np.ndarray,
    hot_streams: StreamCollection | StreamCollectionNumericView | None,
    cold_streams: StreamCollection | StreamCollectionNumericView | None,
    *,
    is_shifted: bool,
    idx: int | None,
    interval_tolerance: float,
    delta_tolerance: float,
) -> dict[ProblemTableLabel, np.ndarray]:
    """The problem table algorithm on a descending temperature grid: each
    interval's heat capacity flows, enthalpy changes and the hot, cold and
    net cascades (the net one shifted so its least is zero, the hot and cold
    composites aligned at the pinch), by problem table column."""

    # Sum m_dot*Cp contributions per interval (CP and rCP) for each side.
    def capacity_flows(streams) -> tuple[np.ndarray, np.ndarray]:
        if streams is None:
            return np.zeros(temperatures.size), np.zeros(temperatures.size)
        cp, rcp = _sum_mcp_between_temperature_boundaries(
            temperatures,
            streams,
            is_shifted,
            idx=idx,
            interval_tolerance=interval_tolerance,
        )
        return np.asarray(cp, dtype=float), np.asarray(rcp, dtype=float)

    cp_hot, rcp_hot = capacity_flows(hot_streams)
    cp_cold, rcp_cold = capacity_flows(cold_streams)

    # ΔT_i = T_{i-1} - T_i
    deltas = temperatures[:-1] - temperatures[1:]
    deltas[np.abs(deltas) <= delta_tolerance] = 0.0
    delta_t = np.insert(deltas, 0, 0.0)

    # ΔH = ΔT * CP and H = Σ ΔH for each side; CP_NET = CP_cold - CP_hot.
    delta_h_hot = delta_t * cp_hot
    h_hot = np.cumsum(delta_h_hot)
    delta_h_cold = delta_t * cp_cold
    h_cold = np.cumsum(delta_h_cold)
    cp_net = cp_cold - cp_hot
    delta_h_net = delta_t * cp_net
    # H_net = -Σ ΔH_net
    h_net = -np.cumsum(delta_h_net)

    # Shift cascades so minimum H_net is zero and the curves align at the pinch.
    least = h_net.min()
    return {
        ProblemTableLabel.CP_HOT: cp_hot,
        ProblemTableLabel.RCP_HOT: rcp_hot,
        ProblemTableLabel.CP_COLD: cp_cold,
        ProblemTableLabel.RCP_COLD: rcp_cold,
        ProblemTableLabel.DELTA_T: delta_t,
        ProblemTableLabel.DELTA_H_HOT: delta_h_hot,
        ProblemTableLabel.H_HOT: h_hot[-1] - h_hot,
        ProblemTableLabel.DELTA_H_COLD: delta_h_cold,
        ProblemTableLabel.H_COLD: (h_cold[-1] + h_net[-1] - least) - h_cold,
        ProblemTableLabel.CP_NET: cp_net,
        ProblemTableLabel.DELTA_H_NET: delta_h_net,
        ProblemTableLabel.H_NET: h_net - least,
    }


def get_heat_recovery_target_from_pt(
    pt: ProblemTable,
) -> float:
    """Compute the heat-recovery target implied by a solved problem table.

    Parameters
    ----------
    pt:
        Problem table with populated ``H_hot`` and ``H_net`` columns.

    Returns
    -------
    float
        Maximum direct heat recovery for the analysed zone.
    """
    return pt.loc[0, ProblemTableLabel.H_HOT] - pt.loc[-1, ProblemTableLabel.H_NET]


def set_zonal_targets(
    pt: ProblemTable,
    pt_real: ProblemTable,
) -> dict:
    """Assign thermal targets and integration degree from process-table data."""
    return {
        "hot_utility_target": pt.loc[0, ProblemTableLabel.H_NET],
        "cold_utility_target": pt.loc[-1, ProblemTableLabel.H_NET],
        "heat_recovery_target": pt.loc[0, ProblemTableLabel.H_HOT]
        - pt.loc[-1, ProblemTableLabel.H_NET],
        "heat_recovery_limit": pt_real.loc[0, ProblemTableLabel.H_HOT]
        - pt_real.loc[-1, ProblemTableLabel.H_NET],
        "degree_of_int": (
            (pt.loc[0, ProblemTableLabel.H_HOT] - pt.loc[-1, ProblemTableLabel.H_NET])
            / (
                pt_real.loc[0, ProblemTableLabel.H_HOT]
                - pt_real.loc[-1, ProblemTableLabel.H_NET]
            )
            if (
                pt_real.loc[0, ProblemTableLabel.H_HOT]
                - pt_real.loc[-1, ProblemTableLabel.H_NET]
            )
            > 0
            else 1.0
        ),
    }


################################################################################
# Helper functions
################################################################################


def _sum_mcp_between_temperature_boundaries(
    temperatures: List[float],
    streams: StreamCollection,
    is_shifted: bool = True,
    idx: int | None = None,
    *,
    interval_tolerance: float = INTERVAL_SPAN_TOL,
) -> tuple[list[float], list[float]]:
    """Vectorized CP and rCP summation across temperature intervals.

    ``streams`` may also be a collection's numeric view."""
    is_view = isinstance(streams, StreamCollectionNumericView)
    return_lists = not is_view and not isinstance(streams, StreamCollection)
    temperatures = np.asarray(temperatures, dtype=float)
    if temperatures.size == 0:
        return [], []
    count = streams.cp.size if is_view else len(streams)
    if count == 0 or temperatures.size == 1:
        zeros = np.zeros(temperatures.size, dtype=float)
        return (zeros.tolist(), zeros.tolist()) if return_lists else (zeros, zeros)

    if return_lists:
        streams = StreamCollection(list(streams))

    numeric = streams if is_view else streams.segment_numeric_view(idx)
    t_min = numeric.t_min_star if is_shifted else numeric.t_min
    t_max = numeric.t_max_star if is_shifted else numeric.t_max
    active_streams = numeric.active & np.isfinite(t_min) & np.isfinite(t_max)
    if not np.any(active_streams):
        zeros = np.zeros(temperatures.size, dtype=float)
        return (zeros.tolist(), zeros.tolist()) if return_lists else (zeros, zeros)

    t_min = t_min[active_streams]
    t_max = t_max[active_streams]
    cp = numeric.cp[active_streams]
    rcp = numeric.rcp[active_streams]
    lower_bounds = temperatures[1:]
    upper_bounds = temperatures[:-1]

    active = (
        t_max[np.newaxis, :] > lower_bounds[:, np.newaxis] + interval_tolerance
    ) & (t_min[np.newaxis, :] < upper_bounds[:, np.newaxis] - interval_tolerance)
    # The tolerance keeps out a stream that only touches an interval; one
    # that covers the whole of it is in it however narrow it is. A segment
    # split by another stream's end into intervals narrower than the
    # tolerance was in none of them (raised by the review of #622).
    # The allowance follows the grid: the ordinary grid rounds temperatures
    # to six decimals, the precise one not at all, and strict overlap holds
    # there (raised again by the review of #622).
    cover_tolerance = interval_tolerance / 10.0
    covers = (
        (t_max[np.newaxis, :] >= upper_bounds[:, np.newaxis] - cover_tolerance)
        & (t_min[np.newaxis, :] <= lower_bounds[:, np.newaxis] + cover_tolerance)
        & (upper_bounds > lower_bounds)[:, np.newaxis]
    )
    active |= covers

    cp_array = np.empty(temperatures.size, dtype=float)
    rcp_array = np.empty(temperatures.size, dtype=float)
    cp_array[0] = 0.0
    rcp_array[0] = 0.0
    cp_array[1:] = active @ cp
    rcp_array[1:] = active @ rcp
    if return_lists:
        return cp_array.tolist(), rcp_array.tolist()
    return cp_array, rcp_array


def _shift_pt_to_set_heat_recovery(
    pt: ProblemTable, heat_recovery_target: float, current_heat_recovery: float
) -> ProblemTable:
    """Shift H_COLD and H_NET columns to match targeted heat recovery levels."""
    delta_shift = current_heat_recovery - heat_recovery_target
    pt[ProblemTableLabel.H_COLD] += delta_shift
    pt[ProblemTableLabel.H_NET] += delta_shift
    return pt


def _insert_temperature_interval_into_pt_at_constant_h(
    pt: ProblemTable,
) -> ProblemTable:
    """Insert temperature intervals where HCC and CCC intersect at constant enthalpy."""
    T_new = []
    # --- HCC to CCC projection ---
    if pt[ProblemTableLabel.H_HOT][0] > 0.0:
        T_new.append(
            _get_T_start_on_opposite_cc(
                pt, pt[ProblemTableLabel.H_HOT][0], ProblemTableLabel.H_COLD
            )
        )
    # --- CCC to HCC projection ---
    if pt[ProblemTableLabel.H_COLD][-1] > 0.0:
        T_new.append(
            _get_T_start_on_opposite_cc(
                pt, pt[ProblemTableLabel.H_COLD][-1], ProblemTableLabel.H_HOT
            )
        )
    T_new = [t for t in T_new if t is not None]
    if len(T_new) > 0:
        pt.insert_temperature_interval(T_new)
    return pt


def _get_T_start_on_opposite_cc(
    pt: ProblemTable,
    h0: float,
    col_CC: str | ProblemTableLabel,
    col_T: str | ProblemTableLabel = ProblemTableLabel.T,
) -> float:
    """Find the temperature where composite curves intersect at constant enthalpy."""

    temp_cc = pt[col_CC] - h0

    if temp_cc.size < 2:
        return None

    zero_hits = np.flatnonzero(np.abs(temp_cc) < tol)
    if zero_hits.size > 0:
        return None

    transitions = np.flatnonzero((temp_cc[:-1] >= tol) & (temp_cc[1:] <= -tol))

    if transitions.size != 1:
        return None

    idx = int(transitions[0])

    return linear_interpolation(
        h0,
        pt[col_CC][idx],
        pt[col_CC][idx + 1],
        pt[col_T][idx],
        pt[col_T][idx + 1],
    )
