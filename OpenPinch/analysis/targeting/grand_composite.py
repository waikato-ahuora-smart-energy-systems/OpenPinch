"""Determine various forms of the grand composite curve."""

from __future__ import annotations

import numpy as np

from ...domain.configuration import heat_resolution, tol
from ...domain.enums import ProblemTableLabel
from ...domain.problem_table import ProblemTable
from ...domain.problem_table_types import ProblemTableUpdateKwargs
from ..numerics import delta_with_zero_at_start, linear_interpolation

__all__ = [
    "get_additional_GCCs",
    "get_GCC_without_pockets",
    "get_GCC_with_partial_pockets",
    "get_GCC_with_vertical_heat_transfer",
    "get_GCC_needing_utility",
    "get_GGC_pockets",
    "get_seperated_gcc_heat_load_profiles",
]


################################################################################
# Public API
################################################################################


def get_additional_GCCs(
    pt: ProblemTable,
    do_vert_cc_calc: bool = False,
    do_assisted_ht_calc: bool = False,
    assisted_ht_dt_cut: float = 10.0,
    assisted_ht_dt_cut_min: float = 0.0,
    is_process_stream: bool = True,
) -> ProblemTable:
    """Populate derived GCC variants used by utility and integration targeting.

    Parameters
    ----------
    pt:
        Problem table containing baseline ``H_net`` and Composite Curve columns.
    do_vert_cc_calc:
        Enable vertical heat-transfer transformation for assisted integration.
    do_assisted_ht_calc:
        Enable pocket extraction and assisted heat-transfer GCC adjustments.

    Returns
    -------
    ProblemTable
        Updated problem table with additional GCC-related columns.
    """
    # Calculate various GCC profiles
    get_GCC_without_pockets(pt)

    actual_h_net = pt[ProblemTableLabel.H_NET_NP]

    if do_vert_cc_calc:
        pt.update(
            **get_GCC_with_vertical_heat_transfer(
                T_col=pt[ProblemTableLabel.T],
                h_cold=pt[ProblemTableLabel.H_COLD],
                h_hot=pt[ProblemTableLabel.H_HOT],
                h_net=pt[ProblemTableLabel.H_NET],
            )
        )
        actual_h_net = pt[ProblemTableLabel.H_NET_V]

    # The vertical (H_NET_V) and assisted (H_NET_AI) GCCs keep their own
    # columns. With both on, the assisted GCC sets the utility target.
    if do_assisted_ht_calc:
        pt.update(
            **get_GCC_with_partial_pockets(
                T_col=pt[ProblemTableLabel.T],
                h_net=pt[ProblemTableLabel.H_NET],
                h_net_np=pt[ProblemTableLabel.H_NET_NP],
                dt_cut=assisted_ht_dt_cut,
                dt_cut_min=assisted_ht_dt_cut_min,
            )
        )
        actual_h_net = pt[ProblemTableLabel.H_NET_AI]
    else:
        pt.update(
            **get_GGC_pockets(
                T_col=pt[ProblemTableLabel.T],
                h_net=pt[ProblemTableLabel.H_NET],
                h_net_np=pt[ProblemTableLabel.H_NET_NP],
            )
        )
        pt.update(
            T_col=pt[ProblemTableLabel.T],
            updates={
                ProblemTableLabel.H_NET_AI: np.asarray(
                    pt[ProblemTableLabel.H_NET_NP], dtype=float
                )
            },
        )

    pt.update(
        **get_GCC_needing_utility(
            T_col=pt[ProblemTableLabel.T],
            h_net=actual_h_net,
        )
    )
    pt.update(
        **get_seperated_gcc_heat_load_profiles(
            T_col=pt[ProblemTableLabel.T],
            H_net=pt[ProblemTableLabel.H_NET_A],
            is_process_stream=is_process_stream,
        )
    )
    return pt


def get_GCC_without_pockets(
    pt: ProblemTable,
    col_H_NP: str | ProblemTableLabel = ProblemTableLabel.H_NET_NP,
    col_H: str | ProblemTableLabel = ProblemTableLabel.H_NET,
) -> ProblemTable:
    """Flatten GCC pockets by inserting breakpoints so the profile becomes monotonic."""
    pt[col_H_NP] = pt[col_H]

    hot_pinch_loc, cold_pinch_loc, valid = pt.pinch_idx(col_H)
    if not valid:
        return pt

    # Remove any possible pocket segments between the pinches
    if hot_pinch_loc + 1 < cold_pinch_loc:
        for j in range(hot_pinch_loc + 1, cold_pinch_loc):
            pt.loc[j, col_H_NP] = 0

    # Remove pocket segments above the Pinch
    pt, hot_pinch_loc, cold_pinch_loc = _remove_pockets_on_one_side_of_the_pinch(
        pt, col_H_NP, col_H, hot_pinch_loc, cold_pinch_loc, True
    )

    # Remove pocket segments below the Pinch
    pt, hot_pinch_loc, cold_pinch_loc = _remove_pockets_on_one_side_of_the_pinch(
        pt, col_H_NP, col_H, hot_pinch_loc, cold_pinch_loc, False
    )
    return pt


def get_GCC_with_partial_pockets(
    T_col: np.ndarray,
    h_net: np.ndarray,
    h_net_np: np.ndarray,
    dt_cut: float = 10,
    dt_cut_min: float = 0,
) -> ProblemTableUpdateKwargs:
    """Return GCC updates for the assisted profile after partially cutting pockets."""
    dt_cut = max(float(dt_cut), float(dt_cut_min))

    T_col = np.asarray(T_col, dtype=float)
    h_net = np.asarray(h_net, dtype=float)
    h_net_np = np.asarray(h_net_np, dtype=float)
    h_net_pk = _normalise_pocket_profile(np.subtract(h_net, h_net_np))
    pocket_pt = ProblemTable(
        {
            ProblemTableLabel.T: T_col,
            ProblemTableLabel.H_NET: h_net,
            ProblemTableLabel.H_NET_NP: h_net_np,
            ProblemTableLabel.H_NET_PK: h_net_pk,
            ProblemTableLabel.H_NET_AI: h_net - h_net_pk,
        }
    )
    if np.nansum(pocket_pt[ProblemTableLabel.H_NET_PK]) <= tol * len(pocket_pt):
        return _assisted_gcc_updates(pocket_pt)

    pockets = []
    scan_idx = 0
    while (run := _next_positive_run(h_net_pk, start_idx=scan_idx)) is not None:
        run_start, scan_idx = run
        if run_start > 0 and scan_idx < len(h_net_pk):
            rows = slice(run_start - 1, scan_idx + 1)
            left = _pockets_left_by_cut(T_col[rows], h_net_pk[rows], dt_cut)
            pockets.append((T_col[run_start - 1], T_col[scan_idx], left))

    # What is left of a pocket starts at the depth it is cut at.
    pocket_pt.insert_temperature_interval(
        [end for *_, left in pockets for t_hi, t_lo, _ in left for end in (t_hi, t_lo)]
    )
    t_vals = pocket_pt[ProblemTableLabel.T]
    h_pockets = pocket_pt[ProblemTableLabel.H_NET_PK]
    for t_upper, t_lower, left in pockets:
        depths = h_pockets.copy()
        h_pockets[(t_vals < t_upper) & (t_vals > t_lower)] = 0.0
        for t_hi, t_lo, cut in left:
            inside = (t_vals < t_hi - tol) & (t_vals > t_lo + tol)
            h_pockets[inside] = depths[inside] - cut

    pocket_pt[ProblemTableLabel.H_NET_PK] = _normalise_pocket_profile(
        pocket_pt[ProblemTableLabel.H_NET_PK]
    )
    pocket_pt[ProblemTableLabel.H_NET_AI] = (
        pocket_pt[ProblemTableLabel.H_NET] - pocket_pt[ProblemTableLabel.H_NET_PK]
    )
    return _assisted_gcc_updates(pocket_pt)


def get_GCC_with_vertical_heat_transfer(
    T_col: np.ndarray,
    h_cold: np.ndarray,
    h_hot: np.ndarray,
    h_net: np.ndarray,
) -> ProblemTableUpdateKwargs:
    """Return the extreme GCC with vertical heat transfer on the composite curves."""
    h_cold = np.asarray(h_cold)
    h_hot = np.asarray(h_hot)
    h_net = np.asarray(h_net)

    hcc_max = h_hot[0]
    base = np.where(h_cold > hcc_max, h_cold - hcc_max, 0.0)

    cu_tar = h_net[-1]
    # A hot composite that only rounds below the cold utility target is not
    # below it: with no recovery its top equals the target, and the exact
    # comparison sent the top row to the wrong branch (review finding 14). The
    # floor scales with the duties, so a sub-watt load stays a load.
    below = (h_hot < cu_tar) & ~np.isclose(
        h_hot, cu_tar, rtol=1e-9, atol=heat_resolution(h_hot, h_cold, h_net)
    )
    h_net_v = np.where(
        below,
        cu_tar - h_hot,
        base,
    )
    return {"T_col": T_col, "updates": {ProblemTableLabel.H_NET_V: h_net_v}}


def get_GCC_needing_utility(
    T_col: np.ndarray,
    h_net: np.ndarray,
) -> ProblemTableUpdateKwargs:
    """Return the actual GCC."""
    return {"T_col": T_col, "updates": {ProblemTableLabel.H_NET_A: h_net}}


def get_GGC_pockets(
    T_col: np.ndarray,
    h_net: np.ndarray,
    h_net_np: np.ndarray,
) -> ProblemTableUpdateKwargs:
    """Store GCC pocket contribution.

    This is the difference between the real and pocket-free GCC profiles.
    """
    h_net_pk = _normalise_pocket_profile(np.subtract(h_net, h_net_np))
    return {
        "T_col": np.asarray(T_col, dtype=float),
        "updates": {ProblemTableLabel.H_NET_PK: h_net_pk},
    }


def get_seperated_gcc_heat_load_profiles(
    T_col: np.ndarray,
    H_net: np.ndarray,
    rcp_net: np.ndarray = None,
    is_process_stream: bool = True,
) -> ProblemTableUpdateKwargs:
    """Determine the net required heating or cooling profile from the GCC."""
    # Calculate ΔH differences
    dh_diff = delta_with_zero_at_start(H_net)

    # Determine whether each row corresponds to a hot-side or cold-side enthalpy change
    if is_process_stream:
        is_hot = dh_diff <= 0
        is_cold = ~is_hot
    else:
        is_cold = dh_diff <= 0
        is_hot = ~is_cold

    # Compute cumulative enthalpy change
    hot_profile = np.cumsum(-dh_diff * is_hot)
    cold_profile = np.cumsum(-dh_diff * is_cold)

    # Handle RCP (HTR x CP)
    if not is_process_stream:
        rcp_hot = rcp_net * is_hot
        rcp_cold = rcp_net * is_cold

    # Normalize hot profile to start at x=0 and cold profile to end at x=0
    if is_process_stream:
        hot_profile *= -1
        hut_max = -cold_profile[-1]
        cold_profile = cold_profile + hut_max
    else:
        cold_profile *= -1
        hut_max = -hot_profile[-1]
        hot_profile = hot_profile + hut_max

    updates = (
        {
            ProblemTableLabel.H_NET_HOT: hot_profile,
            ProblemTableLabel.H_NET_COLD: cold_profile,
        }
        if is_process_stream
        else {
            ProblemTableLabel.H_HOT_UT: hot_profile,
            ProblemTableLabel.H_COLD_UT: cold_profile,
            ProblemTableLabel.RCP_HOT_UT: rcp_hot,
            ProblemTableLabel.RCP_COLD_UT: rcp_cold,
        }
    )
    return {"T_col": T_col, "updates": updates}


################################################################################
# Helper functions
################################################################################


def _remove_pockets_on_one_side_of_the_pinch(
    pt: ProblemTable,
    col_H_NP: str | ProblemTableLabel = ProblemTableLabel.H_NET_NP,
    col_H: str | ProblemTableLabel = ProblemTableLabel.H_NET,
    hot_pinch_loc: int = None,
    cold_pinch_loc: int = None,
    is_above_pinch: bool = True,
) -> tuple[ProblemTable, int, int]:
    """Iteratively eliminate pockets above or below the pinch."""

    # Settings for removing pocket segments for above/below the pinch
    if is_above_pinch:
        i = 0
        pinch_loc = hot_pinch_loc
        sgn = 1
    else:
        i = len(pt) - 1
        pinch_loc = cold_pinch_loc
        sgn = -1

    T_vals, H_vals, H_NP_vals = pt[ProblemTableLabel.T], pt[col_H], pt[col_H_NP]
    # Pocket depths compare with the problem's heat-flow resolution, so a
    # small problem's pockets are not mistaken for rounding noise.
    resolution = heat_resolution(H_vals)

    if H_vals[i] < resolution:
        # No heating or cooling required
        return pt, hot_pinch_loc, cold_pinch_loc

    for _ in range(i, pinch_loc, sgn):
        di = sgn
        n_int_added = 0
        if H_vals[i] < H_vals[i + sgn] - resolution:
            i_0 = i
            i = _pocket_exit_index(H_vals, i, pinch_loc, sgn, resolution)

            if i != pinch_loc:
                T0 = linear_interpolation(
                    H_vals[i_0], H_vals[i], H_vals[i + sgn], T_vals[i], T_vals[i + sgn]
                )
                n_int_added = pt.insert_temperature_interval(T0)

            if n_int_added > 0:
                T_vals, H_vals, H_NP_vals = (
                    pt[ProblemTableLabel.T],
                    pt[col_H],
                    pt[col_H_NP],
                )
                if is_above_pinch:
                    hot_pinch_loc += n_int_added
                    cold_pinch_loc += n_int_added
                    pinch_loc += n_int_added
                else:
                    i_0 += n_int_added

            # Flatten every pocket row, the exit row and the inserted exit
            # row. The exit temperature is inserted rounded, so the inserted
            # row's interpolated H is only close to the pocket level.
            j_rng = (
                range(i_0 + 1, i + 1 + n_int_added) if is_above_pinch else range(i, i_0)
            )
            for j in j_rng:
                H_NP_vals[j] = H_vals[i_0]

            di = n_int_added * sgn

        i += di
        if (pinch_loc - i) * sgn <= 0:
            break

    return pt, hot_pinch_loc, cold_pinch_loc


def _pocket_exit_index(
    H_vals: np.ndarray,
    i_0: int,
    pinch_loc: int,
    sgn: int,
    resolution: float = tol,
) -> int:
    """Return index where a pocket terminates when marching in direction ``sgn``."""
    if sgn > 0:
        for i in range(i_0 + 1, pinch_loc + 1):
            if H_vals[i_0] >= H_vals[i] + resolution:
                return i - 1
        return pinch_loc
    else:
        for i in range(i_0 - 1, pinch_loc - 1, -1):
            if H_vals[i_0] >= H_vals[i] + resolution:
                return i + 1
        return pinch_loc


def _assisted_gcc_updates(pocket_pt: ProblemTable) -> ProblemTableUpdateKwargs:
    """Return aligned assisted GCC updates from a local pocket ProblemTable."""
    return {
        "T_col": pocket_pt[ProblemTableLabel.T],
        "updates": {
            ProblemTableLabel.H_NET_PK: pocket_pt[ProblemTableLabel.H_NET_PK],
            ProblemTableLabel.H_NET_AI: pocket_pt[ProblemTableLabel.H_NET_AI],
        },
    }


def _normalise_pocket_profile(h_pockets: np.ndarray) -> np.ndarray:
    """Clamp a pocket profile to non-negative values and zero near-tolerance noise."""
    h_pockets = np.clip(np.asarray(h_pockets, dtype=float), 0.0, None)
    h_pockets[np.abs(h_pockets) <= tol] = 0.0
    return h_pockets


def _next_positive_run(
    h_pockets: np.ndarray,
    start_idx: int = 0,
) -> tuple[int, int] | None:
    """Return ``(start, stop)`` for the next contiguous positive pocket run."""
    positive_idx = np.flatnonzero(h_pockets[start_idx:] > tol)
    if positive_idx.size == 0:
        return None

    run_start = start_idx + int(positive_idx[0])
    non_positive_idx = np.flatnonzero(h_pockets[run_start:] <= tol)
    run_stop = (
        run_start + int(non_positive_idx[0])
        if non_positive_idx.size > 0
        else h_pockets.size
    )
    return run_start, run_stop


def _pockets_left_by_cut(
    t_vals: np.ndarray, h_pockets: np.ndarray, dt_cut: float
) -> list[tuple[float, float, float]]:
    """What a cut at ``dt_cut`` leaves of one pocket, as (upper temperature,
    lower temperature, depth of the cut) pieces.

    The rows run from the pocket's upper to its lower end, both at the depth it
    starts from. It is opened to the depth at which it is ``dt_cut`` wide, or
    whole where its tip is wider. Where a dip parts it, each side of the dip is
    a pocket of its own.
    """
    filled = np.minimum(
        np.maximum.accumulate(h_pockets), np.maximum.accumulate(h_pockets[::-1])[::-1]
    )
    dips = h_pockets[filled - h_pockets > tol]
    deepest = dips.min() if dips.size else h_pockets.max()
    cut = _depth_of_width(t_vals, h_pockets, deepest, dt_cut)
    if cut < deepest:
        ends = _pocket_ends(t_vals, h_pockets, cut, beyond=False)
        return [(*ends, cut)]

    pieces = []
    deeper = h_pockets > deepest + tol
    starts = np.flatnonzero(deeper[1:] & ~deeper[:-1])
    stops = np.flatnonzero(deeper[:-1] & ~deeper[1:]) + 1
    for start, stop in zip(starts, stops, strict=True):
        t_part = t_vals[start : stop + 1].copy()
        h_part = h_pockets[start : stop + 1].copy()
        t_part[[0, -1]] = _pocket_ends(t_part, h_part, deepest, beyond=True)
        h_part[[0, -1]] = deepest
        pieces += _pockets_left_by_cut(t_part, h_part, dt_cut)
    return pieces


def _depth_of_width(
    t_vals: np.ndarray, h_pockets: np.ndarray, deepest: float, dt_cut: float
) -> float:
    """The greatest depth, up to ``deepest``, at which a pocket is still
    ``dt_cut`` wide: its sides are straight between the depths of its rows."""
    levels = np.unique(h_pockets[h_pockets <= deepest])
    for shallow, deep in zip(levels[:-1], levels[1:]):
        upper, lower = _pocket_ends(t_vals, h_pockets, shallow, beyond=True)
        wide = upper - lower
        if wide < dt_cut:
            return float(shallow)
        upper, lower = _pocket_ends(t_vals, h_pockets, deep, beyond=False)
        narrow = upper - lower
        if narrow < dt_cut:
            return float(shallow + (deep - shallow) * (wide - dt_cut) / (wide - narrow))
    return float(deepest)


def _pocket_ends(
    t_vals: np.ndarray, h_pockets: np.ndarray, depth: float, *, beyond: bool
) -> tuple[float, float]:
    """The temperatures at which a pocket reaches ``depth`` from above and from
    below; past a flat stretch at that depth when ``beyond``."""
    ends = []
    for t, h in ((t_vals, h_pockets), (t_vals[::-1], h_pockets[::-1])):
        k = int(np.argmax(h > depth if beyond else h >= depth))
        ends.append(
            float(np.interp(depth, h[k - 1 : k + 1], t[k - 1 : k + 1]) if k else t[0])
        )
    return ends[0], ends[1]
