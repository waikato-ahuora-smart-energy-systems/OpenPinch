"""Target multiple utilities over a heating or cooling profile from the pinch."""

from __future__ import annotations

import warnings
from typing import Tuple

import numpy as np

from ...domain.configuration import Configuration, tol

# Kept here too: the input preparation and the heat pump prices read it.
from ...domain.emission_accounting import (
    ACCOUNTED_EMISSION_FACTOR as ACCOUNTED_EMISSION_FACTOR,
)
from ...domain.emission_accounting import accounted_emission_factor
from ...domain.enums import ProblemTableLabel, TargetType
from ...domain.problem_table import ProblemTable
from ...domain.stream import Stream
from ...domain.stream_collection import StreamCollection
from ...domain.value import Value
from ..settlement import Demand, Main, least_cost
from .cascade import get_utility_heat_cascade
from .grand_composite import get_seperated_gcc_heat_load_profiles

__all__ = ["target_utilities_for_load_profiles", "get_utility_targets"]

################################################################################
# Public API
################################################################################


def get_utility_targets(
    pt: ProblemTable,
    pt_real: ProblemTable = None,
    hot_utilities: StreamCollection = None,
    cold_utilities: StreamCollection = None,
    is_direct_integration: bool = True,
    idx: int | None = None,
    by_price: bool = True,
    carbon_price: float = 0.0,
    net_profile: np.ndarray | None = None,
) -> Tuple[ProblemTable, ProblemTable, StreamCollection, StreamCollection]:
    """Target utility usage and compute GCC variants for a zone.

    Parameters
    ----------
    pt, pt_real:
        Shifted and real problem tables used for constructing composite curves.
    hot_utilities, cold_utilities:
        Candidate utility collections that will be targeted across temperature
        intervals.
    is_direct_integration:
        When ``True`` (default) the function assumes the zone represents a
        process area and applies additional targeting logic appropriate for that
        context.
    by_price, carbon_price:
        Take the cheapest utility first, its carbon priced in at
        ``carbon_price`` ($/t), or go by temperature alone.

    Returns
    -------
    tuple
        Updated ``(pt, pt_real, hot_utilities, cold_utilities)`` collections with
        derived profiles embedded.
    """

    # Target multiple utility use
    if is_direct_integration:
        hot_utilities, cold_utilities = target_utilities_for_load_profiles(
            hot_utilities=hot_utilities,
            cold_utilities=cold_utilities,
            T_vals=pt[ProblemTableLabel.T],
            H_net_cold=pt[ProblemTableLabel.H_NET_COLD],
            H_net_hot=pt[ProblemTableLabel.H_NET_HOT],
            pinch_idx=pt.pinch_idx(ProblemTableLabel.H_NET_A),
            is_real_temperatures=False,
            idx=idx,
            by_price=by_price,
            carbon_price=carbon_price,
        )
        hot_required = abs(float(pt[ProblemTableLabel.H_NET_COLD][0]))
        cold_required = abs(float(pt[ProblemTableLabel.H_NET_HOT][-1]))
        if net_profile is not None:
            # Takes the pocket loop's heat off the levels (R4.7).
            hot_required, cold_required = _net_assisted_utilities(
                pt[ProblemTableLabel.T],
                np.asarray(net_profile, dtype=float),
                hot_utilities,
                cold_utilities,
                idx=idx,
                by_price=by_price,
                carbon_price=carbon_price,
            )
        _warn_on_unmet_utility_demand(
            hot_required=hot_required,
            cold_required=cold_required,
            hot_utilities=hot_utilities,
            cold_utilities=cold_utilities,
            idx=idx,
            scale=_process_duty_scale(pt),
        )

    pt.update(
        **get_utility_heat_cascade(
            T_int_vals=pt[ProblemTableLabel.T],
            hot_utilities=hot_utilities,
            cold_utilities=cold_utilities,
            is_shifted=True,
            period_idx=idx,
        )
    )
    pt.update(
        **get_seperated_gcc_heat_load_profiles(
            T_col=pt[ProblemTableLabel.T],
            H_net=pt[ProblemTableLabel.H_NET_UT],
            rcp_net=pt[ProblemTableLabel.RCP_UT_NET],
            is_process_stream=False,
        )
    )
    if isinstance(pt_real, ProblemTable):
        pt_real.update(
            **get_utility_heat_cascade(
                T_int_vals=pt_real[ProblemTableLabel.T],
                hot_utilities=hot_utilities,
                cold_utilities=cold_utilities,
                is_shifted=False,
                period_idx=idx,
            )
        )
        pt_real.update(
            **get_seperated_gcc_heat_load_profiles(
                T_col=pt_real[ProblemTableLabel.T],
                H_net=pt_real[ProblemTableLabel.H_NET_UT],
                rcp_net=pt_real[ProblemTableLabel.RCP_UT_NET],
                is_process_stream=False,
            )
        )
    return pt, pt_real, hot_utilities, cold_utilities


################################################################################
# Helper functions
################################################################################


def target_utilities_for_load_profiles(
    *,
    hot_utilities: StreamCollection,
    cold_utilities: StreamCollection,
    T_vals: np.ndarray,
    H_net_cold: np.ndarray,
    H_net_hot: np.ndarray,
    pinch_idx: Tuple[int, int],
    is_real_temperatures: bool = False,
    idx: int | None = None,
    by_price: bool = True,
    carbon_price: float = 0.0,
) -> Tuple[StreamCollection, StreamCollection]:
    """Targets multiple utilities for precomputed hot- and cold-side load
    profiles, the cheapest first (``by_price``, its carbon at
    ``carbon_price`` in $/t priced in, then by temperature), or by
    temperature alone."""
    hot_duties, cold_duties = _calculate_utility_duties_for_load_profiles(
        hot_utilities=hot_utilities,
        cold_utilities=cold_utilities,
        T_vals=T_vals,
        H_net_cold=H_net_cold,
        H_net_hot=H_net_hot,
        pinch_idx=pinch_idx,
        is_real_temperatures=is_real_temperatures,
        idx=idx,
        by_price=by_price,
        carbon_price=carbon_price,
    )
    hot_utilities = _apply_utility_duties(hot_utilities, hot_duties, idx=idx)
    cold_utilities = _apply_utility_duties(cold_utilities, cold_duties, idx=idx)
    return hot_utilities, cold_utilities


# Unmet utility demand (kW) below this is rounding, not a shortfall.
_UNMET_DEMAND_ABS_TOL = 1e-3

_DEFAULT_UTILITY_FLAG = "_is_default_utility"


def mark_default_utility(stream) -> None:
    """Flag ``stream`` as a default HU/CU added during input preparation."""
    setattr(stream, _DEFAULT_UTILITY_FLAG, True)


def is_default_utility(stream) -> bool:
    """Return whether ``stream`` is a default HU/CU (a backup utility)."""
    return bool(getattr(stream, _DEFAULT_UTILITY_FLAG, False))


_OUTSIDE_AIR_FLAG = "_is_outside_air"


def mark_outside_air(stream) -> None:
    """Flag the hot ``stream`` as the outside air a heat pump draws on."""
    setattr(stream, _OUTSIDE_AIR_FLAG, True)


def _outside_air_duty(zone, idx: int) -> float:
    """The outside air (kW) among the hot streams of ``zone`` in a period."""
    return sum(
        _duty(stream, idx)
        for stream in (zone.hot_streams if zone is not None else ())
        if stream.is_active and getattr(stream, _OUTSIDE_AIR_FLAG, False)
    )


_INTEGRATION_TARGETS = frozenset(
    {TargetType.DI.value, TargetType.SA.value, TargetType.II.value}
)


def warn_on_default_utility_duty(targets, *, zones=None) -> None:
    """Warn once for each heat integration target of ``targets`` and side
    whose default utility carries duty beside a given utility of that side:
    it is a backup at ``COSTING_UTILITY_PRICE`` the user did not ask for. For
    finished targets, not for the trials of a search.

    ``zones`` holds the targets' zones by address. The outside air a heat pump
    draws on is a hot stream of its zone, and what the machine leaves of it
    lands on the default cold utility though nothing has to cool it: only the
    duty above that zone's air in that period counts."""
    for target in targets:
        if getattr(target, "type", None) not in _INTEGRATION_TARGETS:
            continue
        idx = target.period_idx or 0
        where = _where(target)
        air = _outside_air_duty((zones or {}).get(target.scope), idx)
        for side in ("hot", "cold"):
            utilities = list(getattr(target, f"{side}_utilities"))
            given = [u for u in utilities if not is_default_utility(u)]
            carrying = [
                u
                for u in utilities
                if is_default_utility(u) and _duty(u, idx) > _UNMET_DEMAND_ABS_TOL
            ]
            if not given or not carrying:
                continue
            reasons = "; ".join(_why_not_more(u, idx, given) for u in given)
            for utility in carrying:
                duty = _duty(utility, idx)
                if side == "cold":
                    duty, air = max(duty - air, 0.0), max(air - duty, 0.0)
                if duty <= _UNMET_DEMAND_ABS_TOL:
                    continue
                besides = " besides outside air" if duty < _duty(utility, idx) else ""
                warnings.warn(
                    f"{where}: the default {side} utility {utility.name} carries "
                    f"{duty:.6g} kW{besides} at {_price_at(utility, idx):g} "
                    f"$/MWh that no given {side} utility serves ({reasons}).",
                    UserWarning,
                    stacklevel=3,
                )


def _where(target) -> str:
    several = len(target.config.problem.period_ids) > 1
    period = f", period {target.period_id}" if several else ""
    return f"{target.scope}, {target.type}{period}"


# The column of a target's table with the surplus heat its cold utilities take,
# and the utility temperatures it is on: shifted, or a site's own.
_HEAT_ON_OFFER = {
    TargetType.DI.value: (ProblemTableLabel.H_NET_HOT, "shifted_"),
    TargetType.II.value: (ProblemTableLabel.H_HOT, ""),
}


def warn_on_cooling_water_without_duty(targets) -> None:
    """Warn once for each Direct or Total Site target whose cooling water (or air)
    takes no heat because it returns hotter than any heat on offer, while a
    dearer given utility takes heat the water would at a lower return.

    A cooling utility returns at its given temperature (the user, 2026-12-27),
    so 0.5 K on it can move a whole duty to chilled water. For finished
    targets, not for the trials of a search."""
    for target in targets:
        if getattr(target, "type", None) not in _HEAT_ON_OFFER:
            continue
        label, scale = _HEAT_ON_OFFER[target.type]
        rows = np.asarray(target.pt[ProblemTableLabel.T], dtype=float)
        surplus = np.asarray(target.pt[label], dtype=float)
        surplus = np.abs(surplus - surplus[0])
        idx = target.period_idx or 0
        carbon_price = target.config.costing.carbon_price
        given = [u for u in target.cold_utilities if not is_default_utility(u)]
        price = {id(u): _price_at(u, idx, carbon_price) for u in given}
        for water in given:
            if idx not in (getattr(water, AMBIENT_ORDER, None) or {}):
                continue
            dearer = [
                u
                for u in given
                if price[id(u)] > price[id(water)]
                and _duty(u, idx) > _UNMET_DEMAND_ABS_TOL
            ]
            if not dearer or _duty(water, idx) > _UNMET_DEMAND_ABS_TOL:
                continue
            # The heat on offer above the water's return and supply.
            at_return, at_supply = (
                float(np.interp(ends[idx], rows[::-1], surplus[::-1]))
                for ends in (
                    getattr(water, f"{scale}maximum_temperature"),
                    getattr(water, f"{scale}minimum_temperature"),
                )
            )
            # What the other coolers take of it does not go to a dearer one.
            to_dearer = sum(_duty(u, idx) for u in dearer)
            to_others = sum(_duty(u, idx) for u in target.cold_utilities) - to_dearer
            missed = min(at_supply - to_others, to_dearer, _limit(water, idx))
            if at_return > _UNMET_DEMAND_ABS_TOL or missed <= _UNMET_DEMAND_ABS_TOL:
                continue
            others = ", ".join(f"{u.name} at {price[id(u)]:g} $/MWh" for u in dearer)
            warnings.warn(
                f"{_where(target)}: {water.name} at {price[id(water)]:g} $/MWh takes "
                f"no heat, as no heat on offer reaches its return temperature, "
                f"{float(water.maximum_temperature[idx]):g} C, by its approach. "
                f"{missed:.6g} kW that it would take at a lower one goes to {others}.",
                UserWarning,
                stacklevel=3,
            )


def _why_not_more(utility, idx: int, given) -> str:
    """Why a utility of the ``given`` ones serves no more than it does."""

    def at_limit(u) -> bool:
        return _duty(u, idx) >= _limit(u, idx) - _UNMET_DEMAND_ABS_TOL

    if at_limit(utility):
        limit = _limit(utility, idx)
        return f"{utility.name} is at its maximum_heat_flow, {limit:.6g} kW"
    if idx in getattr(utility, CHILLER, ()) and any(map(at_limit, given)):
        return (
            f"{utility.name} is refrigeration at {_price_at(utility, idx):g} $/MWh, "
            "which does not take over from a cooler at its limit in a target "
            "(a network design may)"
        )
    return f"{utility.name}'s temperatures do not fit the rest of the demand"


def _process_duty_scale(pt: ProblemTable) -> float:
    """Largest hot or cold composite duty of the table, in kW (0 if absent)."""
    scale = 0.0
    for label in (ProblemTableLabel.H_HOT, ProblemTableLabel.H_COLD):
        if label.value in pt.columns:
            values = np.abs(np.asarray(pt[label], dtype=float))
            if values.size and np.isfinite(values).any():
                scale = max(scale, float(np.nanmax(values)))
    return scale


def _warn_on_unmet_utility_demand(
    *,
    hot_required: float,
    cold_required: float,
    hot_utilities: StreamCollection,
    cold_utilities: StreamCollection,
    idx: int | None,
    scale: float = 0.0,
) -> None:
    """Warn when the assigned utility duty misses the target, either way.

    Duties above the target would be a fault of the assignment.
    A shortfall means the utilities given cannot meet the demand, for example
    because of ``maximum_heat_flow`` caps or a fixed segmented profile. The
    reported utility totals and costs then understate the target. ``scale``
    is the size of the problem (kW): a residue far below it, left by the
    cascade arithmetic, is not a shortfall.
    """
    for label, required, utilities in (
        ("hot", hot_required, hot_utilities),
        ("cold", cold_required, cold_utilities),
    ):
        assigned = sum(
            float(StreamCollection._value_at_idx(utility.heat_flow, idx))
            for utility in utilities
        )
        shortfall = required - assigned
        # Ignore numerical residue: below 1 W, or a millionth of the target or
        # of the problem's duty.
        residue = max(tol, _UNMET_DEMAND_ABS_TOL, 1e-6 * max(required, float(scale)))
        if shortfall < -residue:
            warnings.warn(
                f"The {label} utilities carry {assigned:.6g} against a {label} "
                f"utility target of {required:.6g}, {-shortfall:.6g} above it, so "
                "the utility cost is overstated. Please report the case.",
                UserWarning,
                stacklevel=2,
            )
        if shortfall > residue:
            warnings.warn(
                f"The {label} utilities meet {assigned:.6g} of the {required:.6g} "
                f"{label} utility target; {shortfall:.6g} is unmet. Add a "
                f"{label} utility or raise its maximum_heat_flow.",
                UserWarning,
                stacklevel=2,
            )


def _calculate_utility_duties_for_load_profiles(
    *,
    hot_utilities: StreamCollection,
    cold_utilities: StreamCollection,
    T_vals: np.ndarray,
    H_net_cold: np.ndarray,
    H_net_hot: np.ndarray,
    pinch_idx: Tuple[int, int],
    is_real_temperatures: bool = False,
    idx: int | None = None,
    by_price: bool = True,
    carbon_price: float = 0.0,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Calculate duties without mutating reusable candidate utility streams."""
    hot_duties = (0.0,) * len(hot_utilities)
    cold_duties = (0.0,) * len(cold_utilities)
    if abs(H_net_cold[0]) > tol:
        if len(hot_utilities) == 0:
            raise ValueError(
                "Hot utility targeting failed. No hot utilities provided but "
                "heat load profile indicates utility use is required."
            )
        hot_duties = _calculate_assigned_utility_duties(
            T_vals=T_vals,
            H_vals=np.abs(H_net_cold),
            u_ls=hot_utilities,
            pinch_row=pinch_idx[0],
            is_hot_ut=True,
            is_real_temperatures=is_real_temperatures,
            idx=idx,
            by_price=by_price,
            carbon_price=carbon_price,
        )
    if abs(H_net_hot[-1]) > tol:
        if len(cold_utilities) == 0:
            raise ValueError(
                "Cold utility targeting failed. No cold utilities provided but "
                "heat load profile indicates utility use is required."
            )
        cold_duties = _calculate_assigned_utility_duties(
            T_vals=T_vals,
            H_vals=np.abs(H_net_hot),
            u_ls=cold_utilities,
            pinch_row=pinch_idx[1],
            is_hot_ut=False,
            is_real_temperatures=is_real_temperatures,
            idx=idx,
            by_price=by_price,
            carbon_price=carbon_price,
        )
    return hot_duties, cold_duties


def _apply_utility_duties(
    utilities: StreamCollection,
    duties: tuple[float, ...],
    *,
    idx: int | None,
) -> StreamCollection:
    """Replace the selected-period duty of every utility."""
    for utility, duty in zip(utilities, duties, strict=True):
        assigned_duty = float(duty) if duty > tol else 0.0
        if utility.has_segments:
            utility._set_segmented_total_heat_flow_at_idx(assigned_duty, idx=idx)
        else:
            utility.set_value_attr_at_idx(
                attr_name="heat_flow",
                value=assigned_duty,
                idx=idx,
            )
    return utilities


def _calculate_assigned_utility_duties(
    T_vals: np.ndarray,
    H_vals: np.ndarray,
    u_ls: StreamCollection,
    pinch_row: int,
    is_hot_ut: bool,
    is_real_temperatures: bool,
    idx: int | None,
    by_price: bool = True,
    carbon_price: float = 0.0,
    limits: tuple[float, ...] | None = None,
) -> tuple[float, ...]:
    """Return ordered utility duties using the canonical targeting algorithm,
    each within its ``limits`` (kW): by default its ``maximum_heat_flow``, and
    for a chiller beside a limited cooler what no cooler could take if none
    had a limit. A cooler at its limit leaves the rest to the other coolers
    and the default CU (the user, 2026-12-27)."""
    if limits is None:
        limits = tuple(_limit(u, idx) for u in u_ls)
        chillers = [(idx or 0) in getattr(u, CHILLER, ()) for u in u_ls]
        coolers = [
            np.inf if not chiller else limit
            for limit, chiller in zip(limits, chillers, strict=True)
        ]
        if not is_hot_ut and any(chillers) and tuple(coolers) != limits:
            needed = _calculate_assigned_utility_duties(
                T_vals=T_vals,
                H_vals=H_vals,
                u_ls=u_ls,
                pinch_row=pinch_row,
                is_hot_ut=is_hot_ut,
                is_real_temperatures=is_real_temperatures,
                idx=idx,
                by_price=by_price,
                carbon_price=carbon_price,
                limits=tuple(coolers),
            )
            limits = tuple(
                duty if chiller else limit
                for limit, chiller, duty in zip(limits, chillers, needed, strict=True)
            )
    utilities = tuple(u_ls)
    levels, pieces, T_segment, H_demand = _demand_curve(
        utilities, T_vals, H_vals, pinch_row, is_hot_ut, is_real_temperatures, idx
    )
    segment_limit = H_demand[0] if is_hot_ut else H_demand[-1]
    duties = [0.0] * len(utilities)
    # By temperature alone (DIRECT_UTILITY_ORDER "temperature"), every
    # utility ranks at one price.
    prices = [_price_at(u, idx, carbon_price) if by_price else 0.0 for u in utilities]
    indices = _serving_order(utilities, levels, prices, is_hot_ut)
    Q_assigned = 0.0
    # The demand no utility serves yet, interval by interval: a utility
    # taken out of temperature order (by price) serves the intervals within
    # its reach nearest its level first, which no colder hot (hotter cold)
    # utility could, so a capped one leaves the rest to them (Codex review
    # of #818). In temperature order this is the earlier scalar reduction.
    H_residual = H_demand
    for utility_index in indices:
        Q_ut_max = _maximise_utility_duty(
            T_segment,
            H_residual,
            pieces[utility_index],
            is_hot_ut,
            0.0,
        )
        Q_ut_max = min(Q_ut_max, limits[utility_index])
        if Q_ut_max > tol:
            duties[utility_index] = float(Q_ut_max)
            Q_assigned += Q_ut_max
            H_residual = _served(
                T_segment, H_residual, pieces[utility_index], Q_ut_max, is_hot_ut
            )

        if abs(segment_limit - Q_assigned) < tol:
            break

    if by_price:
        given = [
            _given_on_the_pinch_side(T_segment, each, is_hot_ut, 1.0) for each in pieces
        ]
        costs = _ranked_costs(utilities, prices, indices)
        return _cheaper_where_one_slopes(duties, given, H_demand, costs, limits)
    return tuple(duties)


def _demand_curve(
    utilities,
    T_vals: np.ndarray,
    H_vals: np.ndarray,
    pinch_row: int,
    is_hot_ut: bool,
    is_real_temperatures: bool,
    idx: int | None,
):
    """The levels and pieces of ``utilities``, and the temperatures and the
    cumulative demand (kW) from the pinch of the side they serve."""
    # Assisted heat transfer can keep a pocket below the pinch whose heating
    # demand still needs hot utility. Extend the hot segment to the last row of
    # the demand profile that has any, so the utility balance closes. Without
    # such a pocket the profile is flat there and nothing changes; a residue
    # below 1 W (or a millionth of the profile) is rounding, not demand.
    # The same holds for a pocket above the pinch whose surplus still needs
    # cold utility: the cold segment starts at the first row of the surplus
    # profile that has any (review finding 13).
    threshold = max(_UNMET_DEMAND_ABS_TOL, 1e-6 * float(np.max(H_vals, initial=0.0)))
    if is_hot_ut:
        loaded = np.flatnonzero(H_vals > threshold)
        if loaded.size:
            pinch_row = min(max(pinch_row, int(loaded[-1]) + 1), len(H_vals) - 1)
    else:
        loaded = np.flatnonzero(H_vals > threshold)
        if loaded.size:
            pinch_row = max(min(pinch_row, int(loaded[0]) - 1), 0)
    if is_hot_ut:
        T_segment = T_vals[: pinch_row + 1]
        H_segment = H_vals[: pinch_row + 1]
    else:
        T_segment = T_vals[pinch_row:]
        H_segment = H_vals[pinch_row:]

    if (
        T_segment.ndim != 1
        or H_segment.ndim != 1
        or len(T_segment) != len(H_segment)
        or not np.isfinite(H_segment).all()
        or np.any(H_segment < -tol)
    ):
        raise ValueError(
            "Error in utility targeting. Please report the data that produced "
            "this error."
        )

    levels = []
    for u in utilities:
        if is_real_temperatures:
            t_lo, t_hi = u.minimum_temperature, u.maximum_temperature
        else:
            t_lo, t_hi = u.shifted_minimum_temperature, u.shifted_maximum_temperature
        if is_hot_ut:
            levels.append((float(t_hi[idx]), float(t_lo[idx])))
        else:
            levels.append((float(t_lo[idx]), float(t_hi[idx])))
    pieces = [
        _pieces(utility, idx, is_real_temperatures, default=level)
        for utility, level in zip(utilities, levels, strict=True)
    ]
    # Every utility's ends on the grid, the curve straight between rows, so
    # a level inside an interval serves only the demand beyond it (a frozen
    # residual's grid omits them; Codex review of #818).
    ends = [end for each in pieces for piece in each for end in piece[:2]]
    return levels, pieces, *_refined(T_segment, H_segment, ends)


def _serving_order(utilities, levels, prices, is_hot_ut: bool) -> list[int]:
    """The order the fill serves ``utilities`` in."""
    # The cheapest utility first, at this period's price (the user's answer 3
    # of 2026-12-17, as network design's price placement); at one price, the
    # least valuable first: the coldest hot utility and the hottest cold
    # utility, by shifted level in this period. The collection's own order
    # compares whole multi-period values and can differ from this.
    # A default HU/CU added during input preparation is a backup for what the
    # given utilities cannot supply (for example because of maximum_heat_flow
    # caps), so it always goes last. A user utility named HU/CU is not one.
    collection_order = (
        range(len(utilities) - 1, -1, -1) if is_hot_ut else range(len(utilities))
    )
    return sorted(
        collection_order,
        key=lambda i: (
            is_default_utility(utilities[i]),
            prices[i],
            *(
                (levels[i][0], levels[i][1])
                if is_hot_ut
                else (-levels[i][0], -levels[i][1])
            ),
        ),
    )


def process_demand(
    direct_target, utilities, idx: int | None, *, is_hot: bool
) -> Demand:
    """What ``utilities`` may each give of the demand a process has left on one
    side, on the curve its Direct target serves."""
    pt = direct_target.pt
    label = ProblemTableLabel.H_NET_COLD if is_hot else ProblemTableLabel.H_NET_HOT
    _levels, pieces, temperatures, demand = _demand_curve(
        utilities,
        pt[ProblemTableLabel.T],
        np.abs(pt[label]),
        pt.pinch_idx(ProblemTableLabel.H_NET_A)[0 if is_hot else 1],
        is_hot,
        False,
        idx,
    )
    given = [
        _given_on_the_pinch_side(temperatures, each, is_hot, 1.0) for each in pieces
    ]
    return Demand(np.array(given), demand, float(np.max(demand, initial=0.0)))


def site_mains(
    utilities,
    idx: int | None,
    carbon_price: float,
    *,
    is_hot: bool,
    default_beyond: float = 0.0,
) -> list[Main]:
    """``utilities`` as the mains of a site, at their own temperatures, their
    costs in the order the fill serves them in.

    A default utility comes last, so that it is not bought in place of a given
    one, however dear. More is spent on the given ones to spare it only with
    ``default_beyond`` (``_ranked_costs``)."""
    levels, prices = [], []
    for u in utilities:
        ends = (float(u.maximum_temperature[idx]), float(u.minimum_temperature[idx]))
        levels.append(ends if is_hot else ends[::-1])
        prices.append(_price_at(u, idx, carbon_price))
    order = _serving_order(utilities, levels, prices, is_hot)
    costs = _ranked_costs(utilities, prices, order, default_beyond=default_beyond)
    last = max(costs) + 1e-7 * max(1.0, *map(abs, prices))
    return [
        Main(
            [
                (max(ends), min(ends), share)
                for *ends, share in _pieces(u, idx, True, default=level)
            ],
            float(last if is_default_utility(u) else cost),
            _limit(u, idx),
            is_default_utility(u),
        )
        for u, level, cost in zip(utilities, levels, costs, strict=True)
    ]


# What a process's own target adds to the price of a default utility, in times
# the largest price: it takes one only for what no given utility can serve.
DEFAULT_BEYOND = 100.0


def _ranked_costs(
    utilities, prices, order, *, default_beyond: float = DEFAULT_BEYOND
) -> np.ndarray:
    """``prices`` as a programme is to weigh them: a default utility dearer by
    ``default_beyond`` times the largest, and at one price the first in
    ``order`` the cheapest, by a hair."""
    largest = max(1.0, *map(abs, prices))
    costs = np.array(prices, dtype=float)
    for rank, i in enumerate(order):
        costs[i] += 1e-7 * largest * rank
        if is_default_utility(utilities[i]):
            costs[i] += default_beyond * largest
    return costs


def _cheaper_where_one_slopes(duties, given, demand, costs, limits):
    """``duties``, or those of least cost where they cost less or serve more.

    Serving the cheapest utility first costs the least unless one that slopes
    is held somewhere along its range (``given``, the share of each utility's
    heat on the pinch side of each temperature, is neither none nor all of it
    where no demand is left): it then uses up driving force that a dearer
    utility needs.
    """
    given, served = np.asarray(given), np.asarray(duties)
    total = float(demand.max())
    slight = 1e-6 * max(total, 1.0)
    free = ~(given[:, demand <= slight] > 1e-9).any(axis=1)
    held = (demand > slight) & (demand - served @ given <= slight)
    along = given[free][:, held]
    if not ((along > 1e-9) & (along < 1.0 - 1e-9)).any():
        return tuple(duties)
    best = least_cost([Demand(given, demand, total)], costs, limits)
    if best is None:
        return tuple(duties)
    largest = float(np.abs(costs).max())
    spent = costs @ served + 10.0 * largest * max(total - served.sum(), 0.0)
    return tuple(best) if costs @ best < spent - slight * largest else tuple(duties)


def _limit(utility, idx: int | None) -> float:
    """``utility``'s ``maximum_heat_flow`` (kW) in the period, infinite where
    it has none."""
    if utility.maximum_heat_flow is None:
        return np.inf
    limit = float(StreamCollection._value_at_idx(utility._maximum_heat_flow, idx))
    return limit if np.isfinite(limit) else np.inf


def _refined(T_segment, H_segment, temperatures):
    """``T_segment`` (descending) with each of ``temperatures`` strictly
    inside it inserted, and ``H_segment`` read straight between rows."""
    T = np.asarray(T_segment, dtype=float)
    H = np.asarray(H_segment, dtype=float)
    if T.size < 2:
        return T, H
    low, high = float(T.min()), float(T.max())
    inside = [
        float(t)
        for t in temperatures
        if low + tol < float(t) < high - tol and not np.any(np.abs(T - float(t)) <= tol)
    ]
    if not inside:
        return T, H
    refined = np.unique(np.concatenate([T, np.asarray(inside)]))[::-1]
    # np.interp needs ascending abscissae; the rows are kept as they were.
    heat = np.interp(refined, T[::-1], H[::-1])
    return refined, heat


def _pieces(utility, idx, is_real_temperatures, *, default):
    """``utility``'s heat profile as (end, end, share of duty) pieces: each
    segment of a segmented utility at its own share in the period (as
    ``_apply_utility_duties`` keeps them), else one piece over ``default``.
    """
    if not utility.has_segments:
        return ((default[0], default[1], 1.0),)
    period = 0 if idx is None else idx
    segments = utility.segments
    duties = [float(StreamCollection._value_at_idx(s.heat_flow, idx)) for s in segments]
    total = sum(duties)
    if total > tol:
        shares = [duty / total for duty in duties]
    else:
        cached = utility._segment_targeting_fractions.get(period)
        shares = list(cached) if cached else [1.0 / len(segments)] * len(segments)
    pieces = []
    for segment, share in zip(segments, shares, strict=True):
        if is_real_temperatures:
            ends = (segment.minimum_temperature, segment.maximum_temperature)
        else:
            ends = (
                segment.shifted_minimum_temperature,
                segment.shifted_maximum_temperature,
            )
        low, high = (float(StreamCollection._value_at_idx(t, idx)) for t in ends)
        pieces.append((low, high, share))
    return tuple(pieces)


def _served(
    T_segment: np.ndarray,
    H_segment: np.ndarray,
    pieces,
    duty: float,
    is_hot_ut: bool,
) -> np.ndarray:
    """The cumulative demand left once a utility serves ``duty``.

    ``pieces`` are the utility's (end, end, share) pieces (``_pieces``). Each
    gives its share of the heat (a cold utility takes it) evenly along its
    range, an isothermal one at its level; what an interval does not need
    passes on towards the pinch, as heat cascades: down for a hot utility,
    up for a cold one. So a sensible or segmented utility serves the
    intervals along its whole profile, not only those nearest its supply
    (Codex review of #818).

    ``H_segment`` is cumulative from the pinch: for the hot side it falls
    to the pinch at its last row, for the cold side it rises from the pinch
    at its first.
    """
    T = np.asarray(T_segment, dtype=float)
    H = np.asarray(H_segment, dtype=float)
    if H.size < 2:
        return H
    upper, lower = T[:-1], T[1:]
    given = np.zeros(len(upper))
    beyond = 0.0
    for first, second, share in pieces:
        low, high = min(first, second), max(first, second)
        part = float(duty) * float(share)
        span = high - low
        if span > tol:
            overlap = np.clip(np.minimum(upper, high) - np.maximum(lower, low), 0, None)
            given += overlap * (part / span)
            # The part of the range beyond the segment enters at its far end.
            beyond += (
                max(high - max(low, upper[0]), 0.0)
                if is_hot_ut
                else max(min(high, lower[-1]) - low, 0.0)
            ) * (part / span)
            continue
        # An isothermal piece gives its heat where it sits, or at the far end
        # of the segment when it lies beyond it.
        inside = np.flatnonzero(
            (lower < high) & (high <= upper)
            if is_hot_ut
            else (lower <= low) & (low < upper)
        )
        if inside.size:
            given[inside[0]] += part
        else:
            beyond += part
    if is_hot_ut:
        demand = H[:-1] - H[1:]
        order = range(len(demand))
    else:
        demand = H[1:] - H[:-1]
        order = range(len(demand) - 1, -1, -1)
    demand = np.maximum(demand, 0.0)
    carry = float(beyond)
    for k in order:
        available = carry + float(given[k])
        take = min(available, float(demand[k]))
        demand[k] -= take
        carry = available - take
    if is_hot_ut:
        return H[-1] + np.concatenate([np.cumsum(demand[::-1])[::-1], [0.0]])
    return H[0] + np.concatenate([[0.0], np.cumsum(demand)])


def _net_assisted_utilities(
    T_vals: np.ndarray,
    net_profile: np.ndarray,
    hot_utilities: StreamCollection,
    cold_utilities: StreamCollection,
    *,
    idx: int | None,
    by_price: bool,
    carbon_price: float = 0.0,
) -> tuple[float, float]:
    """Charge only the net utility of assisted heat transfer.

    The utilities are assigned on the assisted grand composite curve, so
    they also carry the pocket heat the transfer moves; that heat is taken
    to run in a loop of its own (the user's answer of 2026-12-21, finding 11
    of the 2026-12-16 review). Each side's duty beyond its target without
    assisted transfer (``net_profile``, that grand composite curve) is taken
    off the levels that carry more than they do without it, in proportion
    to what each carries more, so the levels serve the net. Returns the hot
    and cold targets the duties now meet.
    """
    hot_duties, cold_duties, hot_target, cold_target = net_assisted_duties(
        T_vals,
        net_profile,
        hot_utilities,
        cold_utilities,
        tuple(
            float(StreamCollection._value_at_idx(u.heat_flow, idx))
            for u in hot_utilities
        ),
        tuple(
            float(StreamCollection._value_at_idx(u.heat_flow, idx))
            for u in cold_utilities
        ),
        idx=idx,
        by_price=by_price,
        carbon_price=carbon_price,
    )
    _apply_utility_duties(hot_utilities, hot_duties, idx=idx)
    _apply_utility_duties(cold_utilities, cold_duties, idx=idx)
    return hot_target, cold_target


def net_assisted_duties(
    T_vals: np.ndarray,
    net_profile: np.ndarray,
    hot_utilities: StreamCollection,
    cold_utilities: StreamCollection,
    hot_duties: tuple[float, ...],
    cold_duties: tuple[float, ...],
    *,
    idx: int | None,
    by_price: bool = True,
    carbon_price: float = 0.0,
) -> tuple[tuple[float, ...], tuple[float, ...], float, float]:
    """``hot_duties`` and ``cold_duties`` netted as ``_net_assisted_utilities``
    nets them, without touching the streams, and the targets they meet."""
    table = ProblemTable({ProblemTableLabel.T: T_vals})
    table[ProblemTableLabel.H_NET] = net_profile
    profiles = get_seperated_gcc_heat_load_profiles(T_col=T_vals, H_net=net_profile)
    separated = profiles["updates"]
    plain_cold = np.asarray(separated[ProblemTableLabel.H_NET_COLD], dtype=float)
    plain_hot = np.asarray(separated[ProblemTableLabel.H_NET_HOT], dtype=float)
    plain_hot_duties, plain_cold_duties = _calculate_utility_duties_for_load_profiles(
        hot_utilities=hot_utilities,
        cold_utilities=cold_utilities,
        T_vals=T_vals,
        H_net_cold=plain_cold,
        H_net_hot=plain_hot,
        pinch_idx=table.pinch_idx(ProblemTableLabel.H_NET),
        idx=idx,
        by_price=by_price,
        carbon_price=carbon_price,
    )
    hot_target = abs(float(plain_cold[0]))
    cold_target = abs(float(plain_hot[-1]))

    def netted(duties, plain, target):
        excess = sum(duties) - target
        more = [max(duty - base, 0.0) for duty, base in zip(duties, plain, strict=True)]
        if excess <= tol or sum(more) <= tol:
            return tuple(duties)
        share = min(excess / sum(more), 1.0)
        return tuple(duty - share * extra for duty, extra in zip(duties, more))

    return (
        netted(hot_duties, plain_hot_duties, hot_target),
        netted(cold_duties, plain_cold_duties, cold_target),
        hot_target,
        cold_target,
    )


def _price_at(utility, idx: int | None, carbon_price: float = 0.0) -> float:
    """``utility``'s price ($/MWh) in one period with its carbon priced in,
    as ``compute_utility_cost`` charges it; a utility with none ranks as
    free, so temperature alone orders it. A segmented utility with no duty
    yet has none of its own: it ranks at its segments' prices, each at the
    share of the duty it would carry."""
    price = getattr(utility, "_price", None)
    if price is None:
        return 0.0
    price = float(StreamCollection._value_at_idx(price, idx))
    if utility.has_segments and _duty(utility, idx or 0) <= tol:
        shares = [share for *_ends, share in _pieces(utility, idx, True, default=None)]
        price = sum(
            share * _price_at(segment, idx)
            for share, segment in zip(shares, utility.segments, strict=True)
        )
    return price + float(carbon_price) * accounted_emission_factor(utility, idx or 0)


def _maximise_utility_duty(
    T_segment: np.ndarray,
    H_segment: np.ndarray,
    pieces,
    is_hot_ut: bool,
    Q_assigned: float,
) -> float:
    """Determine remaining heat duty within temperature and assignment limits.

    ``pieces`` are the utility's (end, end, share) pieces (``_pieces``), a
    plain utility being one piece. At each temperature the utility can give
    (take up) on the pinch side no more than the demand there, so its duty is
    at most that demand over the share of its heat it gives there.
    """
    if T_segment.size < 2:
        return 0.0

    ends = [end for piece in pieces for end in piece[:2]]
    if is_hot_ut:
        Ts, Tt = max(ends), min(ends)
        current_T = T_segment[1:]
        previous_T = T_segment[:-1]
        current_H = H_segment[1:]
        adjacent_H = H_segment[:-1]
        dt_tar = Tt - current_T
        dt_sup = Ts - previous_T
    else:
        Ts, Tt = min(ends), max(ends)
        current_T = T_segment[:-1]
        next_T = T_segment[1:]
        current_H = H_segment[:-1]
        adjacent_H = H_segment[1:]
        dt_tar = current_T - Tt
        dt_sup = next_T - Ts
    Q_pot = adjacent_H - Q_assigned

    valid_mask = (adjacent_H != current_H) & (dt_sup >= -tol) & (Q_pot > tol)
    if not np.any(valid_mask):
        return 0.0

    # Within tol, as dt_sup is: a level a rounding past its step serves it.
    if dt_tar[valid_mask].max() < -tol:
        return 0.0

    span = abs(Tt - Ts)
    given = _given_on_the_pinch_side(current_T, pieces, is_hot_ut, span)
    limited = valid_mask & (given > tol)
    limits = (current_H - Q_assigned)[limited] / given[limited] * span
    return min(Q_pot[valid_mask].max(), limits.min(initial=np.inf))


def _given_on_the_pinch_side(
    temperatures: np.ndarray, pieces, is_hot_ut: bool, span: float
) -> np.ndarray:
    """The share of a utility's heat its ``pieces`` give on the pinch side of
    each temperature, times ``span``: for one piece over ``span``, the
    temperature difference to its pinch end."""
    given = np.zeros(len(temperatures))
    for first, second, share in pieces:
        low, high = min(first, second), max(first, second)
        reach = temperatures - low if is_hot_ut else high - temperatures
        if high - low > tol:
            given += np.clip(reach, 0.0, high - low) * (share * (span / (high - low)))
        else:
            given += np.where(reach > tol, share * span, 0.0)
    return given


def compute_utility_cost(
    *utilities, period_idx: int, carbon_price: float = 0.0
) -> float:
    """Total cost ($/h) of the given utility collections in one period,
    each utility's carbon (``carbon_price`` in $/t times its emission factor
    in kg/kWh, so $/MWh, on its duty) priced in.

    A utility with no cost data (``utility_cost`` is ``None``) adds nothing,
    in every targeting method.
    """
    cost = 0.0
    for collection in utilities:
        for utility in collection:
            if utility.utility_cost is None:
                continue
            cost += float(utility.utility_cost[period_idx])
            if carbon_price:
                cost += _carbon_cost(utility, period_idx, carbon_price)
    return cost


def compute_utility_emissions(
    *utilities, period_idx: int, annual_op_time: float
) -> Value:
    """The CO2 (t/y) the given utility collections emit in one period, run
    over ``annual_op_time`` hours: each utility's duty at the factor it is
    accounted at (``accounted_emission_factor``)."""
    kg_per_hour = 0.0
    for collection in utilities:
        for utility in collection:
            factor = accounted_emission_factor(utility, period_idx)
            if factor == 0.0:
                continue
            kg_per_hour += factor * _duty(utility, period_idx)
    return Value(kg_per_hour * float(annual_op_time) / 1000.0, "t/y")


def _duty(utility, period_idx: int) -> float:
    """``utility``'s duty (kW) in one period."""
    duties = np.atleast_1d(np.asarray(utility.heat_flow.to("kW").value, float))
    return float(duties[min(period_idx, duties.size - 1)])


# The cold utility whose price is the ambient (cooling) price holds that
# price by period index here: the utility rejection pricing takes as
# rejecting heat to ambient.
AMBIENT_SINK = "_ambient_sink"

# Each given cooler that can reject heat to ambient holds its place in price
# order by period index here: heat that a machine rejects goes to the first
# with room under its limit. A machine can reject more than the case's own need,
# which the sink is taken by, so those without a limit have a place too.
AMBIENT_ORDER = "_ambient_order"

# Refrigeration holds here the indices of the periods it is priced as such in.
CHILLER = "_chiller"

# A steam main priced at what its turbine's power leaves of it holds the price
# and emission factor of the turbine's inlet steam by period index here.
TURBINE_INLET = "_turbine_inlet"


def turbine_inlet(utility, period_idx: int) -> tuple[float, float] | None:
    """The price ($/MWh) and emission factor (kg CO2/kWh) of the steam that
    enters the turbine whose power is taken off ``utility``'s price in one
    period, or ``None`` where none is (``TURBINE_INLET``)."""
    return getattr(utility, TURBINE_INLET, {}).get(period_idx)


def ambient_sink(cold_utilities, period_idx: int):
    """The utility of ``cold_utilities`` that rejection pricing took as
    rejecting heat to ambient in period ``period_idx``; ``None`` when none is
    marked. The one place that says which utility the ambient cooler is."""
    for utility in cold_utilities or ():
        if period_idx in (getattr(utility, AMBIENT_SINK, None) or {}):
            return utility
    return None


def with_ambient_sink(cold_utilities, config: Configuration, period_idx: int):
    """``cold_utilities`` as they are where one is the ``ambient_sink``; else,
    in a case that gives only steam or hot water mains, a copy with a default
    ``CU`` from ``ENV_TEMPERATURE`` at ``COSTING_UTILITY_PRICE`` that is.
    Utilities that rejection pricing never saw stay as they are too."""
    if ambient_sink(cold_utilities, period_idx) is not None or not all(
        hasattr(utility, AMBIENT_SINK) for utility in cold_utilities
    ):
        return cold_utilities
    return _with_default_cooler(cold_utilities, config, period_idx)


def move_overflow_to_default_cooler(
    cold_utilities, config: Configuration, period_idx: int
):
    """``cold_utilities`` with what the ``ambient_sink`` carries above its
    ``maximum_heat_flow`` on a default ``CU`` at ``COSTING_UTILITY_PRICE``,
    that duty (kW) and that cooler: theirs, unless it is priced as
    refrigeration, or else a new one. As they are, 0 and ``None``, where the
    sink keeps to its limit."""
    sink = ambient_sink(cold_utilities, period_idx)
    limit = np.inf if sink is None else _limit(sink, period_idx)
    if not np.isfinite(limit):
        return cold_utilities, 0.0, None
    over = _duty(sink, period_idx) - limit
    if over <= max(_UNMET_DEMAND_ABS_TOL, 1e-6 * limit):
        return cold_utilities, 0.0, None
    if _plain_default(cold_utilities, config, period_idx) is None:
        cold_utilities = _with_default_cooler(cold_utilities, config, period_idx)
    default = _plain_default(cold_utilities, config, period_idx)
    moved = {sink.name: -over, default.name: over}
    _apply_utility_duties(
        cold_utilities,
        tuple(_duty(u, period_idx) + moved.get(u.name, 0.0) for u in cold_utilities),
        idx=period_idx,
    )
    return cold_utilities, over, default


def _plain_default(utilities, config: Configuration, period_idx: int):
    """The default utility of ``utilities`` that costs ``COSTING_UTILITY_PRICE``
    in the period, or ``None``: rejection pricing may have priced it as
    refrigeration."""
    price = float(config.costing.utility_price)
    for utility in filter(is_default_utility, utilities):
        if np.isclose(_price_at(utility, period_idx), price):
            return utility
    return None


def _with_default_cooler(cold_utilities, config: Configuration, period_idx: int):
    """A copy of ``cold_utilities`` with a default ``CU`` from
    ``ENV_TEMPERATURE`` at ``COSTING_UTILITY_PRICE``."""
    names = {utility.name for utility in cold_utilities}
    start = float(config.environment.temperature)
    price = float(config.costing.utility_price)
    cooler = Stream(
        name=next(
            name
            for name in ("CU", *(f"CU_{n}" for n in range(1, len(names) + 1)))
            if name not in names
        ),
        supply_temperature=Value(start, "degC"),
        target_temperature=Value(start + float(config.thermal.dt_phase_change), "degC"),
        heat_flow=Value(0.0, "kW"),
        delta_t_contribution=Value(float(config.thermal.dt_cont), "delta_degC"),
        heat_transfer_coefficient=Value(float(config.thermal.htc), "kW/m^2/delta_degC"),
        price=Value(price, "$/MW/h"),
        is_process_stream=False,
        emission_factor=float(config.costing.utility_emission_factor),
    )
    mark_default_utility(cooler)
    setattr(cooler, AMBIENT_SINK, {period_idx: price})
    completed = cold_utilities.copy(deep=True)
    completed.add(cooler)
    return completed


def ambient_cooling(cold_utilities, period_idx: int) -> tuple[float, float] | None:
    """The price ($/MWh, before carbon) and emission factor (kg/kWh) of the
    heat ``cold_utilities`` reject to ambient in period ``period_idx``: those
    of the ``ambient_sink``; ``None`` when none is marked."""
    sink = ambient_sink(cold_utilities, period_idx)
    if sink is None:
        return None
    return (
        float(getattr(sink, AMBIENT_SINK)[period_idx]),
        accounted_emission_factor(sink, period_idx),
    )


def book_on_ambient_sink(cold_utilities, duty: float, *, period_idx: int) -> None:
    """Add ``duty`` (kW) of rejected heat to the ambient coolers, whatever
    their temperatures, so their prices and emission factors count it: to
    each as far as it has room, in price order (``AMBIENT_ORDER``), and what
    is beyond all their limits to the ``ambient_sink``."""
    booked = {id(utility): _duty(utility, period_idx) for utility in cold_utilities}
    left = float(duty)
    coolers = {
        order[period_idx]: utility
        for utility in cold_utilities
        if period_idx in (order := getattr(utility, AMBIENT_ORDER, None) or {})
    }
    for _, utility in sorted(coolers.items()):
        room = max(_limit(utility, period_idx) - booked[id(utility)], 0.0)
        booked[id(utility)] += min(room, left)
        left -= min(room, left)
    booked[id(ambient_sink(cold_utilities, period_idx))] += left
    _apply_utility_duties(cold_utilities, tuple(booked.values()), idx=period_idx)


def _default_beyond_limits(cold_utilities, period_idx: int) -> bool:
    """Whether the ``ambient_sink`` is a default utility that carries heat with
    the case's other ambient coolers at their limits."""
    sink = ambient_sink(cold_utilities, period_idx)
    if sink is None or not is_default_utility(sink):
        return False
    others = [
        utility
        for utility in cold_utilities
        if utility is not sink
        and period_idx in (getattr(utility, AMBIENT_ORDER, None) or {})
    ]
    return (
        bool(others)
        and _duty(sink, period_idx) > _UNMET_DEMAND_ABS_TOL
        and all(
            _duty(u, period_idx) >= _limit(u, period_idx) - _UNMET_DEMAND_ABS_TOL
            for u in others
        )
    )


def charge_rejected_heat(
    cold_utilities,
    duty: float,
    config: Configuration,
    *,
    period_idx: int,
    machine: str,
    remedy: str,
):
    """``cold_utilities`` with ``duty`` (kW) that ``machine`` rejects to ambient
    booked on the ambient coolers, and what they cannot take within their
    ``maximum_heat_flow`` on the default ``CU``, with a warning."""
    if duty > 0.0:
        book_on_ambient_sink(cold_utilities, duty, period_idx=period_idx)
    cold_utilities, overflow, default = move_overflow_to_default_cooler(
        cold_utilities, config, period_idx
    )
    if default is None and _default_beyond_limits(cold_utilities, period_idx):
        # The process needed that cooler before the machine.
        default = ambient_sink(cold_utilities, period_idx)
        overflow = _duty(default, period_idx)
    if default is not None:
        warnings.warn(
            f"The case's ambient coolers are at their maximum_heat_flow, so "
            f"{overflow:.6g} kW of the cooling left with {machine} is charged to the "
            f"default cold utility {default.name} at COSTING_UTILITY_PRICE "
            f"({config.costing.utility_price:g} $/MWh); raise a limit or {remedy}.",
            UserWarning,
            stacklevel=4,
        )
    return cold_utilities


def _carbon_cost(utility, period_idx: int, carbon_price: float) -> float:
    """The carbon cost ($/h) of ``utility``'s duty in one period."""
    factor = accounted_emission_factor(utility, period_idx)
    if factor == 0.0:
        return 0.0
    return float(carbon_price) * factor * _duty(utility, period_idx) / 1000.0


def retarget_residual_utilities(
    *,
    T_vals: np.ndarray,
    residual_net: np.ndarray,
    hot_profile: np.ndarray,
    cold_profile: np.ndarray,
    hot_utilities,
    cold_utilities,
    is_real_temperatures: bool,
    period_idx: int,
    by_price: bool = True,
    carbon_price: float = 0.0,
):
    """Reassign the utilities' duties to a residual heating and cooling profile.

    Used after a heat pump target, and by the residual utility case built
    from one: every utility starts at zero duty and is targeted against the
    residual profiles, split at the residual net profile's pinch.
    """
    _apply_utility_duties(hot_utilities, (0.0,) * len(hot_utilities), idx=period_idx)
    _apply_utility_duties(cold_utilities, (0.0,) * len(cold_utilities), idx=period_idx)
    pinch_idx = ProblemTable(
        {ProblemTableLabel.T: T_vals, ProblemTableLabel.H_NET: residual_net}
    ).pinch_idx(ProblemTableLabel.H_NET)
    hot_utilities, cold_utilities = target_utilities_for_load_profiles(
        hot_utilities=hot_utilities,
        cold_utilities=cold_utilities,
        T_vals=T_vals,
        H_net_cold=hot_profile,
        H_net_hot=cold_profile,
        pinch_idx=pinch_idx,
        is_real_temperatures=is_real_temperatures,
        idx=period_idx,
        by_price=by_price,
        carbon_price=carbon_price,
    )
    # The utilities must take all that the residual leaves (V-06).
    cooling = abs(float(cold_profile[-1]))
    _book_unserved_cooling(cold_utilities, cooling, period_idx=period_idx)
    _warn_on_unmet_utility_demand(
        hot_required=abs(float(hot_profile[0])),
        cold_required=cooling,
        hot_utilities=hot_utilities,
        cold_utilities=cold_utilities,
        idx=period_idx,
    )
    return hot_utilities, cold_utilities


def _book_unserved_cooling(cold_utilities, required: float, *, period_idx: int) -> None:
    """Book the part of ``required`` (kW) that no cold utility took on the
    ``ambient_sink``, with a warning; without a sink it stays unmet."""
    unserved = required - sum(_duty(u, period_idx) for u in cold_utilities)
    sink = ambient_sink(cold_utilities, period_idx)
    if sink is None or unserved <= max(_UNMET_DEMAND_ABS_TOL, 1e-6 * required):
        return
    book_on_ambient_sink(cold_utilities, unserved, period_idx=period_idx)
    warnings.warn(
        f"{unserved:.6g} kW of the {required:.6g} kW of cooling left is out of "
        "reach of the cold utilities (by temperature or maximum_heat_flow); it "
        f"is charged to {sink.name}, which rejects heat to ambient, or first to a "
        "cheaper cooler with room under its limit. Give a "
        "colder cold utility, or one with a smaller temperature rise.",
        UserWarning,
        stacklevel=2,
    )
