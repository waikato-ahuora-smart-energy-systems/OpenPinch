"""Direct heat integration entry point for process and unit-level targeting."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from ...domain.configuration import duty_tolerance, heat_resolution, tol
from ...domain.enums import GraphType, ProblemTableLabel, StreamType, TargetType
from ...domain.problem_table import ProblemTable
from ...domain.stream import Stream
from ...domain.stream_collection import StreamCollection
from ...domain.targets import DirectIntegrationTarget
from ...domain.value import Value
from ...domain.zone import Zone
from ..numerics import delta_vals, get_period_index
from .area_cost import (
    get_area_targets,
    get_balanced_CC,
    get_capital_cost_targets,
    get_min_number_hx,
)
from .cascade import (
    _insert_temperature_interval_into_pt_at_constant_h,
    create_problem_table_with_t_int,
    get_heat_recovery_target_from_pt,
    get_process_heat_cascade,
    set_zonal_targets,
)
from .grand_composite import (
    get_additional_GCCs,
    get_seperated_gcc_heat_load_profiles,
)
from .utilities import (
    _calculate_utility_duties_for_load_profiles,
    compute_utility_cost,
    compute_utility_emissions,
    get_utility_targets,
    net_assisted_duties,
    rejected_heat_charges,
)

__all__ = [
    "PreparedDirectIntegrationProfile",
    "PreparedUtilityLoadProfile",
    "compute_direct_integration_targets",
    "prepare_direct_integration_profile",
    "prepare_utility_load_profile",
]


@dataclass(frozen=True)
class PreparedDirectIntegrationProfile:
    """Process-only direct target state copied for candidate utility replay."""

    pt: ProblemTable
    pt_real: ProblemTable
    zonal_targets: dict
    hot_pinch: float | None
    cold_pinch: float | None


@dataclass(frozen=True)
class PreparedUtilityLoadProfile:
    """Completed utility-independent load profile for repeated targeting."""

    pt: ProblemTable
    hot_utility_target: float
    cold_utility_target: float
    # The zone's, which its utilities' approaches are scaled by.
    dt_cont_multiplier: float
    # With assisted heat transfer, the column of the curve without it, which
    # the duties are netted against; None without.
    net_column: ProblemTableLabel | None = None


################################################################################
# Public API
################################################################################


def compute_direct_integration_targets(
    zone: Zone,
    args: dict | None = None,
    *,
    prepared_profile: PreparedDirectIntegrationProfile | None = None,
) -> DirectIntegrationTarget:
    """Populate a ``Zone`` with detailed direct heat integration pinch targets.

    The function aggregates Problem Table calculations, multi-utility targeting,
    pinch temperature detection, and graph preparation.  Results are cached on
    the provided ``zone`` and used later by site and regional aggregation routines.
    """
    idx, sid = get_period_index(period_ids=zone.period_ids, args=args)
    if prepared_profile is None:
        profile = _build_direct_integration_profile(
            zone,
            idx=idx,
            temperature_streams=zone.all_streams,
            insert_constant_heat_intervals=True,
        )
        pt = profile.pt
        pt_real = profile.pt_real
    else:
        profile = prepared_profile
        pt = deepcopy(profile.pt)
        pt_real = deepcopy(profile.pt_real)
    zonal_targets = dict(profile.zonal_targets)
    hot_pinch = profile.hot_pinch
    cold_pinch = profile.cold_pinch
    if prepared_profile is not None:
        _insert_utility_temperature_intervals(
            pt,
            zone.hot_utilities + zone.cold_utilities,
            is_shifted=True,
            period_idx=idx,
        )
        _insert_utility_temperature_intervals(
            pt_real,
            zone.hot_utilities + zone.cold_utilities,
            is_shifted=False,
            period_idx=idx,
        )
        _insert_temperature_interval_into_pt_at_constant_h(pt)
        _insert_temperature_interval_into_pt_at_constant_h(pt_real)

    direct = zone.config.direct
    calculate_area_cost = bool((args or {}).get("_calculate_area_cost", False))
    pt = get_additional_GCCs(
        pt,
        do_vert_cc_calc=direct.vertical_gcc_enabled,
        do_assisted_ht_calc=direct.assisted_ht_enabled,
        assisted_ht_dt_cut=direct.assisted_ht_dt,
    )

    get_utility_targets(
        pt=pt,
        pt_real=pt_real,
        hot_utilities=zone.hot_utilities,
        cold_utilities=zone.cold_utilities,
        is_direct_integration=True,
        idx=idx,
        by_price=direct.utility_order == "price",
        carbon_price=zone.config.costing.carbon_price,
        # With assisted heat transfer only the net utility is charged, that of
        # the pocket-free curve its pockets were cut from (the user's answer of
        # 2026-12-21, R4.7), with the vertical curve on as well.
        net_profile=(
            pt[ProblemTableLabel.H_NET_NP] if direct.assisted_ht_enabled else None
        ),
    )
    zone.net_hot_streams, zone.net_cold_streams = (
        _create_net_hot_and_cold_stream_collections_for_site_analysis(
            T_vals=pt[ProblemTableLabel.T],
            H_vals=pt[ProblemTableLabel.H_NET_A],
            hot_utilities=zone.hot_utilities,
            cold_utilities=zone.cold_utilities,
            idx=idx,
        )
    )
    if should_update_balanced_composite_curves(direct, calculate_area_cost):
        pt.update(
            **get_balanced_CC(
                T_col=pt[ProblemTableLabel.T],
                H_hot=pt[ProblemTableLabel.H_HOT],
                H_cold=pt[ProblemTableLabel.H_COLD],
                H_hot_ut=pt[ProblemTableLabel.H_HOT_UT],
                H_cold_ut=pt[ProblemTableLabel.H_COLD_UT],
            )
        )
        pt_real.update(
            **get_balanced_CC(
                T_col=pt_real[ProblemTableLabel.T],
                H_hot=pt_real[ProblemTableLabel.H_HOT],
                H_cold=pt_real[ProblemTableLabel.H_COLD],
                H_hot_ut=pt_real[ProblemTableLabel.H_HOT_UT],
                H_cold_ut=pt_real[ProblemTableLabel.H_COLD_UT],
                dT_vals=pt_real[ProblemTableLabel.DELTA_T],
                RCP_hot=pt_real[ProblemTableLabel.RCP_HOT],
                RCP_cold=pt_real[ProblemTableLabel.RCP_COLD],
                RCP_hot_ut=pt_real[ProblemTableLabel.RCP_HOT_UT],
                RCP_cold_ut=pt_real[ProblemTableLabel.RCP_COLD_UT],
            )
        )
        area_data = build_area_cost_target_data(
            pt,
            pt_real,
            zone,
            idx,
            enabled=calculate_area_cost,
        )
    else:
        area_data = {}

    air_cost, air_emissions = rejected_heat_charges(zone, idx)
    target_data = (
        zonal_targets
        | {
            "zone_name": zone.name,
            "scope": zone.address,
            "zone_type": zone.type,
            "type": TargetType.DI.value,
            "parent_zone": zone.parent_zone,
            "config": zone.config,
            "pt": pt,
            "pt_real": pt_real,
            "graphs": _save_graph_data(pt, pt_real),
            "hot_utilities": zone.hot_utilities,
            "cold_utilities": zone.cold_utilities,
            "utility_cost": compute_utility_cost(
                zone.hot_utilities,
                zone.cold_utilities,
                period_idx=idx,
                carbon_price=zone.config.costing.carbon_price,
            )
            + air_cost,
            "utility_emissions": compute_utility_emissions(
                zone.hot_utilities,
                zone.cold_utilities,
                period_idx=idx,
                annual_op_time=zone.config.costing.annual_op_time,
            )
            + Value(air_emissions, "t/y"),
            "rejected_heat_cost": air_cost,
            "rejected_heat_emissions": air_emissions,
            "hot_pinch": hot_pinch,
            "cold_pinch": cold_pinch,
            "period_id": sid,
            "period_idx": idx,
        }
        | area_data
    )
    return DirectIntegrationTarget.model_validate(target_data)


def prepare_direct_integration_profile(
    zone: Zone,
    args: dict | None = None,
) -> PreparedDirectIntegrationProfile:
    """Prepare one utility-independent direct load profile for repeated replay."""
    idx, _sid = get_period_index(period_ids=zone.period_ids, args=args)
    process_streams = zone.hot_streams + zone.cold_streams
    return _build_direct_integration_profile(
        zone,
        idx=idx,
        temperature_streams=process_streams,
        insert_constant_heat_intervals=False,
    )


def prepare_utility_load_profile(
    zone: Zone,
    prepared_profile: PreparedDirectIntegrationProfile,
) -> PreparedUtilityLoadProfile:
    """Complete derived process load profiles once before candidate replay."""
    pt = deepcopy(prepared_profile.pt)
    _insert_temperature_interval_into_pt_at_constant_h(pt)
    direct = zone.config.direct
    get_additional_GCCs(
        pt,
        do_vert_cc_calc=direct.vertical_gcc_enabled,
        do_assisted_ht_calc=direct.assisted_ht_enabled,
        assisted_ht_dt_cut=direct.assisted_ht_dt,
    )
    return PreparedUtilityLoadProfile(
        pt=pt,
        hot_utility_target=float(prepared_profile.zonal_targets["hot_utility_target"]),
        cold_utility_target=float(
            prepared_profile.zonal_targets["cold_utility_target"]
        ),
        dt_cont_multiplier=zone.dt_cont_multiplier,
        net_column=(ProblemTableLabel.H_NET_NP if direct.assisted_ht_enabled else None),
    )


def _target_prepared_utility_load_profile_duties(
    prepared_profile: PreparedUtilityLoadProfile,
    *,
    hot_utilities: StreamCollection,
    cold_utilities: StreamCollection,
    period_idx: int | None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Calculate candidate duties from a cached profile without stream mutation."""
    pt = deepcopy(prepared_profile.pt)
    _insert_utility_temperature_intervals(
        pt,
        hot_utilities + cold_utilities,
        is_shifted=True,
        period_idx=period_idx,
    )
    pt.update(
        **get_seperated_gcc_heat_load_profiles(
            T_col=pt[ProblemTableLabel.T],
            H_net=pt[ProblemTableLabel.H_NET_A],
            is_process_stream=True,
        )
    )
    hot_pinch, cold_pinch, *_ = pt.pinch_idx(ProblemTableLabel.H_NET_A)
    hot_duties, cold_duties = _calculate_utility_duties_for_load_profiles(
        hot_utilities=hot_utilities,
        cold_utilities=cold_utilities,
        T_vals=pt[ProblemTableLabel.T],
        H_net_cold=pt[ProblemTableLabel.H_NET_COLD],
        H_net_hot=pt[ProblemTableLabel.H_NET_HOT],
        pinch_idx=(hot_pinch, cold_pinch),
        is_real_temperatures=False,
        idx=period_idx,
        # Placed levels serve by temperature.
        by_price=False,
    )
    if prepared_profile.net_column is None:
        return hot_duties, cold_duties
    # Netted as targeting nets assisted heat transfer (R4.7), so a candidate
    # replays as the returned case targets (Codex review of #818).
    hot_duties, cold_duties, _hot, _cold = net_assisted_duties(
        pt[ProblemTableLabel.T],
        np.asarray(pt[prepared_profile.net_column], dtype=float),
        hot_utilities,
        cold_utilities,
        hot_duties,
        cold_duties,
        idx=period_idx,
        by_price=False,
    )
    return hot_duties, cold_duties


def _build_direct_integration_profile(
    zone: Zone,
    *,
    idx: int | None,
    temperature_streams: StreamCollection,
    insert_constant_heat_intervals: bool,
) -> PreparedDirectIntegrationProfile:
    """Build process cascades on a caller-selected temperature grid."""
    pt = get_process_heat_cascade(
        hot_streams=zone.hot_streams,
        cold_streams=zone.cold_streams,
        all_streams=temperature_streams,
        is_shifted=True,
        period_idx=idx,
        insert_constant_heat_intervals=insert_constant_heat_intervals,
    )
    # The real-temperature cascade has two distinct jobs. The unshifted table
    # defines the thermodynamic heat-recovery limit, while the aligned table is
    # used for presentation and utility allocation.
    pt_real_limit = get_process_heat_cascade(
        hot_streams=zone.hot_streams,
        cold_streams=zone.cold_streams,
        all_streams=temperature_streams,
        is_shifted=False,
        period_idx=idx,
        insert_constant_heat_intervals=insert_constant_heat_intervals,
    )
    pt_real = get_process_heat_cascade(
        hot_streams=zone.hot_streams,
        cold_streams=zone.cold_streams,
        all_streams=temperature_streams,
        is_shifted=False,
        known_heat_recovery=get_heat_recovery_target_from_pt(pt),
        period_idx=idx,
        insert_constant_heat_intervals=insert_constant_heat_intervals,
    )
    zonal_targets = set_zonal_targets(pt=pt, pt_real=pt_real_limit)
    hot_pinch, cold_pinch = pt.pinch_temperatures()
    if hot_pinch is None and cold_pinch is None:
        hot_pinch, cold_pinch = _balanced_pinch_band(pt)
    return PreparedDirectIntegrationProfile(
        pt=pt,
        pt_real=pt_real,
        zonal_targets=zonal_targets,
        hot_pinch=hot_pinch,
        cold_pinch=cold_pinch,
    )


def _balanced_pinch_band(pt: ProblemTable) -> tuple[float | None, float | None]:
    """Return the band ends when heat exchange balances over the whole range.

    A GCC that is zero everywhere makes every temperature a pinch, so the hot
    pinch is the top of the band and the cold pinch its bottom. The band is
    where the process composite curves carry heat: the table also holds the
    utility temperatures, which carry none (review finding 73).
    """
    h_net = np.asarray(pt[ProblemTableLabel.H_NET], dtype=float)
    h_hot = np.asarray(pt[ProblemTableLabel.H_HOT], dtype=float)
    h_cold = np.asarray(pt[ProblemTableLabel.H_COLD], dtype=float)
    if h_net.size < 2 or np.ptp(h_hot) <= heat_resolution(h_hot):
        return None, None
    if np.any(np.abs(h_net) > duty_tolerance(h_hot)):
        return None, None
    resolution = heat_resolution(h_hot)
    changes = np.flatnonzero(
        (np.abs(np.diff(h_hot)) > resolution) | (np.abs(np.diff(h_cold)) > resolution)
    )
    temperatures = pt[ProblemTableLabel.T]
    return float(temperatures[changes[0]]), float(temperatures[changes[-1] + 1])


def _insert_utility_temperature_intervals(
    pt: ProblemTable,
    utilities: StreamCollection,
    *,
    is_shifted: bool,
    period_idx: int | None,
) -> None:
    """Add candidate utility endpoints to a copied process profile."""
    if not utilities:
        return
    utility_grid = create_problem_table_with_t_int(
        streams=utilities,
        is_shifted=is_shifted,
        period_idx=period_idx,
    )
    if len(utility_grid):
        pt.insert_temperature_interval(utility_grid[ProblemTableLabel.T].tolist())


################################################################################
# Helper functions
################################################################################


def should_update_balanced_composite_curves(
    direct_config,
    calculate_area_cost: bool = False,
) -> bool:
    """Return True when balanced composite curves are needed downstream."""
    return bool(direct_config.balanced_cc_enabled or calculate_area_cost)


def build_area_cost_target_data(
    pt: ProblemTable,
    pt_real: ProblemTable,
    zone: Zone,
    idx: int | None,
    *,
    enabled: bool,
) -> dict:
    """Calculate direct-integration area and capital-cost target fields."""
    if not enabled:
        return {}

    num_units = get_min_number_hx(
        T_vals=pt[ProblemTableLabel.T],
        H_hot_bal=pt[ProblemTableLabel.H_HOT_BAL],
        H_cold_bal=pt[ProblemTableLabel.H_COLD_BAL],
        hot_streams=zone.hot_streams,
        cold_streams=zone.cold_streams,
        hot_utilities=zone.hot_utilities,
        cold_utilities=zone.cold_utilities,
        idx=idx,
    )
    area = get_area_targets(
        T_vals=pt_real[ProblemTableLabel.T],
        H_hot_bal=pt_real[ProblemTableLabel.H_HOT_BAL],
        H_cold_bal=pt_real[ProblemTableLabel.H_COLD_BAL],
        R_hot_bal=pt_real[ProblemTableLabel.R_HOT_BAL],
        R_cold_bal=pt_real[ProblemTableLabel.R_COLD_BAL],
    )
    capital_cost, annual_capital_cost = get_capital_cost_targets(
        area=area,
        num_units=num_units,
        config=zone.config,
    )
    annual_utility_cost = Value(
        (
            compute_utility_cost(
                zone.hot_utilities,
                zone.cold_utilities,
                period_idx=idx,
                carbon_price=zone.config.costing.carbon_price,
            )
            + rejected_heat_charges(zone, idx)[0]
        )
        * float(zone.config.costing.annual_op_time),
        "$/y",
    )
    return {
        "area": area,
        "num_units": num_units,
        "capital_cost": capital_cost,
        "annualized_capital_cost": annual_capital_cost,
        "total_cost": annual_capital_cost + annual_utility_cost,
    }


def _create_net_hot_and_cold_stream_collections_for_site_analysis(
    T_vals: np.ndarray,
    H_vals: np.ndarray,
    hot_utilities: StreamCollection,
    cold_utilities: StreamCollection,
    idx: int | None = None,
) -> Tuple[StreamCollection, StreamCollection]:
    """Construct net stream segments requiring utility input by interval."""
    net_hot_streams = StreamCollection()
    net_cold_streams = StreamCollection()

    hot_utilities_seq = list(hot_utilities)
    cold_utilities_seq = list(cold_utilities)
    hot_remaining = [
        StreamCollection._value_at_idx(utility._heat_flow, idx)
        for utility in hot_utilities_seq
    ]
    cold_remaining = [
        StreamCollection._value_at_idx(utility._heat_flow, idx)
        for utility in cold_utilities_seq
    ]

    if np.nansum(hot_remaining) + np.nansum(cold_remaining) < tol:
        # If no utility is needed, there is no net streams for indirect integration.
        return net_hot_streams, net_cold_streams

    if len(T_vals) < 2:
        # A single-row table has no intervals and so no net streams.
        return net_hot_streams, net_cold_streams
    if delta_vals(T_vals).min() < tol:
        raise ValueError("Infeasible temperature interval detected in _store_TSP_data")

    dh_vals = delta_vals(H_vals)

    hu_idx = _initialise_utility_index(hot_utilities_seq, hot_remaining)
    cu_idx = _initialise_utility_index(cold_utilities_seq, cold_remaining)

    k = 1
    for i, dh in enumerate(dh_vals):
        if dh > tol and hu_idx >= 0:
            hu_idx, k = _add_net_segment_period(
                T_ub=T_vals[i],
                T_lb=T_vals[i + 1],
                curr_idx=hu_idx,
                dh_req=dh,
                utilities=hot_utilities_seq,
                remaining=hot_remaining,
                net_streams=net_cold_streams,
                k=k,
                idx=idx,
            )
        elif -dh > tol and cu_idx >= 0:
            cu_idx, k = _add_net_segment_period(
                T_ub=T_vals[i],
                T_lb=T_vals[i + 1],
                curr_idx=cu_idx,
                dh_req=abs(dh),
                utilities=cold_utilities_seq,
                remaining=cold_remaining,
                net_streams=net_hot_streams,
                k=k,
                idx=idx,
            )

    return net_hot_streams, net_cold_streams


def _add_net_segment_period(
    T_ub: float,
    T_lb: float,
    curr_idx: int,
    dh_req: float,
    utilities: StreamCollection,
    remaining: List[float],
    net_streams: StreamCollection,
    k: int,
    j: int = 0,
    idx: int | None = None,
) -> Tuple[int, int]:
    """Add net utility segments, splitting iteratively across utilities."""
    if curr_idx < 0 or not utilities or dh_req <= tol:
        return curr_idx, k

    segment_upper = float(T_ub)
    segment_lower = float(T_lb)
    remaining_dh = float(dh_req)
    split_idx = int(j)

    while remaining_dh > tol and curr_idx >= 0:
        available = float(remaining[curr_idx]) if curr_idx < len(remaining) else 0.0
        if available <= tol:
            next_idx = _find_next_available_utility(curr_idx + 1, utilities, remaining)
            if next_idx == curr_idx:
                break
            curr_idx = next_idx
            continue

        curr_u = utilities[curr_idx]
        dh_curr = float(min(remaining_dh, available))
        remaining[curr_idx] = max(available - dh_curr, 0.0)

        span = segment_upper - segment_lower
        split_temp = (
            segment_upper - (dh_curr / remaining_dh) * span
            if span and remaining_dh > tol
            else segment_lower
        )

        net_streams.add(
            Stream(
                name=f"Segment {k}" if split_idx == 0 else f"Segment {k}-{split_idx}",
                supply_temperature=(
                    split_temp
                    if curr_u.stream_type == StreamType.Hot.value
                    else segment_upper
                ),
                target_temperature=(
                    segment_upper
                    if curr_u.stream_type == StreamType.Hot.value
                    else split_temp
                ),
                heat_flow=dh_curr,
                delta_t_contribution=StreamCollection._value_at_idx(
                    curr_u._dt_cont, idx
                ),
                delta_t_contribution_multiplier=curr_u.delta_t_contribution_multiplier,
                heat_transfer_coefficient=1.0,
                is_process_stream=True,
            )
        )

        remaining_dh -= dh_curr
        if remaining_dh <= tol:
            break

        segment_upper = split_temp
        curr_idx = _find_next_available_utility(curr_idx + 1, utilities, remaining)
        split_idx += 1

    next_idx = (
        curr_idx
        if 0 <= curr_idx < len(remaining) and remaining[curr_idx] > tol
        else _find_next_available_utility(curr_idx + 1, utilities, remaining)
    )
    return next_idx, k + 1


def _initialise_utility_index(
    utilities: StreamCollection, remaining: List[float]
) -> int:
    """Returns the index of the first available utility with remaining capacity."""
    for idx, residual in enumerate(remaining):
        if residual > tol:
            return idx
    return len(utilities) - 1 if utilities else -1


def _find_next_available_utility(
    start: int, utilities: StreamCollection, remaining: List[float]
) -> int:
    """Return the index of the next utility that still has remaining duty."""
    if not utilities:
        return -1
    for idx in range(max(start, 0), len(utilities)):
        if remaining[idx] > tol:
            return idx
    return len(utilities) - 1


def _save_graph_data(pt: ProblemTable, pt_real: ProblemTable) -> dict:
    """Assemble the Problem Table slices required for composite/comparison plots."""
    pt_graph = deepcopy(pt)
    pt_real_graph = deepcopy(pt_real)
    pt_graph.round(decimals=4)
    pt_real_graph.round(decimals=4)
    return {
        GraphType.CC.value: pt_real_graph.slice(
            [ProblemTableLabel.T, ProblemTableLabel.H_HOT, ProblemTableLabel.H_COLD]
        ),
        GraphType.SCC.value: pt_graph.slice(
            [ProblemTableLabel.T, ProblemTableLabel.H_HOT, ProblemTableLabel.H_COLD]
        ),
        GraphType.BCC.value: pt_real_graph.slice(
            [
                ProblemTableLabel.T,
                ProblemTableLabel.H_HOT_BAL,
                ProblemTableLabel.H_COLD_BAL,
            ]
        ),
        GraphType.GCC.value: pt_graph.slice(
            [
                ProblemTableLabel.T,
                ProblemTableLabel.H_NET,
                ProblemTableLabel.H_NET_NP,
                ProblemTableLabel.H_NET_V,
                ProblemTableLabel.H_NET_A,
                ProblemTableLabel.H_NET_UT,
            ]
        ),
        GraphType.GCC_R.value: pt_real_graph.slice(
            [ProblemTableLabel.T, ProblemTableLabel.H_NET, ProblemTableLabel.H_NET_UT]
        ),
        GraphType.NLP.value: pt_graph.slice(
            [
                ProblemTableLabel.T,
                ProblemTableLabel.H_NET_HOT,
                ProblemTableLabel.H_NET_COLD,
                ProblemTableLabel.H_HOT_UT,
                ProblemTableLabel.H_COLD_UT,
                ProblemTableLabel.H_HOT_HP,
                ProblemTableLabel.H_COLD_HP,
            ]
        ),
    }
