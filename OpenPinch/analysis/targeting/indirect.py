"""Indirect heat-integration entry point for total site style targeting.

The routines in this module aggregate process-level direct-integration outputs
from subzones, construct site process/utility cascades, and calculate net
utility balances after feasible inter-zone heat recovery.
"""

from __future__ import annotations

import warnings
from copy import deepcopy
from enum import Enum
from typing import Tuple

import numpy as np

from ...domain.configuration import duty_tolerance
from ...domain.enums import GraphType, ProblemTableLabel, TargetType, ZoneType
from ...domain.problem_table import ProblemTable
from ...domain.problem_table_types import ProblemTableUpdateKwargs
from ...domain.stream_collection import StreamCollection
from ...domain.targets import IndirectIntegrationTarget, SubzoneAggregateTarget
from ...domain.value import Value
from ...domain.zone import Zone
from ..numerics import get_period_index
from .cascade import get_process_heat_cascade
from .direct import _create_net_hot_and_cold_stream_collections_for_site_analysis
from .utilities import (
    _apply_utility_duties,
    _net_assisted_utilities,
    compute_utility_cost,
    compute_utility_emissions,
    is_default_utility,
    target_utilities_for_load_profiles,
)

__all__ = [
    "compute_subzone_aggregate_target",
    "compute_indirect_integration_targets",
]


class _Duties(Enum):
    """The utility duties of its zones that a site balances.

    Without a ``maximum_heat_flow`` the last two are the same.
    """

    BY_TEMPERATURE = "by temperature, uncapped"
    UNCAPPED = "in each zone's own order, uncapped"
    OWN = "each zone's own target, within its caps"


################################################################################
# Public API
################################################################################


def compute_subzone_aggregate_target(
    zone: Zone,
    args: dict | None = None,
) -> SubzoneAggregateTarget:
    """Sums and records zonal targets."""
    # Sum targets from subzones
    idx, sid = get_period_index(period_ids=zone.period_ids, args=args)
    hot_utility_target = cold_utility_target = heat_recovery_target = 0.0
    utility_cost = 0.0
    utility_emissions = 0.0
    # The machine electricity the summed costs hold already, and the process
    # components' work in it: the caller charges only the rest.
    machine_electricity = component_work = 0.0

    for subzone in zone.subzones.values():
        # A child Site takes part through its Total Site result (review
        # finding 19); any other child through its Direct Integration.
        t = _child_site_target(subzone) or subzone.targets[TargetType.DI.value]
        hot_utility_target += t.hot_utility_target
        cold_utility_target += t.cold_utility_target
        heat_recovery_target += t.heat_recovery_target
        utility_cost += t.utility_cost
        machine_electricity += t.machine_electricity_cost
        component_work += t.process_component_work_target or 0.0
        emitted = getattr(t, "utility_emissions", None)
        if emitted is not None:
            utility_emissions += float(emitted.to("t/y").value)
    # A cap is site-wide (the user's answer 4 of 2026-12-17): the children
    # together hold it. The cost moves with the duty moved.
    own = _pooled_utilities(zone, idx, _Duties.OWN)
    hot_utilities, cold_utilities = own
    if any(_over_cap(u, idx) > 0.0 for u in (*hot_utilities, *cold_utilities)):
        _warn_of_shared_caps((*hot_utilities, *cold_utilities), idx)
        hot_utilities, cold_utilities = _aggregate_within_caps(zone, idx)
        costing = zone.config.costing
        held, unheld = (
            compute_utility_cost(
                *utilities, period_idx=idx, carbon_price=costing.carbon_price
            )
            for utilities in ((hot_utilities, cold_utilities), own)
        )
        utility_cost += held - unheld
        held, unheld = (
            compute_utility_emissions(
                *utilities, period_idx=idx, annual_op_time=costing.annual_op_time
            ).value
            for utilities in ((hot_utilities, cold_utilities), own)
        )
        utility_emissions += float(held - unheld)

    heat_recovery_limit = zone.targets[TargetType.DI.value].heat_recovery_limit
    output = {
        "zone_name": zone.name,
        "scope": zone.address,
        "zone_type": zone.type,
        "type": TargetType.SA.value,
        "parent_zone": zone.parent_zone,
        "config": zone.config,
        "hot_utilities": hot_utilities,
        "cold_utilities": cold_utilities,
        "hot_utility_target": hot_utility_target,
        "cold_utility_target": cold_utility_target,
        "heat_recovery_target": heat_recovery_target,
        "heat_recovery_limit": heat_recovery_limit,
        "degree_of_int": (
            (heat_recovery_target / heat_recovery_limit)
            if heat_recovery_limit > 0
            else 1.0
        ),
        "utility_cost": utility_cost,
        "utility_emissions": Value(utility_emissions, "t/y"),
        "machine_electricity_cost": machine_electricity,
        "process_component_work_target": component_work,
        "period_id": sid,
        "period_idx": idx,
    }
    return SubzoneAggregateTarget.model_validate(output)


def compute_indirect_integration_targets(
    zone: Zone,
    args: dict | None = None,
) -> IndirectIntegrationTarget | None:
    """Compute indirect integration targets for an aggregated zone.

    The routine assumes the relevant child zones have already been solved for
    direct integration. It then sums subzone targets, builds site-level net
    stream cascades, performs utility-to-utility balancing, and records the
    resulting Total Site target on ``zone`` before returning it.
    """
    idx, sid = get_period_index(period_ids=zone.period_ids, args=args)
    s_tzt = zone.targets[TargetType.SA.value]
    duties = _cheapest_duties(zone, idx)
    net_hot_streams, net_cold_streams = _reconstruct_subzone_direct_profiles(
        zone,
        args,
        duties=duties,
    )
    if len(net_hot_streams) == 0 and len(net_cold_streams) == 0:
        return None

    # Total site profiles - process side
    pt = get_process_heat_cascade(
        hot_streams=net_hot_streams,
        cold_streams=net_cold_streams,
        is_shifted=True,  # Align a second shift with the real utility scale.
        period_idx=idx,
    )
    pt.update(
        **_shift_site_process_profiles(
            T_col=pt[ProblemTableLabel.T],
            H_hot=pt[ProblemTableLabel.H_HOT],
            H_cold=pt[ProblemTableLabel.H_COLD],
        )
    )
    # The subzones' utility use and generation. A cap is a site-wide limit
    # (the user's answer 4 of 2026-12-17), so the site pools first and caps
    # after its cascade (finding 5).
    pooled_hot, pooled_cold = _pooled_utilities(zone, idx, duties)
    # Apply the problem table algorithm to subzone utility use
    pt.update(
        **_build_site_utility_profile(
            hot_utilities=pooled_hot,
            cold_utilities=pooled_cold,
            is_shifted=False,
            idx=idx,
        )
    )

    # Extract overall heat integration targets
    hot_utility_target = pt.loc[0, ProblemTableLabel.H_NET_UT]
    cold_utility_target = pt.loc[-1, ProblemTableLabel.H_NET_UT]
    heat_recovery_target = s_tzt.heat_recovery_target + (
        s_tzt.hot_utility_target - hot_utility_target
    )
    if abs(heat_recovery_target) <= duty_tolerance(
        s_tzt.hot_utility_target, cold_utility_target
    ):
        heat_recovery_target = 0.0
    hot_pinch, cold_pinch = pt.pinch_temperatures(col_H=ProblemTableLabel.H_NET_UT)

    # Allocate the site's external utilities on the cascaded site profile
    hot_utilities, cold_utilities = _target_site_utilities(
        hot_utilities=pooled_hot,
        cold_utilities=pooled_cold,
        idx=idx,
    )

    output = {
        "zone_name": zone.name,
        "scope": zone.address,
        "zone_type": zone.type,
        "type": TargetType.II.value,
        "parent_zone": zone.parent_zone,
        "config": zone.config,
        "pt": pt,
        "graphs": _save_graph_data(pt),
        "hot_pinch": hot_pinch,
        "cold_pinch": cold_pinch,
        "hot_utilities": hot_utilities,
        "cold_utilities": cold_utilities,
        "hot_utility_target": hot_utility_target,
        "cold_utility_target": cold_utility_target,
        "heat_recovery_target": heat_recovery_target,
        "heat_recovery_limit": s_tzt.heat_recovery_limit,
        "degree_of_int": (
            (heat_recovery_target / s_tzt.heat_recovery_limit)
            if s_tzt.heat_recovery_limit > 0
            else 1.0
        ),
        "utility_cost": compute_utility_cost(
            hot_utilities,
            cold_utilities,
            period_idx=idx,
            carbon_price=zone.config.costing.carbon_price,
        ),
        "utility_emissions": compute_utility_emissions(
            hot_utilities,
            cold_utilities,
            period_idx=idx,
            annual_op_time=zone.config.costing.annual_op_time,
        ),
        "period_id": sid,
        "period_idx": idx,
    }
    return IndirectIntegrationTarget.model_validate(output)


################################################################################
# Helper Functions
################################################################################


def _reconstruct_subzone_direct_profiles(
    zone: Zone,
    args: dict | None = None,
    *,
    duties: _Duties = _Duties.OWN,
) -> tuple[StreamCollection, StreamCollection]:
    """Build one Total Site layer from immediate-child Direct targets.

    A zone's ``net_hot_streams`` and ``net_cold_streams`` belong to its own
    Direct Integration target. Indirect targeting therefore reconstructs fresh
    child profiles from the child targets, against the utility ``duties`` the
    site balances, and stores them in the zone's dedicated immediate-subzone
    collections. The zone's own Direct Integration profiles remain
    independent.
    """
    if not zone.subzones:
        zone.subzone_net_hot_streams = StreamCollection()
        zone.subzone_net_cold_streams = StreamCollection()
        return zone.net_hot_streams, zone.net_cold_streams

    period_idx, _period_id = get_period_index(period_ids=zone.period_ids, args=args)
    zone.subzone_net_hot_streams = StreamCollection()
    zone.subzone_net_cold_streams = StreamCollection()
    net_hot_streams = zone.subzone_net_hot_streams
    net_cold_streams = zone.subzone_net_cold_streams

    for subzone in zone.subzones.values():
        # The utilities the site pools, so that its process and utility
        # profiles are of one balance.
        hot_utilities, cold_utilities = _child_utilities(subzone, period_idx, duties)
        if _child_site_target(subzone) is not None:
            # A child Site takes part through its own Total Site result:
            # its cold utilities give heat and its hot utilities take it
            # (review finding 19).
            child_hot_streams = cold_utilities.get_hot_streams(invert_utility=True)
            child_cold_streams = hot_utilities.get_cold_streams(invert_utility=True)
            for key, stream in child_hot_streams.items():
                net_hot_streams.add(stream, key=f"{subzone.name}.{key}")
            for key, stream in child_cold_streams.items():
                net_cold_streams.add(stream, key=f"{subzone.name}.{key}")
            continue
        direct_target = subzone.targets[TargetType.DI.value]
        target_period_idx = (
            direct_target.period_idx
            if direct_target.period_idx is not None
            else period_idx
        )
        child_hot_streams, child_cold_streams = (
            _create_net_hot_and_cold_stream_collections_for_site_analysis(
                T_vals=direct_target.pt[ProblemTableLabel.T],
                H_vals=direct_target.pt[ProblemTableLabel.H_NET_A],
                hot_utilities=hot_utilities,
                cold_utilities=cold_utilities,
                idx=target_period_idx,
            )
        )
        for key, stream in child_hot_streams.items():
            net_hot_streams.add(stream, key=f"{subzone.name}.{key}")
        for key, stream in child_cold_streams.items():
            net_cold_streams.add(stream, key=f"{subzone.name}.{key}")

    return net_hot_streams, net_cold_streams


def _aggregate_within_caps(
    zone: Zone, idx: int | None
) -> tuple[StreamCollection, StreamCollection]:
    """The children's duties added up, each cap held by all of them together.

    What their own targets put above a cap passes on as the site's does
    (``_pass_over_caps``). Nothing can take it where the capped level is the
    cheapest and lies beyond the others, so the children are also taken by
    temperature, and the better of the two is kept (``_over_caps_then_cost``).
    A child site that would recover more heat by temperature than its own
    result does keeps its own, so the duties add up to the children's targets.
    """
    own = _children_utilities(zone, idx, _Duties.OWN)
    by_temperature = [
        moved if _same_totals(moved, kept, idx) else kept
        for moved, kept in zip(
            _children_utilities(zone, idx, _Duties.BY_TEMPERATURE), own, strict=True
        )
    ]
    balances = []
    for children in (own, by_temperature):
        hot_utilities, cold_utilities = _added_up(zone, children, idx)
        for utilities, is_cold in ((hot_utilities, False), (cold_utilities, True)):
            totals = [float(utility.heat_flow[idx]) for utility in utilities]
            passed_on = _pass_over_caps(utilities, totals, idx, hotter_first=is_cold)
            _apply_utility_duties(utilities, tuple(passed_on), idx=idx)
        balances.append((hot_utilities, cold_utilities))
    return min(balances, key=lambda balance: _over_caps_then_cost(balance, zone, idx))


def _warn_of_shared_caps(utilities, idx: int | None) -> None:
    """Warn of each utility the zones together use beyond its cap: each
    zone's Direct target holds the cap as if alone, and the cap is a
    site-wide limit (the user's answer 4 of 2026-12-17)."""
    for utility in utilities:
        cap = _cap(utility, idx)
        total = float(utility.heat_flow[idx])
        if cap is None or total <= cap + 1e-9 * max(cap, 1.0):
            continue
        warnings.warn(
            f"The zones' Direct Integration targets together use {total:,.6g} kW "
            f"of {utility.name}, above its maximum_heat_flow of {cap:,.6g} kW: "
            "each zone's target holds the cap as if alone, but it is a "
            "site-wide limit, so the Subzone Aggregate and Total Site targets "
            "share it.",
            UserWarning,
            stacklevel=2,
        )


def _uncapped_direct_utilities(
    direct_target, idx: int | None, *, by_temperature: bool = False
) -> tuple[StreamCollection, StreamCollection]:
    """A child's Direct Integration utilities with no ``maximum_heat_flow``.

    The child's own target holds each cap as if it were alone; on a site the
    cap is shared, so the site layer takes what the child would use
    uncapped and caps after pooling. They are taken in the order the child's
    own target used (``DIRECT_UTILITY_ORDER``), whose own utilities are
    returned when none has a cap, or in temperature order.
    """
    hot, cold = direct_target.hot_utilities, direct_target.cold_utilities
    if not by_temperature and all(u.maximum_heat_flow is None for u in (*hot, *cold)):
        return hot, cold
    hot, cold = deepcopy(hot), deepcopy(cold)
    for utility in (*hot, *cold):
        utility._maximum_heat_flow = None
    pt = direct_target.pt
    direct = direct_target.config.direct
    by_price = direct.utility_order == "price" and not by_temperature
    carbon_price = direct_target.config.costing.carbon_price
    hot, cold = target_utilities_for_load_profiles(
        hot_utilities=hot,
        cold_utilities=cold,
        T_vals=pt[ProblemTableLabel.T],
        H_net_cold=pt[ProblemTableLabel.H_NET_COLD],
        H_net_hot=pt[ProblemTableLabel.H_NET_HOT],
        pinch_idx=pt.pinch_idx(ProblemTableLabel.H_NET_A),
        is_real_temperatures=False,
        idx=idx,
        by_price=by_price,
        carbon_price=carbon_price,
    )
    if direct.assisted_ht_enabled:
        # Netted as the child's own target is (R4.7; Codex review of #818).
        _net_assisted_utilities(
            pt[ProblemTableLabel.T],
            np.asarray(pt[ProblemTableLabel.H_NET_NP], dtype=float),
            hot,
            cold,
            idx=idx,
            by_price=by_price,
            carbon_price=carbon_price,
        )
    return hot, cold


def _child_utilities(subzone: Zone, idx: int | None, duties: _Duties):
    """A child's utility duties as the site layer pools them: those of a child
    site's Total Site result, or of a zone's Direct Integration. By
    temperature they are taken so from the innermost zones up."""
    by_temperature = duties is _Duties.BY_TEMPERATURE
    site_target = _child_site_target(subzone)
    if site_target is not None:
        if by_temperature:
            return _target_site_utilities(*_pooled_utilities(subzone, idx, duties), idx)
        return site_target.hot_utilities, site_target.cold_utilities
    direct_target = subzone.targets[TargetType.DI.value]
    if duties is _Duties.OWN:
        return direct_target.hot_utilities, direct_target.cold_utilities
    target_idx = (
        direct_target.period_idx if direct_target.period_idx is not None else idx
    )
    return _uncapped_direct_utilities(
        direct_target, target_idx, by_temperature=by_temperature
    )


def _cheapest_duties(zone: Zone, idx: int | None) -> _Duties:
    """The duties of its zones that leave the site the lowest cost.

    A process alone is cheapest in price order, but added up on a site that
    order can buy a level which another process would have raised; taken by
    temperature the utilities recover the most heat between the processes. A
    cap is the site's, so the zones are pooled without it, but then what is
    above it goes to hotter (colder) utilities, which can cost more than the
    zones' own targets do. The site is balanced each way and keeps the
    cheapest, the first of them at one cost. One that leaves less heat above
    the site's caps goes before any that is cheaper. Both are compared to a
    millionth (kW, $/h). With ``DIRECT_UTILITY_ORDER`` "temperature" the site
    keeps that order whatever it costs.
    """
    if zone.config.direct.utility_order == "temperature":
        return _Duties.BY_TEMPERATURE

    def rank(duties: _Duties) -> tuple[float, float]:
        balance = _target_site_utilities(*_pooled_utilities(zone, idx, duties), idx)
        return _over_caps_then_cost(balance, zone, idx)

    ways = list(_Duties)
    if all(_cap(u, idx) is None for u in (*zone.hot_utilities, *zone.cold_utilities)):
        ways.remove(_Duties.UNCAPPED)
    return min(ways, key=rank)


def _over_caps_then_cost(balance, zone: Zone, idx: int | None) -> tuple[float, float]:
    """What a balance of the site's (hot, cold) utilities is kept for: the
    least heat above their caps (kW), then the lowest cost ($/h)."""
    hot_utilities, cold_utilities = balance
    over_caps = sum(_over_cap(u, idx) for u in (*hot_utilities, *cold_utilities))
    cost = compute_utility_cost(
        hot_utilities,
        cold_utilities,
        period_idx=idx,
        carbon_price=zone.config.costing.carbon_price,
    )
    return round(over_caps, 6), round(cost, 6)


def _pooled_utilities(
    zone: Zone, idx: int | None, duties: _Duties
) -> tuple[StreamCollection, StreamCollection]:
    """The site's utilities carrying the sum of its children's duties
    (``_child_utilities``)."""
    return _added_up(zone, _children_utilities(zone, idx, duties), idx)


def _children_utilities(zone: Zone, idx: int | None, duties: _Duties) -> list[tuple]:
    """The (hot, cold) utilities of each of the zone's children
    (``_child_utilities``)."""
    return [_child_utilities(child, idx, duties) for child in zone.subzones.values()]


def _same_totals(one: tuple, other: tuple, idx: int | None) -> bool:
    """Whether two (hot, cold) sets of utilities carry the same duty on each
    side, to a millionth of a kW."""
    return all(
        abs(
            sum(float(u.heat_flow[idx]) for u in a)
            - sum(float(u.heat_flow[idx]) for u in b)
        )
        < 1e-6
        for a, b in zip(one, other, strict=True)
    )


def _added_up(
    zone: Zone, children: list[tuple], idx: int | None
) -> tuple[StreamCollection, StreamCollection]:
    """The site's utilities carrying the sum of ``children``, each the (hot,
    cold) utilities of one child."""
    hot_totals = [0.0] * len(zone.hot_utilities)
    cold_totals = [0.0] * len(zone.cold_utilities)
    for hot, cold in children:
        for j in range(len(hot_totals)):
            hot_totals[j] += float(hot[j].heat_flow[idx])
        for j in range(len(cold_totals)):
            cold_totals[j] += float(cold[j].heat_flow[idx])
    return (
        _apply_utility_duties(deepcopy(zone.hot_utilities), tuple(hot_totals), idx=idx),
        _apply_utility_duties(
            deepcopy(zone.cold_utilities), tuple(cold_totals), idx=idx
        ),
    )


def _child_site_target(subzone: Zone):
    """A child zone's Total Site target when it has zones of its own and is
    not a Process zone (a Site, Community or Region); else ``None``, and the
    child takes part through its Direct Integration target."""
    if not subzone.subzones or subzone.type == ZoneType.P.value:
        return None
    return subzone.targets.get(TargetType.II.value)


def _target_site_utilities(
    hot_utilities: StreamCollection,
    cold_utilities: StreamCollection,
    idx: int | None = None,
) -> Tuple[StreamCollection, StreamCollection]:
    """Return the site's external utilities from the site utility cascade.

    Subzone utility use (``hot_utilities``) and generation
    (``cold_utilities``) are cascaded by temperature interval from the top, as
    the site utility profile is. Generation flows down to meet use, nearest
    level first; use left unmet is the site's hot utility, and generation left
    over is its cold utility. The duties therefore sum to the site's hot and
    cold utility targets.
    """
    hot_utilities = deepcopy(hot_utilities)
    cold_utilities = deepcopy(cold_utilities)
    uses = [_utility_spans(u, idx) for u in hot_utilities]
    gens = [_utility_spans(u, idx) for u in cold_utilities]
    bounds = sorted(
        {t for spans in uses + gens for span in spans for t in span[:2]},
        reverse=True,
    )
    unmet = [0.0] * len(uses)
    surplus = [0.0] * len(gens)
    # Generation available to lower intervals, most recent (coldest) last.
    stack: list[list] = []
    for t_hi, t_lo in zip(bounds, bounds[1:]):
        use_q = [_interval_duty(spans, t_hi, t_lo) for spans in uses]
        gen_q = [_interval_duty(spans, t_hi, t_lo) for spans in gens]
        # A utility level meets its own use first.
        for j, u_h in enumerate(hot_utilities):
            for k, u_c in enumerate(cold_utilities):
                if u_h.name == u_c.name:
                    matched = min(use_q[j], gen_q[k])
                    use_q[j] -= matched
                    gen_q[k] -= matched
        for k, q in enumerate(gen_q):
            if q > 0.0:
                stack.append([k, q])
        for j, demand in enumerate(use_q):
            while demand > 0.0 and stack:
                take = min(demand, stack[-1][1])
                demand -= take
                stack[-1][1] -= take
                if stack[-1][1] <= 0.0:
                    stack.pop()
            unmet[j] += demand
    for k, q in stack:
        surplus[k] += q
    # A site honours each utility's cap, as a process does: use beyond a
    # hot utility's cap passes to the next hotter one, and surplus beyond a
    # cold utility's cap to the next colder one (review finding 18).
    unmet = _pass_over_caps(hot_utilities, unmet, idx, hotter_first=False)
    surplus = _pass_over_caps(cold_utilities, surplus, idx, hotter_first=True)
    return (
        _apply_utility_duties(hot_utilities, tuple(unmet), idx=idx),
        _apply_utility_duties(cold_utilities, tuple(surplus), idx=idx),
    )


def _pass_over_caps(
    utilities: StreamCollection,
    duties: list[float],
    idx: int | None,
    *,
    hotter_first: bool,
) -> list[float]:
    """Move each utility's duty beyond its ``maximum_heat_flow`` on to other
    utilities that can take it.

    A hot utility takes another's overflow only when it is no colder
    anywhere than that one is at its hottest, so it can serve every
    temperature the overflow was served at (a cold utility, when it is no
    warmer than the other at its coldest); the nearest such goes first. A
    generated backup (the default HU or CU) can serve any process
    temperature, so it takes what is left, last whatever its level, as the
    canonical allocator orders it. What no utility can take stays on the
    capped one, above its cap (review finding 18 and the review of #623).
    """
    duties = list(duties)
    spans = [_span(utilities[i], idx) for i in range(len(duties))]
    # Least valuable first, so overflow moves towards the more valuable
    # levels, whose own overflow is handled after; backups last.
    order = sorted(
        range(len(duties)),
        key=lambda i: (
            is_default_utility(utilities[i]),
            -spans[i][1] if hotter_first else spans[i][0],
        ),
    )
    for i in order:
        cap = _cap(utilities[i], idx)
        if cap is None or duties[i] <= cap:
            continue
        excess = duties[i] - cap
        for k in _receivers(i, spans, utilities, hotter_first, idx):
            room = _cap(utilities[k], idx)
            take = excess if room is None else min(excess, max(room - duties[k], 0.0))
            duties[k] += take
            excess -= take
            if excess <= 0.0:
                break
        duties[i] = cap + excess
    return duties


def _receivers(i, spans, utilities, cold_side: bool, idx=None) -> list[int]:
    """The utilities that can serve what utility ``i`` served: given ones
    with its profile or that dominate it, nearest first, then generated
    backups."""
    low_i, high_i = spans[i]
    given = [
        k
        for k in range(len(spans))
        if k != i
        and not is_default_utility(utilities[k])
        and (
            # The same profile replaces it exactly (raised by the review of
            # #623); otherwise the receiver must lie wholly beyond it.
            _same_profile(utilities[i], utilities[k], idx)
            or (
                spans[k][1] <= low_i + _LEVEL_TOL
                if cold_side
                else spans[k][0] >= high_i - _LEVEL_TOL
            )
        )
    ]
    given.sort(key=lambda k: -spans[k][1] if cold_side else spans[k][0])
    backups = [
        k for k in range(len(spans)) if k != i and is_default_utility(utilities[k])
    ]
    return given + backups


def _same_profile(a, b, idx: int | None) -> bool:
    """Whether two utilities carry their heat over the same temperatures in
    the same shares: the same pieces at the same temperatures, each with the
    same fraction of the duty. Matching ends alone do not make segmented
    utilities interchangeable (raised by the review of #623)."""
    pieces_a, pieces_b = _utility_spans(a, idx), _utility_spans(b, idx)
    if len(pieces_a) != len(pieces_b):
        return False
    if len(pieces_a) == 1:
        # One piece carries all the heat, whatever duty it has so far.
        (ha, la, _qa), (hb, lb, _qb) = pieces_a[0], pieces_b[0]
        return abs(ha - hb) <= _LEVEL_TOL and abs(la - lb) <= _LEVEL_TOL
    shares_a, shares_b = _segment_shares(a, idx), _segment_shares(b, idx)
    if shares_a is None or shares_b is None:
        return False
    return all(
        abs(ha - hb) <= _LEVEL_TOL
        and abs(la - lb) <= _LEVEL_TOL
        and abs(qa - qb) <= 1e-9
        for (ha, la, _a), (hb, lb, _b), qa, qb in zip(
            pieces_a, pieces_b, shares_a, shares_b
        )
    )


def _segment_shares(utility, idx: int | None) -> list[float] | None:
    """Each segment's share of a utility's duty in the period: from its
    duties, or, for an idle utility, the shares it keeps for when it runs
    (raised by the review of #623); ``None`` when it has neither."""
    pieces = _utility_spans(utility, idx)
    total = sum(q for *_t, q in pieces)
    if total > 0.0:
        return [q / total for *_t, q in pieces]
    period = 0 if idx is None else int(idx)
    cached = getattr(utility, "_segment_targeting_fractions", {}).get(period)
    if cached is None or len(cached) != len(pieces):
        return None
    return [float(share) for share in cached]


# Two levels within this of each other count as one temperature.
_LEVEL_TOL = 1e-6


def _span(utility, idx: int | None) -> tuple[float, float]:
    """A utility's lowest and highest temperature in the period."""
    t_s = float(utility.supply_temperature[idx])
    t_t = float(utility.target_temperature[idx])
    return min(t_s, t_t), max(t_s, t_t)


def _cap(utility, idx: int | None) -> float | None:
    """A utility's finite ``maximum_heat_flow`` in the period, or ``None``."""
    if utility.maximum_heat_flow is None:
        return None
    cap = StreamCollection._value_at_idx(utility._maximum_heat_flow, idx)
    return float(cap) if np.isfinite(cap) else None


def _over_cap(utility, idx: int | None) -> float:
    """The duty (kW) a utility carries beyond its ``maximum_heat_flow``."""
    cap = _cap(utility, idx)
    return 0.0 if cap is None else max(float(utility.heat_flow[idx]) - cap, 0.0)


def _utility_spans(utility, idx: int | None) -> list[tuple[float, float, float]]:
    """Return ``(t_high, t_low, heat_flow)`` for each piece of one utility.

    A segmented utility contributes each segment over its own temperatures.
    """
    pieces = utility.segments if utility.has_segments else (utility,)
    spans = []
    for piece in pieces:
        t_s = float(piece.supply_temperature[idx])
        t_t = float(piece.target_temperature[idx])
        spans.append((max(t_s, t_t), min(t_s, t_t), float(piece.heat_flow[idx])))
    return spans


def _interval_duty(
    spans: list[tuple[float, float, float]],
    t_hi: float,
    t_lo: float,
) -> float:
    """Return the share of a utility's duty that lies in ``[t_lo, t_hi]``.

    Stream construction gives every utility piece a temperature span of at
    least 0.01 K, so each piece's duty spreads linearly over its span.
    """
    duty = 0.0
    for u_hi, u_lo, q in spans:
        overlap = min(u_hi, t_hi) - max(u_lo, t_lo)
        if q > 0.0 and overlap > 0.0:
            duty += q * overlap / (u_hi - u_lo)
    return duty


def _match_utility_gen_and_use_at_same_level(
    hot_utilities: StreamCollection,
    cold_utilities: StreamCollection,
    period_idx: int | None = None,
) -> Tuple[StreamCollection, StreamCollection]:
    for u_h in hot_utilities:
        for u_c in cold_utilities:
            if (
                abs(
                    (
                        u_h.supply_temperature[period_idx]
                        - u_c.target_temperature[period_idx]
                    )
                )
                < 1
                and abs(
                    (
                        u_h.target_temperature[period_idx]
                        - u_c.supply_temperature[period_idx]
                    )
                )
                < 1
            ):
                Q = min(u_h.heat_flow[period_idx], u_c.heat_flow[period_idx])
                u_h.set_value_attr_at_idx(
                    "heat_flow",
                    u_h.heat_flow[period_idx] - Q,
                    idx=period_idx,
                )
                u_c.set_value_attr_at_idx(
                    "heat_flow",
                    u_c.heat_flow[period_idx] - Q,
                    idx=period_idx,
                )
    return hot_utilities, cold_utilities


def _shift_site_process_profiles(
    T_col: np.ndarray,
    H_hot: np.ndarray,
    H_cold: np.ndarray,
) -> ProblemTableUpdateKwargs:
    return {
        "T_col": T_col,
        "updates": {
            ProblemTableLabel.H_HOT: H_hot - H_hot[0],
            ProblemTableLabel.H_COLD: H_cold - H_cold[-1],
        },
    }


def _build_site_utility_profile(
    hot_utilities: StreamCollection,
    cold_utilities: StreamCollection,
    is_shifted: bool = False,
    idx: int | None = None,
) -> ProblemTableUpdateKwargs:
    pt_ut = get_process_heat_cascade(
        hot_streams=hot_utilities,
        cold_streams=cold_utilities,
        is_shifted=is_shifted,
        period_idx=idx,
    )
    h_net_ut = pt_ut[ProblemTableLabel.H_HOT] - pt_ut[ProblemTableLabel.H_COLD]
    return {
        "T_col": pt_ut[ProblemTableLabel.T],
        "updates": {
            ProblemTableLabel.H_NET_UT: h_net_ut - h_net_ut.min(),
            ProblemTableLabel.H_HOT_UT: pt_ut[ProblemTableLabel.H_HOT],
            ProblemTableLabel.H_COLD_UT: pt_ut[ProblemTableLabel.H_COLD]
            - pt_ut[ProblemTableLabel.H_COLD].max(),
        },
    }


def _save_graph_data(
    pt: ProblemTable,
) -> Zone:
    """Prepare graph-ready tables capturing site-level utility composite curves.

    Only a copy is rounded for plotting; the stored table keeps full precision.
    """
    pt = deepcopy(pt)
    pt.round(decimals=4)
    return {
        GraphType.TSP.value: pt.slice(
            [
                ProblemTableLabel.T,
                ProblemTableLabel.H_HOT,
                ProblemTableLabel.H_COLD,
                ProblemTableLabel.H_HOT_UT,
                ProblemTableLabel.H_COLD_UT,
            ]
        ),
        GraphType.SUGCC.value: pt.slice(
            [
                ProblemTableLabel.T,
                ProblemTableLabel.H_NET_UT,
                ProblemTableLabel.H_NET_HP,
            ]
        ),
    }
