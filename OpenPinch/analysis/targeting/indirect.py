"""Indirect heat-integration entry point for total site style targeting.

The routines in this module aggregate process-level direct-integration outputs
from subzones, construct site process/utility cascades, and calculate net
utility balances after feasible inter-zone heat recovery.
"""

from __future__ import annotations

import warnings
from copy import deepcopy
from enum import Enum
from functools import partial
from typing import NamedTuple, Tuple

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
from ..settlement import (
    Demand,
    Main,
    Side,
    least_cost,
    least_site_cost,
    net_heat,
    over_their_ranges,
)
from .cascade import get_process_heat_cascade
from .context import without_turbine
from .direct import _create_net_hot_and_cold_stream_collections_for_site_analysis
from .utilities import (
    CHILLER,
    DEFAULT_BEYOND,
    _apply_utility_duties,
    _calculate_utility_duties_for_load_profiles,
    _net_assisted_utilities,
    compute_utility_cost,
    compute_utility_emissions,
    is_default_utility,
    price_at,
    process_demand,
    rejected_heat_charges,
    site_mains,
    target_utilities_for_load_profiles,
    utility_side,
    without_a_machine,
)

__all__ = [
    "compute_subzone_aggregate_target",
    "compute_indirect_integration_targets",
]


class _Duties(Enum):
    """The utility duties of its zones that a site balances."""

    BY_TEMPERATURE = "by temperature, uncapped"
    OWN = "each zone's own target, within its caps"
    OF_SITES = "each site's own result, and the processes beside it by temperature"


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

    for subzone in _parts(zone):
        # A child Site takes part through its Total Site result (review
        # finding 19); any other child through its Direct Integration.
        t = without_turbine(
            _child_site_target(subzone) or subzone.targets[TargetType.DI.value]
        )
        hot_utility_target += t.hot_utility_target
        cold_utility_target += t.cold_utility_target
        heat_recovery_target += t.heat_recovery_target
        utility_cost += t.utility_cost - t.rejected_heat_cost
        machine_electricity += t.machine_electricity_cost
        component_work += t.process_component_work_target or 0.0
        emitted = getattr(t, "utility_emissions", None)
        if emitted is not None:
            utility_emissions += float(emitted.to("t/y").value)
            utility_emissions -= t.rejected_heat_emissions
    # A cap is site-wide (the user's answer 4 of 2026-12-17): the children
    # together hold it, but for child sites, which each hold their own. The
    # cost moves with the duty moved.
    processes, sites = _processes_and_sites(zone)
    own = _added_up(
        zone, [_child_utilities(child, idx, _Duties.OWN) for child in processes], idx
    )
    hot_utilities, cold_utilities = own
    if any(_over_cap(u, idx) > 0.0 for u in (*hot_utilities, *cold_utilities)):
        _warn_of_shared_caps((*hot_utilities, *cold_utilities), idx)
        hot_utilities, cold_utilities = _aggregate_within_caps(zone, processes, idx)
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
    air_cost, air_emissions = _rejected_heat(zone, idx, cold_utilities)
    hot_utilities, cold_utilities = _added_up(
        zone,
        [
            (hot_utilities, cold_utilities),
            *(_child_utilities(site, idx, _Duties.OWN) for site in sites),
        ],
        idx,
    )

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
        "utility_cost": utility_cost + air_cost,
        "utility_emissions": Value(utility_emissions + air_emissions, "t/y"),
        "machine_electricity_cost": machine_electricity,
        "rejected_heat_cost": air_cost,
        "rejected_heat_emissions": air_emissions,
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
    settlement = _cheapest_settlement(zone, idx)
    children, (hot_utilities, cold_utilities) = settlement[:2]
    net_hot_streams, net_cold_streams = _reconstruct_subzone_direct_profiles(
        zone,
        args,
        children=children,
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
    # The subzones' utility use and generation.
    pooled_hot, pooled_cold = _added_up(zone, children, idx)
    # Apply the problem table algorithm to subzone utility use
    pt.update(
        **_build_site_utility_profile(
            hot_utilities=pooled_hot,
            cold_utilities=pooled_cold,
            is_shifted=False,
            idx=idx,
        )
    )

    hot_pinch, cold_pinch = pt.pinch_temperatures(col_H=ProblemTableLabel.H_NET_UT)
    # A main that slopes brings its tail with it, which raised steam does not
    # replace: that much crosses the pinch, and both targets hold it.
    bought = sum(float(utility.heat_flow[idx]) for utility in hot_utilities)
    tail = bought - pt.loc[0, ProblemTableLabel.H_NET_UT]
    if tail > duty_tolerance(bought):
        pt[ProblemTableLabel.H_NET_UT] += tail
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

    utility_cost = compute_utility_cost(
        hot_utilities,
        cold_utilities,
        period_idx=idx,
        carbon_price=zone.config.costing.carbon_price,
    )
    _warn_of_a_paying_outlet(zone, idx, utility_cost, cold_utilities)
    if _processes_and_sites(zone)[1]:
        # What its processes carry of coolers it buys with its sites is known
        # from their own targets only.
        air_cost, air_emissions = (
            s_tzt.rejected_heat_cost,
            s_tzt.rejected_heat_emissions,
        )
    else:
        air_cost, air_emissions = _rejected_heat(zone, idx, cold_utilities)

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
        # What the processes' machines reject to outside air passes no main.
        "utility_cost": utility_cost + air_cost,
        "utility_emissions": compute_utility_emissions(
            hot_utilities,
            cold_utilities,
            period_idx=idx,
            annual_op_time=zone.config.costing.annual_op_time,
        )
        + Value(air_emissions, "t/y"),
        "rejected_heat_cost": air_cost,
        "rejected_heat_emissions": air_emissions,
        "period_id": sid,
        "period_idx": idx,
    }
    target = IndirectIntegrationTarget.model_validate(output)
    target._wanted, target._unlimited = _wanted_utilities(zone, idx, settlement)
    target._processes = tuple(_processes_by_temperature(zone, idx))
    return target


def _processes_by_temperature(zone: Zone, idx: int | None):
    """The shifted temperatures of each process of the zone, those of its sites
    too, with the heat (kW) it wants below and offers above each of them, and its
    (hot, cold) utilities by temperature with no limit."""
    for child in _parts(zone):
        site_target = _child_site_target(child)
        if site_target is not None:
            yield from site_target._processes
            continue
        direct = child.targets[TargetType.DI.value]
        table = direct.pt
        yield (
            np.asarray(table[ProblemTableLabel.T], dtype=float),
            np.abs(np.asarray(table[ProblemTableLabel.H_NET_COLD], dtype=float)),
            np.abs(np.asarray(table[ProblemTableLabel.H_NET_HOT], dtype=float)),
            _uncapped_direct_utilities(direct, idx),
        )


################################################################################
# Helper Functions
################################################################################


class _Settlement(NamedTuple):
    """The (hot, cold) utilities of each child that a zone settles, those it
    buys and sends out, the duties its children were taken at, and whether a
    programme settled them (``_least_cost_settlement``)."""

    children: list[tuple]
    utilities: tuple[StreamCollection, StreamCollection]
    way: _Duties
    by_programme: bool = False


def _cheapest_settlement(zone: Zone, idx: int | None) -> _Settlement:
    """What the zone settles, buys and sends out.

    By temperature processes recover the most heat from each other; what they
    lack is then bought for the site as a whole. Sites each hold their limits
    themselves, so by temperature they can buy dearer steam than their own
    results do: a zone of sites takes the cheaper of the two (by temperature
    whatever it costs where ``DIRECT_UTILITY_ORDER`` says so). Where a main
    slopes, so may one of least cost (``_least_cost_settlement``).
    """
    by_price = zone.config.direct.utility_order == "price"
    carbon_price = zone.config.costing.carbon_price
    ways = [_Duties.BY_TEMPERATURE]
    if by_price and _processes_and_sites(zone)[1]:
        ways.append(_Duties.OF_SITES)
    settled = [
        _Settlement(
            _children_utilities(zone, idx, way),
            _settled(zone, idx, way, by_price=by_price, carbon_price=carbon_price),
            way,
        )
        for way in ways
    ]
    if by_price and _a_main_slopes(zone, idx):
        found = [
            (
                _least_cost_settlement(zone, idx, one.children, one.way, carbon_price),
                one,
            )
            for one in settled
        ]
        settled += [
            _Settlement(*best, one.way, by_programme=True)
            for best, one in found
            if best is not None
        ]
    costs = [
        compute_utility_cost(*one.utilities, period_idx=idx, carbon_price=carbon_price)
        for one in settled
    ]
    # The first that is the cheapest but for rounding, which moves no duty.
    rounding = 1e-6 * max(1.0, *map(abs, costs))
    return next(
        one
        for one, cost in zip(settled, costs, strict=True)
        if cost <= min(costs) + rounding
    )


def _wanted_utilities(
    zone: Zone, idx: int | None, settlement: _Settlement
) -> tuple[tuple, tuple]:
    """What the zone would take of each hot and cold utility if none had a
    limit: by temperature, or as the programme that settled it has it. A side
    that its limits would then settle otherwise (``_settles_as``) is as it was
    settled: a machine of no size has to give the settled bill back. The second
    pair holds what such a side would take, and None for another."""
    children, settled, way, by_programme = settlement
    if by_programme and all(
        _cap(utility, idx) is None for side in settled for utility in side
    ):
        return settled, (None, None)
    direct, carbon_price = zone.config.direct, zone.config.costing.carbon_price
    best = None
    if by_programme:
        best = _least_cost_settlement(
            zone, idx, children, way, carbon_price, limited=False
        )
    wanted = _settled(zone, idx, way, limited=False) if best is None else best[1]
    sides = (
        utility_side(
            bought,
            idx,
            is_hot=is_hot,
            is_real_temperatures=True,
            by_price=direct.utility_order == "price",
            carbon_price=carbon_price,
        )
        for bought, is_hot in zip(settled, (True, False), strict=True)
    )
    holds = [
        _settles_as(bought, mains, side, idx)
        for bought, mains, side in zip(settled, wanted, sides, strict=True)
    ]
    return (
        tuple(
            mains if held else bought
            for bought, mains, held in zip(settled, wanted, holds, strict=True)
        ),
        tuple(
            None if held else mains for mains, held in zip(wanted, holds, strict=True)
        ),
    )


def _settles_as(bought, wanted, side: Side, idx: int | None) -> bool:
    """Whether the mains of a ``side`` serve what is ``wanted`` of them, within
    their limits, at the duties ``bought``."""
    mains = without_a_machine(wanted, bought, side, idx)
    pieces = [piece for each in mains["uses"] for piece in each]
    falling = np.unique([end for piece in pieces for end in piece[:2]])[::-1]
    # What is wanted, the way a cascade adds it up.
    demand = np.zeros(len(falling))
    for high, low, heat in pieces:
        above = np.clip((falling - low) / max(high - low, 1e-6), 0.0, 1.0)
        demand += heat * (above if side.is_hot else 1.0 - above)
    if not demand.any():
        return True
    duties = side.duties(
        *over_their_ranges(falling, demand, **mains, is_hot=side.is_hot)
    )
    settled = np.array([float(utility.heat_flow[idx]) for utility in bought])
    return bool(np.abs(duties - settled).max() <= 1e-6 * max(settled.sum(), 1.0))


# A utility over a wider span than this (K) slopes; steam at 250 to 249 degC
# is one level.
_LEVEL_SPAN = 1.0 + 1e-6


def _demand_with_a_loop(utilities, own, by_temperature, idx: int | None) -> Demand:
    """One side of a process with a loop (``_has_a_loop``) for a programme: its
    ``utilities`` serve it at its ``own`` duties, at those ``by_temperature`` or
    at any mix of the two, and a default utility may stand in for the others,
    as it does for any process."""
    mine, other = (
        np.array([float(u.heat_flow[idx]) for u in side])
        for side in (own, by_temperature)
    )
    default = np.array([is_default_utility(u) for u in utilities])
    more, less = np.maximum(other - mine, 0.0), np.maximum(mine - other, 0.0)
    # No duty is above both, and as one moves towards the other so do all.
    shares, room = list(np.eye(len(mine))), list(np.maximum(mine, other))
    for up in np.flatnonzero((more > 1e-6) & ~default):
        for down in np.flatnonzero((less > 1e-6) & ~default):
            share = np.zeros(len(mine))
            share[[up, down]] = less[down], more[up]
            shares.append(share / share.max())
            room.append(shares[-1] @ mine)
    shares = np.where(default, 0.0, shares)
    kept = shares.any(axis=1)
    return Demand(shares[kept].T, np.array(room)[kept], float(mine.sum()))


def _least_cost_settlement(
    zone: Zone,
    idx: int | None,
    children: list[tuple],
    duties: _Duties,
    carbon_price: float,
    *,
    limited: bool = True,
):
    """The settlement of least cost within the limits of the mains (``_rooms``),
    or without those; None where the mains cannot serve it. Those of the
    ``children`` that are sites stand as they are, and a process with a loop
    (``_has_a_loop``) moves between its own duties and those by temperature.

    Taking each process by temperature and then the cheapest main first costs
    the least for mains at one level. Hot oil or hot water uses up driving force
    over its range, so which main each process uses matters, and a linear
    programme settles the processes and the site at once
    (``least_site_cost``).
    """
    free = [_child_site_target(child) is None for child in _parts(zone)]
    fixed = [
        tuple([float(u.heat_flow[idx]) for u in side] for side in utilities)
        for utilities, is_process in zip(children, free, strict=True)
        if not is_process
    ]

    def demand(process: Zone, is_hot: bool) -> Demand:
        target = process.targets[TargetType.DI.value]
        own = target.hot_utilities if is_hot else target.cold_utilities
        if not _has_a_loop(process):
            return process_demand(target, own, idx, is_hot=is_hot)
        flat = _child_utilities(process, idx, _Duties.BY_TEMPERATURE)
        return _demand_with_a_loop(own, own, flat[0 if is_hot else 1], idx)

    demands = [
        (demand(process, True), demand(process, False))
        for process in _processes_and_sites(zone)[0]
    ]
    mains = [
        main._replace(limit=room if limited else np.inf)
        for main, room in zip(
            (
                *site_mains(zone.hot_utilities, idx, carbon_price, is_hot=True),
                *site_mains(zone.cold_utilities, idx, carbon_price, is_hot=False),
            ),
            _rooms(zone, idx, duties),
            strict=True,
        )
    ]
    hot, cold = mains[: len(zone.hot_utilities)], mains[len(zone.hot_utilities) :]

    def settled(cold):
        return least_site_cost(demands, hot, cold, fixed=fixed)

    def sent_out(cold):
        best = settled(cold)
        return None if best is None else best[-1][1]

    best = settled(_with_chillers_held(cold, zone.cold_utilities, idx, sent_out))
    if best is None:
        return None

    def carrying(utilities, duties) -> tuple[StreamCollection, ...]:
        return tuple(
            _apply_utility_duties(deepcopy(side), tuple(heat), idx=idx)
            for side, heat in zip(utilities, duties, strict=True)
        )

    *found, whole = best
    freed = iter(found)
    return [
        carrying(utilities, next(freed)) if is_process else utilities
        for utilities, is_process in zip(children, free, strict=True)
    ], carrying((zone.hot_utilities, zone.cold_utilities), whole)


def _a_main_slopes(zone: Zone, idx: int | None) -> bool:
    """Whether a main of the zone slopes, so that the cheapest first is not
    always the least cost."""
    mains = (*zone.hot_utilities, *zone.cold_utilities)
    spans = (_span(utility, idx) for utility in mains)
    return any(high - low > _LEVEL_SPAN for low, high in spans)


def _has_a_loop(process: Zone) -> bool:
    """Whether assisted heat transfer cuts a pocket of the ``process``: its
    duties are netted of the pocket's loop, which no programme holds."""
    if not process.config.direct.assisted_ht_enabled:
        return False
    pt = process.targets[TargetType.DI.value].pt
    cut, whole = pt[ProblemTableLabel.H_NET_A], pt[ProblemTableLabel.H_NET_NP]
    return not np.allclose(cut, whole, atol=1e-6)


def _warn_of_a_paying_outlet(
    zone: Zone, idx: int | None, cost: float, sent_out: StreamCollection
) -> None:
    """Warn of a cold utility that pays more than the site's steam costs: heat
    the zones use from each other would earn more there, were steam bought in
    its place. The site is served first and no steam is bought to be sold (the
    user, 2026-12-27); ``cost`` ($/h) is its bill and ``sent_out`` are its cold
    utilities."""
    carbon_price = zone.config.costing.carbon_price
    outlets = [u for u in sent_out if price_at(u, idx, carbon_price) < 0.0]
    if not outlets:
        return
    selling = _settled(
        zone,
        idx,
        _Duties.OWN,
        by_price=zone.config.direct.utility_order == "price",
        carbon_price=carbon_price,
    )
    sold = {u.name: float(u.heat_flow[idx]) for u in selling[1]}
    outlets = [u for u in outlets if sold[u.name] > float(u.heat_flow[idx]) + 1e-3]
    other = compute_utility_cost(*selling, period_idx=idx, carbon_price=carbon_price)
    if not outlets or other >= cost - 1e-6 * max(abs(cost), 1.0):
        return
    pays = " and ".join(
        f"{u.name} pays {-price_at(u, idx, carbon_price):g} $/MWh" for u in outlets
    )
    warnings.warn(
        f"{zone.address}, Total Site: {pays}, more than steam costs the site. "
        f"The utility cost is {cost:,.2f} $/h; it would be {other:,.2f} $/h with "
        "steam bought in place of the heat its zones use from each other and "
        "that heat sold. The site is served first, so no steam is bought to be "
        "sold.",
        UserWarning,
        stacklevel=2,
    )


def _reconstruct_subzone_direct_profiles(
    zone: Zone,
    args: dict | None = None,
    *,
    children: list[tuple] | None = None,
) -> tuple[StreamCollection, StreamCollection]:
    """Build one Total Site layer from immediate-child Direct targets.

    A zone's ``net_hot_streams`` and ``net_cold_streams`` belong to its own
    Direct Integration target. Indirect targeting therefore reconstructs fresh
    child profiles from the child targets, against the (hot, cold) utilities of
    each of the ``children`` the site balances (their own by default), and
    stores them in the zone's dedicated immediate-subzone collections. The
    zone's own Direct Integration profiles remain
    independent.
    """
    period_idx, _period_id = get_period_index(period_ids=zone.period_ids, args=args)
    zone.subzone_net_hot_streams = StreamCollection()
    zone.subzone_net_cold_streams = StreamCollection()
    net_hot_streams = zone.subzone_net_hot_streams
    net_cold_streams = zone.subzone_net_cold_streams

    if children is None:
        children = _children_utilities(zone, period_idx, _Duties.OWN)
    # The utilities the site pools, so that its process and utility profiles
    # are of one balance.
    for subzone, (hot_utilities, cold_utilities) in zip(
        _parts(zone), children, strict=True
    ):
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
    zone: Zone, processes: list[Zone], idx: int | None
) -> tuple[StreamCollection, StreamCollection]:
    """The duties of the zone's ``processes`` added up, each cap held by all of
    them together.

    They are taken by temperature with no cap, so that each level's heat is
    wanted no hotter than it need be, and each side is then bought (sent out)
    for all of them as the site's is, but with no heat passing from one to
    another.
    """
    hot_utilities, cold_utilities = _added_up(
        zone,
        [_child_utilities(child, idx, _Duties.BY_TEMPERATURE) for child in processes],
        idx,
    )
    order = {
        "by_price": zone.config.direct.utility_order == "price",
        "carbon_price": zone.config.costing.carbon_price,
    }
    none = StreamCollection()
    bought, _ = _target_site_utilities(hot_utilities, none, idx, **order)
    _, sent_out = _target_site_utilities(none, cold_utilities, idx, **order)
    if not order["by_price"] or not _a_main_slopes(zone, idx):
        return bought, sent_out
    share = partial(_shared_at_least_cost, processes, idx, order["carbon_price"])
    return share(bought, is_hot=True), share(sent_out, is_hot=False)


def _shared_at_least_cost(
    processes: list[Zone], idx: int | None, carbon_price: float, filled, *, is_hot: bool
) -> StreamCollection:
    """One side of the ``processes`` served at the least cost, each on its own,
    with the caps of ``filled`` held by all of them together: where a main
    slopes, which process takes it matters. The own duties of a process with a
    loop (``_has_a_loop``) stand. The ``filled`` duties where the caps cannot
    be held."""
    # As in each process's own target, the default utility is spared first.
    mains = site_mains(
        filled, idx, carbon_price, is_hot=is_hot, default_beyond=DEFAULT_BEYOND
    )
    demands, stand = [], np.zeros(len(mains))
    for process in processes:
        target = process.targets[TargetType.DI.value]
        utilities = target.hot_utilities if is_hot else target.cold_utilities
        if _has_a_loop(process):
            stand += [float(utility.heat_flow[idx]) for utility in utilities]
        else:
            demands.append(process_demand(target, utilities, idx, is_hot=is_hot))

    def least(mains):
        costs, limits = zip(*((main.cost, main.limit) for main in mains), strict=True)
        left = np.subtract(limits, stand)
        if not demands:
            return stand if min(left) >= -1e-6 else None
        duties = least_cost(demands, costs, left)
        return None if duties is None else duties + stand

    duties = least(_with_chillers_held(mains, filled, idx, least))
    if duties is None:
        return filled
    return _apply_utility_duties(filled, tuple(duties), idx=idx)


def _with_chillers_held(mains: list[Main], utilities, idx: int | None, least):
    """``mains`` with each chiller of ``utilities`` held to the duty that
    ``least`` (mains to duties) gives it where no cooler has a limit: it does
    not take over from a cooler at its limit (the user, 2026-12-27)."""
    chillers = [(idx or 0) in getattr(u, CHILLER, ()) for u in utilities]
    unlimited = [
        main if chiller else main._replace(limit=np.inf)
        for main, chiller in zip(mains, chillers, strict=True)
    ]
    if not any(chillers) or unlimited == mains:
        return mains
    needed = least(unlimited)
    if needed is None:
        return mains
    return [
        main._replace(limit=min(main.limit, float(duty))) if chiller else main
        for main, chiller, duty in zip(mains, chillers, needed, strict=True)
    ]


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
    direct_target, idx: int | None
) -> tuple[StreamCollection, StreamCollection]:
    """A child's Direct Integration utilities by temperature, with no
    ``maximum_heat_flow``.

    The child's own target holds each cap as if it were alone; on a site the
    cap is shared, so the site layer takes what the child would use
    uncapped and holds the cap after pooling.
    """
    hot = deepcopy(direct_target.hot_utilities)
    cold = deepcopy(direct_target.cold_utilities)
    for utility in (*hot, *cold):
        utility._maximum_heat_flow = None
    pt = direct_target.pt
    hot, cold = target_utilities_for_load_profiles(
        hot_utilities=hot,
        cold_utilities=cold,
        T_vals=pt[ProblemTableLabel.T],
        H_net_cold=pt[ProblemTableLabel.H_NET_COLD],
        H_net_hot=pt[ProblemTableLabel.H_NET_HOT],
        pinch_idx=pt.pinch_idx(ProblemTableLabel.H_NET_A),
        is_real_temperatures=False,
        idx=idx,
        by_price=False,
    )
    if direct_target.config.direct.assisted_ht_enabled:
        # Netted as the child's own target is (R4.7; Codex review of #818).
        _net_assisted_utilities(
            pt[ProblemTableLabel.T],
            np.asarray(pt[ProblemTableLabel.H_NET_NP], dtype=float),
            hot,
            cold,
            idx=idx,
            by_price=False,
        )
    return hot, cold


def _settled(
    zone: Zone,
    idx: int | None,
    duties: _Duties,
    *,
    by_price: bool = False,
    carbon_price: float = 0.0,
    limited: bool = True,
) -> tuple[StreamCollection, StreamCollection]:
    """What the zone buys and sends out once its children's ``duties`` have
    served each other (``_target_site_utilities``). A zone of sites has no
    limit of its own: it takes no more of a limited utility than its sites
    do, each within the limit, and its other children within theirs. Not
    ``limited``, it takes what it wants of each."""
    hot, cold = _pooled_utilities(zone, idx, duties)
    limits = [u._maximum_heat_flow for u in (*hot, *cold)]
    for utility, room in zip((*hot, *cold), _rooms(zone, idx, duties), strict=True):
        bound = limited and np.isfinite(room)
        utility._maximum_heat_flow = Value(room, "kW") if bound else None
    settled = _target_site_utilities(
        hot, cold, idx, by_price=by_price, carbon_price=carbon_price
    )
    for utility, limit in zip((*settled[0], *settled[1]), limits, strict=True):
        utility._maximum_heat_flow = limit
    return settled


def _rooms(zone: Zone, idx: int | None, duties: _Duties) -> list[float]:
    """How much (kW) of each hot and then each cold utility the zone may buy or
    send out when its children's ``duties`` are settled: its limit, or for a
    zone of sites what those take, and the limit once for its other children."""
    utilities = (*zone.hot_utilities, *zone.cold_utilities)
    limits = [_cap(utility, idx) for utility in utilities]
    processes, sites = _processes_and_sites(zone)
    taken = _added_up(zone, [_child_utilities(s, idx, duties) for s in sites], idx)
    shares = 1.0 if processes or not sites else 0.0
    return [
        np.inf if limit is None else float(of_sites.heat_flow[idx]) + shares * limit
        for limit, of_sites in zip(limits, (*taken[0], *taken[1]), strict=True)
    ]


def _child_utilities(subzone: Zone, idx: int | None, duties: _Duties):
    """A child's utility duties as the site layer pools them: those of a child
    site's Total Site result, or of a zone's Direct Integration. By
    temperature they are taken so from the innermost zones up. A zone's own
    targets each hold a limit that it shares with the others, so beside sites
    zones are taken by temperature too, and the limit is held once."""
    by_temperature = duties is _Duties.BY_TEMPERATURE
    site_target = _child_site_target(subzone)
    if site_target is not None:
        if by_temperature:
            return _settled(subzone, idx, duties)
        return site_target.hot_utilities, site_target.cold_utilities
    direct_target = subzone.targets[TargetType.DI.value]
    if duties is _Duties.OWN:
        return direct_target.hot_utilities, direct_target.cold_utilities
    target_idx = (
        direct_target.period_idx if direct_target.period_idx is not None else idx
    )
    return _uncapped_direct_utilities(direct_target, target_idx)


def _pooled_utilities(
    zone: Zone, idx: int | None, duties: _Duties
) -> tuple[StreamCollection, StreamCollection]:
    """The site's utilities carrying the sum of its children's duties
    (``_child_utilities``)."""
    return _added_up(zone, _children_utilities(zone, idx, duties), idx)


def _children_utilities(zone: Zone, idx: int | None, duties: _Duties) -> list[tuple]:
    """The (hot, cold) utilities of each of the zone's children
    (``_child_utilities``)."""
    return [_child_utilities(child, idx, duties) for child in _parts(zone)]


def _rejected_heat(zone: Zone, idx: int | None, cold_utilities) -> tuple[float, float]:
    """What the heat that machines in the zone's children reject to outside air
    costs ($/h) and emits (t/y): that of its processes together, under the one
    limit they share, beside what their ``cold_utilities`` carry; that of a site
    as its own result has it."""
    processes, sites = _processes_and_sites(zone)
    carried = {
        key: float(utility.heat_flow[idx]) for key, utility in cold_utilities.items()
    }
    results = [_child_site_target(site) for site in sites]
    cost, emissions = rejected_heat_charges(zone, idx, of=processes, carried=carried)
    return (
        cost + sum(site.rejected_heat_cost for site in results),
        emissions + sum(site.rejected_heat_emissions for site in results),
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


def _parts(zone: Zone) -> list[Zone]:
    """The zones whose utilities ``zone`` settles: those it holds, or itself, its
    own only part, for a process or a unit operation that holds none. Such a zone
    is asked only for the base of a utility heat pump."""
    alone = zone.type in (ZoneType.P.value, ZoneType.UO.value)
    return list(zone.subzones.values()) or ([zone] if alone else [])


def _processes_and_sites(zone: Zone) -> tuple[list[Zone], list[Zone]]:
    """The zone's children that share its limits, and its child sites, each of
    which holds them for itself: a ``maximum_heat_flow`` is the limit of one
    site (the user, 2026-12-27)."""
    children = _parts(zone)
    sites = [child for child in children if _child_site_target(child) is not None]
    return [child for child in children if child not in sites], sites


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
    *,
    by_price: bool = False,
    carbon_price: float = 0.0,
) -> Tuple[StreamCollection, StreamCollection]:
    """Return the site's external utilities from the site utility cascade.

    Subzone utility use (``hot_utilities``) and generation
    (``cold_utilities``) are netted by temperature (``net_heat``). What is
    still wanted is bought, and what is still on offer goes out, as a process
    is served: at the cheapest utility that can take it (``by_price``, its
    carbon at ``carbon_price`` in $/t) or by temperature, each within its
    ``maximum_heat_flow``. The duties therefore sum to the site's hot and
    cold utility targets.
    """
    hot_utilities = deepcopy(hot_utilities)
    cold_utilities = deepcopy(cold_utilities)
    sides = hot_utilities, cold_utilities
    # A default utility's level is made up, so what is booked on it stays on it:
    # no other utility was found to reach that heat.
    booked = [
        [float(u.heat_flow[idx]) if is_default_utility(u) else 0.0 for u in side]
        for side in sides
    ]
    given = [[u for u in side if not is_default_utility(u)] for side in sides]
    temperatures, wanted, offered = net_heat(
        *([span for u in side for span in _utility_spans(u, idx)] for side in given)
    )
    bought, sent_out = _calculate_utility_duties_for_load_profiles(
        hot_utilities=hot_utilities,
        cold_utilities=cold_utilities,
        T_vals=temperatures,
        H_net_cold=wanted,
        H_net_hot=offered,
        pinch_idx=(len(temperatures) - 1, 0),
        is_real_temperatures=True,
        idx=idx,
        by_price=by_price,
        carbon_price=carbon_price,
    )
    bought = _with_the_rest(hot_utilities, bought, wanted[0], idx, is_hot=True)
    sent_out = _with_the_rest(cold_utilities, sent_out, offered[-1], idx, is_hot=False)
    return (
        _apply_utility_duties(hot_utilities, np.add(bought, booked[0]), idx=idx),
        _apply_utility_duties(cold_utilities, np.add(sent_out, booked[1]), idx=idx),
    )


def _with_the_rest(
    utilities: StreamCollection, duties, total: float, idx: int | None, *, is_hot: bool
) -> tuple[float, ...]:
    """``duties`` with what no utility could take of ``total`` (kW), by its
    temperature or its limit: on the default utility, which can serve any
    process temperature, or with none on the hottest hot (coldest cold) one,
    beyond its limit."""
    if not duties:
        return ()

    def last_resort(i: int) -> tuple[bool, float]:
        low, high = _span(utilities[i], idx)
        return is_default_utility(utilities[i]), high if is_hot else -low

    completed = list(duties)
    completed[max(range(len(duties)), key=last_resort)] += float(total) - sum(duties)
    return tuple(completed)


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
