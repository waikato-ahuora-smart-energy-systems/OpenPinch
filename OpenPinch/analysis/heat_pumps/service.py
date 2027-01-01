"""Public entrypoint for heat pump and refrigeration targeting."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from functools import partial
from itertools import product

import numpy as np

from ...analysis.economics import effective_electricity_price
from ...analysis.machine_approach import machine_configuration
from ...analysis.numerics import get_period_index
from ...analysis.targeting.cascade import create_problem_table_with_t_int
from ...analysis.targeting.utilities import (
    ambient_sink,
    is_default_utility,
    price_at,
    settled_uses,
    utility_side,
    with_ambient_sink,
)
from ...contracts.hpr import (
    HPRSearchBudget,
    HPRTargetingError,
)
from ...domain.configuration import Configuration, tol
from ...domain.enums import (
    GraphType,
    ProblemTableLabel,
    TargetType,
)
from ...domain.hpr import HPRLoadSummary, HPRResidualData, HPRThermalSlice
from ...domain.problem_table import ProblemTable
from ...domain.stream import Stream
from ...domain.stream_collection import StreamCollection
from ...domain.targets import (
    DirectHeatPumpTarget,
    DirectRefrigerationTarget,
    IndirectHeatPumpTarget,
    IndirectRefrigerationTarget,
)
from ...domain.value import Value
from ...domain.zone import Zone
from ..settlement import net_heat
from ..targeting.cascade import (
    get_process_heat_cascade,
    get_utility_heat_cascade,
)
from ..targeting.context import (
    add_total_site_target_without_heat,
    place_name,
    wanted_of_the_mains,
    without_pocket_heat,
    without_turbine,
)
from ..targeting.indirect import _LEVEL_SPAN
from ._multiperiod import preparation as _preparation
from ._multiperiod.aggregation import with_idle_period_utilities
from ._multiperiod.execution import get_multiperiod_hpr_targets
from ._multiperiod.preparation import (
    build_multiperiod_hpr_cases,
    hpr_search_budget,
    idle_period_utilities,
    idle_period_weight,
    period_case_by_id,
    period_id_for_index,
)
from ._multiperiod.state import _PreparedHPRPeriodCase
from .common.bill import CaseBill, Water, case_bill
from .common.bundles import HeatPumpTargetInputs, HeatPumpTargetOutputs, HPRPeriodCase
from .common.load_selection import resolve_hpr_target_load
from .common.no_machine import (
    is_nothing_paying,
    no_machine,
    nothing_pays,
    nothing_to_serve,
)
from .common.postprocessing import _get_hpr_residual_utility_summary
from .common.preprocessing import (
    construct_HPRTargetInputs,
    objective_label,
)
from .common.shared import no_heat_pump_costs
from .cycles.registry import family_handlers, resolve_handler
from .level_counts import cheapest_of_level_counts
from .optimisation_adapter import translate_hpr_output
from .performance_maps.targeting import (
    normalize_hpr_simulation_backend,
    preflight_tespy_hpr_targeting,
)

__all__ = [
    "compute_direct_heat_pump_or_refrigeration_target",
    "compute_indirect_heat_pump_or_refrigeration_target",
    "compute_profile_heat_pump_target",
    "aligned_direct_profiles",
    "compute_shared_profile_heat_pump_target",
]


################################################################################
# Public API
################################################################################


def compute_direct_heat_pump_or_refrigeration_target(
    zone: Zone,
    is_heat_pumping: bool,
    args: dict | None = None,
) -> DirectHeatPumpTarget | DirectRefrigerationTarget:
    """Solve an explicit direct Heat Pump or refrigeration target for one zone."""
    if _use_multiperiod_hpr_optimization(zone):
        return _compute_multiperiod_heat_pump_or_refrigeration_target(
            zone=zone,
            is_heat_pumping=is_heat_pumping,
            is_direct=True,
            args=args,
        )
    return _compute_single_period_hpr_target(
        zone,
        is_heat_pumping=is_heat_pumping,
        is_direct=True,
        args=args,
    )


def compute_indirect_heat_pump_or_refrigeration_target(
    zone: Zone,
    is_heat_pumping: bool,
    args: dict | None = None,
) -> IndirectHeatPumpTarget | IndirectRefrigerationTarget:
    """Solve an indirect / utility system Heat Pump or refrigeration target."""
    if _use_multiperiod_hpr_optimization(zone):
        return _compute_multiperiod_heat_pump_or_refrigeration_target(
            zone=zone,
            is_heat_pumping=is_heat_pumping,
            is_direct=False,
            args=args,
        )
    return _compute_single_period_hpr_target(
        zone,
        is_heat_pumping=is_heat_pumping,
        is_direct=False,
        args=args,
    )


def compute_profile_heat_pump_target(
    *,
    T_vals: np.ndarray,
    H_hot: np.ndarray,
    H_cold: np.ndarray,
    config: Configuration,
    args: dict | None = None,
    period_id: str | None = None,
    period_idx: int | None = None,
) -> HeatPumpTargetOutputs | None:
    """Target a heat pump that takes heat only from the source profile
    ``H_hot`` and delivers it only to the sink profile ``H_cold``, with no
    heat recovery between them; ``None`` when the load is below ``tol``.

    The profiles are cumulative duties on the shifted temperatures
    ``T_vals`` (hottest first), as a problem table's ``H(net-hot)`` and
    ``H(net-cold)`` columns. The load is the sink's duty capped by
    ``config``'s HPR load (a period-valued load at ``period_id`` or
    ``period_idx``); ``args`` takes the search budget keys
    (``maximum_iterations``, ``maximum_evaluations``).
    """

    load = resolve_hpr_target_load(
        H_net_cold=H_cold,
        H_net_hot=H_hot,
        is_heat_pumping=True,
        config=config,
        period_id=period_id,
        period_idx=period_idx,
    )
    if load < tol:
        return None
    return _get_hpr_targets(
        Q_hpr_target=load,
        T_vals=T_vals,
        H_hot=H_hot,
        H_cold=H_cold,
        config=config,
        is_heat_pumping=True,
        search_budget=hpr_search_budget(args),
        background_is_utility=False,
    )


def aligned_direct_profiles(
    zone: Zone,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Each period's direct-integration cascade of ``zone`` by period id,
    on one temperature grid, as ``compute_shared_profile_heat_pump_target``
    takes its profiles (a retrofit's ideal heat pump over several
    periods); the zone keeps its targets."""
    return _preparation.aligned_direct_profiles(zone)


def compute_shared_profile_heat_pump_target(
    *,
    profiles: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    period_ids: Mapping[str, int],
    weights: Mapping[str, float],
    config: Configuration | Mapping[str, Configuration],
    args: dict | None = None,
) -> HeatPumpTargetOutputs | None:
    """``compute_profile_heat_pump_target`` designed once for several
    periods, each with its own ``profiles`` (by period id) and, where
    ``config`` maps period ids to configurations, its own configuration.

    The profiles lie on one temperature grid. Each period's load is its
    sink's, capped by ``config``'s HPR load in that period, and counts by
    its share of ``weights``; ``period_ids`` gives each period's index. A
    period whose load is below ``tol`` runs no machine and keeps its share;
    with no load in any period there is no target (``None``).
    """

    cases = []
    idle = 0.0
    for period_id, (T_vals, H_hot, H_cold) in profiles.items():
        index = int(period_ids[period_id])
        # One configuration for every period, or each period its own (a
        # retrofit's network prices, period by period; adoption row 7).
        period_config = config[period_id] if isinstance(config, Mapping) else config
        load = resolve_hpr_target_load(
            H_net_cold=H_cold,
            H_net_hot=H_hot,
            is_heat_pumping=True,
            config=period_config,
            period_id=period_id,
            period_idx=index,
        )
        if load < tol:
            # No machine runs in the period, as a zone's shared design
            # leaves it out; its weight still counts.
            idle += float(weights[period_id])
            continue
        case = HPRPeriodCase(
            period_id=period_id,
            period_idx=index,
            weight=float(weights[period_id]),
            args=construct_HPRTargetInputs(
                Q_hpr_target=load,
                T_vals=T_vals,
                H_hot=np.abs(H_hot) * -1,
                H_cold=np.abs(H_cold),
                is_heat_pumping=True,
                config=period_config,
                period_idx=index,
                search_budget=hpr_search_budget(args),
            ),
        )
        cases.append(
            _PreparedHPRPeriodCase(
                period_id=period_id,
                period_idx=index,
                weight=case.weight,
                solver_case=case,
                base_target=None,
                optimizer_pt=None,
            )
        )
    if not cases:
        return None
    return get_multiperiod_hpr_targets(
        period_cases=cases,
        selected_period_id=cases[0].period_id,
        selected_period_idx=cases[0].period_idx,
        idle_period_weight=idle,
    )


################################################################################
# Helper functions API
################################################################################


def _use_multiperiod_hpr_optimization(zone: Zone) -> bool:
    return bool(getattr(zone.config.hpr, "multiperiod_optimization_enabled", False))


def _compute_single_period_hpr_target(
    zone: Zone,
    *,
    is_heat_pumping: bool,
    is_direct: bool,
    args: dict | None = None,
    no_machine_because: str | None = None,
) -> (
    DirectHeatPumpTarget
    | DirectRefrigerationTarget
    | IndirectHeatPumpTarget
    | IndirectRefrigerationTarget
):
    """The target of one period; without a machine, and unsearched, where the
    caller knows of none (``no_machine_because``)."""
    idx, period_id = get_period_index(period_ids=zone.period_ids, args=args)
    is_refrigeration = not (is_heat_pumping)
    if not is_direct and TargetType.II.value not in zone.targets:
        add_total_site_target_without_heat(zone)
    base_target = without_turbine(
        zone.targets[TargetType.DI.value if is_direct else TargetType.II.value]
    )
    if is_direct:
        base_target = without_pocket_heat(base_target)
    pt = deepcopy(base_target.pt)
    if is_direct:
        pt_target = pt
    else:
        # Create problem table based on inverted utility streams. The duties
        # are the indirect target's: on a site of several processes the
        # zone's own utilities hold what its streams would need read as one
        # process, which is not what the site's utility system carries.
        hot_mains, cold_mains = wanted_of_the_mains(base_target)
        pt_target = get_process_heat_cascade(
            hot_streams=cold_mains.get_hot_streams(invert_utility=True),
            cold_streams=hot_mains.get_cold_streams(invert_utility=True),
            is_shifted=True,
            is_full_analysis=True,
            period_idx=idx,
        )
    place = place_name(zone, period_id)
    # Perform heat pump and/or refrigeration targeting on the correct cascades
    target_load = resolve_hpr_target_load(
        H_net_cold=pt_target[ProblemTableLabel.H_NET_COLD],
        H_net_hot=pt_target[ProblemTableLabel.H_NET_HOT],
        is_heat_pumping=is_heat_pumping,
        is_refrigeration=is_refrigeration,
        config=zone.config,
        period_id=period_id,
        period_idx=idx,
        place=place,
    )
    config = machine_configuration(zone, on_process=is_direct)
    bill = case_bill(
        base_target,
        config,
        idx,
        is_direct=is_direct,
        to_water=not (args or {}).get("_without_cooling_water"),
    )
    reason = no_machine_because
    if reason is None and target_load < tol:
        side = "H_NET_COLD" if is_heat_pumping else "H_NET_HOT"
        reason = nothing_to_serve(
            place,
            is_heat_pumping=is_heat_pumping,
            needed=float(np.nanmax(np.abs(pt_target[ProblemTableLabel[side]]))),
        )
    if reason is None:
        try:
            res = _get_hpr_targets(
                Q_hpr_target=target_load,
                T_vals=pt_target[ProblemTableLabel.T],
                H_hot=pt_target[ProblemTableLabel.H_NET_HOT],
                H_cold=pt_target[ProblemTableLabel.H_NET_COLD],
                config=config,
                is_heat_pumping=is_heat_pumping,
                period_idx=idx,
                simulation_backend=(args or {}).get("simulation_backend", "coolprop"),
                search_budget=hpr_search_budget(args),
                background_is_utility=not is_direct,
                bill=bill,
                free_level_counts=(args or {}).get("_free_level_counts", ()),
            )
        except HPRTargetingError as error:
            reason = nothing_pays(
                place, target_load, error, is_heat_pumping=is_heat_pumping
            )
    if reason is not None:
        # The case without a machine.
        res = no_machine()
    rejected = _booked_reject(res, base_target, zone, idx, is_direct=is_direct)
    pt = _calc_hpr_cascade(
        pt=pt,
        res=res,
        is_T_vals_shifted=True,
        is_heat_pumping=is_heat_pumping,
        period_idx=idx,
        is_direct=is_direct,
        dt_cont=config.hpr.dt_cont,
        rejected=rejected,
        mains=wanted_of_the_mains(base_target),
    )
    hpr_results = _get_hpr_target_summary(res, zone, period_id=period_id)
    util_results = _get_hpr_residual_utility_summary(
        pt=pt,
        base_target=base_target,
        period_idx=idx,
        is_direct=is_direct,
        is_heat_pumping=is_heat_pumping,
        rejected=rejected,
    )
    util_results = _with_machine_electricity(
        util_results, hpr_results, config=zone.config
    )
    if reason is not None:
        # Its yearly bill is that of the case's own utilities.
        hours = float(zone.config.costing.annual_op_time)
        bill_a_year = Value(float(util_results["utility_cost"]) * hours, "$/y")
        plant = _plant_capital_without_a_machine(
            pt_target,
            config,
            bill,
            is_heat_pumping=is_heat_pumping,
            is_direct=is_direct,
            idx=idx,
        )
        hpr_results |= plant | {
            "no_machine_reason": reason,
            "hpr_operating_cost": bill_a_year,
            "hpr_capital_cost": Value(0.0, "$"),
            "hpr_annualized_capital_cost": Value(0.0, "$/y"),
            "hpr_total_annualized_cost": bill_a_year
            + plant.get("hpr_utility_annualized_capital_cost", Value(0.0, "$/y")),
            "hpr_emissions": util_results["utility_emissions"],
        }
    model_cls = _hpr_target_model_cls(
        is_direct=is_direct,
        is_heat_pumping=is_heat_pumping,
    )
    profile = util_results.pop("residual_profile")
    numerical = _hpr_numerical_records(
        zone=zone,
        base_target=base_target,
        res=res,
        profile=profile,
        cooling_need=util_results.pop("cooling_need"),
        selected=target_load,
        rejected=rejected,
        water=bill.water,
        period_id=period_id,
        period_idx=idx,
        is_direct=is_direct,
        is_heat_pumping=is_heat_pumping,
    )
    general_results = {
        "zone_name": zone.name,
        "scope": zone.address,
        "zone_type": zone.type,
        "type": _hpr_target_type(is_direct=is_direct, is_heat_pumping=is_heat_pumping),
        "parent_zone": zone.parent_zone,
        "config": zone.config,
        "pt": pt,
        "graphs": _get_hpr_graphs(
            pt=pt,
            is_direct=is_direct,
            is_heat_pumping=is_heat_pumping,
        ),
        "period_id": period_id,
        "period_idx": idx,
    }
    target = model_cls.model_validate(
        general_results | hpr_results | util_results | numerical
    )
    if is_refrigeration:
        _warn_if_dearer(target, base_target)
    if not is_direct:
        _warn_of_a_sloping_main(target, base_target, res, zone, idx)
        _warn_of_room_under_a_limit(target, base_target, idx)
    return target


def _plant_capital_without_a_machine(
    profile, config: Configuration, bill: CaseBill, *, is_heat_pumping, is_direct, idx
) -> dict[str, Value]:
    """The yearly capital of the boiler and the chiller that the case needs
    without a machine, counted as in a design's costs: 0 $/y where it needs
    neither, and empty where the case does not count it."""
    if not config.costing.hpr_utility_capital_recovery_enabled:
        return {}
    capital = {
        f"hpr_{plant}_annualized_capital_cost": Value(0.0, "$/y")
        for plant in ("hot_utility", "refrigeration", "utility")
    }
    hot, cold = (
        np.abs(profile[side])
        for side in (ProblemTableLabel.H_NET_HOT, ProblemTableLabel.H_NET_COLD)
    )
    # What they serve is the same for either machine, at any load.
    for heating in (is_heat_pumping, not is_heat_pumping):
        need = float(np.nanmax(cold if heating else hot))
        if need < tol:
            continue
        costs = no_heat_pump_costs(
            construct_HPRTargetInputs(
                Q_hpr_target=need,
                T_vals=profile[ProblemTableLabel.T],
                H_hot=-hot,
                H_cold=cold,
                is_heat_pumping=heating,
                config=config,
                period_idx=idx,
                background_is_utility=not is_direct,
                bill=bill,
            )
        )
        return {name: getattr(costs, name) for name in capital}
    return capital


def _warn_of_a_sloping_main(
    target, base_target, res: HeatPumpTargetOutputs, zone: Zone, period_idx: int
) -> None:
    """Warn where a site's machine ends part way along a main that slopes. The
    target spreads what the machine leaves over that main's range, and a process
    that runs close beside the main can use less, and needs the mains beyond it,
    or the default utility where they have limits."""
    away = machine_configuration(zone, on_process=False).hpr.dt_cont
    sides = zip(
        (res.hpr_hot_streams, res.hpr_cold_streams),
        wanted_of_the_mains(base_target),
        (base_target.hot_utilities, base_target.cold_utilities),
        (target.hot_utilities, target.cold_utilities),
        (True, False),
        strict=True,
    )
    for machine, mains, before, bought, is_hot in sides:
        laid = _beside_mains(machine, mains, away, period_idx)
        levels = laid.numeric_view(period_idx)
        # A condenser leaves the hot end of the main, an evaporator the cold.
        ends = levels.t_max_star if is_hot else levels.t_min_star
        ends = ends[levels.heat_flow > tol]
        # By the case: the target's own chillers are held at the duty they have.
        limited = {main.name for main in mains if main.maximum_heat_flow is not None}
        given = [
            (main, *_range_of(main, period_idx))
            for main in bought
            if not is_default_utility(main)
        ]
        # A main that the machine leaves nothing of still spared the one beyond it.
        used = {
            main.name
            for main in (*before, *bought)
            if float(main.heat_flow[period_idx]) > tol
        }
        for main, coldest, hottest in given:
            slopes = [
                (low, high)
                for part in main.segments or (main,)
                for low, high in [_range_of(part, period_idx)]
                if high - low > _LEVEL_SPAN
            ]
            if main.name not in used or not slopes:
                continue
            # Some of the slope has to lie beyond the level: steam that condenses
            # there is one level, whatever its condensate runs over.
            if is_hot:
                nearest, last = coldest, max(high for _, high in slopes)
            else:
                nearest, last = min(low for low, _ in slopes), hottest
            inside = (ends > nearest + tol) & (ends < last - tol)
            if not inside.any():
                continue
            beyond = [
                other
                for other, low, high in given
                if (high > hottest + tol if is_hot else low < coldest - tol)
            ]
            if not _short_beyond(
                base_target,
                bought,
                zip(ends, levels.heat_flow[levels.heat_flow > tol], strict=True),
                float(main.effective_delta_t_contribution[period_idx]),
                ends[inside].min() if is_hot else ends[inside].max(),
                period_idx,
                is_hot=is_hot,
            ):
                continue
            others = [other.name for other in beyond]
            if limited.issuperset(others):
                others.append(f"the default {'hot' if is_hot else 'cold'} utility")
            warnings.warn(
                f"{target.zone_name}: the machine ends part way along {main.name}, "
                f"which runs over {hottest - coldest:.0f} K. The target takes "
                f"what it leaves of {main.name} as spread evenly over that range. A "
                f"process that runs close beside {main.name} may need "
                f"{' or '.join(others)} for part of it, and cost more than the target "
                "shows.",
                UserWarning,
                stacklevel=2,
            )


def _warn_of_room_under_a_limit(target, base_target, period_idx: int) -> None:
    """Warn where a site's machine leaves a main that stands in for a cheaper one
    beyond its limit, and room under that limit. That is on a side where it works
    against what the site buys (``_unlimited``): it relieves the main at its own
    level, where relieving the dear one could cost less."""
    side_wants = getattr(base_target, "_unlimited", (None, None))
    if side_wants == (None, None):
        return
    carbon_price = float(target.config.costing.carbon_price)
    sides = zip(
        side_wants,
        (base_target.hot_utilities, base_target.cold_utilities),
        (target.hot_utilities, target.cold_utilities),
        strict=True,
    )

    def duties(mains) -> dict[str, float]:
        return {main.name: float(main.heat_flow[period_idx]) for main in mains}

    for unlimited, before, bought in sides:
        if unlimited is None:
            continue
        wanted, had, left = duties(unlimited), duties(before), duties(bought)
        trace = max(1e-2, 1e-5 * sum(had.values()))
        prices = {m.name: price_at(m, period_idx, carbon_price) for m in unlimited}
        relieved = [
            main.name
            for main in unlimited
            if main.maximum_heat_flow is not None
            and left[main.name] < had[main.name] - trace
        ]
        pairs = [
            (cheap, name)
            for cheap, name in product(relieved, wanted)
            if left[name] > wanted[name] + trace and prices[cheap] < prices[name]
        ]
        if not pairs:
            continue
        cheaper, dearer = (", ".join(dict.fromkeys(names)) for names in zip(*pairs))
        warnings.warn(
            f"{target.zone_name}: the machine relieves {cheaper}, limited by "
            f"maximum_heat_flow, and leaves {dearer}, bought in its place at a "
            "higher price. The target may cost more than the site needs.",
            UserWarning,
            stacklevel=2,
        )


def _range_of(utility, period_idx: int) -> tuple[float, float]:
    """The coldest and the hottest temperature (degC) of a utility."""
    return (
        float(utility.minimum_temperature[period_idx]),
        float(utility.maximum_temperature[period_idx]),
    )


def _short_beyond(
    base_target, bought, machine, approach, end, period_idx: int, *, is_hot: bool
) -> bool:
    """Whether a site's processes want more heat above the temperature ``end``
    (degC) of a hot main, or above a temperature beyond it, than a target supplies
    there; or offer more below that of a cold one.

    It supplies what it has ``bought`` of the mains, each spread evenly over its
    range, what the processes raise, and the ``machine``'s levels ``(degC, kW)``
    beyond. ``approach`` (K) is what the main keeps to a process."""
    # The cold side counts its temperatures downwards.
    sign, own, other = (1.0, 0, 1) if is_hot else (-1.0, 1, 0)
    processes = [
        (sign * temperatures[rising], heats[own][rising], utilities[other])
        for temperatures, *heats, utilities in base_target._processes
        for rising in [np.argsort(sign * temperatures, kind="stable")]
    ]
    names = {main.name for main in bought}
    mains = [*bought, *(u for *_, raised in processes for u in raised)]
    supplies = [
        (
            *sorted(sign * at - kept for at in _range_of(part, period_idx)),
            float(part.heat_flow[period_idx]),
        )
        for main in mains
        if main.name in names
        for kept in [float(main.effective_delta_t_contribution[period_idx])]
        for part in main.segments or (main,)
    ]
    levels = [(sign * at - approach, heat) for at, heat in machine]
    end = sign * end - approach
    bends = [at for temperatures, *_ in processes for at in temperatures]
    bends += [at for low, high, _ in supplies for at in (low, high)]
    bends += [at for at, _ in levels]
    for at in {end, *(at for at in bends if at > end)}:
        wanted = sum(
            heat[-1] - np.interp(at, temperatures, heat)
            for temperatures, heat, _ in processes
        )
        supplied = sum(heat for level, heat in levels if level > at + tol) + sum(
            heat * min(max(high - at, 0.0) / max(high - low, tol), 1.0)
            for low, high, heat in supplies
        )
        if wanted > supplied + max(1e-2, 1e-5 * wanted):
            return True
    return False


def _compute_multiperiod_heat_pump_or_refrigeration_target(
    *,
    zone: Zone,
    is_heat_pumping: bool,
    is_direct: bool,
    args: dict | None = None,
) -> (
    DirectHeatPumpTarget
    | DirectRefrigerationTarget
    | IndirectHeatPumpTarget
    | IndirectRefrigerationTarget
):
    idx, period_id = get_period_index(period_ids=zone.period_ids, args=args)
    selected_period_id = period_id_for_index(zone, idx)
    place = place_name(zone, selected_period_id)
    without_machine = partial(
        _compute_single_period_hpr_target,
        zone,
        is_heat_pumping=is_heat_pumping,
        is_direct=is_direct,
        args=args,
    )
    cases = build_multiperiod_hpr_cases(
        zone=zone,
        is_heat_pumping=is_heat_pumping,
        is_direct=is_direct,
        args=args,
    )
    if selected_period_id not in {str(case.period_id) for case in cases}:
        # No HPR load in the selected period: no machine, as for one period.
        reason = nothing_to_serve(place, is_heat_pumping=is_heat_pumping)
        runs_in = str(cases[0].period_id) if cases else None
        if runs_in is not None:
            side = "heating" if is_heat_pumping else "cooling"
            reason += f" The first period with {side} to serve is {runs_in!r}."
        idle = without_machine(no_machine_because=reason)
        idle._shared_runs_in = runs_in
        return idle
    selected_case = period_case_by_id(cases, selected_period_id)

    def shared_machine(at: HeatPumpTargetInputs) -> HeatPumpTargetOutputs:
        """The machine the periods share, at the level counts of ``at``."""
        return get_multiperiod_hpr_targets(
            period_cases=[_at_level_counts(case, at) for case in cases],
            selected_period_id=selected_period_id,
            selected_period_idx=idx,
            # Periods without HPR load have no case but keep their schedule share.
            idle_period_weight=idle_period_weight(zone, cases),
        )

    # Each search takes a minute or more here, and fewer levels were not
    # cheaper where the default's found a machine.
    free = (args or {}).get("_free_level_counts", ())
    asked = selected_case.solver_case.args
    try:
        res = _paying_or_asked_for(
            lambda at: cheapest_of_level_counts(
                shared_machine, at, free, only_if_none=True
            ),
            asked,
        )
    except HPRTargetingError as error:
        return without_machine(
            no_machine_because=nothing_pays(
                place, asked.Q_hpr_target, error, is_heat_pumping=is_heat_pumping
            )
        )
    # Added after the machine is chosen: no machine changes what a period
    # without a load buys, so no choice depends on it.
    if idle_period_weight(zone, cases) > 0.0:
        operating_cost, emissions = idle_period_utilities(
            zone, cases, is_direct=is_direct, args=args
        )
        res = with_idle_period_utilities(
            res, operating_cost=operating_cost, emissions=emissions
        )
    rejected = _booked_reject(
        res, selected_case.base_target, zone, idx, is_direct=is_direct
    )
    pt = _calc_hpr_cascade(
        pt=deepcopy(selected_case.base_target.pt),
        res=res,
        is_T_vals_shifted=True,
        is_heat_pumping=is_heat_pumping,
        period_idx=idx,
        is_direct=is_direct,
        dt_cont=machine_configuration(zone, on_process=is_direct).hpr.dt_cont,
        rejected=rejected,
        mains=wanted_of_the_mains(selected_case.base_target),
    )
    general_results = {
        "zone_name": zone.name,
        "scope": zone.address,
        "zone_type": zone.type,
        "type": _hpr_target_type(is_direct=is_direct, is_heat_pumping=is_heat_pumping),
        "parent_zone": zone.parent_zone,
        "config": zone.config,
        "pt": pt,
        "graphs": _get_hpr_graphs(
            pt=pt,
            is_direct=is_direct,
            is_heat_pumping=is_heat_pumping,
        ),
        "period_id": period_id,
        "period_idx": idx,
    }
    hpr_results = _get_hpr_target_summary(res, zone)
    util_results = _get_hpr_residual_utility_summary(
        pt=pt,
        base_target=selected_case.base_target,
        period_idx=idx,
        is_direct=is_direct,
        is_heat_pumping=is_heat_pumping,
        rejected=rejected,
    )
    util_results = _with_machine_electricity(
        util_results, hpr_results, config=zone.config
    )
    # The reporting period's load and residual, as one period reports them.
    numerical = _hpr_numerical_records(
        zone=zone,
        base_target=selected_case.base_target,
        res=res,
        profile=util_results.pop("residual_profile"),
        cooling_need=util_results.pop("cooling_need"),
        selected=float(selected_case.solver_case.args.Q_hpr_target),
        rejected=rejected,
        water=selected_case.solver_case.args.bill.water,
        period_id=selected_period_id,
        period_idx=idx,
        is_direct=is_direct,
        is_heat_pumping=is_heat_pumping,
    )
    target = _hpr_target_model_cls(
        is_direct=is_direct,
        is_heat_pumping=is_heat_pumping,
    ).model_validate(general_results | hpr_results | util_results | numerical)
    if not is_heat_pumping:
        _warn_if_dearer(target, selected_case.base_target)
    if not is_direct:
        _warn_of_a_sloping_main(target, selected_case.base_target, res, zone, idx)
        _warn_of_room_under_a_limit(target, selected_case.base_target, idx)
    return target


def _at_level_counts(
    case: _PreparedHPRPeriodCase, at: HeatPumpTargetInputs
) -> _PreparedHPRPeriodCase:
    """``case`` with the condenser and evaporator counts of ``at``, and its rule
    for the load."""
    same = {"n_cond", "n_evap", "enforce_cooling_duty"}
    args = case.solver_case.args.model_copy(update=at.model_dump(include=same))
    return replace(case, solver_case=case.solver_case.model_copy(update={"args": args}))


def _with_machine_electricity(util_results: dict, hpr_results: dict, *, config):
    """Add the machine's electricity to the target's ``utility_cost`` ($/h).

    A network's ``utility_cost`` includes its heat pumps' electricity, so a
    heat pump or refrigeration target's does too, at the HPR electricity
    price with its carbon (``effective_electricity_price``), as a network's
    is.
    """
    work = max(float(hpr_results.get("hpr_work") or 0.0), 0.0)
    price = effective_electricity_price(config.costing)
    electricity = work * price / 1000.0
    results = {
        **util_results,
        "utility_cost": float(util_results["utility_cost"]) + electricity,
        "machine_electricity_cost": electricity,
    }
    if util_results.get("utility_emissions") is not None:
        # Its emissions (t/y) count that electricity too, over the year.
        costing = config.costing
        results["utility_emissions"] = Value(
            util_results["utility_emissions"].to("t/y").value
            + work * float(costing.ele_emission_factor) * costing.annual_op_time / 1e3,
            "t/y",
        )
    return results


def _hpr_target_type(*, is_direct: bool, is_heat_pumping: bool) -> str:
    if is_direct:
        return TargetType.DHP.value if is_heat_pumping else TargetType.DR.value
    return TargetType.IHP.value if is_heat_pumping else TargetType.IR.value


def _hpr_target_model_cls(*, is_direct: bool, is_heat_pumping: bool):
    if is_direct:
        return DirectHeatPumpTarget if is_heat_pumping else DirectRefrigerationTarget
    return IndirectHeatPumpTarget if is_heat_pumping else IndirectRefrigerationTarget


def _get_hpr_targets(
    Q_hpr_target: float,
    T_vals: np.ndarray,
    H_hot: np.ndarray,
    H_cold: np.ndarray,
    config: Configuration,
    is_heat_pumping: bool,
    period_idx: int = 0,
    simulation_backend: str = "coolprop",
    search_budget: HPRSearchBudget | None = None,
    background_is_utility: bool = False,
    bill: CaseBill | None = None,
    free_level_counts: tuple[str, ...] = (),
) -> HeatPumpTargetOutputs:
    normalized_backend = normalize_hpr_simulation_backend(simulation_backend)
    args = construct_HPRTargetInputs(
        Q_hpr_target=Q_hpr_target,
        T_vals=T_vals,
        H_hot=np.abs(H_hot) * -1,
        H_cold=np.abs(H_cold),
        is_heat_pumping=is_heat_pumping,
        config=config,
        period_idx=period_idx,
        debug=False,
        simulation_backend=normalized_backend,
        search_budget=search_budget,
        background_is_utility=background_is_utility,
        bill=bill,
    )
    handler = _placement_handler(args.hpr_type)
    if getattr(args, "simulation_backend", normalized_backend) == "tespy":
        prepared_tespy = preflight_tespy_hpr_targeting(args)
        result = handler(
            args,
            prepared_tespy=prepared_tespy,
        )
    else:
        result = _paying_or_asked_for(
            lambda at: cheapest_of_level_counts(handler, at, free_level_counts), args
        )
    return translate_hpr_output(
        result,
        objective=objective_label(args),
        asked_loads=[float(Q_hpr_target)],
    )


def _paying_or_asked_for(search, args: HeatPumpTargetInputs):
    """What ``search`` finds for ``args``. Where no refrigerator pays, the
    cheapest that serves the whole load: it was asked for, and the target warns
    of what it costs (``_warn_if_dearer``)."""
    try:
        return search(args)
    except HPRTargetingError as error:
        if args.is_heat_pumping or not is_nothing_paying(error):
            raise
    return search(
        args.model_copy(
            update={"enforce_cooling_duty": True, "refrigeration_allowance": None}
        )
    )


def _warn_if_dearer(target, base_target) -> None:
    """Warn where a refrigerator costs more to run than the case's own cold
    utilities do."""
    with_it, without = float(target.utility_cost), float(base_target.utility_cost)
    if with_it > without * (1.0 + 1e-6) + 1e-6:
        warnings.warn(
            f"The refrigerator costs more than the case's own cold utilities: "
            f"{target.zone_name} pays {with_it:.2f} $/h with it and {without:.2f} "
            "$/h without. It is returned because its load was asked for.",
            UserWarning,
            stacklevel=2,
        )


def _get_hpr_target_summary(
    res: HeatPumpTargetOutputs,
    zone: Zone,
    *,
    period_id: str | None = None,
) -> dict:
    target_simulation_record = getattr(res, "target_simulation_record", None)
    if target_simulation_record is not None and period_id is not None:
        res = res.model_copy(
            update={
                "target_simulation_record": target_simulation_record.model_copy(
                    update={"period_id": period_id}
                )
            }
        )
    return {
        "hpr_cycle": str(zone.config.hpr.type),
        "hpr_simulation_backend": getattr(res, "simulation_backend", "coolprop"),
        "hpr_utility_total": res.utility_tot,
        "hpr_work": res.w_net,
        "hpr_external_utility": res.Q_ext,
        "hpr_ambient_hot": res.Q_amb_hot,
        "hpr_ambient_cold": res.Q_amb_cold,
        "hpr_cop": res.cop_h,
        "hpr_eta_he": res.eta_he,
        "hpr_operating_cost": res.hpr_operating_cost,
        "hpr_capital_cost": res.hpr_capital_cost,
        "hpr_annualized_capital_cost": res.hpr_annualized_capital_cost,
        "hpr_hot_utility_annualized_capital_cost": (
            res.hpr_hot_utility_annualized_capital_cost
        ),
        "hpr_refrigeration_annualized_capital_cost": (
            res.hpr_refrigeration_annualized_capital_cost
        ),
        "hpr_utility_annualized_capital_cost": res.hpr_utility_annualized_capital_cost,
        "hpr_total_annualized_cost": res.hpr_total_annualized_cost,
        "hpr_emissions": getattr(res, "hpr_emissions", None),
        "hpr_machine_capital_costs": getattr(res, "hpr_machine_capital_costs", None),
        "hpr_machine_annualized_capital_costs": getattr(
            res, "hpr_machine_annualized_capital_costs", None
        ),
        "hpr_success": res.success,
        # A shared multi-period solve records the periods it was designed for.
        "hpr_shared_design": bool(getattr(res, "period_ids", None)),
        "hpr_hot_streams": res.hpr_hot_streams,
        "hpr_cold_streams": res.hpr_cold_streams,
        "hpr_details": res,
    }


def _get_hpr_graphs(
    pt: ProblemTable,
    *,
    is_direct: bool,
    is_heat_pumping: bool,
) -> dict:
    graph_pt = deepcopy(pt)
    if not is_direct:
        graph_pt[ProblemTableLabel.H_NET_HOT] = pt[ProblemTableLabel.H_COLD_UT]
        graph_pt[ProblemTableLabel.H_NET_COLD] = pt[ProblemTableLabel.H_HOT_UT]
    net = (
        ProblemTableLabel.H_NET_HP if is_heat_pumping else ProblemTableLabel.H_NET_RFRG
    )
    hot = (
        ProblemTableLabel.H_HOT_HP if is_heat_pumping else ProblemTableLabel.H_HOT_RFRG
    )
    cold = (
        ProblemTableLabel.H_COLD_HP
        if is_heat_pumping
        else ProblemTableLabel.H_COLD_RFRG
    )
    return {
        (
            GraphType.NLP_HP if is_heat_pumping else GraphType.NLP_RFRG
        ).value: graph_pt.slice(
            [
                ProblemTableLabel.T,
                ProblemTableLabel.H_NET_HOT,
                ProblemTableLabel.H_NET_COLD,
                hot,
                cold,
            ]
        ),
        (
            GraphType.GCC_HP if is_heat_pumping else GraphType.GCC_RFRG
        ).value: graph_pt.slice(
            [ProblemTableLabel.T, ProblemTableLabel.H_NET_W_AIR, net]
        ),
    }


def _align_problem_table_column(
    *,
    target_temperatures: np.ndarray,
    source: ProblemTable,
    column: ProblemTableLabel,
) -> np.ndarray:
    """Align one shared-grid column while preserving duplicate target rows."""
    target = np.asarray(target_temperatures, dtype=float)
    source_temperatures = np.asarray(source[ProblemTableLabel.T], dtype=float)
    if (
        target.ndim != 1
        or source_temperatures.ndim != 1
        or not len(source_temperatures)
    ):
        raise ValueError(
            "HPR problem-table temperature grids must be non-empty 1D arrays."
        )
    distances = np.abs(target[:, None] - source_temperatures[None, :])
    source_indices = np.argmin(distances, axis=1)
    closest = distances[np.arange(len(target)), source_indices]
    # Two rows may lie the tolerance itself apart, give or take rounding.
    if np.any(np.round(closest, 12) > tol):
        raise ValueError(
            "HPR problem-table columns cannot be aligned to the shared "
            "temperature grid."
        )
    return np.asarray(source[column], dtype=float)[source_indices]


def _booked_reject(
    res: HeatPumpTargetOutputs,
    base_target,
    zone: Zone,
    period_idx: int,
    *,
    is_direct: bool,
) -> float:
    """The heat (kW) the condensers reject to air and to the case's cooling
    water, which is booked by duty on the utility that rejects heat to ambient
    (V-05); 0 where none does, and it is then left to the cold utilities by
    temperature."""
    rejected = sum(
        float(getattr(res, name, 0.0))
        for name in ("Q_amb_cold_condenser", "Q_water_condenser")
    )
    if rejected <= tol:
        return 0.0
    cold_utilities = with_ambient_sink(
        base_target.cold_utilities, zone.config, period_idx
    )
    if ambient_sink(cold_utilities, period_idx) is None:
        return 0.0
    if is_direct:
        return rejected
    # The search saw this heat miss the machine's load. A main may still take it:
    # at its own level, or for the heating that is not that load.
    away = machine_configuration(zone, on_process=False).hpr.dt_cont
    mains = wanted_of_the_mains(base_target)[0]
    return min(rejected, _not_taken(res.hpr_hot_streams, mains, away, period_idx))


def _condensers_ambient(
    res: HeatPumpTargetOutputs,
    rejected: float,
    water: Water | None,
    period_idx: int | None,
) -> StreamCollection:
    """The ``water`` and air that take the ``rejected`` heat (kW) of the
    condensers."""
    ambient = StreamCollection()
    to_water = min(rejected, float(getattr(res, "Q_water_condenser", 0.0)))
    if to_water > tol:
        ambient.add(
            Stream(
                name="WATER",
                supply_temperature=water.supply,
                target_temperature=water.target,
                heat_flow=to_water,
                delta_t_contribution=water.approach,
            )
        )
    to_air = rejected - to_water
    if to_air > tol:
        (whole,) = res.amb_streams.get_cold_streams()
        idx = period_idx or 0
        ambient.add(
            Stream(
                name=whole.name,
                supply_temperature=float(whole.supply_temperature[idx]),
                target_temperature=float(whole.target_temperature[idx]),
                heat_flow=to_air,
                delta_t_contribution=float(whole.delta_t_contribution[idx]),
            )
        )
    return ambient


_LATENT_BAND = 0.1  # K


def _supplied(
    machine: StreamCollection, duty: float, period_idx: int
) -> StreamCollection:
    """The streams that serve ``duty`` (kW) of a ``machine``'s side at its own
    levels: of its condensers from the coldest up, of its evaporators from the
    warmest down."""
    served = StreamCollection()
    side = machine.segment_numeric_view(period_idx)
    condensers = bool(side.is_hot.any())
    for i in np.argsort(side.t_min_star if condensers else -side.t_max_star):
        part = min(duty, float(side.heat_flow[i]))
        if part <= tol:
            continue
        low, high = float(side.t_min_star[i]), float(side.t_max_star[i])
        share = high - low
        # A latent level's band is too thin to cut.
        if share > _LATENT_BAND:
            share *= part / float(side.heat_flow[i])
        ends = (low, low + share) if condensers else (high, high - share)
        served.add(
            Stream(
                name=f"AIR_{i}",
                supply_temperature=ends[0],
                target_temperature=ends[1],
                heat_flow=part,
                delta_t_contribution=0.0,
            )
        )
        duty -= part
    return served


def _not_taken(condensers, hot_mains, dt_cont: float, period_idx: int) -> float:
    """The heat (kW) of a machine's ``condensers`` that none of the ``hot_mains``
    takes, at the levels the target lays them."""
    laid = _beside_mains(condensers, hot_mains, dt_cont, period_idx)
    levels = laid.segment_numeric_view(period_idx)
    side = utility_side(hot_mains, period_idx, is_hot=True, is_real_temperatures=True)
    uses = settled_uses(hot_mains, side, period_idx)
    *_, offered = net_heat(
        [piece for pieces in uses for piece in pieces if piece[2] > 0.0],
        list(zip(levels.t_max_star, levels.t_min_star, levels.heat_flow, strict=True)),
    )
    return float(offered[-1])


def _beside_mains(
    machine: StreamCollection, mains, dt_cont: float, period_idx: int
) -> StreamCollection:
    """A copy of a ``machine``'s side that keeps ``dt_cont`` (K) and the main's
    own approach to the last of the ``mains`` it meets: the hottest a condenser
    can raise, or the coldest an evaporator can draw on. It lies beyond a main
    that it cannot reach at that approach."""
    machine = _with_approach(machine, dt_cont)
    ends, levels = (view.numeric_view(period_idx) for view in (machine, mains))
    working = levels.heat_flow > tol
    approach = dt_cont + np.abs(levels.t_max_star - levels.t_max)[working]
    low, high = levels.t_min[working], levels.t_max[working]
    for i, stream in enumerate(machine):
        # Along the way its heat goes: a condenser's down, an evaporator's up.
        end, near, far = (
            (ends.t_max[i], low, high)
            if ends.is_hot[i]
            else (-ends.t_min[i], -high, -low)
        )
        at = np.minimum(end - approach, far)
        met = at >= near - tol
        stands_off, last = dt_cont, -np.inf
        if met.any():
            main = np.argmax(np.where(met, at, -np.inf))
            stands_off, last = approach[main], at[main]
            # The table joins points this close: a level that has one of its
            # ends moved to the main's would be wider, and hold more heat.
            if abs(end - far[main] - stands_off) <= 2.0 * tol:
                stands_off = end - far[main]
        missed = near[~met & (near > last)]
        if missed.size:
            stands_off = max(stands_off, end - missed.min())
        stream.delta_t_contribution = float(stands_off)
    return machine


def _with_approach(streams: StreamCollection, dt_cont: float) -> StreamCollection:
    """A copy of ``streams`` that keep ``dt_cont`` (K) to a process."""
    streams = streams.copy(deep=True)
    for stream in streams:
        stream.delta_t_contribution = dt_cont
    return streams


def _calc_hpr_cascade(
    pt: ProblemTable,
    res: HeatPumpTargetOutputs,
    is_T_vals_shifted: bool = True,
    is_heat_pumping: bool = True,
    period_idx: int | None = None,
    is_direct: bool = True,
    dt_cont: float = 0.0,
    rejected: float = 0.0,
    mains=None,
) -> ProblemTable:
    """``pt`` with the machine and its air laid against the process or the
    utilities. The machine's streams keep ``dt_cont`` (``HPR_DT_CONT``, K) to a
    process, as in the search, and to the ``mains`` (a base target's hot and
    cold utilities) also each main's own approach. The ``rejected`` heat (kW)
    of the condensers, which is booked by duty, leaves at their level."""
    machine_hot, machine_cold = res.hpr_hot_streams, res.hpr_cold_streams
    idx = period_idx or 0
    air_hot = res.amb_streams.get_hot_streams()
    if is_direct:
        machine_hot = _with_approach(machine_hot, dt_cont)
        machine_cold = _with_approach(machine_cold, dt_cont)
    else:
        machine_hot = _beside_mains(machine_hot, mains[0], dt_cont, idx)
        machine_cold = _beside_mains(machine_cold, mains[1], dt_cont, idx)
        # Beside a main an evaporator stands above the air that it draws on.
        air_hot = _supplied(machine_cold, float(res.Q_amb_hot), idx)
    air_cold = _supplied(machine_hot, rejected, idx)
    # Add new temperature intervals to the process heat cascade
    pt_hpr_grid = create_problem_table_with_t_int(
        streams=(machine_hot + machine_cold + air_hot + air_cold),
        is_shifted=is_T_vals_shifted,
        period_idx=period_idx,
    )
    pt.share_temperature_intervals(pt_hpr_grid)

    # Ambient air addition to the process stream set
    if is_direct:
        pt[ProblemTableLabel.H_NET_W_AIR] = pt[ProblemTableLabel.H_NET_A]
    else:
        # The mains as the search reads them (``wanted_of_the_mains``).
        wanted = get_process_heat_cascade(
            hot_streams=mains[1].get_hot_streams(invert_utility=True),
            cold_streams=mains[0].get_cold_streams(invert_utility=True),
            is_shifted=False,
            period_idx=period_idx,
        )
        pt.share_temperature_intervals(wanted)
        pt[ProblemTableLabel.H_NET_W_AIR] = _align_problem_table_column(
            target_temperatures=pt[ProblemTableLabel.T],
            source=wanted,
            column=ProblemTableLabel.H_NET,
        )
    # Air as a source of heat is free. Process heat rejected to air is left to
    # the cold utilities, which charge rejection to ambient at its price.
    if len(air_hot) > 0 or len(air_cold) > 0:
        pt_air = get_process_heat_cascade(
            hot_streams=air_hot,
            cold_streams=air_cold,
            is_shifted=is_T_vals_shifted,
            is_full_analysis=True,
            period_idx=period_idx,
        )
        pt.share_temperature_intervals(pt_air)
        target_temperatures = pt[ProblemTableLabel.T]
        pt[ProblemTableLabel.H_NET_W_AIR] += _align_problem_table_column(
            target_temperatures=target_temperatures,
            source=pt_air,
            column=ProblemTableLabel.H_NET,
        )
        pt[ProblemTableLabel.H_NET_HOT] += _align_problem_table_column(
            target_temperatures=target_temperatures,
            source=pt_air,
            column=ProblemTableLabel.H_NET_HOT,
        )
        pt[ProblemTableLabel.H_NET_COLD] += _align_problem_table_column(
            target_temperatures=target_temperatures,
            source=pt_air,
            column=ProblemTableLabel.H_NET_COLD,
        )

    # Heat pump or refrigeration cascade
    hpr_profile = get_utility_heat_cascade(
        T_int_vals=pt[ProblemTableLabel.T],
        hot_utilities=machine_hot,
        cold_utilities=machine_cold,
        is_shifted=is_T_vals_shifted,
        period_idx=period_idx,
    )
    hpr_updates = hpr_profile["updates"]
    if is_heat_pumping:
        pt.update(
            T_col=hpr_profile["T_col"],
            updates={
                ProblemTableLabel.H_NET_HP: hpr_updates[ProblemTableLabel.H_NET_UT],
                ProblemTableLabel.H_HOT_HP: hpr_updates[ProblemTableLabel.H_HOT_UT],
                ProblemTableLabel.H_COLD_HP: hpr_updates[ProblemTableLabel.H_COLD_UT],
            },
        )
    else:
        pt.update(
            T_col=hpr_profile["T_col"],
            updates={
                ProblemTableLabel.H_NET_RFRG: hpr_updates[ProblemTableLabel.H_NET_UT],
                ProblemTableLabel.H_HOT_RFRG: hpr_updates[ProblemTableLabel.H_HOT_UT],
                ProblemTableLabel.H_COLD_RFRG: hpr_updates[ProblemTableLabel.H_COLD_UT],
            },
        )

    return pt


def _placement_handler(hpr_type: str):
    """The registered cycle's placement optimiser for this ``HPR_TYPE``."""
    try:
        handlers = family_handlers(hpr_type)
    except ValueError:
        raise ValueError("No valid heat pump targeting type selected.") from None
    return resolve_handler(handlers.placement)


def _hpr_numerical_records(
    *,
    zone,
    base_target,
    res,
    profile,
    cooling_need,
    selected,
    rejected,
    water,
    period_id,
    period_idx,
    is_direct,
    is_heat_pumping,
):
    if is_direct:
        hot = zone.hot_streams.copy(deep=True)
        cold = zone.cold_streams.copy(deep=True)
        available_col = (
            ProblemTableLabel.H_NET_COLD
            if is_heat_pumping
            else ProblemTableLabel.H_NET_HOT
        )
        available = float(np.max(np.abs(base_target.pt[available_col])))
    else:
        hot_mains, cold_mains = wanted_of_the_mains(base_target)
        hot = cold_mains.get_hot_streams(invert_utility=True)
        cold = hot_mains.get_cold_streams(invert_utility=True)
        available = float(
            base_target.hot_utility_target
            if is_heat_pumping
            else base_target.cold_utility_target
        )
    # Process heat rejected to air is the residual's to place, as cold utility.
    hot = hot + res.hpr_hot_streams + res.amb_streams.get_hot_streams()
    cold = cold + res.hpr_cold_streams
    cold = cold + _condensers_ambient(res, rejected, water, period_idx)
    physical = get_process_heat_cascade(
        hot_streams=hot, cold_streams=cold, is_shifted=False, period_idx=period_idx
    )
    slices = []
    for side, streams in (("hot", hot), ("cold", cold)):
        for stream in streams:
            for part in stream.segments or (stream,):
                q = float(part.heat_flow[period_idx])
                if stream.is_active and q > 0:
                    slices.append(
                        HPRThermalSlice(
                            side=side,
                            supply_temperature=float(
                                part.supply_temperature[period_idx]
                            ),
                            target_temperature=float(
                                part.target_temperature[period_idx]
                            ),
                            duty=q,
                        )
                    )
    # A machine that is off in this period has no streams: 0 kW.
    qh, qc = (
        float(streams.sum_stream_attribute("heat_flow", idx=period_idx))
        if len(streams)
        else 0.0
        for streams in (res.hpr_hot_streams, res.hpr_cold_streams)
    )
    return {
        "hpr_load": HPRLoadSummary(
            mode="heat_pump" if is_heat_pumping else "refrigeration",
            available=available,
            selected=selected,
            achieved=min(selected, qh if is_heat_pumping else qc),
            cycle_heating=qh,
            cycle_cooling=qc,
            work=float(res.w_net),
            ambient_hot=float(res.Q_amb_hot),
            ambient_cold=float(res.Q_amb_cold),
        ),
        "hpr_residual": None
        # A zone without a stream leaves nothing to serve.
        if not len(physical[ProblemTableLabel.T])
        else HPRResidualData(
            profile=profile,
            period_id=str(
                period_id
                or next(k for k, v in zone.period_ids.items() if v == period_idx)
            ),
            mode="heat_pump" if is_heat_pumping else "refrigeration",
            physical_temperatures=tuple(physical[ProblemTableLabel.T]),
            physical_hot_composite=tuple(physical[ProblemTableLabel.H_HOT]),
            physical_cold_composite=tuple(physical[ProblemTableLabel.H_COLD]),
            thermal_slices=tuple(slices),
            rejected=rejected,
            cooling_need=cooling_need,
        ),
    }
