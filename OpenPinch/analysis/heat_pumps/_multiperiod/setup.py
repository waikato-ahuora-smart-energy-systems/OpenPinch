"""Build cycle-specific optimisation inputs for a shared HPR design."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from functools import partial

import numpy as np

from ....domain.enums import HeatPumpAndRefrigerationCycle
from ..common.bundles import HPRPeriodCase
from ..common.encoding import decode_available_fractions, encode_available_fractions
from ..common.shared import validate_vapour_hp_refrigerant_ls
from ..cycles.registry import family_handlers, resolve_handler
from ..optimisation_adapter import initialise_hpr_seed, run_hpr_candidate_search
from ..performance_maps.coolprop_preflight import (
    preflight_coolprop_fluid_names,
    preflight_coolprop_hpr_targeting,
    representative_hpr_point,
)
from ..targeting import cascade_vapour_compression, vapour_compression_mvr
from ..targeting.cascade_carnot import (
    _cascade_carnot_layout,
    _compute_cascade_carnot_cycle_obj,
    _get_cascade_carnot_hp_opt_setup,
    _parse_cascade_carnot_cycle_state_variables,
    optimise_cascade_carnot_heat_pump_placement,
)
from ..targeting.cascade_vapour_compression import (
    _cascade_idle_point,
    _cascade_layout,
    _cascade_stage_preflight_state,
    _compute_cascade_hp_system_obj,
    _get_cascade_hp_opt_setup,
    _parse_cascade_hp_state_variables,
)
from ..targeting.parallel_carnot import (
    _compute_parallel_carnot_hp_opt_obj,
    _get_parallel_carnot_hp_opt_setup,
    _parallel_carnot_layout,
    _parse_parallel_carnot_hp_state_variables,
    optimise_parallel_carnot_heat_pump_placement,
)
from ..targeting.parallel_vapour_compression import (
    _compute_parallel_hp_system_obj,
    _get_parallel_hp_opt_setup,
    _parallel_layout,
    _parse_parallel_hp_state_temperatures,
)
from ..targeting.vapour_compression_mvr import (
    _compute_vc_mvr_system_obj,
    _get_vc_mvr_opt_setup,
    _num_vc_stages,
    _parse_vc_mvr_state_variables,
    _vc_mvr_idle_point,
    _vc_mvr_layout,
    use_mvr_cascade_fluids,
)


def get_multiperiod_hpr_optimisation_setup(
    period_cases: list[HPRPeriodCase],
    *,
    selected_case: HPRPeriodCase,
    preflight: bool = True,
) -> tuple[np.ndarray | None, list, Callable, bool]:
    """Return starts, bounds, the period objective and whether the shared
    design is one installed machine, designed and operated per period
    (vapour compression cycles), rather than one shared vector (Carnot).

    The selected case's model family picks the setup from the cycle registry.
    ``preflight`` checks every period's CoolProp fluids and a representative
    state; a setup built again for another selected period skips it.
    """
    hpr_type = selected_case.args.hpr_type
    try:
        handlers = family_handlers(hpr_type)
    except ValueError:
        raise ValueError("No valid heat pump targeting type selected.") from None
    if handlers.multiperiod_setup is None:
        raise NotImplementedError(
            f"{hpr_type} HPR targeting is not supported for multi-period optimisation."
        )
    handler = resolve_handler(handlers.multiperiod_setup)
    if "preflight" not in inspect.signature(handler).parameters:
        # A setup registered with the two-argument protocol preflights itself.
        return handler(period_cases, selected_case)
    return handler(period_cases, selected_case, preflight=preflight)


def period_design_search(hpr_type: str) -> Callable:
    """The search of one period's own design, as a single-period target of the
    cycle runs it."""
    if hpr_type == HeatPumpAndRefrigerationCycle.VapourCompMVR.value:
        return vapour_compression_mvr.VC_MVR_KINK_SEARCH
    if hpr_type == HeatPumpAndRefrigerationCycle.CascadeVapourComp.value:
        return cascade_vapour_compression.CASCADE_KINK_SEARCH
    return run_hpr_candidate_search


def multiperiod_idle_point(hpr_type: str) -> Callable | None:
    """The cycle's machine off (``x, args -> x``) where its lower bounds are
    not; ``None`` where they are."""
    if hpr_type == HeatPumpAndRefrigerationCycle.VapourCompMVR.value:
        return _vc_mvr_idle_point
    if hpr_type == HeatPumpAndRefrigerationCycle.CascadeVapourComp.value:
        return _cascade_idle_point
    return None


def multiperiod_same_duty_point(hpr_type: str) -> Callable | None:
    """The cycle's design carried from one period to another at the same
    duties (``x, from_args, args -> x``); ``None`` for a cycle without one."""
    family = _SAME_DUTY_FAMILIES.get(hpr_type)
    if family is None:
        return None
    layout, parse = family
    return partial(_same_duty_point, layout=layout, parse=parse)


# Each cycle's vector layout and decoding, by cycle type.
_SAME_DUTY_FAMILIES = {
    HeatPumpAndRefrigerationCycle.CascadeVapourComp.value: (
        _cascade_layout,
        _parse_cascade_hp_state_variables,
    ),
    HeatPumpAndRefrigerationCycle.ParallelVapourComp.value: (
        _parallel_layout,
        _parse_parallel_hp_state_temperatures,
    ),
    HeatPumpAndRefrigerationCycle.VapourCompMVR.value: (
        _vc_mvr_layout,
        _parse_vc_mvr_state_variables,
    ),
    HeatPumpAndRefrigerationCycle.CascadeCarnot.value: (
        _cascade_carnot_layout,
        _parse_cascade_carnot_cycle_state_variables,
    ),
    HeatPumpAndRefrigerationCycle.ParallelCarnot.value: (
        _parallel_carnot_layout,
        _parse_parallel_carnot_hp_state_variables,
    ),
}


def _same_duty_point(
    x: np.ndarray, from_args, args, *, layout: Callable, parse: Callable
) -> np.ndarray:
    """``x`` serving in ``args``'s period the stage duties it serves in
    ``from_args``'s period, its levels kept.

    A design holds each stage's duty as a fraction of the duty available at
    its level in its period; each fraction is re-encoded against what is
    available at the same level in ``args``'s period, a duty over that
    encoding as all of it.
    """
    point = np.asarray(x, dtype=float).copy()
    there, here = parse(point, from_args), parse(point, args)
    slices = layout(args)
    for part, split, available, here_available in (
        (
            slices.heat_split_slice,
            there.x_heat_split,
            there.Q_heat_available,
            here.Q_heat_available,
        ),
        (
            slices.cool_split_slice,
            there.x_cool_split,
            there.Q_cool_available,
            here.Q_cool_available,
        ),
    ):
        if split is None or available is None or here_available is None:
            continue
        point[part] = encode_available_fractions(
            decode_available_fractions(split, available), here_available
        )
    return point


def _preflight_fluid_names(period_cases, topology_id: str) -> None:
    for case in period_cases:
        if case.args.simulation_backend == "coolprop":
            preflight_coolprop_fluid_names(case.args, topology_id)


def _cascade_carnot_setup(period_cases, selected_case, *, preflight=True):
    x0_ls, bounds = _get_cascade_carnot_hp_opt_setup(selected_case.args)
    return x0_ls, bounds, _compute_cascade_carnot_cycle_obj, True


def _parallel_carnot_setup(period_cases, selected_case, *, preflight=True):
    n_stages = max(selected_case.args.n_cond, selected_case.args.n_evap)
    for case in period_cases:
        case.args.n_cond = case.args.n_evap = n_stages
    x0_ls, bounds = _get_parallel_carnot_hp_opt_setup(selected_case.args)
    return x0_ls, bounds, _compute_parallel_carnot_hp_opt_obj, True


def _cascade_vapour_compression_setup(period_cases, selected_case, *, preflight=True):
    if preflight:
        _preflight_fluid_names(period_cases, "cascade_vapour_compression")
    num_stages = int(selected_case.args.n_cond + selected_case.args.n_evap - 1)
    initial_result = initialise_hpr_seed(
        optimise_cascade_carnot_heat_pump_placement, selected_case.args
    )
    for case in period_cases:
        case.args.refrigerant_ls = validate_vapour_hp_refrigerant_ls(
            num_stages,
            case.args,
        )
        # One installed machine runs every period, so its stages keep these
        # fluids, one per stage, rather than each period choosing its own
        # (``stage_refrigerants``).
        case.args.do_refrigerant_sort = False
    x0_ls, bounds = _get_cascade_hp_opt_setup(
        initial_result,
        selected_case.args,
    )
    if preflight and selected_case.args.simulation_backend == "coolprop":
        point = representative_hpr_point(x0_ls, bounds)
        for case in period_cases:
            state = _parse_cascade_hp_state_variables(point, case.args)
            preflight_coolprop_hpr_targeting(
                args=case.args,
                state=_cascade_stage_preflight_state(state, case.args),
                topology_id="cascade_vapour_compression",
            )
    return x0_ls, bounds, _compute_cascade_hp_system_obj, True


def _parallel_vapour_compression_setup(period_cases, selected_case, *, preflight=True):
    if preflight:
        _preflight_fluid_names(period_cases, "parallel_vapour_compression")
    num_stages = max(selected_case.args.n_cond, selected_case.args.n_evap)
    for case in period_cases:
        case.args.n_cond = case.args.n_evap = int(num_stages)
    initial_result = initialise_hpr_seed(
        optimise_parallel_carnot_heat_pump_placement, selected_case.args
    )
    for case in period_cases:
        case.args.refrigerant_ls = validate_vapour_hp_refrigerant_ls(
            int(num_stages),
            case.args,
        )
    x0_ls, bounds = _get_parallel_hp_opt_setup(
        initial_result,
        selected_case.args,
    )
    if preflight and selected_case.args.simulation_backend == "coolprop":
        point = representative_hpr_point(x0_ls, bounds)
        for case in period_cases:
            preflight_coolprop_hpr_targeting(
                args=case.args,
                state=_parse_parallel_hp_state_temperatures(point, case.args),
                topology_id="parallel_vapour_compression",
            )
    return x0_ls, bounds, _compute_parallel_hp_system_obj, True


def _vapour_compression_mvr_setup(period_cases, selected_case, *, preflight=True):
    for case in period_cases:
        use_mvr_cascade_fluids(case.args)
    if preflight:
        _preflight_fluid_names(period_cases, "vapour_compression_mvr")
    if not selected_case.args.is_heat_pumping:
        raise ValueError(
            "Vapour compression with MVR cascade is heat-pump-only; "
            "refrigeration targets are not supported."
        )
    n_vc = _num_vc_stages(selected_case.args)
    initial_result = initialise_hpr_seed(
        optimise_cascade_carnot_heat_pump_placement, selected_case.args
    )
    for case in period_cases:
        case.args.refrigerant_ls = validate_vapour_hp_refrigerant_ls(
            n_vc,
            case.args,
        )
        # One installed machine runs every period, so its stages keep these
        # fluids rather than each period choosing its own, as a cascade's.
        case.args.do_refrigerant_sort = False
    x0_ls, bounds = _get_vc_mvr_opt_setup(initial_result, selected_case.args)
    if preflight and selected_case.args.simulation_backend == "coolprop":
        point = representative_hpr_point(x0_ls, bounds)
        for case in period_cases:
            preflight_coolprop_hpr_targeting(
                args=case.args,
                state=_parse_vc_mvr_state_variables(point, case.args),
                topology_id="vapour_compression_mvr",
            )
    return x0_ls, bounds, _compute_vc_mvr_system_obj, True


__all__ = ["get_multiperiod_hpr_optimisation_setup"]
