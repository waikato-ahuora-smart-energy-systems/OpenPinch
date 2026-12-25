"""Vapour-compression plus MVR cascade HP targeting."""

from __future__ import annotations

import copy
import logging

import numpy as np

from ....contracts.hpr import HPREvaluationMode, HPRTopologyIdentifier
from ..common.bundles import (
    ZERO_USEFUL_DUTY_REASON,
    HeatPumpTargetInputs,
    HPRBackendResult,
    HPRParsedState,
)
from ..common.encoding import (
    DutyAllocationRequest,
    decode_available_fractions,
    encode_available_fractions,
    limit_available_duty,
    map_T_arr_to_x_arr,
    map_x_arr_to_DT_arr,
    map_x_arr_to_T_arr,
)
from ..common.layout import HPRoptVectorLayout, clip_to_bounds
from ..common.shared import (
    cap_stage_condensing_temperatures,
    condensing_temperature_search_range,
    cycle_limits,
    evaluate_vapour_hpr_result,
    floor_stage_evaporating_temperatures,
    is_negligible_useful_duty,
    limit_parallel_pressure_ratios,
    post_solve_error,
    stage_refrigerants,
    subcritical_stage_condensing_temperatures,
    validate_vapour_hp_refrigerant_ls,
    vapour_seed_evaporating_temperatures,
)
from ..common.streams import get_Q_vals_at_T_hpr_from_bckgrd_profile
from ..common.topology import effective_topology
from ..cycles.cascade_vapour_compression_cycle import cascade_link_approaches
from ..cycles.vapour_compression_mvr_cascade import (
    MVR_FLUID,
    VapourCompressionMvrCascade,
)
from ..kink_search.search import KinkSearch
from ..optimisation_adapter import normalise_hpr_penalty_terms, solve_hpr_placement
from ..performance_maps.coolprop_preflight import (
    preflight_coolprop_fluid_names,
    preflight_coolprop_hpr_targeting,
    representative_hpr_point,
)
from ..performance_maps.target_records import build_coolprop_target_simulation_record

__all__ = [
    "optimise_vapour_compression_mvr_heat_pump_placement",
]

MAX_MVR_STAGE_LIFT = 20.0


_LOGGER = logging.getLogger(__name__)


def optimise_vapour_compression_mvr_heat_pump_placement(
    args: HeatPumpTargetInputs,
) -> HPRBackendResult:
    """Optimise a VC low-stage plus MVR high-stage placement."""
    if not getattr(args, "is_heat_pumping", True):
        raise ValueError(
            "Vapour compression with MVR cascade is heat-pump-only; "
            "refrigeration targets are not supported."
        )

    n_vc = _num_vc_stages(args)
    use_mvr_cascade_fluids(args)
    preflight_coolprop_fluid_names(args, HPRTopologyIdentifier.VAPOUR_COMPRESSION_MVR)
    args.refrigerant_ls = validate_vapour_hp_refrigerant_ls(n_vc, args)
    _, bnds = _get_vc_mvr_opt_setup(None, args)
    preflight_coolprop_hpr_targeting(
        args=args,
        state=_parse_vc_mvr_state_variables(representative_hpr_point(None, bnds), args),
        topology_id=HPRTopologyIdentifier.VAPOUR_COMPRESSION_MVR,
    )
    return solve_hpr_placement(
        f_obj=_compute_vc_mvr_system_obj,
        x0_ls=None,
        bnds=bnds,
        args=args,
        candidate_search=VC_MVR_KINK_SEARCH,
    )


def use_mvr_cascade_fluids(args: HeatPumpTargetInputs) -> None:
    """Let ``mvr_fluid_ls``, when given, replace the VC stage refrigerants.

    The MVR stages always run on water; ``mvr_fluid_ls`` (``HPR_MVR_FLUIDS``)
    names the fluids of the vapour compression stages below them, and the
    only ones a stage may take by temperature (``stage_refrigerants``).
    """
    fluids = _normalise_fluid_list(getattr(args, "mvr_fluid_ls", []))
    if fluids:
        args.refrigerant_ls = fluids
        args.refrigerant_candidates = list(fluids)


def _num_vc_stages(args: HeatPumpTargetInputs) -> int:
    return int(max(args.n_cond, args.n_evap))


def _num_mvr_stages(args: HeatPumpTargetInputs) -> int:
    n_mvr = int(getattr(args, "n_mvr", 1))
    if n_mvr < 1:
        raise ValueError("VC+MVR targeting requires at least one MVR stage.")
    return n_mvr


def _vc_mvr_layout(args: HeatPumpTargetInputs) -> HPRoptVectorLayout:
    n_vc = _num_vc_stages(args)
    n_mvr = _num_mvr_stages(args)
    return HPRoptVectorLayout(
        n_cond=n_vc,
        n_evap=n_vc,
        n_subcool=n_mvr + n_vc,
        n_heat_split=n_vc,
        n_ihx=n_vc,
        n_misc=1 + n_mvr + max(n_mvr - 1, 0),
    )


def _vc_mvr_idle_point(x: np.ndarray, args: HeatPumpTargetInputs) -> np.ndarray:
    """``x`` with the machine off: its levels kept, no process heat.

    The cycle at its lower bounds is infeasible rather than off.
    """
    off = np.asarray(x, dtype=float).copy()
    off[_vc_mvr_layout(args).heat_split_slice] = 0.0
    return off


def _get_vc_mvr_opt_setup(
    init_res: HPRBackendResult | None,
    args: HeatPumpTargetInputs,
) -> tuple[np.ndarray | None, list]:
    layout = _vc_mvr_layout(args)
    bnds = layout.build_bounds(
        x_cond=(0.0, 1.0),
        x_evap=(0.0, 1.0),
        x_subcool=(0.0, 1.0),
        x_heat_split=(0.0, 1.0),
        x_ihx=(0.0, 1.0),
        x_misc=(0.0, 1.0),
    )
    if init_res is None:
        return None, bnds

    n_vc = _num_vc_stages(args)
    n_mvr = _num_mvr_stages(args)
    T_cond_seed = _fit_stage_array(init_res.T_cond, n_vc)
    T_evap_seed = _fit_stage_array(
        vapour_seed_evaporating_temperatures(
            init_res.T_evap[::-1], args.dt_phase_change
        ),
        n_vc,
    )
    Q_heat_seed = _fit_stage_array(init_res.Q_cond, n_vc)
    # Seed and decode against the same subcritical range as cascade/parallel.
    x_cond = np.clip(
        map_T_arr_to_x_arr(T_cond_seed, *condensing_temperature_search_range(args)),
        0.0,
        1.0,
    )
    x_evap = map_T_arr_to_x_arr(T_evap_seed, args.T_hot[-1], args.T_hot[0])
    T_cond_carnot = map_x_arr_to_T_arr(
        x_cond, *condensing_temperature_search_range(args)
    )
    # The limits are those of the fluids the stages would run on at the
    # Carnot levels (``stage_refrigerants``): held to the positional ones,
    # the second stage of basic_pinch's 175.7 C seed was capped below
    # ammonia's critical point (review finding 18).
    seed_args = copy.copy(args)
    seed_args.refrigerant_ls = stage_refrigerants(
        map_x_arr_to_T_arr(x_evap, args.T_hot[-1], args.T_hot[0]),
        T_cond_carnot,
        args,
    )
    # The search penalises a pressure ratio over the limit: seed the closed
    # stages within it so even a small search starts unpenalised.
    T_cond_limited = subcritical_stage_condensing_temperatures(T_cond_carnot, seed_args)
    x_cond = np.clip(
        map_T_arr_to_x_arr(T_cond_limited, *condensing_temperature_search_range(args)),
        0.0,
        1.0,
    )
    T_evap_limited = limit_parallel_pressure_ratios(
        T_cond_limited,
        floor_stage_evaporating_temperatures(
            map_x_arr_to_T_arr(x_evap, args.T_hot[-1], args.T_hot[0]), seed_args
        ),
        seed_args,
    )
    x_evap = map_T_arr_to_x_arr(T_evap_limited[::-1], args.T_hot[-1], args.T_hot[0])
    x_subcool = np.zeros(n_mvr + n_vc, dtype=float)
    x_ihx = np.zeros(n_vc, dtype=float)
    x_mvr_source_split = np.array([0.5], dtype=float)
    x_mvr_lift = np.full(n_mvr, 0.5, dtype=float)
    x_mvr_process_split = np.zeros(max(n_mvr - 1, 0), dtype=float)
    x_misc = np.concatenate([x_mvr_source_split, x_mvr_lift, x_mvr_process_split])
    seed = dict(
        x_cond=x_cond,
        x_evap=x_evap,
        x_subcool=x_subcool,
        x_heat_split=np.ones(n_vc, dtype=float),
        x_ihx=x_ihx,
        x_misc=x_misc,
    )
    # Encode the seed duties against the availability at the seed's own
    # condensing temperatures, exactly as the search will decode them.
    Q_heat_available = _parse_vc_mvr_state_variables(
        layout.pack(**seed), args
    ).Q_heat_available
    seed["x_heat_split"] = encode_available_fractions(Q_heat_seed, Q_heat_available)
    return clip_to_bounds(layout.pack(**seed), bnds), bnds


def _parse_vc_mvr_state_variables(
    x: np.ndarray,
    args: HeatPumpTargetInputs,
) -> HPRParsedState:
    n_mvr = _num_mvr_stages(args)
    parts = _vc_mvr_layout(args).unpack(x)
    T_cond_vc = cap_stage_condensing_temperatures(
        map_x_arr_to_T_arr(parts["x_cond"], *condensing_temperature_search_range(args)),
        args,
    )
    T_evap_vc = floor_stage_evaporating_temperatures(
        map_x_arr_to_T_arr(
            parts["x_evap"],
            args.T_hot[-1],
            args.T_hot[0],
        ),
        args,
        # A stage may run on any listed fluid (``stage_refrigerants``).
        any_listed=True,
    )
    # Each vapour compression stage runs the fluid that suits its levels, as
    # a cascade's stages do; given by position, the default 3x2 machine ran
    # ammonia above its critical point on basic_pinch (review finding 18).
    fluids = stage_refrigerants(T_evap_vc, T_cond_vc, args)
    x_subcool_mvr = parts["x_subcool"][:n_mvr]
    x_subcool_vc = parts["x_subcool"][n_mvr:]
    dT_subcool_vc = map_x_arr_to_DT_arr(x_subcool_vc, T_cond_vc, T_evap_vc)
    dT_ihx_gas_side = map_x_arr_to_DT_arr(parts["x_ihx"], T_cond_vc, T_evap_vc)
    misc = parts["x_misc"]
    x_mvr_source_split = misc[0]
    dT_lift_mvr = misc[1 : 1 + n_mvr] * MAX_MVR_STAGE_LIFT
    x_mvr_process_split = misc[1 + n_mvr :]
    T_evap_mvr, T_cond_mvr = _derive_provisional_mvr_temperatures(
        T_cond_vc=T_cond_vc,
        dT_lift_mvr=dT_lift_mvr,
        # No approach where the top stage runs water, one fluid with the
        # MVR steam (user 2026-12-18).
        dt_cascade_hx=float(
            cascade_link_approaches([MVR_FLUID, fluids[0]], args.dt_cascade_hx)[0]
        ),
    )
    dT_subcool_mvr = x_subcool_mvr * dT_lift_mvr
    Q_heat_available = _available_duty(
        T_cond_vc, float(T_cond_mvr[-1]), float(x_mvr_source_split), args
    )
    Q_heat_base = float(
        decode_available_fractions(parts["x_heat_split"], Q_heat_available).sum()
    )
    return HPRParsedState(
        T_cond=np.concatenate([T_cond_mvr, T_cond_vc]),
        dT_subcool=np.concatenate([dT_subcool_mvr, dT_subcool_vc]),
        T_evap=np.concatenate([T_evap_mvr, T_evap_vc]),
        Q_cool=None,
        dT_ihx_gas_side=dT_ihx_gas_side,
        Q_heat_base=Q_heat_base,
        x_heat_split=parts["x_heat_split"],
        Q_heat_available=Q_heat_available,
        x_mvr_source_split=float(x_mvr_source_split),
        x_mvr_process_split=x_mvr_process_split,
        refrigerants=tuple(fluids),
    )


def _available_duty(
    T_cond_vc: np.ndarray,
    T_mvr: float,
    mvr_share: float,
    args: HeatPumpTargetInputs,
) -> np.ndarray:
    """The most heat each vapour compression stage can give the sink (kW).

    The top stage passes ``mvr_share`` of its heat to the MVR stages, which
    deliver it at up to ``T_mvr``. Only the rest is held to what the sink takes
    at the stage's own level; all of it is held to what it takes at ``T_mvr``.
    """

    def reach(T_top: float) -> np.ndarray:
        return get_Q_vals_at_T_hpr_from_bckgrd_profile(
            np.concatenate([[T_top], T_cond_vc[1:]]),
            args.T_cold,
            args.H_cold,
            is_cond=True,
        )

    Q_available = reach(T_cond_vc[0])
    if mvr_share > 0.0:
        most = reach(max(T_mvr, T_cond_vc[0]))[0]
        kept = 1.0 - mvr_share
        Q_available[0] = min(most, Q_available[0] / kept) if kept > 0.0 else most
    return limit_available_duty(Q_available, args.Q_heat_max)


def _build_and_solve_vc_mvr_cascade(
    state_vars: HPRParsedState, args: HeatPumpTargetInputs
) -> VapourCompressionMvrCascade:
    parsed = _unpack_vc_mvr_state(state_vars, args)
    hp = VapourCompressionMvrCascade()
    hp.solve(
        T_evap_vc=parsed["T_evap_vc"],
        T_cond_vc=parsed["T_cond_vc"],
        dT_lift_mvr=parsed["dT_lift_mvr"],
        duty_allocation=DutyAllocationRequest.from_state(state_vars),
        mvr_source_split=parsed["mvr_source_split"],
        mvr_process_split=parsed["mvr_process_split"],
        dT_subcool_vc=parsed["dT_subcool_vc"],
        dT_subcool_mvr=parsed["dT_subcool_mvr"],
        dT_ihx_gas_side_vc=state_vars.dT_ihx_gas_side,
        dt_ihx=args.dt_hp_ihx,
        limits=cycle_limits(args),
        eta_comp=args.eta_comp,
        eta_mvr_comp=args.eta_mvr_comp,
        eta_motor=args.eta_mvr_motor,
        eta_vc_motor=args.eta_motor,
        refrigerant=list(state_vars.refrigerants or args.refrigerant_ls),
        dt_cascade_hx=args.dt_cascade_hx,
        dtcont=args.dtcont_hp,
    )
    return hp


def _vc_mvr_streams(x: np.ndarray, args: HeatPumpTargetInputs):
    """The machine's streams at ``x`` as plain numbers, not costed; ``None``
    where the cycle does not solve."""
    try:
        hp = _build_and_solve_vc_mvr_cascade(
            _parse_vc_mvr_state_variables(x, args), args
        )
        if not hp.solved:
            return None
        return hp.build_stream_collection(
            include_cond=True,
            include_evap=True,
            is_process_stream=False,
            dtcont=args.dtcont_hp,
            numeric=True,
        )
    except ValueError:
        return None


def _vc_mvr_stages(state_vars: HPRParsedState, args: HeatPumpTargetInputs):
    """Each vapour compression unit's fluid, evaporating and condensing
    temperature (degC) and subcooling (K), as the cycle runs them."""
    first = _num_mvr_stages(args)
    return list(
        zip(
            state_vars.refrigerants,
            state_vars.T_evap[first:].tolist(),
            state_vars.T_cond[first:].tolist(),
            state_vars.dT_subcool[first:].tolist(),
        )
    )


# The only search of a VC+MVR machine's design.
VC_MVR_KINK_SEARCH = KinkSearch(
    layout_of=_vc_mvr_layout,
    parse=_parse_vc_mvr_state_variables,
    streams_of=_vc_mvr_streams,
    stages_of=_vc_mvr_stages,
    feeds_mvr=True,
)


def _compute_vc_mvr_system_obj(
    x: np.ndarray,
    args: HeatPumpTargetInputs,
    *,
    debug: bool = False,
    artifact_mode: HPREvaluationMode = HPREvaluationMode.FINAL,
) -> HPRBackendResult:
    if not getattr(args, "is_heat_pumping", True):
        return HPRBackendResult.failure(
            reason=(
                "Vapour compression with MVR cascade is heat-pump-only; "
                "refrigeration targets are not supported."
            )
        )

    state_vars = _parse_vc_mvr_state_variables(x, args)
    if not isinstance(state_vars, HPRParsedState):
        state_vars = HPRParsedState.model_validate(state_vars)

    cycle_evaluated = False
    try:
        hp = _build_and_solve_vc_mvr_cascade(state_vars, args)
        if not hp.solved:
            return _finite_failed_vc_mvr_result(
                reason="VC+MVR cascade candidate is infeasible.",
                state=state_vars,
                work=hp.work,
                penalty_terms=hp.penalty,
                args=args,
            )

        solved_state = _build_solved_vc_mvr_state(state_vars, hp, args)
        hpr_streams = hp.build_stream_collection(
            include_cond=True,
            include_evap=True,
            is_process_stream=False,
            dtcont=args.dtcont_hp,
            numeric=artifact_mode is HPREvaluationMode.SEARCH,
        )
        cycle_evaluated = True
        w_hpr = hp.work
        if not np.isfinite(hp.Q_heat) or hp.Q_heat < 0.0:
            return HPRBackendResult.failure(reason="Cycle delivers negative duty.")
        if (
            is_negligible_useful_duty(hp.Q_heat, args)
            and artifact_mode is HPREvaluationMode.FINAL
        ):
            return HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON)
        cop = hp.Q_heat / w_hpr if w_hpr > 0 else 1.0
        Q_heat_ordered, Q_cool_ordered = _order_vc_mvr_result_duties(hp, args)
        result = evaluate_vapour_hpr_result(
            args=args,
            state=solved_state,
            work=w_hpr,
            work_arr=_order_vc_mvr_work(hp, args),
            Q_heat=Q_heat_ordered,
            Q_cool=Q_cool_ordered,
            cop_h=cop,
            hpr_streams=hpr_streams,
            model=hp,
            penalty_terms=hp.penalty,
            dT_subcool=solved_state.dT_subcool,
            machines=[[*hp.vc_cycles, *hp.mvr_cycles]],
            debug=debug,
            artifact_mode=artifact_mode,
        )
        record = (
            build_coolprop_target_simulation_record(
                args=args,
                state=solved_state,
                cycle=hp,
                topology_id=HPRTopologyIdentifier.VAPOUR_COMPRESSION_MVR,
            )
            if artifact_mode is HPREvaluationMode.FINAL
            else None
        )
        return result.with_updates(
            simulation_backend=(
                "coolprop" if artifact_mode is HPREvaluationMode.FINAL else None
            ),
            target_simulation_record=record,
            effective_topology=(
                effective_topology(hp, args)
                if artifact_mode is HPREvaluationMode.FINAL
                else None
            ),
        )
    except ValueError as exc:
        if cycle_evaluated:
            # A post-solve error is a contract defect, not an infeasible
            # candidate, so it surfaces in every mode, naming where it arose.
            raise post_solve_error("VC+MVR", x, artifact_mode, exc) from exc
        if debug:
            # Debug mode reports the failure but must not change the outcome.
            _LOGGER.debug("VC+MVR candidate failed: %s", exc)
        fallback_work = max(float(state_vars.Q_heat_base or 0.0), 1.0)
        return _finite_failed_vc_mvr_result(
            reason=str(exc),
            state=state_vars,
            work=fallback_work,
            penalty_terms=[fallback_work],
            args=args,
        )


def _finite_failed_vc_mvr_result(
    *,
    reason: str,
    state: HPRParsedState,
    work: float,
    penalty_terms: list[float],
    args: HeatPumpTargetInputs,
) -> HPRBackendResult:
    work = max(float(work), 1.0)
    penalty = float(
        np.maximum(
            np.asarray(normalise_hpr_penalty_terms(penalty_terms), dtype=float),
            0.0,
        ).sum()
    )
    obj = (work + penalty) / max(float(args.Q_hpr_target), 1.0)
    return HPRBackendResult(
        obj=float(obj),
        utility_tot=float(work + penalty),
        w_net=float(work),
        w_hpr=float(work),
        Q_ext_heat=0.0,
        Q_ext_cold=0.0,
        Q_amb_hot=state.Q_amb_hot,
        Q_amb_cold=state.Q_amb_cold,
        success=False,
        failure_reason=reason,
    )


def _fit_stage_array(values, size: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0:
        return np.zeros(size, dtype=float)
    if arr.size >= size:
        return arr[:size]
    return np.concatenate([arr, np.full(size - arr.size, arr[-1], dtype=float)])


def _normalise_fluid_list(values) -> list[str]:
    if isinstance(values, str):
        values = [values]
    fluids = [str(value).strip() for value in values if str(value).strip()]
    return fluids


def _derive_provisional_mvr_temperatures(
    *,
    T_cond_vc: np.ndarray,
    dT_lift_mvr: np.ndarray,
    dt_cascade_hx: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Provisional serial MVR temperatures before the VC profile is solved."""
    T_evap_mvr = np.empty_like(dT_lift_mvr, dtype=float)
    T_cond_mvr = np.empty_like(dT_lift_mvr, dtype=float)
    T_evap_mvr[0] = T_cond_vc[0] - float(dt_cascade_hx)
    for j, lift in enumerate(dT_lift_mvr):
        T_cond_mvr[j] = T_evap_mvr[j] + lift
        if j + 1 < dT_lift_mvr.size:
            T_evap_mvr[j + 1] = T_cond_mvr[j]
    return T_evap_mvr, T_cond_mvr


def _build_solved_vc_mvr_state(
    state: HPRParsedState,
    hp: VapourCompressionMvrCascade,
    args: HeatPumpTargetInputs,
) -> HPRParsedState:
    """Replace provisional MVR temperatures with solved cascade temperatures."""
    n_vc = _num_vc_stages(args)
    n_mvr = _num_mvr_stages(args)
    parsed = _unpack_vc_mvr_state(state, args)
    dT_subcool_mvr = np.array(
        [cycle.dT_subcool for cycle in hp.mvr_cycles],
        dtype=float,
    )
    dT_subcool_vc = np.array(
        [cycle.dT_subcool for cycle in hp.vc_cycles],
        dtype=float,
    )
    if dT_subcool_mvr.size != n_mvr or dT_subcool_vc.size != n_vc:
        raise ValueError("Solved VC+MVR stage counts do not match targeting inputs.")
    return state.model_copy(
        update={
            "T_cond": np.concatenate([hp.T_cond_mvr, parsed["T_cond_vc"]]),
            "T_evap": np.concatenate([hp.T_evap_mvr, parsed["T_evap_vc"]]),
            "dT_subcool": np.concatenate([dT_subcool_mvr, dT_subcool_vc]),
        }
    )


def _order_vc_mvr_result_duties(
    hp: VapourCompressionMvrCascade,
    args: HeatPumpTargetInputs,
) -> tuple[np.ndarray, np.ndarray]:
    """Return result duties in the shared [MVR, VC] temperature order."""
    n_vc = _num_vc_stages(args)
    return (
        np.concatenate([hp.Q_heat_arr[n_vc:], hp.Q_heat_arr[:n_vc]]),
        np.concatenate([hp.Q_cool_arr[n_vc:], hp.Q_cool_arr[:n_vc]]),
    )


def _order_vc_mvr_work(
    hp: VapourCompressionMvrCascade,
    args: HeatPumpTargetInputs,
) -> np.ndarray:
    """Return per-stage work in the shared [MVR, VC] temperature order."""
    n_vc = _num_vc_stages(args)
    return np.concatenate([hp.work_arr[n_vc:], hp.work_arr[:n_vc]])


def _unpack_vc_mvr_state(
    state: HPRParsedState,
    args: HeatPumpTargetInputs,
) -> dict[str, np.ndarray]:
    n_vc = _num_vc_stages(args)
    n_mvr = _num_mvr_stages(args)
    T_cond = state.T_cond
    T_evap = state.T_evap
    dT_subcool = state.dT_subcool
    if T_cond is None or T_evap is None or dT_subcool is None:
        raise ValueError("VC+MVR parsed state must include stage temperature arrays.")
    expected_temperature_size = n_mvr + n_vc
    if T_cond.size != expected_temperature_size:
        raise ValueError(
            "VC+MVR parsed condenser temperatures must include VC and MVR stages."
        )
    if T_evap.size != expected_temperature_size:
        raise ValueError(
            "VC+MVR parsed evaporator temperatures must include VC and MVR stages."
        )
    if state.x_heat_split is None or state.x_heat_split.size != n_vc:
        raise ValueError(
            "VC+MVR parsed heat state must include VC heat split fractions."
        )
    if dT_subcool.size != expected_temperature_size:
        raise ValueError("VC+MVR parsed subcooling must include MVR and VC stages.")
    return {
        "T_cond_mvr": T_cond[:n_mvr],
        "T_cond_vc": T_cond[n_mvr:],
        "T_evap_mvr": T_evap[:n_mvr],
        "T_evap_vc": T_evap[n_mvr:],
        "dT_subcool_mvr": dT_subcool[:n_mvr],
        "dT_subcool_vc": dT_subcool[n_mvr:],
        "mvr_source_split": float(state.x_mvr_source_split),
        "mvr_process_split": state.x_mvr_process_split,
        "dT_lift_mvr": T_cond[:n_mvr] - T_evap[:n_mvr],
    }
