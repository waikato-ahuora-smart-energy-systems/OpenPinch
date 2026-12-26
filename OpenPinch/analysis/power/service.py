"""Utility routines for estimating turbine cogeneration targets."""

from __future__ import annotations

import warnings
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from ...contracts.turbine import TurbineSolveResult
from ...domain.configuration import T_CRIT, Configuration, tol
from ...domain.enums import CogenerationTarget, TargetType
from ...domain.value import Value
from ..economics import effective_price
from ..numerics import get_period_index
from ..targeting.context import (
    clone_target_with_zone_settings,
    format_selected_period_suffix,
    normalize_base_target_type,
    prepare_enrichment_run,
    target_matches_requested_period,
)
from ..targeting.utilities import accounted_emission_factor
from ..thermodynamics.water import psat_T
from .steam_turbine import MultiStageSteamTurbine

if TYPE_CHECKING:
    import numpy as np

    from ...domain.stream import Stream

__all__ = [
    "get_power_cogeneration_above_pinch",
    "get_power_cogeneration_below_pinch",
    "run_power_cogeneration_service",
]

_COGENERATION_TARGET_ORDER = (
    TargetType.II.value,
    TargetType.IHP.value,
    TargetType.IR.value,
    TargetType.DHP.value,
    TargetType.DR.value,
    TargetType.DI.value,
)


def get_power_cogeneration_above_pinch(
    target: CogenerationTarget,
    args: dict | None = None,
) -> CogenerationTarget:
    """Calculate above-Pinch cogeneration for a compatible thermal target object."""
    turbine_params = _prepare_turbine_parameters(target.config)
    period_ids = getattr(target, "period_ids", None)
    period_args = dict(args or {})
    if not period_ids and "period_idx" in period_args:
        period_args.pop("period_id", None)
    idx, sid = get_period_index(
        period_ids=period_ids,
        args=period_args,
    )
    utility_data = _preprocess_utilities(target, turbine_params, idx=idx)
    if utility_data is None:
        # A target reused through base_target must not keep its earlier run.
        target.work_target = None
        target.turbine_efficiency_target = None
        target.turbine_converged = None
        target.turbine_diagnostics = []
        target.turbine_result = None
        target.power_value_change = None
        target.power_emissions_change = None
        warnings.warn(
            f"Cogeneration target {target.name!r}"
            f"{format_selected_period_suffix({'period_id': target.period_id})} "
            "has no turbine work: "
            f"{_why_no_turbine_work(target, turbine_params, idx=idx)}.",
            UserWarning,
            stacklevel=2,
        )
        return target

    turbine = MultiStageSteamTurbine()
    total_work, details = turbine.solve(
        utility_data["stage_temperatures"],
        utility_data["stage_heat_flows"],
        mode="above_pinch",
        T_in=turbine_params["T_in"],
        P_in=turbine_params["P_in"],
        model=turbine_params["model"],
        min_eff=turbine_params["min_eff"],
        load_frac=turbine_params["load_frac"],
        mech_eff=turbine_params["mech_eff"],
        is_high_p_cond_flash=turbine_params["is_high_p_cond_flash"],
    )

    target.work_target = total_work
    target.turbine_efficiency_target = details["overall_efficiency"]
    target.turbine_converged = details["converged"]
    target.turbine_diagnostics = details["diagnostics"]
    target.turbine_result = _result_with_utility_indices(
        turbine.result, utility_data["source_indices"]
    )
    target.power_value_change, target.power_emissions_change = _power_economics(
        target, total_work, utility_data, idx=idx
    )
    notes = _stage_notes(target, turbine_params, idx=idx)
    for message in (*details["diagnostics"], *notes):
        warnings.warn(
            f"Cogeneration target {target.name!r}"
            f"{format_selected_period_suffix({'period_id': target.period_id})}: "
            f"{message}",
            UserWarning,
            stacklevel=2,
        )
    return target


def get_power_cogeneration_below_pinch(
    temperatures: np.ndarray,
    heat_flows: np.ndarray,
    *,
    config: Configuration | None = None,
    T_sink: float | None = None,
) -> tuple[float, dict]:
    """Solve a below Pinch turbine target against an environmental sink."""
    config = config or Configuration()
    turbine_params = _prepare_turbine_parameters(config)
    sink_temperature = (
        config.environment.temperature if T_sink is None else float(T_sink)
    )

    turbine = MultiStageSteamTurbine()
    return turbine.solve(
        temperatures,
        heat_flows,
        mode="below_pinch",
        T_sink=sink_temperature,
        model=turbine_params["model"],
        min_eff=turbine_params["min_eff"],
        load_frac=turbine_params["load_frac"],
        mech_eff=turbine_params["mech_eff"],
        is_high_p_cond_flash=turbine_params["is_high_p_cond_flash"],
    )


def run_power_cogeneration_service(
    zone,
    args: dict | None = None,
    *,
    refresh_services: dict[str, object],
    cogeneration_func=get_power_cogeneration_above_pinch,
):
    """Post-process one compatible target in service preference order."""
    runtime_args, compare_args, explicit_target_type = prepare_enrichment_run(
        zone, args, _COGENERATION_TARGET_ORDER, service="cogeneration"
    )
    zone._selected_cogeneration_target_type = None

    for target_type in _get_cogeneration_candidate_order(explicit_target_type):
        target = _ensure_cogeneration_target(
            zone,
            target_type=target_type,
            refresh_args=runtime_args,
            compare_args=compare_args,
            refresh_services=refresh_services,
            # A base that the caller names is used as it was made.
            config=zone.config if explicit_target_type is None else None,
        )
        if target is None:
            if explicit_target_type is not None:
                raise RuntimeError(
                    "Cogeneration could not produce target "
                    f"{target_type!r} for zone {zone.name!r}"
                    f"{format_selected_period_suffix(runtime_args)}."
                )
            continue

        target = clone_target_with_zone_settings(target, zone, prefix="POWER_")
        cogeneration_func(target, args=runtime_args)
        zone.add_target(target, invalidate_dependents=False)
        zone._selected_cogeneration_target_type = target_type
        return zone

    raise RuntimeError(
        "Cogeneration could not find a compatible target for zone "
        f"{zone.name!r}{format_selected_period_suffix(runtime_args)} "
        f"using implicit order {' -> '.join(_COGENERATION_TARGET_ORDER)}."
    )


_normalize_cogeneration_base_target_type = partial(
    normalize_base_target_type,
    supported=_COGENERATION_TARGET_ORDER,
    service="cogeneration",
)


def _get_cogeneration_candidate_order(
    base_target_type: str | None,
) -> tuple[str, ...]:
    """Return the exact cogeneration target search order for this call."""
    if base_target_type is not None:
        return (base_target_type,)
    return _COGENERATION_TARGET_ORDER


def _ensure_cogeneration_target(
    zone,
    *,
    target_type: str,
    refresh_args: dict | None,
    compare_args: dict | None,
    refresh_services: dict[str, object],
    config: Configuration | None = None,
):
    """Ensure one compatible target family exists for the requested state, and
    for the settings of ``config`` where it is given."""
    target = zone.targets.get(target_type)
    if target_matches_requested_period(
        target,
        args=compare_args,
        period_ids=getattr(zone, "period_ids", None),
        config=config,
    ):
        return target

    refresh_service = refresh_services.get(target_type)
    if refresh_service is None:
        return None

    refresh_service(zone, refresh_args)
    refreshed_target = zone.targets.get(target_type)
    if target_matches_requested_period(
        refreshed_target,
        args=compare_args,
        period_ids=getattr(zone, "period_ids", None),
        config=zone.config,
    ):
        return refreshed_target
    return None


def _prepare_turbine_parameters(config: Configuration) -> dict:
    """The turbine parameters ``config`` gives; the solver holds the
    fractions to 0 to 1 and warns of one outside."""
    power = config.power
    return {
        "P_in": float(power.turb_p_in),
        "T_in": float(power.turb_t_in),
        "min_eff": float(power.min_eff),
        "model": power.turb_model,
        "load_frac": float(power.load_fraction),
        "mech_eff": float(power.eta_mech),
        "is_high_p_cond_flash": bool(power.high_p_cond_flash_enabled),
    }


def _power_economics(
    target: CogenerationTarget,
    work: float,
    utility_data: dict,
    *,
    idx: int,
) -> tuple[Value, Value]:
    """The turbine's value ($/y) and CO2 change (t/y) against no turbine.

    Its shaft work is worth ``POWER_ELE_PRICE`` with its carbon at
    ``COSTING_ELE_EMISSION_FACTOR`` (as ORC power is); the extra boiler fuel,
    the work over ``POWER_BOILER_EFFICIENCY``, is charged at the effective
    price of the steam the turbine feeds at its top (its hottest stage's
    utility) and emits at that utility's factor. The value is positive when
    the turbine earns; the CO2 change is negative when it saves CO2.
    """
    costing, power = target.config.costing, target.config.power
    hottest = int(np.argmax(utility_data["stage_temperatures"]))
    steam = list(target.hot_utilities)[int(utility_data["source_indices"][hottest])]
    steam_price = 0.0 if steam.price is None else float(steam.price[idx])
    steam_factor = accounted_emission_factor(steam, idx)
    carbon = float(costing.carbon_price)
    ele_factor = float(costing.ele_emission_factor)
    fuel = float(work) / float(power.boiler_efficiency)
    per_hour = float(work) * effective_price(
        power.ele_price, ele_factor, carbon
    ) - fuel * effective_price(steam_price, steam_factor, carbon)
    kg_per_hour = fuel * steam_factor - float(work) * ele_factor
    hours = float(costing.annual_op_time)
    return (
        Value(per_hour * hours / 1000.0, "$/y"),
        Value(kg_per_hour * hours / 1000.0, "t/y"),
    )


def _result_with_utility_indices(
    result: TurbineSolveResult,
    utility_indices: np.ndarray,
) -> TurbineSolveResult:
    """Point each stage's ``source_index`` at the target's hot utilities.

    The solver only sees the utilities that passed preprocessing, so its index
    is a position in that shorter list.
    """
    return result.model_copy(
        update={
            "stages": [
                stage.model_copy(
                    update={"source_index": int(utility_indices[stage.source_index])}
                )
                for stage in result.stages
            ]
        }
    )


def _condensing_temperature(u: Stream, *, idx: int | None) -> float | None:
    """The temperature (degC) a steam main condenses at: the coldest one
    within 1 K above which ``u`` gives more than half of its duty, whatever
    superheat or subcooling its other segments add. None for a utility
    without one, a hot water loop."""
    parts = [
        (
            float(part.supply_temperature[idx]),
            float(part.target_temperature[idx]),
            float(part.heat_flow[idx]),
        )
        for part in u.segments or (u,)
    ]
    total = sum(heat for _, _, heat in parts)
    for level in sorted(cold for _, cold, _ in parts):
        condensed = sum(
            heat
            for hot, cold, heat in parts
            if cold >= level and hot < level + 1.0 + tol
        )
        if condensed > 0.5 * total:
            return level
    return None


def _turbine_stage(
    u: Stream, turbine_params: dict, *, idx: int | None
) -> tuple[float, str]:
    """The temperature a turbine stage must condense at to supply ``u``, and why
    the turbine has no such stage: empty where it has one."""
    t_supply = float(u.supply_temperature[idx])
    T_stage = _condensing_temperature(u, idx=idx)
    if T_stage is None:
        # A sensible utility (a hot water loop) is heated by a stage that
        # condenses above its supply, the hot end, by both contributions.
        T_stage = t_supply + float(u.effective_delta_t_contribution[idx]) * 2
    # A stage condenses steam, so it must lie in water's saturation range
    # (a hot-oil utility above the critical point is skipped).
    if not 0.01 < T_stage < T_CRIT:
        return T_stage, "outside water's saturation range"
    P_in = turbine_params["P_in"]
    if P_in + tol < psat_T(T_stage):
        return (
            T_stage,
            f"which the {P_in:g} bar turbine inlet (POWER_TURB_P_IN) cannot give",
        )
    return T_stage, ""


def _stage_notes(
    target: CogenerationTarget, turbine_params: dict, *, idx: int | None
) -> list[str]:
    """What the turbine's stages take for granted: each hot utility with a
    duty that has no stage, and each that is read as a hot water loop though
    a part of it spans under 5 K, as a steam main does, with its stage's
    temperature."""
    notes = []
    for u in target.hot_utilities:
        heat_flow = float(u.heat_flow[idx])
        if heat_flow <= tol:
            continue
        T_stage, refusal = _turbine_stage(u, turbine_params, idx=idx)
        if refusal:
            notes.append(
                f"the turbine leaves out {u.name!r} ({heat_flow:g} kW), which "
                f"needs steam condensing at {T_stage:.4g} degC, {refusal}."
            )
        elif _condensing_temperature(u, idx=idx) is None and any(
            float(part.supply_temperature[idx] - part.target_temperature[idx]) < 5.0
            for part in u.segments or (u,)
        ):
            notes.append(
                f"{u.name!r} does not give most of its heat within 1 K, so it "
                "is taken for a hot water loop and its stage condenses at "
                f"{T_stage:.4g} degC. Give a steam main a span of up to 1 K, "
                "with any superheat or subcooling as segments."
            )
    return notes


def _why_no_turbine_work(
    target: CogenerationTarget, turbine_params: dict, *, idx: int | None
) -> str:
    """Why no hot utility of ``target`` drives the turbine."""
    reasons = []
    for u in target.hot_utilities:
        if float(u.heat_flow[idx]) > tol:
            T_stage, refusal = _turbine_stage(u, turbine_params, idx=idx)
            reasons.append(
                f"{u.name!r} needs steam condensing at {T_stage:.4g} degC, {refusal}"
            )
    return "; ".join(reasons) or "no hot utility has a heat flow"


def _preprocess_utilities(
    target: CogenerationTarget,
    turbine_params: dict,
    *,
    idx: int | None = None,
) -> dict | None:
    """Translate target hot-utility demands into turbine stage temperatures."""
    stage_temperatures: list[float] = []
    stage_heat_flows: list[float] = []
    source_indices: list[int] = []

    u: Stream
    for i, u in enumerate(target.hot_utilities):
        heat_flow = float(u.heat_flow[idx])
        if heat_flow <= tol:
            continue
        T_stage, refusal = _turbine_stage(u, turbine_params, idx=idx)
        if refusal:
            continue

        stage_temperatures.append(T_stage)
        stage_heat_flows.append(heat_flow)
        source_indices.append(i)

    if not stage_temperatures:
        return None

    return {
        "stage_temperatures": np.asarray(stage_temperatures, dtype=float),
        "stage_heat_flows": np.asarray(stage_heat_flows, dtype=float),
        "source_indices": np.asarray(source_indices, dtype=int),
    }
