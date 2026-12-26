"""Which limit rules a refrigerant out of a load, whatever the design.

A search that finds no heat pump cannot tell a machine that does not pay from
one that no listed fluid can run. Each fluid is held here to the pressure
limits of the cycles at the easiest levels the load offers, so a fluid named
breaks its limit in every design of the load.
"""

from __future__ import annotations

from typing import Any

import CoolProp.CoolProp as _coolprop
import numpy as np

from ....domain.configuration import tol
from ....domain.enums import HeatPumpAndRefrigerationCycle
from ....domain.fluids import build_coolprop_abstract_state, critical_point, same_fluid
from .air import (
    ambient_sink_temperature,
    ambient_source_temperature,
    cooling_water_sink_temperature,
)

__all__ = ["fluid_limit_breaches"]


def fluid_limit_breaches(args: Any) -> str:
    """What each listed refrigerant breaks at the load's own levels, or
    ``""`` when some design may work (or the inputs do not say).

    A machine condenses no colder than the coldest heat sink and evaporates
    no hotter than the source it needs (``_needed_source``). A single stage
    does both on one fluid; the stages of a cascade share them out, so there
    every fluid must fail on the same side. An MVR stage runs on water. A
    Carnot cycle has no fluid, and TESPy holds none of these limits.
    """
    cycle = str(args.hpr_type)
    if (
        getattr(args, "H_cold", None) is None
        or "Carnot" in cycle
        or getattr(args, "simulation_backend", "coolprop") == "tespy"
    ):
        return ""
    fluids = getattr(args, "refrigerant_candidates", None) or args.refrigerant_ls
    fluids = [str(fluid) for fluid in fluids]
    with_mvr = cycle == HeatPumpAndRefrigerationCycle.VapourCompMVR.value
    if with_mvr:
        fluids.append("WATER")
    T_cond, T_evap = _coldest_sink(args), _needed_source(args)
    if not np.isfinite([T_cond, T_evap]).all():
        return ""
    discharge = [_discharge_breach(fluid, T_cond, args) for fluid in fluids]
    suction = [_suction_breach(fluid, T_evap, args) for fluid in fluids]
    single_stage = not with_mvr and (
        cycle == HeatPumpAndRefrigerationCycle.ParallelVapourComp.value
        or int(args.n_cond) + int(args.n_evap) == 2
    )
    if single_stage:
        sides = [
            [
                high or low or _ratio_breach(fluid, T_evap, T_cond, args)
                for fluid, high, low in zip(fluids, discharge, suction)
            ]
        ]
    else:
        sides = [discharge, suction]
    return next(("; ".join(side) for side in sides if all(side)), "")


def _coldest_sink(args: Any) -> float:
    """The coldest level (degC) that takes a machine's heat: the sink profile
    a heat pump is there to serve, and for a refrigerator also ambient air
    and cooling water."""
    H_cold = np.asarray(args.H_cold, dtype=float)
    level = np.argmax(H_cold <= H_cold[-1] + tol)
    # At the first level there is no duty below it: no process sink.
    process = float(np.asarray(args.T_cold)[level]) if level else np.inf
    if getattr(args, "is_heat_pumping", True):
        return process
    levels = [process]
    if getattr(args, "ambient_air_enabled", True):
        levels.append(ambient_sink_temperature(args))
    cooling_water = cooling_water_sink_temperature(args)
    if cooling_water is not None:
        levels.append(cooling_water)
    return min(levels)


def _needed_source(args: Any) -> float:
    """The source level (degC) a machine must reach: the hottest that gives a
    heat pump heat, ambient air included, and the coldest cooling of a
    refrigerator, which it must serve."""
    H_hot, T_hot = np.asarray(args.H_hot, dtype=float), np.asarray(args.T_hot)
    if not getattr(args, "is_heat_pumping", True):
        return float(T_hot[np.argmax(H_hot <= H_hot[-1] + tol)])
    level = np.flatnonzero(H_hot >= H_hot[0] - tol)[-1]
    # At the last level there is no duty below it: no process source.
    process = float(T_hot[level]) if level < H_hot.size - 1 else -np.inf
    if getattr(args, "ambient_air_enabled", True):
        return max(process, ambient_source_temperature(args))
    return process


def _ratio_breach(fluid: str, T_evap: float, T_cond: float, args: Any) -> str:
    """How one stage of ``fluid`` from ``T_evap`` to ``T_cond`` (degC) breaks
    the pressure ratio limit, or ``""``."""
    limit = getattr(args, "max_pressure_ratio", None)
    if limit is None or max(T_evap, T_cond) + 273.15 >= critical_point(fluid)[0]:
        return ""
    state = build_coolprop_abstract_state(fluid)
    state.update(_coolprop.QT_INPUTS, 1.0, T_evap + 273.15)
    P_evap = state.p()
    state.update(_coolprop.QT_INPUTS, 0.0, T_cond + 273.15)
    ratio = state.p() / P_evap
    if ratio <= limit:
        return ""
    return (
        f"{fluid} would need a pressure ratio of {ratio:.3g} from {T_evap:.4g} to "
        f"{T_cond:.4g} degC, above HPR_MAX_PRESSURE_RATIO ({limit:.4g})"
    )


def _suction_breach(fluid: str, T_evap: float, args: Any) -> str:
    """How ``fluid`` evaporating at ``T_evap`` (degC) breaks the suction
    limit, or ``""``."""
    limit = getattr(args, "min_suction_pressure", None)
    if limit is None:
        return ""
    state = build_coolprop_abstract_state(fluid)
    T_lowest = state.Tmin() - 273.15
    if T_evap < T_lowest:
        return (
            f"{fluid} cannot evaporate at {T_evap:.4g} degC: its lowest "
            f"temperature is {T_lowest:.3g} degC"
        )
    if T_evap + 273.15 >= critical_point(fluid)[0]:
        # It evaporates below its critical point, colder than the source.
        return ""
    state.update(_coolprop.QT_INPUTS, 1.0, T_evap + 273.15)
    if state.p() >= limit:
        return ""
    return (
        f"{fluid} would evaporate at {state.p() / 1e5:.3g} bar at {T_evap:.4g} "
        f"degC, below HPR_SCREEN_MIN_SUCTION_PRESSURE ({limit / 1e5:.4g} bar)"
    )


def _discharge_breach(fluid: str, T_cond: float, args: Any) -> str:
    """How ``fluid`` condensing at ``T_cond`` (degC) breaks its discharge
    limit, or ``""``."""
    option = "HPR_MAX_DISCHARGE_PRESSURE"
    limit = getattr(args, "max_discharge_pressure", None)
    co2_limit = getattr(args, "max_discharge_pressure_co2", None)
    if co2_limit is not None and same_fluid(fluid, "CO2"):
        option, limit = "HPR_MAX_DISCHARGE_PRESSURE_CO2", co2_limit
    if limit is None:
        return ""
    above = f"above {option} ({limit / 1e5:.4g} bar)"
    T_critical, p_critical, _ = critical_point(fluid)
    if T_cond + 273.15 >= T_critical:
        # Transcritical, its high side stands over the critical pressure.
        if p_critical <= limit:
            return ""
        return (
            f"{fluid} would run above its critical point "
            f"({T_critical - 273.15:.3g} degC, {p_critical / 1e5:.3g} bar) at "
            f"{T_cond:.4g} degC, {above}"
        )
    state = build_coolprop_abstract_state(fluid)
    state.update(_coolprop.QT_INPUTS, 0.0, T_cond + 273.15)
    if state.p() <= limit:
        return ""
    return (
        f"{fluid} would condense at {state.p() / 1e5:.3g} bar at {T_cond:.4g} "
        f"degC, {above}"
    )
