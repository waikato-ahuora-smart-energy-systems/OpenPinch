"""The levels a kink search tries: a machine's cost has its kinks there.

A condenser serves a step of the sink best from the step's hot end, and an
evaporator empties a step of the source best from its cold end.
"""

from __future__ import annotations

from typing import Literal

import CoolProp
import numpy as np

from ....domain.fluids import build_coolprop_abstract_state, critical_point
from ..common.bundles import HeatPumpTargetInputs
from ..common.shared import cycle_limits

__all__ = ["machine_limit_levels", "profile_levels"]

# How far inside a pressure limit its level is set.
_INSIDE_LIMIT_K = 0.05

# Breakpoints closer than this (K) are one level.
_SAME_LEVEL_K = 0.6
# A step carrying a smaller share of the heat is no level.
_SMALLEST_STEP = 1e-3
# A slope longer than this (K) carrying more than this share of the heat has
# levels inside it: one at its middle, or two above the larger share.
_LONG_SLOPE_K = 8.0
_SLOPE_SHARE = 0.12
_LARGE_SLOPE_SHARE = 0.3


def profile_levels(
    T: np.ndarray, H: np.ndarray, *, side: Literal["sink", "source"], count: int
) -> list[float]:
    """The ``count`` steps of a profile that carry most heat, each at the end
    a machine serves it from, and levels inside its long slopes (degC)."""
    T, H = np.asarray(T, dtype=float), np.asarray(H, dtype=float)
    total = max(float(np.ptp(H)), 1e-9)
    corners = _main_corners(T, H, 3 * count)
    order = np.argsort(T)

    def heat_at(t: float) -> float:
        return float(np.interp(t, T[order], H[order]))

    ends: list[float] = []
    for t in sorted(corners, reverse=side == "sink"):
        if not ends or abs(t - ends[-1]) > _SAME_LEVEL_K:
            ends.append(t)
    ends.sort()
    step = {}
    for i, t in enumerate(ends):
        beyond = i - 1 if side == "sink" else i + 1
        inside = 0 <= beyond < len(ends)
        step[t] = abs(heat_at(ends[beyond]) - heat_at(t)) if inside else 0.0
    largest = sorted(ends, key=lambda t: -step[t])[:count]
    levels = [t for t in largest if step[t] > _SMALLEST_STEP * total]
    for cold, hot in zip(corners[:-1], corners[1:]):
        share = abs(heat_at(hot) - heat_at(cold)) / total
        if hot - cold > _LONG_SLOPE_K and share > _SLOPE_SHARE:
            inside = (0.5,) if share < _LARGE_SLOPE_SHARE else (0.33, 0.67)
            levels += [cold + (hot - cold) * z for z in inside]
    return sorted({round(t, 3) for t in levels})


def machine_limit_levels(args: HeatPumpTargetInputs) -> list[float]:
    """Levels just inside a listed fluid's pressure limits (degC): condensing
    at the highest discharge pressure, the level the stage above then
    evaporates at, and evaporating at the lowest suction pressure."""
    limits = cycle_limits(args)
    fluids = getattr(args, "refrigerant_candidates", None) or args.refrigerant_ls
    levels = []
    for fluid in dict.fromkeys(fluids):
        _, critical_pressure, _ = critical_point(fluid)
        state = build_coolprop_abstract_state(fluid)
        is_co2 = state.fluid_names() == ["CarbonDioxide"]
        discharge = (
            limits.max_discharge_pressure_co2
            if is_co2 and limits.max_discharge_pressure_co2 is not None
            else limits.max_discharge_pressure
        )
        hottest = _hottest_condensing_level(fluid, state, discharge, critical_pressure)
        levels += [
            hottest - _INSIDE_LIMIT_K,
            hottest - float(args.dt_cascade_hx) - _INSIDE_LIMIT_K,
        ]
        if limits.min_suction_pressure is not None:
            try:
                state.update(CoolProp.PQ_INPUTS, limits.min_suction_pressure, 1.0)
            except ValueError:
                # Its triple point lies above the lowest suction pressure.
                continue
            levels.append(state.T() - 273.15 + _INSIDE_LIMIT_K)
    return sorted({round(t, 3) for t in levels})


def _hottest_condensing_level(
    fluid: str, state, discharge: float | None, critical_pressure: float
) -> float:
    if discharge is None or discharge >= critical_pressure:
        return critical_point(fluid)[0] - 273.15 - 1.0
    state.update(CoolProp.PQ_INPUTS, discharge, 0.0)
    return state.T() - 273.15


def _main_corners(T: np.ndarray, H: np.ndarray, count: int) -> list[float]:
    """Up to ``count`` profile temperatures, those furthest off the line
    through the ones already kept taken first."""
    kept = {0, len(T) - 1}
    while len(kept) < count:
        ends = sorted(kept)
        off = np.zeros(len(T))
        for a, b in zip(ends[:-1], ends[1:]):
            if b - a > 1:
                part = (T[a + 1 : b] - T[a]) / (T[b] - T[a]) if T[b] != T[a] else 0.0
                off[a + 1 : b] = np.abs(H[a + 1 : b] - (H[a] + part * (H[b] - H[a])))
        furthest = int(np.argmax(off))
        if off[furthest] <= 1e-4 * max(float(np.ptp(H)), 1e-9):
            break
        kept.add(furthest)
    return sorted({round(float(T[k]), 3) for k in kept})
