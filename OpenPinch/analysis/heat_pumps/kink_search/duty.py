"""The duty at which a machine's cost has its kink.

At fixed levels a machine's heat flows are close to linear in its duty. It
pays to run it up to the duty at which its source runs out or its sink is
full, and no further, so a kink search solves that duty instead of searching
for it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..common.bundles import HeatPumpTargetInputs

__all__ = ["DutyLimits", "HeatFlows"]

# Ambient air takes over the source this far above its coldest level (K).
_AIR_BAND_K = 10.0
# A level's own heat counts as reaching it, in spite of rounding (K).
_AT_LEVEL_K = 1e-7


@dataclass(frozen=True)
class HeatFlows:
    """One side's segments: hot end and cold end (degC) and heat (kW)."""

    hot_end: np.ndarray
    cold_end: np.ndarray
    heat: np.ndarray

    @property
    def total(self) -> float:
        return float(self.heat.sum())

    def above(self, t: np.ndarray) -> np.ndarray:
        """The heat of the parts hotter than each of ``t``."""
        span = np.maximum(self.hot_end - self.cold_end, 1e-9)
        part = np.clip((self.hot_end - np.asarray(t)[:, None]) / span, 0.0, 1.0)
        return (self.heat * part).sum(axis=1)

    def scaled(self, factor: float) -> HeatFlows:
        return HeatFlows(self.hot_end, self.cold_end, self.heat * factor)


class DutyLimits:
    """Finds how far a design's duty can go on one site's source and sink.

    ``streams_of(x)`` gives the cycle's streams for a design vector, or
    ``None`` where the cycle does not solve.
    """

    def __init__(self, args: HeatPumpTargetInputs, streams_of: Callable) -> None:
        self._streams_of = streams_of
        self._period = getattr(args, "period_idx", 0) or 0
        # Coldest first; the source's heat is what lies above a temperature,
        # the sink's what lies below it.
        self.source_T = np.asarray(args.T_hot, dtype=float)[::-1]
        self.source_heat = -np.asarray(args.H_hot, dtype=float)[::-1]
        self.sink_T = np.asarray(args.T_cold, dtype=float)[::-1]
        self.sink_heat = np.asarray(args.H_cold, dtype=float)[::-1]
        # Below this level air, which does not run out, is the source.
        self.air_level = (
            self.source_T[0] + _AIR_BAND_K
            if getattr(args, "ambient_air_enabled", False)
            else -np.inf
        )

    def heat_flows(self, x: np.ndarray) -> tuple[HeatFlows, HeatFlows] | None:
        """What a design takes from the source and gives to the sink."""
        streams = self._streams_of(x)
        if streams is None:
            return None
        view = streams.segment_numeric_view(self._period)
        is_hot = np.asarray(view.is_hot, dtype=bool)
        heat = np.abs(np.asarray(view.heat_flow, dtype=float))
        taken, given = (
            HeatFlows(
                np.asarray(view.t_max, dtype=float)[side],
                np.asarray(view.t_min, dtype=float)[side],
                heat[side],
            )
            for side in (~is_hot, is_hot)
        )
        return taken, given

    def factors(
        self, x: np.ndarray, splits: slice, *, proportional: bool
    ) -> tuple[float, float] | None:
        """How many times its duty (``x[splits]``) a design can carry before
        the source runs out, and before the sink is full."""
        base = np.asarray(x, dtype=float)[splits].copy()

        def flows_at(factor: float):
            y = np.array(x, dtype=float)
            y[splits] = np.clip(base * factor, 0.0, 1.0)
            return self.heat_flows(y)

        largest = 1.0 / max(base.max(), 1e-9)
        high = min(1.0, largest)
        at_high = flows_at(high)
        if at_high is None:
            return None
        if proportional:
            at_none = tuple(side.scaled(0.0) for side in at_high)
            return self._extrapolated(high, at_high, 0.0, at_none)

        low = 0.6 * high
        at_low = flows_at(low)
        if at_low is None:
            return None
        found = self._extrapolated(high, at_high, low, at_low)
        reached = min(found[0], largest)
        if reached <= 0.0 or 0.55 * high <= reached <= 1.1 * high:
            return found
        # The limit lies outside the duties probed, where another evaporator
        # may run: probe there.
        high, low = reached, 0.9 * reached
        at_high, at_low = flows_at(high), flows_at(low)
        if at_high is None or at_low is None:
            return found
        return self._extrapolated(high, at_high, low, at_low)

    def _extrapolated(self, high, at_high, low, at_low) -> tuple[float, float]:
        factors = []
        for side, is_sink in enumerate((False, True)):
            T, available = (
                (self.sink_T, self.sink_heat)
                if is_sink
                else (self.source_T, self.source_heat)
            )
            upper, lower = at_high[side], at_low[side]
            ends = (upper.hot_end, upper.cold_end, lower.hot_end, lower.cold_end)
            levels = np.unique(np.concatenate([T, *ends]))
            if not is_sink:
                levels = levels[levels > self.air_level + 0.02]
            if not levels.size:
                factors.append(np.inf)
                continue
            used_high = _heat_past(upper, levels, is_sink)
            used_low = _heat_past(lower, levels, is_sink)
            slope = (used_high - used_low) / (high - low)
            fixed = used_high - slope * high
            grows = slope > 1e-6 * max(upper.total, 1e-9)
            room = np.interp(levels, T, available) - fixed
            factors.append(
                max(float(np.min(room[grows] / slope[grows])), 0.0)
                if grows.any()
                else np.inf
            )
        return factors[0], factors[1]


def _heat_past(flows: HeatFlows, levels: np.ndarray, is_sink: bool) -> np.ndarray:
    """Heat a machine takes above, or gives below, each of ``levels``."""
    if is_sink:
        return flows.total - flows.above(levels + _AT_LEVEL_K)
    return flows.above(levels - _AT_LEVEL_K)
