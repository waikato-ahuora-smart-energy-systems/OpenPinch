"""A machine's design in degC and kW, and its place in the design vector.

The kinks of the cost lie at temperatures and duties, so a kink search moves
those. The objective reads a vector of fractions, each counted from the level
or the duty before it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..common.bundles import HeatPumpTargetInputs, HPRParsedState
from ..common.encoding import map_T_arr_to_x_arr
from ..common.layout import HPRoptVectorLayout
from ..common.shared import condensing_temperature_search_range

__all__ = ["CascadeMachine", "Design", "Unit"]

# An idle condenser waits this far above the hottest working one, and each
# further idle one this far above it (K).
_IDLE_ABOVE_K = 20.0
_IDLE_STEP_K = 5.0


@dataclass(frozen=True)
class Unit:
    """A working condenser: its level and outlet (degC) and its heat (kW)."""

    level: float
    outlet: float
    heat: float


@dataclass(frozen=True)
class Design:
    """The working condensers and the evaporators, hottest first, and the
    fractions of the vector's other controls."""

    units: tuple[Unit, ...]
    evaporators: tuple[float, ...]
    cool_splits: tuple[float, ...]
    ihx: tuple[float, ...]


class CascadeMachine:
    """A vapour compression cascade that serves a heat load.

    ``parse(x, args)`` decodes a design vector as the objective does.
    """

    def __init__(
        self,
        args: HeatPumpTargetInputs,
        layout: HPRoptVectorLayout,
        parse: Callable[[np.ndarray, HeatPumpTargetInputs], HPRParsedState],
    ) -> None:
        self.args = args
        self.layout = layout
        self._parse = parse
        self._condensing_range = condensing_temperature_search_range(args)
        self._evaporating_range = float(args.T_hot[-1]), float(args.T_hot[0])
        self.hottest_condenser = max(self._condensing_range)

    def vector(self, design: Design) -> np.ndarray:
        """The design vector the objective reads as ``design``."""
        units = sorted(design.units, key=lambda unit: -unit.level)
        idle = int(self.layout.n_cond) - len(units)
        parked = [
            min(
                self.hottest_condenser,
                units[0].level + _IDLE_ABOVE_K + _IDLE_STEP_K * (idle - 1 - k),
            )
            for k in range(idle)
        ]
        x = np.zeros(self.layout.size)
        x[self.layout.cond_slice] = _fractions(
            [*parked, *(unit.level for unit in units)], self._condensing_range
        )
        x[self.layout.evap_slice] = _fractions(
            design.evaporators, self._evaporating_range
        )
        x[self.layout.cool_split_slice] = design.cool_splits
        x[self.layout.ihx_slice] = design.ihx
        self._place_units(x, units, first=idle)
        return np.clip(x, 0.0, 1.0)

    def _place_units(self, x: np.ndarray, units: list[Unit], *, first: int) -> None:
        """Set the subcooling and the heat split of each working condenser."""
        x[self.layout.subcool_slice] = 1.0
        state = self._parse(x, self.args)
        levels = np.asarray(state.T_cond, dtype=float)
        deepest = np.asarray(state.dT_subcool, dtype=float)
        available = np.asarray(state.Q_heat_available, dtype=float)
        x[self.layout.subcool_slice] = 0.0
        for stage, unit in enumerate(units, start=first):
            if deepest[stage] > 1e-9 and unit.outlet < unit.level - 1e-9:
                x[self.layout.subcool_slice.start + stage] = np.clip(
                    (levels[stage] - unit.outlet) / deepest[stage], 0.0, 1.0
                )
            if available[stage] > 1e-9:
                x[self.layout.heat_split_slice.start + stage] = np.clip(
                    unit.heat / available[stage], 0.0, 1.0
                )


def _fractions(levels, search_range: tuple[float, float]) -> np.ndarray:
    """Levels as the fractions that decode to them, within their bounds."""
    first, last = search_range
    ordered = np.sort(np.asarray(levels, dtype=float))
    if first > last:
        ordered = ordered[::-1]
    return np.clip(map_T_arr_to_x_arr(ordered, first, last), 0.0, 1.0)
