"""A machine's design in degC and kW, and its place in the design vector.

The kinks of the cost lie at temperatures and duties, so a kink search moves
those. The objective reads a vector of fractions, each counted from the level
or the duty before it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..common.bundles import HeatPumpTargetInputs, HPRParsedState
from ..common.encoding import map_T_arr_to_x_arr
from ..common.layout import HPRoptVectorLayout
from ..common.shared import condensing_temperature_search_range

__all__ = ["CascadeMachine", "Design", "MvrMachine", "RefrigeratorMachine", "Unit"]

# An idle condenser waits this far above the hottest working one, and each
# further idle one this far above it (K).
_IDLE_ABOVE_K = 20.0
_IDLE_STEP_K = 5.0
# The idle units of a VC+MVR machine wait this far apart above its working
# ones and below them, at least this far over the coldest evaporator (K).
_IDLE_MVR_ABOVE_K = 3.0
_IDLE_MVR_BELOW_K = 2.0
_IDLE_MVR_LIFT_K = 30.0


@dataclass(frozen=True)
class Unit:
    """A working condenser: its level and outlet (degC), its heat (kW) and,
    where each condenser has its own, its evaporator's level."""

    level: float
    outlet: float
    heat: float
    evaporator: float | None = None


@dataclass(frozen=True)
class Design:
    """The working condensers and the evaporators, hottest first, and the
    fractions of the vector's other controls.

    A VC+MVR design also has the idle units above its working ones, the top
    one of which feeds the MVR stages, and those stages' controls: ``mvr``
    holds the share of the vapour they take, their lifts and their splits.
    """

    units: tuple[Unit, ...]
    evaporators: tuple[float, ...] = ()
    cool_splits: tuple[float, ...] = ()
    ihx: tuple[float, ...] = ()
    idle_above: int = 0
    mvr: tuple[float, ...] = ()
    mvr_subcool: tuple[float, ...] = ()


class _Machine:
    """What turns designs into vectors for every machine.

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
        self.coldest_condenser = min(self._condensing_range)

    def _at_levels(self, condensers, evaporators) -> np.ndarray:
        x = np.zeros(self.layout.size)
        x[self.layout.cond_slice] = _fractions(condensers, self._condensing_range)
        x[self.layout.evap_slice] = _fractions(evaporators, self._evaporating_range)
        return x

    def _place_units(
        self, x: np.ndarray, units: list[Unit], *, first: int, mvr_stages: int = 0
    ) -> None:
        """Set the subcooling and the heat split of each working condenser."""
        state = self._set_outlets(x, units, first=first, mvr_stages=mvr_stages)
        available = np.asarray(state.Q_heat_available, dtype=float)
        for stage, unit in enumerate(units, start=first):
            if available[stage] > 1e-9:
                x[self.layout.heat_split_slice.start + stage] = np.clip(
                    unit.heat / available[stage], 0.0, 1.0
                )

    def _set_outlets(
        self, x: np.ndarray, units: Sequence[Unit], *, first: int, mvr_stages: int = 0
    ) -> HPRParsedState:
        """Subcool each condenser to its outlet; the state the levels give.
        The levels and the subcooling of any MVR stages come before theirs."""
        subcool = self.layout.subcool_slice
        x[subcool] = 1.0
        state = self._parse(x, self.args)
        levels = np.asarray(state.T_cond, dtype=float)[mvr_stages:]
        deepest = np.asarray(state.dT_subcool, dtype=float)[mvr_stages:]
        x[subcool] = 0.0
        for stage, unit in enumerate(units, start=first):
            if deepest[stage] > 1e-9 and unit.outlet < unit.level - 1e-9:
                x[subcool.start + mvr_stages + stage] = np.clip(
                    (levels[stage] - unit.outlet) / deepest[stage], 0.0, 1.0
                )
        return state


class CascadeMachine(_Machine):
    """A vapour compression cascade that serves a heat load."""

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
        x = self._at_levels(
            [*parked, *(unit.level for unit in units)], design.evaporators
        )
        x[self.layout.cool_split_slice] = design.cool_splits
        x[self.layout.ihx_slice] = design.ihx
        self._place_units(x, units, first=idle)
        return np.clip(x, 0.0, 1.0)


class RefrigeratorMachine(_Machine):
    """A cascade that serves a cooling load.

    Its ``cool_splits`` are each evaporator's share of the source it can
    reach. A condenser's ``heat`` is its share of the sink it can reach; the
    top one takes the balance, so it has none.
    """

    def vector(self, design: Design) -> np.ndarray:
        """The design vector the objective reads as ``design``."""
        x = self._at_levels([unit.level for unit in design.units], design.evaporators)
        x[self.layout.ihx_slice] = design.ihx
        self._set_outlets(x, design.units, first=0)
        x[self.layout.heat_split_slice] = [unit.heat for unit in design.units[1:]]
        x[self.layout.cool_split_slice] = design.cool_splits
        return np.clip(x, 0.0, 1.0)


class MvrMachine(_Machine):
    """Parallel vapour compression units, the top one feeding MVR stages."""

    def vector(self, design: Design) -> np.ndarray:
        """The design vector the objective reads as ``design``."""
        units = sorted(design.units, key=lambda unit: -unit.level)
        evaporators = sorted((unit.evaporator for unit in units), reverse=True)
        hottest, coldest = units[0].level, units[-1].level
        idle = int(self.layout.n_cond) - len(units)
        above = min(design.idle_above, idle)
        below = idle - above
        parked_above = [
            min(self.hottest_condenser, hottest + _IDLE_MVR_ABOVE_K * (above - k))
            for k in range(above)
        ]
        parked_below = [
            max(
                self.coldest_condenser,
                min(
                    coldest - _IDLE_MVR_BELOW_K * (k + 1),
                    evaporators[-1] + _IDLE_MVR_LIFT_K,
                ),
            )
            for k in range(below)
        ]
        x = self._at_levels(
            [*parked_above, *(unit.level for unit in units), *parked_below],
            [evaporators[0]] * above + evaporators + [evaporators[-1]] * below,
        )
        x[self.layout.ihx_slice] = design.ihx
        x[self.layout.misc_slice] = design.mvr
        stages = len(design.mvr_subcool)
        self._place_units(x, units, first=above, mvr_stages=stages)
        x[self.layout.subcool_slice.start :][:stages] = design.mvr_subcool
        return np.clip(x, 0.0, 1.0)


def _fractions(levels, search_range: tuple[float, float]) -> np.ndarray:
    """Levels as the fractions that decode to them, within their bounds."""
    first, last = search_range
    ordered = np.sort(np.asarray(levels, dtype=float))
    if first > last:
        ordered = ordered[::-1]
    return np.clip(map_T_arr_to_x_arr(ordered, first, last), 0.0, 1.0)
