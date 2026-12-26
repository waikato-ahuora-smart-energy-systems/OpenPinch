"""A machine's design in degC and kW, and its place in the design vector.

The kinks of the cost lie at temperatures and duties, so a kink search moves
those. The objective reads a vector of fractions, each counted from the level
or the duty before it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..common.bundles import HeatPumpTargetInputs, HPRParsedState
from ..common.encoding import map_T_arr_to_x_arr
from ..common.layout import HPRoptVectorLayout
from ..common.shared import condensing_temperature_search_range, cycle_limits
from .duty import HeatFlows

__all__ = [
    "CascadeMachine",
    "Design",
    "Machine",
    "MvrMachine",
    "RefrigeratorMachine",
    "Unit",
]

# An idle condenser waits this far above the hottest working one, and each
# further idle one this far above it (K).
_IDLE_ABOVE_K = 20.0
_IDLE_STEP_K = 5.0
# The idle units of a VC+MVR machine wait this far apart above its working
# ones and below them, at least this far over the coldest evaporator (K).
_IDLE_MVR_ABOVE_K = 3.0
_IDLE_MVR_BELOW_K = 2.0
_IDLE_MVR_LIFT_K = 30.0
# Levels a stage lifts between are set this far over the minimum lift (K).
_OVER_SHORTEST_LIFT_K = 0.02
# Heat taken from this far below an evaporator's level up is its own (K).
_OWN_HEAT_K = 1e-3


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


class Machine:
    """What turns designs into vectors for every machine.

    ``parse(x, args)`` decodes a design vector as the objective does.
    """

    @property
    def proportional(self) -> bool:
        """The heat flows are proportional to the duty at any duty: no
        evaporator shares the source with another."""
        return int(self.layout.n_evap) == 1

    @property
    def evaporators_start_in_turn(self) -> bool:
        """A lower evaporator takes over the duty once the source above the
        one before it is used up."""
        return False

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
        self.hottest_evaporator = max(self._evaporating_range)
        self.coldest_evaporator = min(self._evaporating_range)
        self.shortest_lift = cycle_limits(args).min_lift + _OVER_SHORTEST_LIFT_K

    @property
    def serves_heat(self) -> bool:
        """The machine's duty is its condensers' heat."""
        return self.duty_splits == self.layout.heat_split_slice

    @property
    def duty_splits(self) -> slice:
        """The part of the design vector that carries the machine's duty."""
        return self.layout.heat_split_slice

    def vector(self, design: Design) -> np.ndarray:
        """The design vector the objective reads as ``design``."""
        raise NotImplementedError

    def in_order(self, design: Design) -> Design:
        """``design`` with its units in the order its vector gives them the
        machine's stages: hottest first. A move may take one past another."""
        units = sorted(design.units, key=lambda unit: -unit.level)
        return replace(design, units=tuple(units))

    def stage_of(self, design: Design, unit: int) -> int:
        """The machine's stage that a unit of a design in order runs on."""
        return int(self.layout.n_cond) - len(design.units) + unit

    def evaporators(self, design: Design) -> tuple[float, ...]:
        """The level of each evaporator, hottest first (degC)."""
        return design.evaporators

    def with_evaporators(self, design: Design, levels: Sequence[float]) -> Design:
        """``design`` with its evaporators at ``levels``, within their range."""
        placed = sorted((self.in_source(level) for level in levels), reverse=True)
        return replace(design, evaporators=tuple(placed))

    def in_source(self, level: float) -> float:
        """The evaporating level nearest ``level`` that the source allows."""
        return float(min(max(level, self.coldest_evaporator), self.hottest_evaporator))

    def spaced(self, design: Design, levels: Sequence[float]) -> list[float]:
        """Evaporating ``levels`` at least the shortest lift below the coldest
        condenser and each other."""
        below = design.units[-1].level
        spaced = []
        for level in levels:
            below = min(level, below - self.shortest_lift)
            spaced.append(below)
        return spaced

    def lifts(self, design: Design) -> list[float]:
        """How far each evaporator lies below the level above it (K)."""
        levels = [design.units[-1].level, *design.evaporators]
        return [above - below for above, below in zip(levels[:-1], levels[1:])]

    def at_lifts(self, design: Design, lifts: Sequence[float]) -> Design:
        """``design`` with its evaporators ``lifts`` below the levels above."""
        level = design.units[-1].level
        placed = []
        for lift in lifts:
            level = self.in_source(level - lift)
            placed.append(level)
        return replace(design, evaporators=tuple(placed))

    def duty_above(self, levels: Sequence[float], taken: HeatFlows) -> list[float]:
        """The heat the source has to give above each evaporator (kW), of the
        heat ``taken`` from it."""
        return [taken.total] * len(levels)

    def parsed(self, x: np.ndarray) -> HPRParsedState:
        """The state the objective decodes from a design vector."""
        return self._parse(x, self.args)

    def reach(self, x: np.ndarray) -> np.ndarray:
        """The heat each condenser of a design vector can give the sink (kW)."""
        return np.asarray(self.parsed(x).Q_heat_available, dtype=float)

    def scaled(self, design: Design, x: np.ndarray, factor: float) -> Design:
        """``design``, whose vector is ``x``, at ``factor`` times its duty,
        each unit up to all it can reach."""
        reach = self.reach(x)
        units = []
        for number, unit in enumerate(design.units):
            stage = self.stage_of(design, number)
            share = x[self.duty_splits.start + stage] * factor
            # A unit with all it can reach keeps a larger duty asked of it, for
            # a level where it can reach more.
            heat = share * reach[stage] if 0.0 < share < 1.0 else unit.heat
            if share >= 1.0:
                heat = max(heat, reach[stage])
            units.append(replace(unit, heat=float(heat)))
        return replace(design, units=tuple(units))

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


class CascadeMachine(Machine):
    """A vapour compression cascade that serves a heat load."""

    @property
    def evaporators_start_in_turn(self) -> bool:
        return int(self.layout.n_evap) > 1

    def vector(self, design: Design) -> np.ndarray:
        """The design vector the objective reads as ``design``."""
        units = self.in_order(design).units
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


class RefrigeratorMachine(Machine):
    """A cascade that serves a cooling load.

    Its ``cool_splits`` are each evaporator's share of the source it can
    reach. A condenser's ``heat`` is its share of the sink it can reach; the
    top one takes the balance, so it has none.
    """

    @property
    def duty_splits(self) -> slice:
        return self.layout.cool_split_slice

    def in_order(self, design: Design) -> Design:
        """``design``: its moves keep the units in order, and the first one
        takes the balance of the heat."""
        return design

    def scaled(self, design: Design, x: np.ndarray, factor: float) -> Design:
        shares = tuple(min(share * factor, 1.0) for share in design.cool_splits)
        return replace(design, cool_splits=shares)

    def ordered(self, design: Design) -> Design:
        """``design`` with every level in its range and none above the one
        before it."""
        units = []
        hottest = self.hottest_condenser
        for unit in design.units:
            hottest = float(min(max(unit.level, self.coldest_condenser), hottest))
            outlet = float(min(unit.outlet, hottest))
            units.append(replace(unit, level=hottest, outlet=outlet))
        evaporators = []
        hottest = self.hottest_evaporator
        for level in design.evaporators:
            hottest = float(min(max(level, self.coldest_evaporator), hottest))
            evaporators.append(hottest)
        return replace(design, units=tuple(units), evaporators=tuple(evaporators))

    def vector(self, design: Design) -> np.ndarray:
        """The design vector the objective reads as ``design``."""
        x = self._at_levels([unit.level for unit in design.units], design.evaporators)
        x[self.layout.ihx_slice] = design.ihx
        self._set_outlets(x, design.units, first=0)
        x[self.layout.heat_split_slice] = [unit.heat for unit in design.units[1:]]
        x[self.layout.cool_split_slice] = design.cool_splits
        return np.clip(x, 0.0, 1.0)


class MvrMachine(Machine):
    """Parallel vapour compression units, the top one feeding MVR stages."""

    @property
    def proportional(self) -> bool:
        # Each unit has its own evaporator.
        return True

    def in_order(self, design: Design) -> Design:
        """``design`` as its vector pairs it: the hottest condenser with the
        hottest evaporator."""
        placed = super().in_order(design)
        levels = sorted(self.evaporators(design), reverse=True)
        units = tuple(
            replace(unit, evaporator=level) for unit, level in zip(placed.units, levels)
        )
        return replace(placed, units=units)

    def stage_of(self, design: Design, unit: int) -> int:
        idle = int(self.layout.n_cond) - len(design.units)
        return min(design.idle_above, idle) + unit

    def evaporators(self, design: Design) -> tuple[float, ...]:
        return tuple(unit.evaporator for unit in design.units)

    def with_evaporators(self, design: Design, levels: Sequence[float]) -> Design:
        units = tuple(
            replace(unit, evaporator=self.in_source(level))
            for unit, level in zip(design.units, levels)
        )
        return replace(design, units=units)

    def spaced(self, design: Design, levels: Sequence[float]) -> list[float]:
        return [
            min(level, unit.level - self.shortest_lift)
            for level, unit in zip(levels, design.units)
        ]

    def lifts(self, design: Design) -> list[float]:
        return [unit.level - unit.evaporator for unit in design.units]

    def at_lifts(self, design: Design, lifts: Sequence[float]) -> Design:
        levels = [unit.level - lift for unit, lift in zip(design.units, lifts)]
        return self.with_evaporators(design, levels)

    def duty_above(self, levels: Sequence[float], taken: HeatFlows) -> list[float]:
        return [
            float(taken.above(np.array([level - _OWN_HEAT_K]))[0]) for level in levels
        ]

    def vector(self, design: Design) -> np.ndarray:
        """The design vector the objective reads as ``design``."""
        design = self.in_order(design)
        units = design.units
        evaporators = list(self.evaporators(design))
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
