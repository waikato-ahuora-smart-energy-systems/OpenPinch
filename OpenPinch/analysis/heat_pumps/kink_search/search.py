"""The kink search as a heat pump or refrigeration target calls it."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from ....optimisation.models import OptimisationCandidate
from ..common.bundles import HeatPumpTargetInputs, HPRParsedState, fixes_heating_load
from ..common.layout import HPRoptVectorLayout
from ..common.shared import refrigeration_load
from ..optimisation_adapter import HPRObjective, collect_hpr_candidates
from .costs import FAILED, CostedDesign, KinkCosts
from .descent import Descent
from .designs import CascadeMachine, Design, Machine, MvrMachine, RefrigeratorMachine
from .drying import DrySuction, Stage
from .duty import DutyLimits
from .levels import machine_limit_levels, profile_levels
from .moves import CascadeMoves
from .mvr import MvrMoves, MvrStarts, MvrStructures, idle_mvr_starts
from .race import Race
from .refinement import Refinement
from .refrigerator import RefrigeratorMoves, RefrigeratorStarts, RefrigeratorStructures
from .starts import CascadeStarts
from .structures import CascadeStructures
from .ties import EvaporatorTies

__all__ = ["KinkSearch"]

# A design's feasibility penalty counts this many times over, so that the best
# design lies inside its limits, not a little past them.
_PENALTY_WEIGHT = 100.0
_SINK_LEVELS = 10
_SOURCE_LEVELS = 12
# A heat pump's evaporators may also start this far above the coldest one (K).
_ABOVE_COLDEST_K = 10.0
# A refrigerator may also reject its heat at these levels, to air or cooling
# water (degC).
_REJECTION_LEVELS = (26.0, 31.0, 36.0)
# The machine off is tried at the levels of up to this many designs, and for no
# more than one in this many of the evaluations.
_LEVELS_TRIED_OFF = 20
_SHARE_TRIED_OFF = 5
# The descents a race takes to their end: in the race of all starts, and in
# that of the starts which leave the MVR stages idle.
_FINALISTS = 3
_IDLE_MVR_FINALISTS = 1


@dataclass(frozen=True)
class _Kind:
    """The parts of the search that differ between machines, and how many
    starts, runners and moves the race takes."""

    machine: type[Machine]
    moves: type[CascadeMoves]
    structures: type[CascadeStructures]
    starts: type[CascadeStarts]
    one_unit_starts: int = 4
    two_unit_starts: int = 3
    field: tuple[int, int] = (3, 3)
    width: int = 4


_CASCADE = _Kind(CascadeMachine, CascadeMoves, CascadeStructures, CascadeStarts)
_MVR = _Kind(MvrMachine, MvrMoves, MvrStructures, MvrStarts)
_REFRIGERATOR = _Kind(
    RefrigeratorMachine,
    RefrigeratorMoves,
    RefrigeratorStructures,
    RefrigeratorStarts,
    one_unit_starts=7,
    two_unit_starts=0,
    field=(5, 4),
    width=6,
)


@dataclass(frozen=True)
class KinkSearch:
    """Searches one machine's designs on one site, called as
    ``run_hpr_candidate_search`` is.

    ``layout_of(args)`` and ``parse(x, args)`` are the machine's design vector
    and its decoding, ``streams_of(x, args)`` its streams, or ``None`` where
    its cycle does not solve. ``stages_of(state, args)`` gives the stages whose
    suction gas is heated where they would discharge wet (``DrySuction``).
    ``feeds_mvr`` is for parallel units that feed MVR stages. The search takes
    its starts from the profiles, not from the caller, and gives the same
    result at every call.
    """

    layout_of: Callable[[HeatPumpTargetInputs], HPRoptVectorLayout]
    parse: Callable[[np.ndarray, HeatPumpTargetInputs], HPRParsedState]
    streams_of: Callable
    stages_of: Callable[[HPRParsedState, HeatPumpTargetInputs], Iterable[Stage]]
    feeds_mvr: bool = False

    def __call__(
        self, *, objective: HPRObjective, args: HeatPumpTargetInputs, **_options
    ) -> tuple[OptimisationCandidate, ...]:
        return collect_hpr_candidates(
            lambda cost: self._search(cost, args),
            objective=objective,
            args=args,
            penalty_weight=_PENALTY_WEIGHT,
        )

    def _search(self, cost: Callable, args: HeatPumpTargetInputs) -> None:
        serves_heat = getattr(args, "is_heat_pumping", True)
        kind = _MVR if self.feeds_mvr else _CASCADE if serves_heat else _REFRIGERATOR
        machine = kind.machine(args, self.layout_of(args), self.parse)
        limits = DutyLimits(args, lambda x: self.streams_of(x, args))
        costs = KinkCosts(
            machine,
            limits,
            cost,
            every_kink=not serves_heat or fixes_heating_load(args),
            load=None if serves_heat else refrigeration_load(args),
            suction=DrySuction(machine, self.stages_of).applied,
        )
        moves = kind.moves(machine, *_levels(machine))
        starts = kind.starts(moves, costs)
        tries = min(_LEVELS_TRIED_OFF, max(starts.budget // _SHARE_TRIED_OFF, 1))
        _cost_the_machine_off(cost, machine, starts.singles(), tries)
        ties = EvaporatorTies(machine, limits)
        descent = Descent(
            costs, ties, moves, kind.structures(moves, costs), width=kind.width
        )
        refinement = Refinement(costs, ties, moves)

        def race(one_unit: list[CostedDesign], finalists: int) -> None:
            chosen = one_unit[: kind.one_unit_starts]
            if kind.two_unit_starts and int(machine.layout.n_cond) > 1:
                chosen += starts.two_units(one_unit)[: kind.two_unit_starts]
            if chosen:
                Race(descent, refinement, field=kind.field, finalists=finalists).run(
                    chosen
                )

        one_unit = starts.one_unit()
        race(one_unit, _FINALISTS)
        if self.feeds_mvr:
            # Starts whose MVR stages work can cost less for a cycle or two
            # and end dearer, so those that leave them idle, a vapour
            # compression machine, are raced again without them.
            race(idle_mvr_starts(one_unit), _IDLE_MVR_FINALISTS)


def _cost_the_machine_off(
    cost: Callable, machine: Machine, designs: Sequence[Design], tries: int
) -> None:
    """Cost a machine with no duty, for a design to beat. Its levels must still
    give a cycle that solves: the shortest lifts are the likeliest to."""
    shortest = sorted(designs, key=lambda design: sum(machine.lifts(design)))
    for design in shortest[:tries]:
        try:
            x = machine.vector(design)
        except ValueError:
            continue
        x[machine.duty_splits] = 0.0
        if cost(x) < FAILED:
            return


def _levels(machine: Machine) -> tuple[list[float], list[float]]:
    """The levels of the sink and of the source that ``machine`` can use."""
    args = machine.args
    limits = machine_limit_levels(args)
    sink = profile_levels(args.T_cold, args.H_cold, side="sink", count=_SINK_LEVELS)
    source = profile_levels(args.T_hot, args.H_hot, side="source", count=_SOURCE_LEVELS)
    if machine.serves_heat:
        coldest = machine.coldest_evaporator
        source = [*source, coldest, coldest + _ABOVE_COLDEST_K]
    else:
        sink = [*sink, *(float(t) for t in args.T_cold), *_REJECTION_LEVELS]
    return (
        _within([*sink, *limits], machine.coldest_condenser, machine.hottest_condenser),
        _within(
            [*source, *limits], machine.coldest_evaporator, machine.hottest_evaporator
        ),
    )


def _within(levels: list[float], coldest: float, hottest: float) -> list[float]:
    return sorted({level for level in levels if coldest <= level <= hottest})
