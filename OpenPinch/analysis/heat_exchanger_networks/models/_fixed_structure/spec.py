"""The fixed-structure model's specification and result types."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import NamedTuple

FIXED_STRUCTURE_GOALS = frozenset(
    {"total utility", "utility cost", "total area", "total cost", "rating", "retrofit"}
)


HEATER = "hot"


COOLER = "cold"


@dataclass(frozen=True)
class RecoveryMatch:
    """Process-to-process exchanger: hot index, cold index, 0-based stage."""

    hot: int
    cold: int
    stage: int


@dataclass(frozen=True)
class UtilityMatch:
    """Utility exchanger on one process stream.

    ``side`` is ``"hot"`` for a heater (hot utility -> cold stream ``stream``)
    and ``"cold"`` for a cooler (hot stream ``stream`` -> cold utility).
    ``after_stage`` is the 0-based stage the stream has just left.
    """

    side: str
    stream: int
    utility: int
    after_stage: int


class SolveTry(NamedTuple):
    """How one try of a solve on segmented streams is set up.

    ``margin`` (K) widens the limits of the temperatures at the boundaries
    inside an exchanger beyond their stream's own range: Ipopt can stop at a
    limit that the answer touches. ``positions_started`` starts each
    boundary's place along the duty where the start temperatures put it, not
    at 0 kW. ``area_slack`` widens an installed area by that share: a unit
    rated at its design area has no room at its cap, which Ipopt can find
    infeasible; verification accepts areas 1e-4 short.
    """

    margin: float = 0.0
    positions_started: bool = False
    area_slack: float = 1e-6


@dataclass(frozen=True)
class FixedStructureSpec:
    """Solver-index structure and per-exchanger settings."""

    stage_count: int
    recovery: tuple[RecoveryMatch, ...]
    utilities: tuple[UtilityMatch, ...]
    recovery_approach: Mapping[int, float] = field(default_factory=dict)
    utility_approach: Mapping[int, float] = field(default_factory=dict)
    initial_recovery_duties: Mapping[int, float] = field(default_factory=dict)
    initial_utility_duties: Mapping[int, float] = field(default_factory=dict)
    # Installed area of each exchanger, for the "rating" goal.
    recovery_areas: Mapping[int, float] = field(default_factory=dict)
    utility_areas: Mapping[int, float] = field(default_factory=dict)
    # The design point of each exchanger, by solver period, for the "rating"
    # goal: (duty, theta_1, theta_2, required area or None). Rating caps duty
    # by area * factor * U * Chen-LMTD, the factor making the installed area
    # carry its design duty: required area / Chen area at that point, or
    # exact over Chen LMTD when no required area is given. A point with
    # slices adds the source and sink inlet and outlet temperatures and split
    # fractions, and a unit capped on its slices takes the required area over
    # its own slices rebuilt there as its factor (_design_slice_area).
    recovery_design_points: Mapping[int, Mapping[int, tuple]] = field(
        default_factory=dict
    )
    utility_design_points: Mapping[int, Mapping[int, tuple]] = field(
        default_factory=dict
    )
    # The solver periods each recovery match is held idle in, by match
    # index: the network being solved carries no duty on it there.
    recovery_idle: Mapping[int, frozenset[int]] = field(default_factory=dict)
    # The solver periods each heater or cooler of a plant at hand runs in, by
    # utility index: one out of its utility's reach there raises, not rests.
    utility_runs: Mapping[int, frozenset[int]] = field(default_factory=dict)
    # The "retrofit" goal widens each installed area by this fraction, to
    # cover the approximate mean's error and rounded plant areas.
    area_tolerance: float = 0.0
    # Existing units the "retrofit" goal may enlarge, by solver index.
    enlargeable_recovery: frozenset[int] = frozenset()
    enlargeable_utilities: frozenset[int] = frozenset()
    # The "retrofit" goal adds as little area as lets the network run,
    # whatever the utilities cost: which units are too small, and by how much.
    least_added_area: bool = False
    # Caps an enlargeable unit's added area at this fraction of its installed
    # area; None leaves it uncapped.
    max_added_area_fraction: float | None = None
    # Existing units the "retrofit" goal treats as enhanced (tube inserts,
    # for example), by solver index: each multiplies the unit's heat
    # transfer coefficient, so its capacity, by the factor.
    enhanced_recovery: Mapping[int, float] = field(default_factory=dict)
    enhanced_utilities: Mapping[int, float] = field(default_factory=dict)
    # Heat recovery loops, each (cooler, heater): two utility exchangers, by
    # index in ``utilities``, with equal duties in every period (the loop
    # delivers what it collects, with no loss).
    loops: tuple[tuple[int, int], ...] = ()
    # Utility levels held at their targets, each (utilities, per-period
    # duties): the duties of those utility exchangers, by index in
    # ``utilities``, sum to the level's target in every period.
    level_holds: tuple[tuple[tuple[int, ...], tuple[float, ...]], ...] = ()
    # What the network at hand draws of a utility over its limit, by (side,
    # utility, period): the limit there is the draw.
    utility_draws: Mapping[tuple[str, int, int], float] = field(default_factory=dict)
    # Utility exchangers of the network that this solve leaves out, idle in an
    # earlier one: a default utility stays held on their streams.
    removed_utilities: tuple[UtilityMatch, ...] = ()


@dataclass
class ExchangerPeriodResult:
    """Solved operating state of one exchanger in one period."""

    duty: float
    active: bool
    approach: tuple[float, float]
    source_inlet: float
    source_outlet: float
    sink_inlet: float
    sink_outlet: float
    required_area: float
    source_split: float | None = None
    sink_split: float | None = None
    slices: tuple = ()
    utility_flow: float | None = None


@dataclass
class ExchangerResult:
    """Solved exchanger: per-period states plus the common design area."""

    periods: list[ExchangerPeriodResult]
    area: float
    capital_cost: float
    # Area a retrofit installs on this unit: all of a new unit's area.
    added_area: float = 0.0
    # A retrofit's existing unit: the largest share of its area limit, as the
    # solve holds it, that any period uses (1 at the limit).
    limit_share: float = 0.0

    @property
    def active(self) -> bool:
        return any(period.active for period in self.periods)

    @property
    def max_duty(self) -> float:
        return max(period.duty for period in self.periods)
