"""Fixed-structure duty allocation model for heat exchanger networks.

The user fixes the network: recovery matches by stage, plus heaters and
coolers. Several utilities may serve one stream, and a utility exchanger may
sit between stages as well as at the stream end. The NLP decides only the duty
on every exchanger and the split fractions where several recovery matches share
a stream in one stage (non-isothermal mixing).

Stage and temperature conventions (0-based stages ``k = 0 .. S-1``):

* hot streams pass stages ``0 -> S-1``; cold streams pass ``S-1 -> 0``;
* ``th_in[k]``/``th_out[k]`` and ``tc_in[k]``/``tc_out[k]`` are the stream
  temperatures entering and leaving stage ``k``;
* a utility exchanger placed ``after_stage = k`` acts on its stream just after
  the stream leaves stage ``k``: a cooler between hot stages ``k`` and ``k+1``
  (``k = S-1`` is the hot stream end), a heater between cold stages ``k`` and
  ``k-1`` (``k = 0`` is the cold stream end);
* several utility exchangers at one position run in series: heaters from the
  coldest to the hottest utility, coolers from the warmest to the coldest.

Streams are described by heat-temperature profiles (``ThermalProfile``), so
segmented streams with piecewise heat capacities are handled exactly: energy
balances use ``heat(T)``, the minimum approach is enforced at segment
boundaries inside each exchanger, and reported areas are summed over
duty-aligned slices. A segmented utility keeps its profile shape and segment
prices with a free flow scale.

Objectives (all multi-period aware, weighted by period weights):

* ``"total utility"``: minimise utility duty;
* ``"utility cost"``: minimise operating cost with no area model, so each
  utility's price (segment prices for a segmented utility) decides which
  carries the load;
* ``"total area"``: minimise the sum of common exchanger areas. Each exchanger
  has one area shared by all periods; in every period it must provide at
  least the area that period needs (bypass covers any surplus);
* ``"total cost"``: minimise operating cost plus exchanger capital on the
  common areas;
* ``"rating"``: minimise operating cost with every exchanger's area fixed
  (``FixedStructureSpec.recovery_areas`` and ``utility_areas``). Every
  period's duty must fit within that area; a period needing less runs with a
  bypass.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..solver.arrays import pair_minimum_approach
from ..solver.piecewise import (
    duty_aligned_area_contributions,
    profile_from_solver_arrays,
    utility_thermal_profile,
)
from ._base import piecewise as _piecewise
from .base import BaseHeatExchangerNetworkModel
from .thermal_profiles import ThermalProfile, smooth_clip

FIXED_STRUCTURE_GOALS = frozenset(
    {"total utility", "utility cost", "total area", "total cost", "rating", "retrofit"}
)
HEATER = "hot"
COOLER = "cold"
_AREA_SMOOTHING = 1e-3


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
    # The "retrofit" goal widens each installed area by this fraction, to
    # cover Chen's LMTD error and rounded plant areas.
    area_tolerance: float = 0.0
    # Existing units the "retrofit" goal may enlarge, by solver index.
    enlargeable_recovery: frozenset[int] = frozenset()
    enlargeable_utilities: frozenset[int] = frozenset()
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

    @property
    def active(self) -> bool:
        return any(period.active for period in self.periods)

    @property
    def max_duty(self) -> float:
        return max(period.duty for period in self.periods)


class FixedStructureModel(BaseHeatExchangerNetworkModel):
    """Duty-only NLP on a fixed network with free stream splits."""

    def __init__(
        self,
        *,
        name: str,
        solver: str,
        solver_arrays,
        spec: FixedStructureSpec,
        minimisation_goal: str,
        default_approach: float | None = None,
        max_hot_utility: float | None = None,
        max_cold_utility: float | None = None,
        tol: float = 1e-3,
        solver_options: Mapping[str, Any] | Sequence[str] | None = None,
    ) -> None:
        if minimisation_goal not in FIXED_STRUCTURE_GOALS:
            raise ValueError(
                "fixed-structure duty optimisation supports minimisation goals "
                f"{sorted(FIXED_STRUCTURE_GOALS)}; got {minimisation_goal!r}."
            )
        self.spec = spec
        self.default_approach = default_approach
        self.max_hot_utility = max_hot_utility
        self.max_cold_utility = max_cold_utility
        super().__init__(
            name=name,
            framework="ESM",
            solver=solver,
            solver_arrays=solver_arrays,
            dTmin=float(default_approach or 1.0),
            z_restriction=None,
            min_dqda=0.0,
            minimisation_goal=minimisation_goal,
            non_isothermal_model=True,
            integers=False,
            tol=tol,
            solver_options=solver_options,
        )

    # -- construction -----------------------------------------------------

    def setup(self) -> None:
        self.set_blank_input_parameters()
        self.get_model_parameters_from_solver_arrays()
        self.set_preprocessing()
        self.set_stage_wise_superstructure()
        self.set_obj()

    def set_preprocessing(self) -> None:
        prepare_fixed_structure(self)

    def set_stage_wise_superstructure(self) -> None:
        build_fixed_structure_equations(self)

    def set_obj(self) -> None:
        set_fixed_structure_objective(self)

    def get_post_process(self) -> None:
        post_process_fixed_structure(self)

    def output_to_cmd_line(self) -> None:
        return None

    # -- solver primitives (overridden in tests) --------------------------

    def _var(self, name: str, value: float, lb: float | None, ub: float | None):
        return self.m.Var(value=value, lb=lb, ub=ub)

    def _param(self, name: str, value: float):
        return self.m.Param(value=value)

    def _equal(self, lhs, rhs) -> None:
        self.m.Equation(lhs == rhs)

    def _at_least(self, lhs, rhs):
        return self.m.Equation(lhs >= rhs)

    def _minimise(self, expression) -> None:
        self.m.Minimize(expression)

    def _intermediate(self, expression, name: str):
        return self.m.Intermediate(expression)


# -- preprocessing ------------------------------------------------------------


def prepare_fixed_structure(owner) -> None:
    """Build stream and utility profiles, approach limits and series chains."""

    spec: FixedStructureSpec = owner.spec
    owner.S = int(spec.stage_count)
    owner.K = owner.S + 1
    owner.I = owner.T_h_in_period.shape[1]
    owner.J = owner.T_c_in_period.shape[1]
    owner.N_hu = owner.T_hu_in_period.shape[1]
    owner.N_cu = owner.T_cu_in_period.shape[1]
    _check_indices(owner)
    periods = range(owner.N_periods)

    owner.hot_profiles = [
        [_stream_profile(owner, "hot", n, i) for i in range(owner.I)] for n in periods
    ]
    owner.cold_profiles = [
        [_stream_profile(owner, "cold", n, j) for j in range(owner.J)] for n in periods
    ]
    owner.hot_utility_profiles = [
        [_utility_profile(owner, "hot", n, u) for u in range(owner.N_hu)]
        for n in periods
    ]
    owner.cold_utility_profiles = [
        [_utility_profile(owner, "cold", n, u) for u in range(owner.N_cu)]
        for n in periods
    ]
    owner.hot_load = [[p.total for p in row] for row in owner.hot_profiles]
    owner.cold_load = [[p.total for p in row] for row in owner.cold_profiles]
    largest = max(
        [abs(value) for row in owner.hot_load + owner.cold_load for value in row]
        or [0.0]
    )
    owner.duty_tolerance = max(float(owner.tol), 1e-4 * largest)

    owner.recovery_U = [
        [
            _overall(
                owner.hot_profiles[n][m.hot].mean_htc,
                owner.cold_profiles[n][m.cold].mean_htc,
            )
            for m in spec.recovery
        ]
        for n in periods
    ]
    owner.utility_U = [
        [
            _overall(
                _utility_htc(owner, n, m),
                stream_profile(owner, n, m).mean_htc,
            )
            for m in spec.utilities
        ]
        for n in periods
    ]
    owner.recovery_dt = [
        [
            _approach_limit(
                owner,
                spec.recovery_approach.get(r),
                pair_minimum_approach(
                    owner.hot_profiles[n][m.hot].max_contribution,
                    owner.cold_profiles[n][m.cold].max_contribution,
                ),
            )
            for r, m in enumerate(spec.recovery)
        ]
        for n in periods
    ]
    owner.utility_dt = [
        [
            _approach_limit(
                owner,
                spec.utility_approach.get(e),
                pair_minimum_approach(
                    _utility_contribution(owner, n, m),
                    stream_profile(owner, n, m).max_contribution,
                ),
            )
            for e, m in enumerate(spec.utilities)
        ]
        for n in periods
    ]
    owner.utility_chain = utility_chains(owner)
    owner.hot_matches_at = {
        (i, k): [r for r, m in enumerate(spec.recovery) if (m.hot, m.stage) == (i, k)]
        for i in range(owner.I)
        for k in range(owner.S)
    }
    owner.cold_matches_at = {
        (j, k): [r for r, m in enumerate(spec.recovery) if (m.cold, m.stage) == (j, k)]
        for j in range(owner.J)
        for k in range(owner.S)
    }
    owner.recovery_idle = _idle_recovery_periods(owner)
    _check_utility_reach(owner)
    owner.implied_cold_ends = utility_free_components(owner)


def _stream_profile(owner, side: str, n: int, index: int) -> ThermalProfile:
    """Stream profile for one period; a stream that is off has zero flow."""

    prefix = "h" if side == "hot" else "c"
    if _piecewise._solver_parent_is_segmented(owner, side, index) and _has_duty(
        owner, side, n, index
    ):
        return ThermalProfile.from_piecewise(
            side,
            profile_from_solver_arrays(
                owner.solver_arrays, side=side, parent_index=index, period_index=n
            ),
        )
    names = owner.hot_names if side == "hot" else owner.cold_names
    return ThermalProfile.single(
        side,
        _safe_name(names, index, f"{side}{index}"),
        float(getattr(owner, f"T_{prefix}_in_period")[n][index]),
        float(getattr(owner, f"T_{prefix}_out_period")[n][index]),
        float(getattr(owner, f"f_{prefix}_period")[n][index]),
        float(getattr(owner, f"htc_{prefix}_period")[n][index]),
        float(getattr(owner, f"T_{prefix}_cont_period")[n][index]),
    )


def _has_duty(owner, side: str, n: int, index: int) -> bool:
    """Whether a segmented stream carries heat in period ``n`` (it may be off)."""

    duties = owner.solver_arrays.arrays.get(f"{side}_segment_duty_period")
    if duties is None:
        return True
    return float(sum(duties[n][index])) > 0.0


def _utility_profile(owner, side: str, n: int, index: int) -> ThermalProfile | None:
    """Segmented utilities keep their profile shape; others stay ``None``.

    The shape (segment temperatures, relative heat capacities, prices and
    film coefficients) comes from the targeted utility profile. Its flow
    scales freely with use, like any other utility.
    """

    if not _piecewise._solver_parent_is_segmented(owner, f"{side}_utility", index):
        return None
    try:
        profile = profile_from_solver_arrays(
            owner.solver_arrays,
            side=f"{side}_utility",
            parent_index=index,
            period_index=n,
        )
    except ValueError as exc:
        raise ValueError(
            f"segmented {side} utility {_utility_name(owner, side, index)} has no "
            f"targeted duty in period {n}, so its profile shape is unknown; "
            "target with a demand on this utility or give it a single "
            "temperature range."
        ) from exc
    return ThermalProfile.from_piecewise(side, profile)


def _off(profile: ThermalProfile) -> bool:
    return profile.total <= 0.0


def _recovery_off(owner, n: int, match: RecoveryMatch) -> bool:
    return _off(owner.hot_profiles[n][match.hot]) or _off(
        owner.cold_profiles[n][match.cold]
    )


def stream_off(owner, n: int, match: UtilityMatch) -> bool:
    """Whether the process stream of a utility exchanger is off in period n."""

    return _off(stream_profile(owner, n, match))


def stream_profile(owner, n: int, match: UtilityMatch) -> ThermalProfile:
    """Process-stream profile on the stream side of a utility exchanger."""

    if match.side == HEATER:
        return owner.cold_profiles[n][match.stream]
    return owner.hot_profiles[n][match.stream]


def utility_profile(owner, n: int, match: UtilityMatch) -> ThermalProfile | None:
    if match.side == HEATER:
        return owner.hot_utility_profiles[n][match.utility]
    return owner.cold_utility_profiles[n][match.utility]


def _utility_htc(owner, n: int, match: UtilityMatch) -> float:
    profile = utility_profile(owner, n, match)
    if profile is not None:
        return profile.mean_htc
    table = owner.htc_hu_period if match.side == HEATER else owner.htc_cu_period
    return float(table[n][match.utility])


def _utility_contribution(owner, n: int, match: UtilityMatch) -> float:
    profile = utility_profile(owner, n, match)
    if profile is not None:
        return profile.max_contribution
    table = owner.T_hu_cont_period if match.side == HEATER else owner.T_cu_cont_period
    return float(table[n][match.utility])


def utility_side_temperatures(owner, n: int, e: int) -> tuple[float, float]:
    """(inlet, outlet) of a constant-temperature (non-segmented) utility."""

    match = owner.spec.utilities[e]
    if match.side == HEATER:
        return (
            float(owner.T_hu_in_period[n][match.utility]),
            float(owner.T_hu_out_period[n][match.utility]),
        )
    return (
        float(owner.T_cu_in_period[n][match.utility]),
        float(owner.T_cu_out_period[n][match.utility]),
    )


def _overall(first: float, second: float) -> float:
    """Series film resistance; a missing coefficient (stream off) counts as 1."""

    first = float(first) if float(first) > 0.0 else 1.0
    second = float(second) if float(second) > 0.0 else 1.0
    return 1.0 / (1.0 / first + 1.0 / second)


def _approach_limit(owner, override: float | None, contribution: float) -> float:
    if override is not None:
        return float(override)
    if owner.default_approach is not None:
        return float(owner.default_approach)
    return float(contribution)


def utility_chains(owner) -> dict[tuple[str, int, int], list[int]]:
    """Return utility exchangers per (side, stream, after_stage) in series order."""

    chains: dict[tuple[str, int, int], list[int]] = {}
    for e, match in enumerate(owner.spec.utilities):
        chains.setdefault((match.side, match.stream, match.after_stage), []).append(e)
    for (side, _stream, _stage), members in chains.items():
        if side == HEATER:
            members.sort(key=lambda e: _utility_supply(owner, e))
        else:
            members.sort(key=lambda e: -_utility_supply(owner, e))
    return chains


def _utility_supply(owner, e: int) -> float:
    match = owner.spec.utilities[e]
    profiles = (
        getattr(owner, "hot_utility_profiles", None)
        if match.side == HEATER
        else getattr(owner, "cold_utility_profiles", None)
    )
    if profiles is not None and profiles[0][match.utility] is not None:
        return profiles[0][match.utility].supply
    table = owner.T_hu_in_period if match.side == HEATER else owner.T_cu_in_period
    return float(table[0][match.utility])


def _check_indices(owner) -> None:
    spec = owner.spec
    for match in spec.recovery:
        if not (
            0 <= match.hot < owner.I
            and 0 <= match.cold < owner.J
            and 0 <= match.stage < owner.S
        ):
            raise ValueError(f"recovery match {match} is outside the problem axes.")
    for match in spec.utilities:
        streams, utilities = (
            (owner.J, owner.N_hu) if match.side == HEATER else (owner.I, owner.N_cu)
        )
        if match.side not in {HEATER, COOLER} or not (
            0 <= match.stream < streams
            and 0 <= match.utility < utilities
            and 0 <= match.after_stage < owner.S
        ):
            raise ValueError(f"utility match {match} is outside the problem axes.")


def utility_free_components(owner) -> set[int]:
    """Return one cold stream per utility-free group whose end is implied.

    Streams linked only by recovery (no heater or cooler anywhere in the
    group) must balance exactly. Their target equations are then dependent,
    so one cold stream's end condition is dropped (energy balance implies it)
    to keep the system square for the NLP solver.
    """

    parent = {("hot", i): ("hot", i) for i in range(owner.I)}
    parent.update({("cold", j): ("cold", j) for j in range(owner.J)})

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for match in owner.spec.recovery:
        parent[find(("hot", match.hot))] = find(("cold", match.cold))
    with_utility = {
        find(("cold", m.stream) if m.side == HEATER else ("hot", m.stream))
        for m in owner.spec.utilities
    }
    groups: dict[Any, list[tuple[str, int]]] = {}
    for node in parent:
        groups.setdefault(find(node), []).append(node)
    implied: set[int] = set()
    for root, members in groups.items():
        colds = sorted(index for side, index in members if side == "cold")
        hots = sorted(index for side, index in members if side == "hot")
        if root in with_utility or not colds or not hots:
            continue
        for n in range(owner.N_periods):
            imbalance = sum(owner.hot_load[n][i] for i in hots) - sum(
                owner.cold_load[n][j] for j in colds
            )
            if abs(imbalance) > max(owner.duty_tolerance, 1e-6):
                names = [_name(owner, "hot", i) for i in hots] + [
                    _name(owner, "cold", j) for j in colds
                ]
                raise ValueError(
                    "streams " + ", ".join(names) + " have no heater or cooler "
                    f"and their heat loads differ by {imbalance:g} kW in period "
                    f"{n}; add a utility exchanger."
                )
        implied.add(colds[0])
    return implied


def _idle_recovery_periods(owner) -> list[list[bool]]:
    """Per period, the matches that carry no duty there.

    A match whose supply temperatures are too close for its approach in a
    period cannot run in it at any duty, so it idles there, as it does in
    the design models. One that is too close in every period cannot run at
    all and raises. A match also idles in the periods the structure holds
    it idle in (``FixedStructureSpec.recovery_idle``).
    """

    periods = range(owner.N_periods)
    idle = [[False] * len(owner.spec.recovery) for _n in periods]
    for r, match in enumerate(owner.spec.recovery):
        spans = [
            owner.hot_profiles[n][match.hot].supply
            - owner.cold_profiles[n][match.cold].supply
            for n in periods
        ]
        close = [spans[n] < owner.recovery_dt[n][r] for n in periods]
        if all(close):
            raise ValueError(
                f"recovery match {_name(owner, 'hot', match.hot)} -> "
                f"{_name(owner, 'cold', match.cold)} in stage {match.stage + 1} "
                f"cannot meet its {owner.recovery_dt[0][r]:g} K minimum "
                f"approach: the hot supply is only {spans[0]:g} K above the cold "
                "supply."
            )
        held = owner.spec.recovery_idle.get(r, ())
        for n in periods:
            idle[n][r] = close[n] or n in held
    return idle


def _check_utility_reach(owner) -> None:
    """Reject utility exchangers that cannot meet their approach at any duty.

    Every listed exchanger keeps its approach constraint even at zero duty, so
    a utility that is too cold (or too hot) for its stream would make the
    whole problem infeasible rather than idle.
    """

    for n in range(owner.N_periods):
        for (side, stream, k), members in owner.utility_chain.items():
            for position, e in enumerate(members):
                match = owner.spec.utilities[e]
                dt = owner.utility_dt[n][e]
                profile = stream_profile(owner, n, match)
                own = utility_profile(owner, n, match)
                if own is None:
                    util_in, util_out = utility_side_temperatures(owner, n, e)
                else:
                    util_in = util_out = own.supply
                last_at_end = position == len(members) - 1 and (
                    (side == HEATER and k == 0) or (side == COOLER and k == owner.S - 1)
                )
                if side == HEATER:
                    reach = util_out - profile.supply
                    end_reach = util_in - profile.target
                    what = f"cold stream {_name(owner, 'cold', stream)}"
                else:
                    reach = profile.supply - util_out
                    end_reach = profile.target - util_in
                    what = f"hot stream {_name(owner, 'hot', stream)}"
                label = (
                    f"{'heater' if side == HEATER else 'cooler'} using "
                    f"{_utility_name(owner, side, match.utility)} on {what}"
                )
                if reach + owner.tol < dt:
                    raise ValueError(
                        f"{label} cannot meet its {dt:g} K minimum approach at "
                        "any duty; the utility is on the wrong side of the "
                        "stream's temperature range."
                    )
                if last_at_end and end_reach + owner.tol < dt:
                    raise ValueError(
                        f"{label} is last at the stream end but cannot meet its "
                        f"{dt:g} K minimum approach against the stream target."
                    )


# -- initial point ------------------------------------------------------------


def initial_point(owner, n: int) -> dict[str, Any]:
    """Return a heat-balanced starting point for period ``n``."""

    spec = owner.spec
    q_r = []
    for r, match in enumerate(spec.recovery):
        given = spec.initial_recovery_duties.get(r)
        if given is None:
            hot_share = owner.hot_load[n][match.hot] / max(
                1, _count_on(owner, "hot", match.hot)
            )
            cold_share = owner.cold_load[n][match.cold] / max(
                1, _count_on(owner, "cold", match.cold)
            )
            given = 0.5 * min(hot_share, cold_share, _q_reach(owner, n, r, match))
        q_r.append(max(0.0, min(float(given), _q_max(owner, n, match))))
    q_u = []
    for e, match in enumerate(spec.utilities):
        given = spec.initial_utility_duties.get(e)
        if given is None:
            key = "cold" if match.side == HEATER else "hot"
            recovered = sum(
                q
                for q, m in zip(q_r, spec.recovery)
                if (m.cold if key == "cold" else m.hot) == match.stream
            )
            load = owner.cold_load if key == "cold" else owner.hot_load
            residual = load[n][match.stream] - recovered
            given = max(residual, 0.0) / max(
                _utilities_on(owner, match.side, match.stream), 1
            )
        q_u.append(max(0.0, float(given)))

    utility_out = [0.0] * len(spec.utilities)
    th_in = [[0.0] * owner.S for _ in range(owner.I)]
    th_out = [[0.0] * owner.S for _ in range(owner.I)]
    for i in range(owner.I):
        profile = owner.hot_profiles[n][i]
        h = 0.0
        for k in range(owner.S):
            th_in[i][k] = _clamp(profile, profile.temperature_at(h))
            h += sum(q_r[r] for r in owner.hot_matches_at[(i, k)])
            th_out[i][k] = _clamp(profile, profile.temperature_at(h))
            for e in owner.utility_chain.get((COOLER, i, k), []):
                h += q_u[e]
                utility_out[e] = _clamp(profile, profile.temperature_at(h))
    tc_in = [[0.0] * owner.S for _ in range(owner.J)]
    tc_out = [[0.0] * owner.S for _ in range(owner.J)]
    for j in range(owner.J):
        profile = owner.cold_profiles[n][j]
        h = 0.0
        for k in reversed(range(owner.S)):
            tc_in[j][k] = _clamp(profile, profile.temperature_at(h))
            h += sum(q_r[r] for r in owner.cold_matches_at[(j, k)])
            tc_out[j][k] = _clamp(profile, profile.temperature_at(h))
            for e in owner.utility_chain.get((HEATER, j, k), []):
                h += q_u[e]
                utility_out[e] = _clamp(profile, profile.temperature_at(h))
    return {
        "q_r": q_r,
        "q_u": q_u,
        "th_in": th_in,
        "th_out": th_out,
        "tc_in": tc_in,
        "tc_out": tc_out,
        "utility_out": utility_out,
    }


def _clamp(profile: ThermalProfile, temperature: float) -> float:
    return min(max(temperature, profile.lowest), profile.highest)


def _count_on(owner, side: str, stream: int) -> int:
    return sum(
        1 for m in owner.spec.recovery if (m.hot if side == "hot" else m.cold) == stream
    )


def _utilities_on(owner, side: str, stream: int) -> int:
    return sum(1 for m in owner.spec.utilities if (m.side, m.stream) == (side, stream))


def _q_reach(owner, n: int, r: int, match: RecoveryMatch) -> float:
    """Largest duty the end temperatures allow for one match on its own."""

    hot = owner.hot_profiles[n][match.hot]
    cold = owner.cold_profiles[n][match.cold]
    dt = owner.recovery_dt[n][r]
    hot_limit = hot.heat(
        min(max(cold.supply + dt, hot.lowest), hot.highest), smooth=False
    )
    cold_limit = cold.heat(
        min(max(hot.supply - dt, cold.lowest), cold.highest), smooth=False
    )
    return max(0.0, min(hot_limit, cold_limit))


def _q_max(owner, n: int, match: RecoveryMatch) -> float:
    return max(
        0.0,
        min(
            owner.hot_profiles[n][match.hot].total,
            owner.cold_profiles[n][match.cold].total,
        ),
    )


# -- equations ----------------------------------------------------------------


# A held level's duty stays within this share of its target (or of 1 kW),
# half the tolerance a network is checked against when it holds its levels.
LEVEL_BAND = 5e-4


def build_fixed_structure_equations(owner) -> None:
    """Create variables and constraints for every period."""

    for name in (
        "q_r",
        "q_u",
        "th_in",
        "th_out",
        "tc_in",
        "tc_out",
        "x",
        "y",
        "t_hx",
        "t_cy",
        "theta_r",
        "theta_u",
        "utility_in",
        "utility_out",
        "utility_fraction",
        "utility_outlet",
    ):
        setattr(owner, name, [])
    # Each segmented unit's slice area by (area name, period), for the goals
    # that size areas (``_slice_area``).
    owner.slice_areas = {}
    for n in range(owner.N_periods):
        start = initial_point(owner, n)
        _period_variables(owner, n, start)
        _stream_balances(owner, n)
        _recovery_equations(owner, n, start)
        _utility_equations(owner, n, start)
        _utility_caps(owner, n)
        for cooler, heater in owner.spec.loops:
            owner._equal(owner.q_u[n][heater], owner.q_u[n][cooler])
        for units, targets in owner.spec.level_holds:
            # A band, not an equality: a level at zero would otherwise pin
            # duties bounded at zero, which some Ipopt builds cannot solve.
            target = float(targets[n])
            band = LEVEL_BAND * max(1.0, abs(target))
            duty = sum(owner.q_u[n][e] for e in units)
            owner._at_least(duty, target - band)
            owner._at_least(target + band, duty)
    if owner.minimisation_goal in {"total area", "total cost"}:
        _common_areas(owner)
    elif owner.minimisation_goal == "rating":
        _installed_areas(owner)
    elif owner.minimisation_goal == "retrofit":
        _retrofit_areas(owner)
    else:
        owner.area_r = None
        owner.area_u = None


def _period_variables(owner, n: int, start: Mapping[str, Any]) -> None:
    spec = owner.spec
    # A stream that is off in a period carries no duty there: its exchangers'
    # duties are fixed at zero and its heat balances are skipped, which keeps
    # the period's equations free of empty or duplicated rows.
    owner.q_r.append(
        [
            owner._param(f"qr{r}p{n}", 0.0)
            if _recovery_off(owner, n, m) or owner.recovery_idle[n][r]
            else owner._var(f"qr{r}p{n}", start["q_r"][r], 0.0, _q_max(owner, n, m))
            for r, m in enumerate(spec.recovery)
        ]
    )
    owner.q_u.append(
        [
            owner._param(f"qu{e}p{n}", 0.0)
            if stream_off(owner, n, m)
            else owner._var(
                f"qu{e}p{n}",
                start["q_u"][e],
                0.0,
                stream_profile(owner, n, m).total,
            )
            for e, m in enumerate(spec.utilities)
        ]
    )

    def temperature(name, profile, value):
        return owner._var(name, value, profile.lowest, profile.highest)

    hot = owner.hot_profiles[n]
    cold = owner.cold_profiles[n]
    owner.th_in.append(
        [
            [
                owner._param(f"thi{i}s{k}p{n}", hot[i].supply)
                if k == 0
                else temperature(f"thi{i}s{k}p{n}", hot[i], start["th_in"][i][k])
                for k in range(owner.S)
            ]
            for i in range(owner.I)
        ]
    )
    owner.th_out.append(
        [
            [
                temperature(f"tho{i}s{k}p{n}", hot[i], start["th_out"][i][k])
                for k in range(owner.S)
            ]
            for i in range(owner.I)
        ]
    )
    owner.tc_in.append(
        [
            [
                owner._param(f"tci{j}s{k}p{n}", cold[j].supply)
                if k == owner.S - 1
                else temperature(f"tci{j}s{k}p{n}", cold[j], start["tc_in"][j][k])
                for k in range(owner.S)
            ]
            for j in range(owner.J)
        ]
    )
    owner.tc_out.append(
        [
            [
                temperature(f"tco{j}s{k}p{n}", cold[j], start["tc_out"][j][k])
                for k in range(owner.S)
            ]
            for j in range(owner.J)
        ]
    )
    # The last exchanger of a chain shares its outlet with what follows: the
    # next stage's inlet, or the fixed stream target at the stream end.
    utility_out: list[Any] = [None] * len(spec.utilities)
    utility_in: list[Any] = [None] * len(spec.utilities)
    for (side, stream, k), members in owner.utility_chain.items():
        profile = cold[stream] if side == HEATER else hot[stream]
        if side == HEATER:
            previous = owner.tc_out[n][stream][k]
            following = (
                owner.tc_in[n][stream][k - 1]
                if k > 0
                else owner._param(f"tce{stream}p{n}", profile.target)
            )
        else:
            previous = owner.th_out[n][stream][k]
            following = (
                owner.th_in[n][stream][k + 1]
                if k < owner.S - 1
                else owner._param(f"the{stream}p{n}", profile.target)
            )
        for position, e in enumerate(members):
            utility_in[e] = previous
            utility_out[e] = (
                following
                if position == len(members) - 1
                else temperature(f"tuo{e}p{n}", profile, start["utility_out"][e])
            )
            previous = utility_out[e]
    owner.utility_out.append(utility_out)
    owner.utility_in.append(utility_in)


def _stream_balances(owner, n: int) -> None:
    q_r = owner.q_r[n]
    q_u = owner.q_u[n]
    for i in range(owner.I):
        profile = owner.hot_profiles[n][i]
        for k in range(owner.S):
            if not _off(profile):
                owner._equal(
                    profile.heat(owner.th_out[n][i][k])
                    - profile.heat(owner.th_in[n][i][k]),
                    _sum([q_r[r] for r in owner.hot_matches_at[(i, k)]]),
                )
            _close_stream_link(
                owner,
                profile,
                owner.th_out[n][i][k],
                owner.utility_chain.get((COOLER, i, k), []),
                n,
                owner.th_in[n][i][k + 1] if k < owner.S - 1 else profile.target,
            )
    for j in range(owner.J):
        profile = owner.cold_profiles[n][j]
        for k in range(owner.S):
            if not _off(profile):
                owner._equal(
                    profile.heat(owner.tc_out[n][j][k])
                    - profile.heat(owner.tc_in[n][j][k]),
                    _sum([q_r[r] for r in owner.cold_matches_at[(j, k)]]),
                )
            _close_stream_link(
                owner,
                profile,
                owner.tc_out[n][j][k],
                owner.utility_chain.get((HEATER, j, k), []),
                n,
                owner.tc_in[n][j][k - 1] if k > 0 else profile.target,
                implied=k == 0 and j in owner.implied_cold_ends,
            )
    del q_u


def _close_stream_link(
    owner, profile, leaving, chain, n, downstream, *, implied: bool = False
) -> None:
    """Utility exchangers in series between a stage and the next one (or end).

    A chain's last outlet already is ``downstream``; without a chain the
    leaving temperature must equal it (unless the energy balance implies it).
    """

    current = leaving
    for e in chain:
        outlet = owner.utility_out[n][e]
        if not _off(profile):
            owner._equal(profile.heat(outlet) - profile.heat(current), owner.q_u[n][e])
        current = outlet
    if not chain and not implied:
        owner._equal(current, downstream)


def _recovery_equations(owner, n: int, start: Mapping[str, Any]) -> None:
    spec = owner.spec
    x_row, y_row, hx_row, cy_row, theta_row = [], [], [], [], []
    for r, match in enumerate(spec.recovery):
        i, j, k = match.hot, match.cold, match.stage
        hot = owner.hot_profiles[n][i]
        cold = owner.cold_profiles[n][j]
        hot_branches = owner.hot_matches_at[(i, k)]
        cold_branches = owner.cold_matches_at[(j, k)]
        x = (
            owner._param(f"x{r}p{n}", 1.0)
            if len(hot_branches) == 1
            else owner._var(f"x{r}p{n}", 1.0 / len(hot_branches), 0.0, 1.0)
        )
        y = (
            owner._param(f"y{r}p{n}", 1.0)
            if len(cold_branches) == 1
            else owner._var(f"y{r}p{n}", 1.0 / len(cold_branches), 0.0, 1.0)
        )
        if owner.recovery_idle[n][r]:
            # An idle match changes neither stream: each leaves at its inlet
            # temperature, and the approaches are constants no equation holds.
            dt = owner.recovery_dt[n][r]
            x_row.append(x)
            y_row.append(y)
            hx_row.append(owner.th_in[n][i][k])
            cy_row.append(owner.tc_in[n][j][k])
            theta_row.append(
                (owner._param(f"tr1{r}p{n}", dt), owner._param(f"tr2{r}p{n}", dt))
            )
            continue
        th_in0 = start["th_in"][i][k]
        tc_in0 = start["tc_in"][j][k]
        q0 = start["q_r"][r]
        hx0 = _clamp(
            hot,
            hot.temperature_at(hot.heat(th_in0, smooth=False) + q0 * len(hot_branches)),
        )
        cy0 = _clamp(
            cold,
            cold.temperature_at(
                cold.heat(tc_in0, smooth=False) + q0 * len(cold_branches)
            ),
        )
        t_hx = owner._var(f"thx{r}p{n}", hx0, hot.lowest, hot.highest)
        t_cy = owner._var(f"tcy{r}p{n}", cy0, cold.lowest, cold.highest)
        dt = owner.recovery_dt[n][r]
        upper = hot.supply - cold.supply
        theta_1 = owner._var(
            f"tr1{r}p{n}", min(max(dt, th_in0 - cy0), upper), dt, upper
        )
        theta_2 = owner._var(
            f"tr2{r}p{n}", min(max(dt, hx0 - tc_in0), upper), dt, upper
        )
        q = owner.q_r[n][r]
        th_in = owner.th_in[n][i][k]
        tc_in = owner.tc_in[n][j][k]
        if not _off(hot):
            owner._equal(q, x * (hot.heat(t_hx) - hot.heat(th_in)))
        if not _off(cold):
            owner._equal(q, y * (cold.heat(t_cy) - cold.heat(tc_in)))
        owner._equal(theta_1, th_in - t_cy)
        owner._equal(theta_2, t_hx - tc_in)
        if not _recovery_off(owner, n, match):
            bounds = _interior_approaches(
                owner,
                f"r{r}p{n}",
                (hot, x, th_in, t_hx),
                (cold, y, tc_in, t_cy),
                q,
                dt,
            )
            if bounds is not None:
                owner.slice_areas[(f"ar{r}", n)] = _slice_area(
                    owner,
                    _segments(hot),
                    _segments(cold),
                    q,
                    (theta_1, theta_2),
                    *bounds,
                )
        x_row.append(x)
        y_row.append(y)
        hx_row.append(t_hx)
        cy_row.append(t_cy)
        theta_row.append((theta_1, theta_2))
    owner.x.append(x_row)
    owner.y.append(y_row)
    owner.t_hx.append(hx_row)
    owner.t_cy.append(cy_row)
    owner.theta_r.append(theta_row)
    for branches in owner.hot_matches_at.values():
        if len(branches) > 1:
            owner._equal(_sum([x_row[r] for r in branches]), 1.0)
    for branches in owner.cold_matches_at.values():
        if len(branches) > 1:
            owner._equal(_sum([y_row[r] for r in branches]), 1.0)


# Smoothing width of a slice overlap, as a share of the exchanger's duty.
_SLICE_WIDTH = 1e-4

# Goals whose areas are sized by slices on segmented streams.
_SIZED_GOALS = frozenset({"total area", "total cost", "rating", "retrofit"})


def _interior_approaches(owner, tag: str, hot_side, cold_side, q, dt: float):
    """Minimum approach at segment boundaries inside a counter-current match.

    Each side is ``(profile, flow fraction, inlet, outlet)``. A boundary of one
    side is clipped (smoothly) into that side's temperature range; the other
    side's temperature at the same duty position follows from its heat
    balance and must stay ``dt`` away.

    When the goal sizes areas by slices, returns each side's boundaries as
    ``(position, approach)`` for ``_slice_area``; otherwise ``None``.
    """

    hot, a, h_in, h_out = hot_side
    cold, b, c_in, c_out = cold_side
    sized = owner.minimisation_goal in _SIZED_GOALS and (
        hot.segmented or cold.segmented
    )
    hot_bounds, cold_bounds = [], []
    for index, boundary in enumerate(hot.breakpoints):
        point = smooth_clip(boundary, h_out, h_in, hot.rounding_widths[index])
        given = a * (hot.heat(point) - hot.heat(h_in))
        at = _start_clip(boundary, h_out, h_in)
        start = _midpoint(cold)
        partner = owner._var(f"bh{index}{tag}", start, cold.lowest, cold.highest)
        owner._equal(b * (cold.heat(partner) - cold.heat(c_in)), q - given)
        owner._at_least(point - partner, dt)
        if sized:
            approach = _approach_var(
                owner, f"dh{index}{tag}", dt, None if at is None else at - start
            )
            owner._equal(approach, point - partner)
            hot_bounds.append((given, approach))
    for index, boundary in enumerate(cold.breakpoints):
        point = smooth_clip(boundary, c_in, c_out, cold.rounding_widths[index])
        received = b * (cold.heat(point) - cold.heat(c_in))
        at = _start_clip(boundary, c_in, c_out)
        start = _midpoint(hot)
        partner = owner._var(f"bc{index}{tag}", start, hot.lowest, hot.highest)
        owner._equal(a * (hot.heat(partner) - hot.heat(h_in)), q - received)
        owner._at_least(partner - point, dt)
        if sized:
            approach = _approach_var(
                owner, f"dc{index}{tag}", dt, None if at is None else start - at
            )
            owner._equal(approach, partner - point)
            cold_bounds.append((q - received, approach))
    if not sized:
        return None
    return hot_bounds, cold_bounds


def _approach_var(owner, name: str, dt: float, start: float | None = None):
    """The approach at a boundary inside an exchanger, bounded at zero so the
    slice LMTDs stay real while the solver moves. It starts where the
    temperatures around it start (``start``) when that is positive, so its
    equation holds at the start."""

    value = start if start is not None and start > 0.0 else max(float(dt), 1.0)
    return owner._var(name, value, 0.0, None)


def _start_clip(boundary: float, low, high) -> float | None:
    """``boundary`` clipped between the start values of ``low`` and ``high``
    (numbers or solver variables); ``None`` when one has no start value."""

    lower, upper = _start_of(low), _start_of(high)
    if lower is None or upper is None:
        return None
    lower, upper = sorted((lower, upper))
    return min(max(float(boundary), lower), upper)


def _start_of(value) -> float | None:
    """The start value of a number or solver variable; ``None`` for an
    expression, which has none of its own."""

    try:
        return _numeric(value)
    except (TypeError, ValueError, AttributeError, IndexError):
        return None


def _segments(profile: ThermalProfile) -> list[tuple[float, float, float]]:
    """``profile``'s segments as ``(lowest, highest, film coefficient)``, in
    the order a counter-current exchanger meets them from its hot inlet end:
    a hot stream's from its supply, a cold stream's from its target."""

    segments = [
        (min(a, b), max(a, b), h)
        for a, b, h in zip(profile.t_in, profile.t_out, profile.htc)
    ]
    return segments if profile.side == "hot" else segments[::-1]


def _slice_area(owner, hot_segments, cold_segments, q, ends, hot_bounds, cold_bounds):
    """An exchanger's area as the sum of its slices, for the solver.

    Positions run along the duty from the hot inlet end (0) to the hot outlet
    end (``q``). Each side's segments lie between its boundaries there, given
    as ``(position, approach)``: ``hot_bounds`` from the hot inlet end,
    ``cold_bounds`` in profile order, so from the other end. A slice is where
    a hot segment overlaps a cold one: both sides run linearly and the overall
    film coefficient is constant, so its area is its duty over that
    coefficient and the Chen LMTD of the approaches at its two ends. Each end
    is a boundary of one side or the other, whichever lies further in.
    Overlaps use smooth maxima over a width that is a share of the
    exchanger's own duty (``_SLICE_WIDTH``, with a floor so a unit at no
    duty stays smooth), so a pair that does not overlap adds next to nothing
    however small the exchanger is beside the model's largest load; a pair
    whose hot segment is nowhere hotter than the cold one never overlaps and
    is left out.
    """

    # Each boundary's position is a variable: every cell it bounds reads it,
    # and repeating its heat expression there made each solver iteration
    # many times dearer (a Hallberg retrofit step took 257 s, not 6 s).
    hot_bounds = [(_position_var(owner, p), d) for p, d in hot_bounds]
    cold_bounds = [(_position_var(owner, p), d) for p, d in cold_bounds]
    return _slice_cells(
        float(owner.duty_tolerance),
        hot_segments,
        cold_segments,
        q,
        ends,
        hot_bounds,
        cold_bounds,
    )


def _slice_cells(
    tolerance, hot_segments, cold_segments, q, ends, hot_bounds, cold_bounds
):
    """The cells of ``_slice_area`` summed, for solver expressions or for
    numbers (one-element arrays round as the solver does)."""

    width = _SLICE_WIDTH * q + 1e-6 * tolerance
    theta_1, theta_2 = ends
    hot_marks = [(0.0, theta_1), *hot_bounds, (q, theta_2)]
    cold_marks = [(0.0, theta_1), *reversed(cold_bounds), (q, theta_2)]
    terms = []
    for k, (_hot_low, hot_high, hot_htc) in enumerate(hot_segments):
        (h0, dh0), (h1, dh1) = hot_marks[k], hot_marks[k + 1]
        for j, (cold_low, _cold_high, cold_htc) in enumerate(cold_segments):
            if hot_high <= cold_low:
                continue
            (c0, dc0), (c1, dc1) = cold_marks[j], cold_marks[j + 1]
            # Both sides share the ends (0 and ``q``): there the overlap
            # starts or stops exactly, with no smoothing to take off.
            if h0 is c0:
                start, first = h0, dh0
            else:
                start = c0 + _smooth_max0(h0 - c0, width)
                first = dc0 + _smooth_step(h0 - c0, width) * (dh0 - dc0)
            if h1 is c1:
                end, last = h1, dh1
            else:
                end = h1 - _smooth_max0(h1 - c1, width)
                last = dc1 + _smooth_step(c1 - h1, width) * (dh1 - dc1)
            length = _smooth_max0(end - start, width)
            overall = _overall(hot_htc, cold_htc)
            terms.append(length / (overall * chen_lmtd(first, last)))
    return _sum(terms)


def _design_slice_area(owner, unit, n: int, point) -> float | None:
    """The slice area the solver's own geometry gives an exchanger (``unit``
    a ``(side, index)``) at a design point ``(duty, theta_1, theta_2,
    required, source inlet, source outlet, sink inlet, sink outlet, source
    split, sink split)``.

    The solver rounds each segment kink, which puts its slice area a few
    tenths of a percent from the exact slices'. The boundaries are clipped
    and their heat taken as the solve does, on one-element arrays (which
    round as the solver's expressions do); the outlets and each boundary's
    partner follow from the inlets and the duty. Against a utility without
    a profile its temperature runs linearly in duty, as in
    ``_linear_utility_interior``.
    """

    side, index = unit
    if side != "recovery":
        return _design_utility_slice_area(owner, index, n, point)
    match = owner.spec.recovery[index]
    hot, cold = owner.hot_profiles[n][match.hot], owner.cold_profiles[n][match.cold]
    duty = float(point[0])

    def fraction(profile, inlet, outlet, recorded) -> float:
        # Each side's flow fraction is the duty over its rounded heat from
        # inlet to outlet, as the solve's balance holds it; a record need
        # not carry its split.
        span = abs(_rounded_heat(profile, outlet) - _rounded_heat(profile, inlet))
        return duty / span if span > 1e-9 else float(recorded or 1.0)

    h_in, h_out, c_in, c_out = _solver_endpoints(point, (hot, hot, cold, cold))
    a = fraction(hot, h_in, h_out, point[8])
    b = fraction(cold, c_in, c_out, point[9])
    return _design_pair_slice_area(owner, (hot, a, h_in), (cold, b, c_in), duty)


def _solver_endpoints(point, profiles) -> list[float]:
    """A design point's source and sink inlet and outlet temperatures on the
    solver's rounded heat curves. An endpoint the point flags as taken from
    its slices (its eleventh field) is on the exact profile, so it is mapped
    to the solver's temperature with the same heat; ``profiles`` gives each
    endpoint's profile, ``None`` to leave it as it is."""

    flags = point[10] if len(point) > 10 else (False,) * 4
    endpoints = []
    for temperature, profile, exact in zip(point[4:8], profiles, flags):
        temperature = float(temperature)
        if exact and profile is not None:
            temperature = _rounded_temperature(profile, profile.heat(temperature))
        endpoints.append(temperature)
    return endpoints


def _design_pair_slice_area(owner, hot_side, cold_side, duty: float) -> float:
    """``_design_slice_area`` between two profiles, each side given as
    ``(profile, flow fraction, inlet)``."""

    import numpy as np

    hot, a, h_in = hot_side
    cold, b, c_in = cold_side
    h_out = _rounded_temperature(hot, _rounded_heat(hot, h_in) + duty / a)
    c_out = _rounded_temperature(cold, _rounded_heat(cold, c_in) + duty / b)
    hot_bounds, cold_bounds = [], []
    for k, boundary in enumerate(hot.breakpoints):
        at = smooth_clip(np.array([boundary]), h_out, h_in, hot.rounding_widths[k])
        given = a * (hot.heat(at) - _rounded_heat(hot, h_in))
        rest = (duty - given[0]) / b
        partner = _rounded_temperature(cold, _rounded_heat(cold, c_in) + rest)
        hot_bounds.append((given, at - partner))
    for k, boundary in enumerate(cold.breakpoints):
        at = smooth_clip(np.array([boundary]), c_in, c_out, cold.rounding_widths[k])
        received = b * (cold.heat(at) - _rounded_heat(cold, c_in))
        rest = (duty - received[0]) / a
        partner = _rounded_temperature(hot, _rounded_heat(hot, h_in) + rest)
        cold_bounds.append((duty - received, partner - at))
    sized = _slice_cells(
        float(owner.duty_tolerance),
        _segments(hot),
        _segments(cold),
        np.array([duty]),
        (np.array([h_in - c_out]), np.array([h_out - c_in])),
        hot_bounds,
        cold_bounds,
    )
    return float(np.asarray(sized).ravel()[0])


def _rounded_heat(profile: ThermalProfile, temperature: float) -> float:
    """``profile``'s heat at ``temperature``, rounded at its kinks as the
    solver's expressions are (an array takes that path; a number is exact)."""

    import numpy as np

    return float(profile.heat(np.array([float(temperature)]))[0])


def _rounded_temperature(profile: ThermalProfile, heat: float) -> float:
    """The inverse of ``_rounded_heat``, by bisection over the profile's
    range: the solve finds each temperature on the rounded curve, which near
    a kink parts from the exact one ``temperature_at`` inverts."""

    low, high = float(profile.lowest), float(profile.highest)
    for _ in range(100):
        middle = 0.5 * (low + high)
        if (_rounded_heat(profile, middle) < heat) == (profile.side == "cold"):
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _design_utility_slice_area(owner, index: int, n: int, point) -> float | None:
    """``_design_slice_area`` for heater or cooler ``index``. Against a
    utility without a profile the stream's boundaries carry the approach to
    the utility's temperature, linear in duty. A segmented utility is a
    profile like a stream's, its flow scale the duty over its heat from its
    supply to its recorded outlet (rounded, as the solve's)."""

    import numpy as np

    match = owner.spec.utilities[index]
    profile = stream_profile(owner, n, match)
    own = utility_profile(owner, n, match)
    heater = match.side == HEATER
    # Source then sink, each inlet and outlet: a heater's source is its
    # utility, a cooler's its stream.
    sides = (own, own, profile, profile) if heater else (profile, profile, own, own)
    source_in, source_out, sink_in, sink_out = _solver_endpoints(point, sides)
    if own is not None:
        outlet = source_out if heater else sink_out
        scale = float(point[0]) / float(own.heat(np.array([outlet]))[0])
        utility = (own, scale, own.supply)
        stream = (profile, 1.0, sink_in if heater else source_in)
        hot_side, cold_side = (utility, stream) if heater else (stream, utility)
        return _design_pair_slice_area(owner, hot_side, cold_side, float(point[0]))
    util_in, util_out = utility_side_temperatures(owner, n, index)
    duty = float(point[0])
    stream_in = sink_in if heater else source_in
    stream_out = _rounded_temperature(profile, _rounded_heat(profile, stream_in) + duty)
    bounds = []
    for boundary, width in zip(profile.breakpoints, profile.rounding_widths):
        low, high = (stream_in, stream_out) if heater else (stream_out, stream_in)
        at = smooth_clip(np.array([boundary]), low, high, width)
        d = profile.heat(at) - profile.heat(np.array([stream_in]))
        if heater:
            gap = duty * (util_in - at) - (util_in - util_out) * (duty - d)
            bounds.append((duty - d, gap / duty))
        else:
            gap = duty * (at - util_in) - (util_out - util_in) * (duty - d)
            bounds.append((d, gap / duty))
    utility = [(min(util_in, util_out), max(util_in, util_out))]
    utility = [(*utility[0], _utility_htc(owner, n, match))]
    stream = _segments(profile)
    if heater:
        ends = (util_in - stream_out, util_out - stream_in)
        hot, cold, hot_bounds, cold_bounds = utility, stream, [], bounds
    else:
        ends = (stream_in - util_out, stream_out - util_in)
        hot, cold, hot_bounds, cold_bounds = stream, utility, bounds, []
    sized = _slice_cells(
        float(owner.duty_tolerance),
        hot,
        cold,
        np.array([duty]),
        tuple(np.array([end]) for end in ends),
        hot_bounds,
        cold_bounds,
    )
    return float(np.asarray(sized).ravel()[0])


def _position_var(owner, position):
    """``position`` held by a variable of its own; a number stays as it is."""

    if isinstance(position, int | float):
        return position
    held = owner._var("slice_position", 0.0, None, None)
    owner._equal(held, position)
    return held


def _smooth_max0(x, width: float):
    """Smooth ``max(x, 0)`` over ``width``; exact for plain numbers."""

    if isinstance(x, int | float):
        return max(float(x), 0.0)
    return 0.5 * (x + (x * x + width * width) ** 0.5)


def _smooth_step(x, width: float):
    """Smooth step from 0 (``x`` well below zero) to 1 (well above)."""

    if isinstance(x, int | float):
        return 1.0 if x > 0.0 else (0.5 if x == 0.0 else 0.0)
    return 0.5 + 0.5 * x / (x * x + width * width) ** 0.5


def _midpoint(profile: ThermalProfile) -> float:
    return 0.5 * (profile.supply + profile.target)


def _utility_equations(owner, n: int, start: Mapping[str, Any]) -> None:
    theta_row = []
    fraction_row: list[Any] = []
    outlet_row: list[Any] = []
    for e, match in enumerate(owner.spec.utilities):
        profile = stream_profile(owner, n, match)
        own = utility_profile(owner, n, match)
        stream_in = owner.utility_in[n][e]
        stream_out = owner.utility_out[n][e]
        q = owner.q_u[n][e]
        dt = owner.utility_dt[n][e]
        if own is None:
            util_in, util_out = utility_side_temperatures(owner, n, e)
            fraction = None
            util_outlet = util_out
        else:
            fraction = owner._var(
                f"w{e}p{n}", start["q_u"][e] / max(own.total, 1e-9), 0.0, None
            )
            util_in = own.supply
            util_outlet = owner._var(f"tw{e}p{n}", own.target, own.lowest, own.highest)
            owner._equal(q, fraction * own.heat(util_outlet))
        if match.side == HEATER:
            hot_end = util_in - stream_out
            cold_end = util_outlet - stream_in
        else:
            hot_end = stream_in - util_outlet
            cold_end = stream_out - util_in
        start_in = _start_stream_inlet(owner, n, e, start)
        start_out = start["utility_out"][e]
        start_util_out = own.target if own is not None else util_out
        if match.side == HEATER:
            start_ends = (util_in - start_out, start_util_out - start_in)
        else:
            start_ends = (start_in - start_util_out, start_out - util_in)
        theta_1 = owner._var(f"tu1{e}p{n}", max(dt, start_ends[0]), dt, None)
        theta_2 = owner._var(f"tu2{e}p{n}", max(dt, start_ends[1]), dt, None)
        owner._equal(theta_1, hot_end)
        owner._equal(theta_2, cold_end)
        if stream_off(owner, n, match):
            pass
        elif own is not None:
            utility_side = (own, fraction, util_in, util_outlet)
            stream_side = (profile, 1.0, stream_in, stream_out)
            hot_side, cold_side = (
                (utility_side, stream_side)
                if match.side == HEATER
                else (stream_side, utility_side)
            )
            bounds = _interior_approaches(
                owner, f"u{e}p{n}", hot_side, cold_side, q, dt
            )
            if bounds is not None:
                owner.slice_areas[(f"au{e}", n)] = _slice_area(
                    owner,
                    _segments(hot_side[0]),
                    _segments(cold_side[0]),
                    q,
                    (theta_1, theta_2),
                    *bounds,
                )
        elif profile.segmented and (
            abs(util_in - util_out) > 1e-9 or owner.minimisation_goal in _SIZED_GOALS
        ):
            bounds = _linear_utility_interior(
                owner,
                match,
                profile,
                stream_in,
                stream_out,
                util_in,
                util_out,
                q,
                dt,
                tag=f"u{e}p{n}",
            )
            if bounds is not None:
                utility = [
                    (
                        min(util_in, util_out),
                        max(util_in, util_out),
                        _utility_htc(owner, n, match),
                    )
                ]
                stream = _segments(profile)
                hot, cold = (
                    (utility, stream) if match.side == HEATER else (stream, utility)
                )
                owner.slice_areas[(f"au{e}", n)] = _slice_area(
                    owner, hot, cold, q, (theta_1, theta_2), *bounds
                )
        theta_row.append((theta_1, theta_2))
        fraction_row.append(fraction)
        outlet_row.append(util_outlet)
    owner.theta_u.append(theta_row)
    owner.utility_fraction.append(fraction_row)
    owner.utility_outlet.append(outlet_row)


def _start_stream_inlet(owner, n: int, e: int, start) -> float:
    """Stream-side inlet temperature of utility exchanger ``e`` at the start."""

    match = owner.spec.utilities[e]
    members = owner.utility_chain[(match.side, match.stream, match.after_stage)]
    position = members.index(e)
    if position > 0:
        return start["utility_out"][members[position - 1]]
    if match.side == HEATER:
        return start["tc_out"][match.stream][match.after_stage]
    return start["th_out"][match.stream][match.after_stage]


def _linear_utility_interior(
    owner, match, profile, stream_in, stream_out, util_in, util_out, q, dt, tag=""
):
    """Approach at stream segment boundaries against a sliding utility.

    A constant-flow utility's temperature is linear in duty, so with ``d`` the
    stream-side duty at the boundary the utility temperature there is
    ``util_in + (util_out - util_in) * (q - d) / q``. Multiplying by ``q``
    keeps the constraint smooth and trivially true at zero duty.

    When the goal sizes areas by slices, returns the stream's boundaries as
    ``(position, approach)`` on its side, none on the utility's, for
    ``_slice_area``; otherwise ``None``. Each approach is a variable bounded
    at zero that ``q`` times holds the constraint's left side.
    """

    sized = owner.minimisation_goal in _SIZED_GOALS
    bounds = []
    for index, (boundary, width) in enumerate(
        zip(profile.breakpoints, profile.rounding_widths)
    ):
        if match.side == HEATER:
            point = smooth_clip(boundary, stream_in, stream_out, width)
            d = profile.heat(point) - profile.heat(stream_in)
            gap = q * (util_in - point) - (util_in - util_out) * (q - d)
            position = q - d
        else:
            point = smooth_clip(boundary, stream_out, stream_in, width)
            d = profile.heat(point) - profile.heat(stream_in)
            gap = q * (point - util_in) - (util_out - util_in) * (q - d)
            position = d
        owner._at_least(gap, dt * q)
        if sized:
            approach = _approach_var(owner, f"ds{index}{tag}", dt)
            owner._equal(q * approach, gap)
            bounds.append((position, approach))
    if not sized:
        return None
    return ([], bounds) if match.side == HEATER else (bounds, [])


def _utility_caps(owner, n: int) -> None:
    heaters = [
        e
        for e, m in enumerate(owner.spec.utilities)
        if m.side == HEATER and not stream_off(owner, n, m)
    ]
    coolers = [
        e
        for e, m in enumerate(owner.spec.utilities)
        if m.side == COOLER and not stream_off(owner, n, m)
    ]
    if owner.max_hot_utility is not None and heaters:
        owner._at_least(
            float(owner.max_hot_utility), _sum([owner.q_u[n][e] for e in heaters])
        )
    if owner.max_cold_utility is not None and coolers:
        owner._at_least(
            float(owner.max_cold_utility), _sum([owner.q_u[n][e] for e in coolers])
        )


def chen_lmtd(theta_1, theta_2):
    """Chen (1987) LMTD approximation with the source smoothing constant."""

    return (theta_1 * theta_2 * (theta_1 + theta_2) / 2 + _AREA_SMOOTHING) ** (1 / 3)


def cube_root_lmtd(theta_1, theta_2):
    """Underwood's cube-root mean ``((theta_1**(1/3) + theta_2**(1/3)) / 2)**3``.

    Closer to the exact LMTD than Chen's for uneven ends: at end approaches
    20 K and 1 K it is 1.0 % over the exact 6.342 K where Chen's is 6.3 %
    under. An installed-area cap with no design point to calibrate it uses
    this (review finding 43).
    """

    return ((theta_1 ** (1 / 3) + theta_2 ** (1 / 3)) / 2) ** 3


def _unit_terms(owner, side: str, index: int):
    """One unit's duty, U and end approaches in every period."""

    duty, coefficient, theta = (
        (owner.q_r, owner.recovery_U, owner.theta_r)
        if side == "recovery"
        else (owner.q_u, owner.utility_U, owner.theta_u)
    )
    periods = range(owner.N_periods)
    return (
        [duty[n][index] for n in periods],
        [coefficient[n][index] for n in periods],
        [theta[n][index] for n in periods],
    )


def _common_area(owner, name: str, duties, coefficients, thetas):
    """One area for a unit, at least what every period needs.

    With one period the area is the Chen-LMTD expression itself. With several
    periods it is a variable bounded below by each period's requirement, so
    periods that need less area run with a bypass. A period whose area is
    sized by slices (``_slice_area``) needs the slices' sum instead.
    """

    slices = owner.slice_areas

    def needed(n: int):
        sliced = slices.get((name, n))
        if sliced is not None:
            return sliced
        return duties[n] / (coefficients[n] * chen_lmtd(*thetas[n]))

    if owner.N_periods == 1:
        return owner._intermediate(needed(0), name)
    start = max(
        _numeric(duties[n]) / (coefficients[n] * _start_lmtd(thetas[n]))
        for n in range(owner.N_periods)
    )
    area = owner._var(name, start, 0.0, None)
    for n in range(owner.N_periods):
        if (name, n) in slices:
            owner._at_least(area, slices[(name, n)])
        else:
            owner._at_least(area * coefficients[n] * chen_lmtd(*thetas[n]), duties[n])
    return area


def _design_factor(point, coefficient: float) -> float:
    """Installed-area capacity factor at a unit's design point (1 without)."""

    if point is None:
        return 1.0
    duty, theta_1, theta_2, required = point[:4]
    if duty <= 0.0 or min(theta_1, theta_2) <= 0.0:
        return 1.0
    chen = chen_lmtd(theta_1, theta_2)
    if required:
        return duty / (float(coefficient) * chen) / float(required)
    return exact_lmtd(theta_1, theta_2) / chen


def _slice_factor(owner, unit, n: int, point) -> float:
    """A slice cap's factor at a unit's design point: its recorded slice
    area (exact LMTD) over the area the solver's own slices give there
    (``_design_slice_area``), so the installed area carries the design duty
    and no more; 1 without a recorded slice area or a geometry to rebuild."""

    if point is None or len(point) < 10 or not point[3]:
        return 1.0
    sized = _design_slice_area(owner, unit, n, point)
    if sized is None or sized <= 0.0:
        return 1.0
    return float(point[3]) / sized


def _cap_installed(
    owner, capacity, design, duties, coefficients, thetas, slices=None, unit=None
) -> list:
    """The unit's duty in every period fits ``capacity`` (an area).

    Returns each period's cap with its slope in area, as ``(constraint,
    factor, thetas, mean)``: the cap's left side grows by ``factor *
    mean(*thetas)`` per m2. ``mean`` is Chen's LMTD where a design point
    calibrates the factor to the exact mean there, and the cube-root mean
    (``cube_root_lmtd``) where none does. A period with a slice area
    (``slices``, from ``_slice_area``) caps that area times its design factor
    instead, ``capacity >= factor * slices[n]`` (``_slice_factor`` of
    ``unit``, a ``(side, index)``), returned with ``thetas`` ``None``.
    """

    caps = []
    for n in range(owner.N_periods):
        sliced = None if slices is None else slices[n]
        if sliced is not None:
            factor = (
                1.0 if unit is None else _slice_factor(owner, unit, n, design.get(n))
            )
            caps.append(
                (owner._at_least(capacity, factor * sliced), factor, None, chen_lmtd)
            )
            continue
        point = design.get(n)
        mean = chen_lmtd if _calibrates(point) else cube_root_lmtd
        factor = _design_factor(point, coefficients[n]) * coefficients[n]
        constraint = owner._at_least(capacity * factor * mean(*thetas[n]), duties[n])
        caps.append((constraint, factor, thetas[n], mean))
    return caps


def _calibrates(point) -> bool:
    """Whether a design point sets a cap's factor (``_design_factor``)."""

    if point is None:
        return False
    duty, theta_1, theta_2 = point[:3]
    return duty > 0.0 and min(theta_1, theta_2) > 0.0


def _common_areas(owner) -> None:
    """One area per exchanger, at least what every period needs."""

    owner.area_r = [
        _common_area(owner, f"ar{r}", *_unit_terms(owner, "recovery", r))
        for r in range(len(owner.spec.recovery))
    ]
    owner.area_u = [
        _common_area(owner, f"au{e}", *_unit_terms(owner, "utility", e))
        for e in range(len(owner.spec.utilities))
    ]


# The rating cap widens each installed area by this share: a unit rated at
# exactly its design area runs at its cap with no slack, which Ipopt can find
# infeasible. Verification accepts areas 1e-4 short, far wider.
_RATING_SLACK = 1e-6


def _installed_areas(owner) -> None:
    """Each exchanger's installed area caps its duty in every period."""

    owner.rating_terms = {}
    # A rating's ``area_tolerance`` widens every installed area, as a
    # retrofit's does its existing units'.
    widen = (1.0 + _RATING_SLACK) * (
        1.0 + float(getattr(owner.spec, "area_tolerance", 0.0) or 0.0)
    )

    def installed(side, areas, points, count):
        fixed = []
        tag = "ar" if side == "recovery" else "au"
        for e in range(count):
            area = float(areas[e])
            caps = _cap_installed(
                owner,
                area * widen,
                points.get(e, {}),
                *_unit_terms(owner, side, e),
                slices=[
                    owner.slice_areas.get((f"{tag}{e}", n))
                    for n in range(owner.N_periods)
                ],
                unit=(side, e),
            )
            # Per period, the cap's factor per m2 and end approaches, to
            # compare with verification's exact sizing (``rating_allowances``).
            owner.rating_terms[(side, e)] = [
                (factor, thetas, mean) for _constraint, factor, thetas, mean in caps
            ]
            fixed.append(area)
        return fixed

    spec = owner.spec
    owner.area_r = installed(
        "recovery",
        spec.recovery_areas,
        spec.recovery_design_points,
        len(spec.recovery),
    )
    owner.area_u = installed(
        "utility", spec.utility_areas, spec.utility_design_points, len(spec.utilities)
    )


def _retrofit_areas(owner) -> None:
    """Existing units keep their installed areas; new units are sized.

    A unit with an installed area (an existing unit) is capped at that area
    widened by ``spec.area_tolerance``; an enlargeable one adds a free added
    area to the cap. A unit without one (a new unit) gets a common design
    area, all of it added. The objective prices every added area.
    """

    widen = 1.0 + float(owner.spec.area_tolerance)
    fraction = owner.spec.max_added_area_fraction
    owner.area_caps = {}
    owner.rating_terms = {}
    if hasattr(owner.m, "import_duals"):
        owner.m.import_duals()

    def unit(side, tag, index, areas, points, enlargeable):
        terms = _unit_terms(owner, side, index)
        if index not in areas:
            area = _common_area(owner, f"{tag}{index}", *terms)
            return area, area
        installed = float(areas[index])
        cap = None if fraction is None else float(fraction) * installed
        added = (
            owner._var(f"d{tag}{index}", 0.0, 0.0, cap) if index in enlargeable else 0.0
        )
        enhancement = float(
            (
                owner.spec.enhanced_recovery
                if side == "recovery"
                else owner.spec.enhanced_utilities
            ).get(index, 1.0)
        )
        caps = _cap_installed(
            owner,
            (installed * widen + added) * enhancement,
            points.get(index, {}),
            *terms,
            slices=[
                owner.slice_areas.get((f"{tag}{index}", n))
                for n in range(owner.N_periods)
            ],
            unit=(side, index),
        )
        # Per period, the cap's factor per m2 (design calibration times U)
        # and end approaches, to compare with verification's sizing.
        owner.rating_terms[(side, index)] = [
            (factor, thetas, mean) for _constraint, factor, thetas, mean in caps
        ]
        # The value of installed area counts its widening and enhancement. A
        # slice cap (``thetas`` ``None``) holds its factor on the slices'
        # side, so its slope in installed area leaves the factor out.
        owner.area_caps[(side, index)] = [
            (
                constraint,
                (1.0 if thetas is None else factor) * widen * enhancement,
                thetas,
                mean,
            )
            for constraint, factor, thetas, mean in caps
        ]
        return installed, added

    spec = owner.spec
    recovery = [
        unit(
            "recovery",
            "ar",
            r,
            spec.recovery_areas,
            spec.recovery_design_points,
            spec.enlargeable_recovery,
        )
        for r in range(len(spec.recovery))
    ]
    utilities = [
        unit(
            "utility",
            "au",
            e,
            spec.utility_areas,
            spec.utility_design_points,
            spec.enlargeable_utilities,
        )
        for e in range(len(spec.utilities))
    ]
    owner.area_r = [area for area, _added in recovery]
    owner.added_area_r = [added for _area, added in recovery]
    owner.area_u = [area for area, _added in utilities]
    owner.added_area_u = [added for _area, added in utilities]


def _start_lmtd(thetas) -> float:
    theta_1, theta_2 = (_numeric(theta) for theta in thetas)
    return max(chen_lmtd(max(theta_1, 1e-6), max(theta_2, 1e-6)), 1e-6)


# -- objective ----------------------------------------------------------------


def set_fixed_structure_objective(owner) -> None:
    goal = owner.minimisation_goal
    if goal == "total utility":
        owner.objective_expression = _weighted(
            owner, [_sum(owner.q_u[n]) for n in range(owner.N_periods)]
        )
    elif goal == "total area":
        owner.objective_expression = _sum(list(owner.area_r) + list(owner.area_u))
    elif goal in {"rating", "utility cost"}:
        owner.objective_expression = operating_cost_expression(owner)
    elif goal == "retrofit":
        owner.objective_expression = operating_cost_expression(
            owner
        ) + retrofit_capital_expression(owner)
    else:
        owner.objective_expression = operating_cost_expression(
            owner
        ) + capital_cost_expression(owner)
    owner._minimise(owner.objective_expression)


def operating_cost_expression(owner):
    """Weighted utility cost; segmented utilities pay their segment prices."""

    return _weighted(
        owner,
        [
            _sum(
                [
                    _utility_cost_term(owner, n, e)
                    for e in range(len(owner.spec.utilities))
                ]
            )
            for n in range(owner.N_periods)
        ],
    )


def _utility_cost_term(owner, n: int, e: int):
    match = owner.spec.utilities[e]
    own = utility_profile(owner, n, match)
    if own is None:
        return _utility_price(owner, n, e) * owner.q_u[n][e]
    return owner.utility_fraction[n][e] * own.cost(owner.utility_outlet[n][e])


def capital_cost_expression(owner):
    """Exchanger capital on the common areas (unit costs are constant)."""

    terms = [
        _area_cost(owner.A_coeff[0], owner.A_exp[0], area) for area in owner.area_r
    ]
    for e, area in enumerate(owner.area_u):
        coeff, exponent = _utility_area_cost_parameters(owner, e)
        terms.append(_area_cost(coeff, exponent, area))
    return _sum(terms) + fixed_unit_cost(owner)


def retrofit_capital_expression(owner):
    """Annualised area cost of the area a retrofit adds (fixed costs apart)."""

    return _sum(_added_area_costs(owner, owner.added_area_r, owner.added_area_u))


def _added_area_costs(owner, recovery, utilities) -> list:
    terms = [
        _area_cost(owner.A_coeff[0], owner.A_exp[0], added)
        for added in recovery
        if not _is_zero(added)
    ]
    for e, added in enumerate(utilities):
        if not _is_zero(added):
            coeff, exponent = _utility_area_cost_parameters(owner, e)
            terms.append(_area_cost(coeff, exponent, added))
    return terms


def _is_zero(value: Any) -> bool:
    return isinstance(value, int | float) and value == 0.0


def fixed_unit_cost(owner) -> float:
    unit = float(owner.unit_cost[0]) * len(owner.spec.recovery)
    for match in owner.spec.utilities:
        unit += float(
            owner.hu_unit_cost[0] if match.side == HEATER else owner.cu_unit_cost[0]
        )
    return unit


def _area_cost(coeff, exponent, area):
    coeff = float(coeff)
    exponent = float(exponent)
    if exponent == 1.0:
        return coeff * area
    return coeff * (area + 1e-6) ** exponent


def _utility_area_cost_parameters(owner, e: int) -> tuple[float, float]:
    if owner.spec.utilities[e].side == HEATER:
        return float(owner.hu_coeff[0]), float(owner.hu_exp[0])
    return float(owner.cu_coeff[0]), float(owner.cu_exp[0])


def _utility_price(owner, n: int, e: int) -> float:
    match = owner.spec.utilities[e]
    prices = owner.hu_cost_period if match.side == HEATER else owner.cu_cost_period
    return float(prices[n][match.utility])


def _weighted(owner, values):
    weights = [float(w) for w in owner.period_weights]
    total = sum(weights) or 1.0
    return _sum([weights[n] / total * values[n] for n in range(owner.N_periods)])


def _sum(values):
    values = list(values)
    if not values:
        return 0.0
    total = values[0]
    for value in values[1:]:
        total = total + value
    return total


# -- post-processing ----------------------------------------------------------


def _numeric(value: Any) -> float:
    """Plain float from a number, a ``[value]`` list or a solver variable.

    Unwrap ``.value`` until a number or sequence remains.
    """

    for _ in range(3):
        if not hasattr(value, "value"):
            break
        value = value.value
    if isinstance(value, list | tuple) or getattr(value, "ndim", 0):
        return float(value[0])
    return float(value)


def exact_lmtd(theta_1: float, theta_2: float) -> float:
    if theta_1 <= 0.0 or theta_2 <= 0.0:
        return 0.0
    if math.isclose(theta_1, theta_2, rel_tol=1e-9, abs_tol=1e-9):
        return theta_1
    return (theta_1 - theta_2) / math.log(theta_1 / theta_2)


def _required_area(duty: float, coefficient: float, theta_1, theta_2) -> float:
    if duty <= 0.0:
        return 0.0
    lmtd = exact_lmtd(theta_1, theta_2)
    if lmtd <= 0.0:
        return math.inf
    return duty / (coefficient * lmtd)


def _activity_floor(owner, *loads: float) -> float:
    """The duty (kW) under which an exchanger between streams of ``loads``
    is idle: 1e-4 of the smaller load, never under the model's tolerance. A
    floor on the largest stream of the problem took a small stream's
    exchangers beside a large one for idle (5 kW beside 50,000 kW)."""
    smallest = min((abs(float(load)) for load in loads), default=0.0)
    return max(float(owner.tol), 1e-4 * smallest)


def post_process_fixed_structure(owner) -> None:
    """Read the solution into plain exchanger results and cost totals."""

    value = _numeric
    spec = owner.spec
    period_ids = [str(p) for p in owner.period_ids]

    owner.recovery_results = []
    for r, match in enumerate(spec.recovery):
        periods = []
        for n in range(owner.N_periods):
            hot = owner.hot_profiles[n][match.hot]
            cold = owner.cold_profiles[n][match.cold]
            duty = value(owner.q_r[n][r])
            active = duty > _activity_floor(
                owner, owner.hot_load[n][match.hot], owner.cold_load[n][match.cold]
            )
            theta_1, theta_2 = (value(t) for t in owner.theta_r[n][r])
            x = value(owner.x[n][r])
            y = value(owner.y[n][r])
            th_in = value(owner.th_in[n][match.hot][match.stage])
            tc_in = value(owner.tc_in[n][match.cold][match.stage])
            if owner.recovery_idle[n][r]:
                # An idle match holds no approach: its streams pass at this.
                theta_1 = theta_2 = th_in - tc_in
            slices: tuple = ()
            if active and (hot.segmented or cold.segmented):
                slices = _slices(
                    hot.piecewise(max(x, 1e-9)),
                    cold.piecewise(max(y, 1e-9)),
                    duty,
                    th_in,
                    tc_in,
                    period_ids[n],
                )
            periods.append(
                ExchangerPeriodResult(
                    duty=duty if active else 0.0,
                    active=active,
                    approach=(theta_1, theta_2),
                    source_inlet=th_in,
                    source_outlet=value(owner.t_hx[n][r]),
                    sink_inlet=tc_in,
                    sink_outlet=value(owner.t_cy[n][r]),
                    required_area=(
                        sum(s.area for s in slices)
                        if slices
                        else _required_area(
                            duty if active else 0.0,
                            owner.recovery_U[n][r],
                            theta_1,
                            theta_2,
                        )
                    ),
                    source_split=x,
                    sink_split=y,
                    slices=slices,
                )
            )
        area, added = _reported_area(owner, spec.recovery_areas, r, periods, "recovery")
        owner.recovery_results.append(
            ExchangerResult(
                periods=periods,
                area=area,
                added_area=added,
                capital_cost=_capital(
                    area, owner.unit_cost[0], owner.A_coeff[0], owner.A_exp[0]
                ),
            )
        )

    owner.utility_results = []
    for e, match in enumerate(spec.utilities):
        periods = []
        for n in range(owner.N_periods):
            profile = stream_profile(owner, n, match)
            own = utility_profile(owner, n, match)
            duty = value(owner.q_u[n][e])
            active = duty > _activity_floor(owner, profile.total)
            theta_1, theta_2 = (value(t) for t in owner.theta_u[n][e])
            stream_in = value(owner.utility_in[n][e])
            stream_out = value(owner.utility_out[n][e])
            fraction = None
            if own is None:
                util_in, util_out = utility_side_temperatures(owner, n, e)
                utility_curve = None
            else:
                fraction = value(owner.utility_fraction[n][e])
                util_in = own.supply
                util_out = value(owner.utility_outlet[n][e])
                utility_curve = own.piecewise(max(fraction, 1e-9))
            slices = ()
            if active and (profile.segmented or own is not None):
                if utility_curve is None:
                    utility_curve = utility_thermal_profile(
                        identity=_utility_name(owner, match.side, match.utility),
                        inlet_temperature=util_in,
                        outlet_temperature=util_out,
                        duty=duty,
                        heat_transfer_coefficient=_utility_htc(owner, n, match),
                    )
                stream_curve = profile.piecewise()
                if match.side == HEATER:
                    slices = _slices(
                        utility_curve,
                        stream_curve,
                        duty,
                        util_in,
                        stream_in,
                        period_ids[n],
                    )
                else:
                    slices = _slices(
                        stream_curve,
                        utility_curve,
                        duty,
                        stream_in,
                        util_in,
                        period_ids[n],
                    )
            source, sink = (
                ((util_in, util_out), (stream_in, stream_out))
                if match.side == HEATER
                else ((stream_in, stream_out), (util_in, util_out))
            )
            periods.append(
                ExchangerPeriodResult(
                    duty=duty if active else 0.0,
                    active=active,
                    approach=(theta_1, theta_2),
                    source_inlet=source[0],
                    source_outlet=source[1],
                    sink_inlet=sink[0],
                    sink_outlet=sink[1],
                    required_area=(
                        sum(s.area for s in slices)
                        if slices
                        else _required_area(
                            duty if active else 0.0,
                            owner.utility_U[n][e],
                            theta_1,
                            theta_2,
                        )
                    ),
                    utility_flow=fraction,
                    slices=slices,
                )
            )
        area, added = _reported_area(owner, spec.utility_areas, e, periods, "utility")
        unit, coeff, exponent = (
            (owner.hu_unit_cost[0], owner.hu_coeff[0], owner.hu_exp[0])
            if match.side == HEATER
            else (owner.cu_unit_cost[0], owner.cu_coeff[0], owner.cu_exp[0])
        )
        owner.utility_results.append(
            ExchangerResult(
                periods=periods,
                area=area,
                added_area=added,
                capital_cost=_capital(area, unit, coeff, exponent),
            )
        )

    weights = [float(w) for w in owner.period_weights]
    weight_sum = sum(weights) or 1.0
    owner.operating_cost_by_period = [
        sum(
            _solved_utility_cost(owner, n, e, result)
            for e, result in enumerate(owner.utility_results)
        )
        for n in range(owner.N_periods)
    ]
    owner.utility_cost_value = (
        sum(w * c for w, c in zip(weights, owner.operating_cost_by_period)) / weight_sum
    )
    owner.capital_cost_value = sum(
        result.capital_cost for result in owner.recovery_results + owner.utility_results
    )
    owner.TAC = owner.utility_cost_value + owner.capital_cost_value
    owner.total_area = sum(
        result.area for result in owner.recovery_results + owner.utility_results
    )
    if owner.minimisation_goal == "rating":
        owner.rating_allowances = _rating_allowances(owner)
    if owner.minimisation_goal == "retrofit":
        owner.area_values = _area_values(owner)
        owner.rating_allowances = _rating_allowances(owner)
        owner.retrofit_capital_value = float(
            sum(
                _added_area_costs(
                    owner,
                    [result.added_area for result in owner.recovery_results],
                    [result.added_area for result in owner.utility_results],
                )
            )
        )


def _area_values(owner) -> dict[tuple[str, int], float] | None:
    """Each installed unit's area value, keyed ``(side, index)``: what
    one more m2 of installed area would save in the objective ($/y per m2),
    the sum over periods of its cap's dual times the cap's slope in area.
    A cap on slices (``thetas`` ``None``) is in m2 already, so its slope is
    its factor. ``None`` when the solver reported no duals."""

    read = getattr(owner.m, "dual", None)
    if read is None:
        return None
    values = {}
    for key, caps in owner.area_caps.items():
        total = 0.0
        for constraint, factor, thetas, mean in caps:
            dual = read(constraint)
            if dual is None:
                return None
            if thetas is None:
                total += abs(dual) * float(factor)
                continue
            theta_1, theta_2 = (max(_numeric(t), 1e-6) for t in thetas)
            total += abs(dual) * float(factor) * mean(theta_1, theta_2)
        values[key] = total
    return values


def _rating_allowances(owner) -> dict[tuple[str, int], float]:
    """How much more area verification needs than the model's cap for each
    installed unit, keyed ``(side, index)``: the largest, over its active
    periods, of the required area verification sizes (exact LMTD, or summed
    slice areas) over the area the cap needs at that duty (duty over the
    cap's factor and mean), at least 1, times a rating's area tolerance
    widening. Off its design point the cap's
    calibration and Chen's LMTD let an installed area carry more duty than
    exact sizing allows. A cap on slices (``thetas`` ``None``) needs the
    reported slices' areas at Chen's LMTD, times its factor."""

    allowances = {}
    # A rating's caps hold the installed areas widened by its area tolerance
    # (a retrofit judges its widening apart).
    widen = 1.0
    if getattr(owner, "minimisation_goal", None) == "rating":
        widen += float(getattr(owner.spec, "area_tolerance", 0.0) or 0.0)
    for (side, index), terms in owner.rating_terms.items():
        results = (
            owner.recovery_results if side == "recovery" else owner.utility_results
        )
        worst = 1.0
        for (factor, thetas, mean), period in zip(
            terms, results[index].periods, strict=True
        ):
            if not period.active or period.duty <= 0.0:
                continue
            if thetas is None:
                capped = float(factor) * _chen_slice_area(period.slices)
                if capped > 0.0:
                    worst = max(worst, period.required_area / capped)
                continue
            theta_1, theta_2 = (max(float(t), 1e-6) for t in period.approach)
            capped = period.duty / (float(factor) * mean(theta_1, theta_2))
            worst = max(worst, period.required_area / capped)
        allowances[(side, index)] = worst * widen
    return allowances


def _chen_slice_area(slices) -> float:
    """The summed area of ``slices`` at Chen's LMTD of each slice's end
    approaches, as the solver sizes them (``_slice_area``)."""

    total = 0.0
    for piece in slices:
        theta_1 = max(piece.hot_inlet_temperature - piece.cold_outlet_temperature, 1e-6)
        theta_2 = max(piece.hot_outlet_temperature - piece.cold_inlet_temperature, 1e-6)
        total += piece.duty / (piece.overall_htc * chen_lmtd(theta_1, theta_2))
    return total


def _reported_area(
    owner, installed: Mapping[int, float], index: int, periods, side: str
) -> tuple[float, float]:
    """A unit's reported area and the part of it a retrofit adds.

    Rating reports the installed area. A retrofit reports an existing unit's
    installed area plus any area it adds, and a new unit's design area, all
    of it added.
    """

    goal = owner.minimisation_goal
    if goal == "rating":
        # A slice cap keeps room for the solver's rounded kinks, so the exact
        # slices can need a little more than installed; an exchanger may not
        # have less area than its slices.
        sliced = [p.required_area for p in periods if p.active and p.slices]
        return max([float(installed[index]), *sliced]), 0.0
    if goal == "retrofit" and index in installed:
        added_areas = owner.added_area_r if side == "recovery" else owner.added_area_u
        added = max(0.0, _numeric(added_areas[index]))
        return float(installed[index]) + added, added
    area = _design_area(periods)
    return area, area if goal == "retrofit" else 0.0


def _solved_utility_cost(owner, n: int, e: int, result: ExchangerResult) -> float:
    period = result.periods[n]
    if not period.active:
        return 0.0
    match = owner.spec.utilities[e]
    own = utility_profile(owner, n, match)
    if own is None:
        return _utility_price(owner, n, e) * period.duty
    fraction = _numeric(owner.utility_fraction[n][e])
    outlet = _numeric(owner.utility_outlet[n][e])
    return fraction * own.cost(outlet, smooth=False)


def _at_solver_heat(curve, side: str, temperature: float) -> float:
    """The temperature at which ``curve``'s exact profile holds the heat the
    solver's rounded kinks give ``temperature``.

    Slices are cut on the exact profile; an inlet just past a kink holds a
    little more heat there than the solver saw, and the solved duty would
    overrun the profile (review finding 27).
    """
    import numpy as np

    profile = ThermalProfile.from_piecewise(side, curve)
    if not profile.segmented:
        return temperature
    # An array is rounded as a solver expression is; a number is exact.
    heat = float(profile.heat(np.array([temperature]))[0])
    return profile.temperature_at(heat)


def _slices(hot_curve, cold_curve, duty, hot_inlet, cold_inlet, period):
    hot_inlet = _at_solver_heat(hot_curve, "hot", hot_inlet)
    cold_inlet = _at_solver_heat(cold_curve, "cold", cold_inlet)
    return duty_aligned_area_contributions(
        hot_curve,
        cold_curve,
        duty=duty,
        hot_inlet_temperature=min(max(hot_inlet, _low(hot_curve)), _high(hot_curve)),
        cold_inlet_temperature=min(
            max(cold_inlet, _low(cold_curve)), _high(cold_curve)
        ),
        period=period,
        tolerance=1e-6,
    )


def _low(curve) -> float:
    return float(min(curve.temperatures_in[0], curve.temperatures_out[-1]))


def _high(curve) -> float:
    return float(max(curve.temperatures_in[0], curve.temperatures_out[-1]))


def _design_area(periods: Sequence[ExchangerPeriodResult]) -> float:
    """Common design area: the largest area any period needs (exact LMTD).

    Periods needing less run with a bypass. The solver's Chen-LMTD area is
    only used inside the optimisation, so reported areas agree across
    objectives.
    """

    if not any(p.active for p in periods):
        return 0.0
    return max(p.required_area for p in periods)


def _capital(area: float, unit, coeff, exponent) -> float:
    if area <= 0.0:
        return 0.0
    return float(unit) + float(coeff) * area ** float(exponent)


def _utility_name(owner, side: str, index: int) -> str:
    axis = getattr(owner.solver_arrays, "axis_maps", {}).get(f"{side}_utilities", {})
    for name, position in axis.items():
        if position == index:
            return str(name)
    return f"{side} utility {index}"


def _safe_name(names, index: int, default: str) -> str:
    try:
        return str(names[index])
    except (TypeError, IndexError):
        return default


def _name(owner, side: str, index: int) -> str:
    names = getattr(owner, "cold_names" if side == "cold" else "hot_names", None)
    return _safe_name(names, index, f"{side}[{index}]")


__all__ = [
    "COOLER",
    "FIXED_STRUCTURE_GOALS",
    "HEATER",
    "ExchangerPeriodResult",
    "ExchangerResult",
    "FixedStructureModel",
    "FixedStructureSpec",
    "RecoveryMatch",
    "UtilityMatch",
    "chen_lmtd",
    "exact_lmtd",
    "initial_point",
    "utility_chains",
]
