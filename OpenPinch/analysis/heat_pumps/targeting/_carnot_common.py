"""Shared Carnot HPR targeting for the cascade and parallel topologies.

Both Carnot screening topologies use the same optimisation vector, state
parsing and objective; they differ only in the cycle model, whether the
condenser and evaporator stage counts are equalised, and which extra
cycle attributes are forwarded to the result builder.  The topology-specific
modules (``cascade_carnot`` and ``parallel_carnot``) keep their public and
private entry points as thin wrappers around the functions defined here, and
pass the cycle class, state parser and result evaluator at call time so that
module-level names remain patchable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from math import comb
from typing import Any

import numpy as np

from ....contracts.hpr import HPREvaluationMode
from ....domain.configuration import tol
from ..common.air import water_sink_temperature
from ..common.bundles import HeatPumpTargetInputs, HPRBackendResult, HPRParsedState
from ..common.encoding import (
    DutyAllocationRequest,
    decode_available_fractions,
    encode_available_fractions,
    limit_available_duty,
    map_T_arr_to_x_arr,
    map_x_arr_to_T_arr,
)
from ..common.layout import HPRoptVectorLayout
from ..common.streams import get_Q_vals_at_T_hpr_from_bckgrd_profile

__all__ = [
    "CarnotTopology",
    "carnot_opt_setup",
    "compute_carnot_objective",
    "normalise_carnot_stage_counts",
    "parse_carnot_state_variables",
    "place_idle_cascade_levels",
]


@dataclass(frozen=True)
class CarnotTopology:
    """Static description of one Carnot HPR topology."""

    equal_stage_counts: bool
    extra_result_kwargs: Callable[[Any], dict[str, Any]]
    place_idle_levels: bool = False


def normalise_carnot_stage_counts(
    topology: CarnotTopology,
    args: HeatPumpTargetInputs,
) -> None:
    """Apply the topology's stage-count rule to ``args`` in place.

    Parallel stages pair one condenser with one evaporator, so both counts are
    raised to the larger of the two.  Callers rely on the normalised counts
    remaining on ``args`` after the solve.
    """
    if topology.equal_stage_counts:
        args.n_cond = args.n_evap = max(args.n_cond, args.n_evap)


def carnot_opt_setup(
    args: HeatPumpTargetInputs,
) -> tuple[np.ndarray, list]:
    """Return the warm starts and bounds of the Carnot optimisation vector.

    The first start puts every condenser at all the duty it can deliver and
    the evaporators at the bottom of the source: the largest lift. A heat
    pump has a second, its evaporators lifted to where the source above
    them holds the condensers' duty (``_evaporators_at_the_duty``): from the
    first alone a one-run search on basic_pinch fell onto the machine off
    (review finding 1). Where a machine with fewer levels was found
    (``args.fewer_levels``) it is a start too, with the levels it lacks
    idle: without it three condensers ended dearer than two. The search
    runs from the better first.
    """
    n_stages = int(args.n_cond)
    layout = _carnot_layout(args)
    x0 = layout.pack(
        x_cond=[0.0] * layout.n_cond,
        x_evap=[0.0] * layout.n_evap,
        x_heat_split=[1.0] * n_stages,
    )
    bounds = layout.build_bounds(
        x_cond=(0.0, 1.0),
        x_evap=(0.0, 1.0),
        x_heat_split=(0.0, 1.0),
    )
    lifted = (
        _evaporators_at_the_duty(x0, args)
        if args.is_heat_pumping and _one_run(args)
        else None
    )
    fewer = getattr(args, "fewer_levels", None)
    smaller = None if fewer is None else _with_idle_levels(fewer, args)
    starts = [start for start in (x0, lifted, smaller) if start is not None]
    return (x0 if len(starts) == 1 else np.vstack(starts)), bounds


def _with_idle_levels(
    machine: HPRBackendResult, args: HeatPumpTargetInputs
) -> np.ndarray:
    """``machine``, found with fewer levels than ``args`` has, as a point of
    this search. The condensers it lacks sit without duty at its hottest, as
    a condenser takes what the sink holds down to the next colder one, and
    the evaporators at its coldest."""
    T_cond = np.asarray(machine.T_cond, dtype=float)
    T_evap = np.asarray(machine.T_evap, dtype=float)
    idle = int(args.n_cond) - T_cond.size
    duty = np.zeros(int(args.n_cond))
    duty[idle:] = machine.Q_cond
    if machine.Q_cond_he is not None:
        duty[idle:] += machine.Q_cond_he
    T_cond = np.pad(T_cond, (idle, 0), mode="edge")
    T_evap = np.pad(T_evap, (0, int(args.n_evap) - T_evap.size), mode="edge")
    whole = np.asarray(_pack_levels(args, T_cond, T_evap, np.ones(duty.size)))
    available = parse_carnot_state_variables(whole, args).Q_heat_available
    split = encode_available_fractions(duty, available)
    return np.asarray(_pack_levels(args, T_cond, T_evap, split))


def _one_run(args: HeatPumpTargetInputs) -> bool:
    """Whether the search runs once (``max_multi_start`` 0 or 1). Its one
    run starts from one warm start only; several runs explore anyway, and
    a second start moved a budget-limited search (a two-period retrofit's
    Carnot design from 0.383 to 0.631)."""
    return int(getattr(args, "max_multi_start", 1) or 1) <= 1


def _evaporators_at_the_duty(
    x0: np.ndarray, args: HeatPumpTargetInputs
) -> np.ndarray | None:
    """``x0`` with its evaporators where the source above them holds the
    condensers' duty, each evaporator (hottest first) at an equal further
    share of it; ``None`` when the condensers have no duty or the source
    none to give. Where the source holds less, the coldest evaporators sit
    at its bottom."""
    layout = _carnot_layout(args)
    duty = float(np.sum(parse_carnot_state_variables(x0, args).Q_heat_available))
    T = np.asarray(args.T_hot, dtype=float)
    # The heat the source holds above each of its temperatures.
    above = -np.asarray(_available_source(args), dtype=float)
    if duty <= 0.0 or above[-1] <= 0.0:
        return None
    shares = duty * np.arange(1, layout.n_evap + 1) / layout.n_evap
    T_evap = np.interp(np.minimum(shares, above[-1]), above, T)
    parts = layout.unpack(x0)
    return layout.pack(
        x_cond=parts["x_cond"],
        x_evap=map_T_arr_to_x_arr(T_evap[::-1], T[-1], T[0]),
        x_heat_split=parts["x_heat_split"],
    )


def _carnot_layout(args: HeatPumpTargetInputs) -> HPRoptVectorLayout:
    return HPRoptVectorLayout(
        n_cond=int(args.n_cond),
        n_evap=int(args.n_evap),
        n_heat_split=int(args.n_cond),
    )


def _most_work(args: HeatPumpTargetInputs) -> float:
    """The most work (kW) a Carnot refrigerator in the search box can draw:
    all the cooling at the largest lift, condensing at the top of the sink
    profile and evaporating at the bottom of the source profile."""
    t_evap = float(args.T_hot[-1]) + 273.15
    lift = float(args.T_cold[0]) - float(args.T_hot[-1])
    eta = float(getattr(args, "eta_ii_hpr_carnot", 1.0) or 1.0)
    if lift <= 0.0 or t_evap <= 0.0:
        return 0.0
    return float(args.Q_cool_max) * lift / (eta * t_evap)


def _air_allowance(args: HeatPumpTargetInputs) -> float:
    """The duty air can give or take where it is a partner.

    Air can be a refrigerator's heat sink and a heat pump's heat source, but
    never a heat pump's load or a refrigerator's duty. Where it is a partner
    it adds generous availability; the cascade decides how much air is used.
    """
    if (
        not getattr(args, "ambient_air_enabled", True)
        and water_sink_temperature(args) is None
    ):
        return 0.0
    return float(args.Q_heat_max + args.Q_cool_max)


def _available_source(args: HeatPumpTargetInputs) -> np.ndarray:
    """The source profile's enthalpies with a heat pump's air added."""
    cool_air = _air_allowance(args) if args.is_heat_pumping else 0.0
    return args.H_hot + args.z_amb_hot * cool_air


def parse_carnot_state_variables(
    x: np.ndarray,
    args: HeatPumpTargetInputs,
) -> HPRParsedState:
    """Decode a Carnot optimisation vector into temperatures and duties."""
    parts = _carnot_layout(args).unpack(x)
    T_cond = map_x_arr_to_T_arr(parts["x_cond"], args.T_cold[0], args.T_cold[-1])
    T_evap = map_x_arr_to_T_arr(parts["x_evap"], args.T_hot[-1], args.T_hot[0])
    air_allowance = _air_allowance(args)
    # A refrigerator's condenser also rejects its work, which can exceed the
    # duty at a large lift: air must have room for that too (review finding 6).
    heat_air = (
        0.0
        if args.is_heat_pumping
        else air_allowance + (_most_work(args) if air_allowance > 0.0 else 0.0)
    )
    H_cold_available = args.H_cold + args.z_amb_cold * heat_air
    H_hot_available = _available_source(args)
    Q_heat_available = limit_available_duty(
        get_Q_vals_at_T_hpr_from_bckgrd_profile(
            T_cond,
            args.T_cold,
            H_cold_available,
            is_cond=True,
        ),
        args.Q_heat_max + heat_air,
    )
    Q_heat_base = float(
        decode_available_fractions(parts["x_heat_split"], Q_heat_available).sum()
    )
    Q_cool_available = get_Q_vals_at_T_hpr_from_bckgrd_profile(
        T_evap,
        args.T_hot,
        H_hot_available,
        is_cond=False,
    )
    return HPRParsedState(
        T_cond=T_cond,
        T_evap=T_evap,
        Q_heat_base=Q_heat_base,
        x_heat_split=parts["x_heat_split"],
        Q_heat_available=Q_heat_available,
        Q_cool_available=Q_cool_available,
    )


IDLE_LEVEL_FRACTION = 0.01
"""A level is idle below this fraction of its side's total duty."""


def place_idle_cascade_levels(
    *,
    T_cond: np.ndarray,
    Q_cond: np.ndarray,
    T_evap: np.ndarray,
    Q_evap: np.ndarray,
    min_lift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the cascade's levels with each idle level at a defined temperature.

    An idle level carries less than ``IDLE_LEVEL_FRACTION`` of its side's
    duty, so the cascade Carnot objective does not fix its temperature. The
    levels form one chain in layout order (condensers, then evaporators, each
    hottest first), and an idle level is still a stage boundary of that
    chain. The k idle levels between two active levels sit at equal
    temperature ratios (in K) between them, the optimum of a chain of Carnot
    stages: the j-th at ``T_hot * (T_cold / T_hot) ** (j / (k + 1))``. Idle
    levels beyond the hottest or coldest active level have no level on their
    other side; they are stacked ``min_lift`` apart beyond it, the smallest
    lift their stages may have.
    """
    T = np.concatenate([T_cond, T_evap]).astype(float)
    active = np.concatenate([_active_levels(Q_cond), _active_levels(Q_evap)])
    on = np.flatnonzero(active)
    if not on.size:
        return T[: len(T_cond)], T[len(T_cond) :]
    first, last = on[0], on[-1]
    T[:first] = T[first] + min_lift * np.arange(first, 0, -1)
    T[last + 1 :] = T[last] - min_lift * np.arange(1, T.size - last)
    for upper, lower in zip(on[:-1], on[1:]):
        k = lower - upper - 1
        T_hot, T_cold = T[upper] + 273.15, T[lower] + 273.15
        for j in range(1, k + 1):
            T[upper + j] = T_hot * (T_cold / T_hot) ** (j / (k + 1)) - 273.15
    return T[: len(T_cond)], T[len(T_cond) :]


def _condenser_sink_pools(
    point, args: HeatPumpTargetInputs
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each condenser's available duty, the part of it the process sink
    takes (the rest is air), and the point's heat splits."""
    state = parse_carnot_state_variables(np.asarray(point, dtype=float), args)
    available = np.asarray(state.Q_heat_available, dtype=float)
    sink = get_Q_vals_at_T_hpr_from_bckgrd_profile(
        state.T_cond, args.T_cold, args.H_cold, is_cond=True
    )
    split = np.clip(np.asarray(state.x_heat_split, dtype=float), 0.0, 1.0)
    return available, np.minimum(np.maximum(sink, 0.0), available), split


def sink_first_splits(point, args: HeatPumpTargetInputs) -> tuple[float, ...]:
    """``point`` with each heat split read sink first.

    A condenser whose pool holds air (a refrigerator's, at the ambient step)
    gets a split whose first half spans its process sink duty and whose
    second half the air on top; any other split is unchanged. The same
    design, so a search can reach a condenser's sink duty across half its
    coordinate, not near 0 beside thousands of kW of air.
    """
    available, sink, split = _condenser_sink_pools(point, args)
    duty = split * available
    air = available - sink
    has_air = air > 0.0
    safe_sink = np.where(sink > 0.0, sink, 1.0)
    safe_air = np.where(has_air, air, 1.0)
    first = np.where(
        duty <= sink, np.where(sink > 0.0, 0.5 * duty / safe_sink, 0.0), 0.5
    )
    sink_first = np.where(duty <= sink, first, 0.5 + 0.5 * (duty - sink) / safe_air)
    layout = _carnot_layout(args)
    parts = layout.unpack(point)
    return tuple(
        float(value)
        for value in layout.pack(
            x_cond=parts["x_cond"],
            x_evap=parts["x_evap"],
            x_heat_split=np.where(has_air, sink_first, parts["x_heat_split"]),
        )
    )


def splits_from_sink_first(point, args: HeatPumpTargetInputs) -> tuple[float, ...]:
    """The heat splits of a point read sink first (``sink_first_splits``),
    back to fractions of each condenser's available duty."""
    layout = _carnot_layout(args)
    parts = layout.unpack(point)
    available, sink, _split = _condenser_sink_pools(point, args)
    sink_first = np.clip(np.asarray(parts["x_heat_split"], dtype=float), 0.0, 1.0)
    duty = np.where(
        sink_first <= 0.5,
        2.0 * sink_first * sink,
        sink + (2.0 * sink_first - 1.0) * (available - sink),
    )
    has_air = available > sink
    split = np.where(
        has_air, duty / np.where(has_air, available, 1.0), parts["x_heat_split"]
    )
    return tuple(
        float(value)
        for value in layout.pack(
            x_cond=parts["x_cond"], x_evap=parts["x_evap"], x_heat_split=split
        )
    )


def refine_with_sink_first_splits(
    point,
    value: float,
    args: HeatPumpTargetInputs,
    objective: Callable[[tuple[float, ...]], float],
    descend: Callable,
) -> tuple[tuple[float, ...], float]:
    """A refrigerator's best point descended again with its splits read sink
    first (``sink_first_splits``), from the point and from every condenser at
    its sink duty with no air; the better point, or ``point``.

    A heat pump's condensers have no air in their pools, so it is returned
    as it is.
    """
    if args.is_heat_pumping:
        return tuple(point), value
    layout = _carnot_layout(args)
    start = sink_first_splits(point, args)
    parts = layout.unpack(start)
    available, sink, _split = _condenser_sink_pools(point, args)
    # All its sink duty is half a sink-first split for a condenser with air,
    # all of a plain one for a condenser without. The condensers without air
    # are also tried at half their duty: from all of it one seed of
    # crude_preheat_train refrigeration stayed 5.4 % short, from half 1 %.
    has_air = available > sink
    starts = [start]
    for plain_split in (1.0, 0.5):
        candidate = layout.pack(
            x_cond=parts["x_cond"],
            x_evap=parts["x_evap"],
            x_heat_split=np.where(has_air, 0.5, plain_split),
        )
        if not any(np.array_equal(candidate, other) for other in starts[1:]):
            starts.append(candidate)

    def plain(own) -> tuple[float, ...]:
        return splits_from_sink_first(_levels_from_own_scale(own, args), args)

    best_point, best_value = tuple(point), float(value)
    for sink_first_start in starts:
        reached, reached_value = descend(
            lambda own: float(objective(plain(own))),
            _levels_on_own_scale(sink_first_start, args),
        )
        if reached_value < best_value:
            best_point, best_value = plain(reached), float(reached_value)
    return best_point, best_value


def _levels_on_own_scale(point, args: HeatPumpTargetInputs) -> tuple[float, ...]:
    """``point`` with each level's place on its whole profile, not between the
    level before it and the end."""
    layout = _carnot_layout(args)
    parts = layout.unpack(np.asarray(point, dtype=float))
    left = [1.0 - np.cumprod(1.0 - parts[side]) for side in ("x_cond", "x_evap")]
    return tuple(
        layout.pack(
            x_cond=left[0], x_evap=left[1], x_heat_split=parts["x_heat_split"]
        ).tolist()
    )


def _levels_from_own_scale(own, args: HeatPumpTargetInputs) -> tuple[float, ...]:
    """The point whose levels, in order, ``_levels_on_own_scale`` gives."""
    layout = _carnot_layout(args)
    parts = layout.unpack(np.asarray(own, dtype=float))
    return tuple(
        layout.pack(
            x_cond=map_T_arr_to_x_arr(np.sort(parts["x_cond"]), 0.0, 1.0),
            x_evap=map_T_arr_to_x_arr(np.sort(parts["x_evap"]), 0.0, 1.0),
            x_heat_split=parts["x_heat_split"],
        ).tolist()
    )


def revive_idle_cascade_levels(
    point: np.ndarray,
    args: HeatPumpTargetInputs,
    objective: Callable[..., HPRBackendResult],
) -> tuple[float, ...] | None:
    """A cascade Carnot point with its idle levels given duty, or ``None``.

    The point's design is evaluated, so its idle levels sit at their placed
    levels (``place_idle_cascade_levels``). The returned point keeps every
    level there and gives each idle condenser its whole available duty (heat
    split 1); an idle evaporator takes duty at its placed level from the
    cycle. A search that stops with idle levels cannot use them again: no
    single coordinate both moves a level and gives it duty. ``None`` when no
    level is idle or the point has no design.
    """
    result = objective(
        np.asarray(point, dtype=float), args, artifact_mode=HPREvaluationMode.SEARCH
    )
    if not result.success:
        return None
    idle_cond, idle_evap = _idle_levels(result)
    if not (idle_cond.any() or idle_evap.any()):
        return None
    split = np.array(_carnot_layout(args).unpack(point)["x_heat_split"], dtype=float)
    split[idle_cond] = 1.0
    return _pack_levels(args, result.T_cond, result.T_evap, split)


# Most corner revival starts built and ranked; the sample cases need at most
# 1,653 (pulp_mill), and a long profile with several idle levels millions.
CORNER_REVIVAL_STARTS = 2_000


def revive_at_profile_corners(
    point: np.ndarray,
    args: HeatPumpTargetInputs,
    objective: Callable[..., HPRBackendResult],
) -> list[tuple[float, ...]]:
    """Starts with the point's idle levels at corners of their profiles.

    An idle level revived where it was placed (``revive_idle_cascade_levels``)
    gets no heat if that is a flat stretch of its background profile. Each
    start puts the idle levels at one set of the profile's corners and
    midpoints between them (condensers on the sink profile, evaporators on
    the source profile), keeps the active levels and gives every condenser
    its whole available duty. Empty when no level is idle or the point has
    no design.
    """
    result = objective(
        np.asarray(point, dtype=float), args, artifact_mode=HPREvaluationMode.SEARCH
    )
    if not result.success:
        return []
    idle_cond, idle_evap = _idle_levels(result)
    if not (idle_cond.any() or idle_evap.any()):
        return []
    layout = _carnot_layout(args)
    split = np.ones(len(layout.unpack(point)["x_heat_split"]))
    n_cond, n_evap = int(idle_cond.sum()), int(idle_evap.sum())
    corners_cond, corners_evap = _corners(args.T_cold), _corners(args.T_hot)
    # Thin the longer list of corners, every other one kept with both ends,
    # until the sets of corners are few enough to build and rank.
    while (
        comb(len(corners_cond), n_cond) * comb(len(corners_evap), n_evap)
        > CORNER_REVIVAL_STARTS
    ):
        if comb(len(corners_cond), n_cond) >= comb(len(corners_evap), n_evap):
            corners_cond = _thinned(corners_cond)
        else:
            corners_evap = _thinned(corners_evap)
    starts = []
    for T_idle_cond in combinations(corners_cond, n_cond):
        for T_idle_evap in combinations(corners_evap, n_evap):
            T_cond = np.asarray(result.T_cond, dtype=float).copy()
            T_evap = np.asarray(result.T_evap, dtype=float).copy()
            T_cond[idle_cond] = T_idle_cond
            T_evap[idle_evap] = T_idle_evap
            starts.append(
                _pack_levels(args, np.sort(T_cond)[::-1], np.sort(T_evap)[::-1], split)
            )
    return starts


def _thinned(T: np.ndarray) -> np.ndarray:
    """Every other temperature of ``T``, with both ends."""
    return np.unique(np.append(T[::2], T[-1]))


def _corners(T) -> np.ndarray:
    """A background profile's temperatures and the midpoints between them."""
    T = np.unique(np.asarray(T, dtype=float))
    return np.unique(np.concatenate((T, (T[1:] + T[:-1]) / 2.0)))


def _idle_levels(result: HPRBackendResult) -> tuple[np.ndarray, np.ndarray]:
    """Which condensers and evaporators of a design are idle: every level of
    a design with no duty at all (the machine off), else each level below
    ``IDLE_LEVEL_FRACTION`` of its side's duty."""
    Q_cond = np.asarray(result.Q_cond, dtype=float) + np.asarray(
        0.0 if result.Q_cond_he is None else result.Q_cond_he, dtype=float
    )
    Q_evap = np.asarray(result.Q_evap, dtype=float) + np.asarray(
        0.0 if result.Q_evap_he is None else result.Q_evap_he, dtype=float
    )
    if not (np.any(Q_cond) or np.any(Q_evap)):
        return np.ones(Q_cond.shape, dtype=bool), np.ones(Q_evap.shape, dtype=bool)
    return ~_active_levels(Q_cond), ~_active_levels(Q_evap)


def _pack_levels(
    args: HeatPumpTargetInputs, T_cond, T_evap, split
) -> tuple[float, ...]:
    """A point with levels at ``T_cond`` and ``T_evap`` (each hottest first)
    and heat splits ``split``."""
    return tuple(
        float(value)
        for value in _carnot_layout(args).pack(
            x_cond=np.clip(
                map_T_arr_to_x_arr(
                    np.asarray(T_cond, dtype=float), args.T_cold[0], args.T_cold[-1]
                ),
                0.0,
                1.0,
            ),
            # Evaporator levels are encoded from the coldest up.
            x_evap=np.clip(
                map_T_arr_to_x_arr(
                    np.asarray(T_evap, dtype=float)[::-1],
                    args.T_hot[-1],
                    args.T_hot[0],
                ),
                0.0,
                1.0,
            ),
            x_heat_split=split,
        )
    )


def _active_levels(Q: np.ndarray) -> np.ndarray:
    Q = np.abs(np.asarray(Q, dtype=float))
    return ~(Q < IDLE_LEVEL_FRACTION * Q.sum())


def compute_carnot_objective(
    x: np.ndarray,
    args: HeatPumpTargetInputs,
    *,
    topology: CarnotTopology,
    parse_state: Callable[[np.ndarray, HeatPumpTargetInputs], Any],
    cycle_cls: Callable[[], Any],
    evaluate: Callable[..., HPRBackendResult],
    debug: bool = False,
    artifact_mode: HPREvaluationMode = HPREvaluationMode.FINAL,
) -> HPRBackendResult:
    """Solve the topology's Carnot cycle at ``x`` and build the backend result."""
    state_vars = parse_state(x, args)
    if not isinstance(state_vars, HPRParsedState):
        state_vars = HPRParsedState.model_validate(state_vars)

    cycle = _solve_carnot_cycle(cycle_cls, state_vars, args)
    if cycle.solved and topology.place_idle_levels:
        T_cond, T_evap = place_idle_cascade_levels(
            T_cond=state_vars.T_cond,
            Q_cond=cycle.Q_cond,
            T_evap=state_vars.T_evap,
            Q_evap=cycle.Q_evap,
            min_lift=float(getattr(args, "min_stage_lift", 0.0) or 0.0),
        )
        if not (
            np.array_equal(T_cond, state_vars.T_cond)
            and np.array_equal(T_evap, state_vars.T_evap)
        ):
            # The design is the one reported: the cycle is solved again with
            # the same duties at the placed levels. Levels with no duty to
            # give change no duty where they are, so they are only moved.
            state_vars = state_vars.model_copy(
                update={"T_cond": T_cond, "T_evap": T_evap}
            )
            if _idle_levels_have_no_duty_to_give(state_vars, cycle):
                cycle.move_idle_levels(T_cond=T_cond, T_evap=T_evap)
            else:
                cycle = _solve_carnot_cycle(cycle_cls, state_vars, args)
    if not cycle.solved:
        return HPRBackendResult.failure(
            reason=(
                "Carnot cycle failed its energy balance or second-law "
                "(entropy generation) check."
            ),
        )

    result = evaluate(
        args=args,
        state=state_vars,
        w_net=cycle.work,
        w_hpr=cycle.w_hpr,
        w_he=cycle.w_he,
        heat_recovery=cycle.heat_recovery,
        # hpr_cop follows the duty: heating COP for heat pumps, cooling COP
        # for refrigeration, as the vapour-compression models report it.
        cop_h=cycle.COP_h if args.is_heat_pumping else cycle.COP_c,
        Q_cond_total=cycle.Q_cond,
        Q_evap_total=cycle.Q_evap,
        penalty_terms=cycle.penalty,
        debug=debug,
        artifact_mode=artifact_mode,
        **topology.extra_result_kwargs(cycle),
    )
    if not result.success:
        return result
    return result.with_updates(carnot_lift_excess=cycle.lift_excess)


def _idle_levels_have_no_duty_to_give(state_vars: HPRParsedState, cycle: Any) -> bool:
    """Whether moving ``cycle``'s idle levels to ``state_vars``' levels can
    change no duty: every idle level has an empty pool in the duties
    ``state_vars`` allocates, and every level with a pool is in the heat
    pumps' pools at the new levels as at the old. A level joins them when a
    level on the other side, empty or not, lies across a lift from it, so
    moving an empty level can admit or drop a level with duty (review of
    #737)."""
    duties = DutyAllocationRequest.from_state(state_vars)
    heat = duties.heat.allocate("heat").Q_model
    cool = np.maximum(duties.cool.Q_available, 0.0)
    if np.any(heat[~_active_levels(cycle.Q_cond)] != 0.0) or np.any(
        cool[~_active_levels(cycle.Q_evap)] != 0.0
    ):
        return False
    before = np.subtract.outer(cycle.T_cond, cycle.T_evap) > tol
    after = np.subtract.outer(state_vars.T_cond, state_vars.T_evap) > tol
    with_pool_c, with_pool_e = heat != 0.0, cool != 0.0
    return np.array_equal(
        before.any(axis=1) & with_pool_c, after.any(axis=1) & with_pool_c
    ) and np.array_equal(
        before.any(axis=0) & with_pool_e, after.any(axis=0) & with_pool_e
    )


def _solve_carnot_cycle(
    cycle_cls: Callable[[], Any],
    state_vars: HPRParsedState,
    args: HeatPumpTargetInputs,
) -> Any:
    cycle = cycle_cls()
    cycle.solve(
        T_cond=state_vars.T_cond,
        T_evap=state_vars.T_evap,
        duty_allocation=DutyAllocationRequest.from_state(state_vars),
        eta_ii_hpr_carnot=args.eta_ii_hpr_carnot,
        eta_ii_he_carnot=args.eta_ii_he_carnot,
        args=args,
    )
    return cycle
