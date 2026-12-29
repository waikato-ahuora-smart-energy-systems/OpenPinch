"""Preprocessing: stream and utility profiles, utility chains and the reach
checks.
"""

from __future__ import annotations

from typing import Any

from ...solver.arrays import pair_minimum_approach
from ...solver.piecewise import (
    profile_from_solver_arrays,
)
from .._base import piecewise as _piecewise
from ..thermal_profiles import ThermalProfile
from .common import (
    _name,
    _safe_name,
    _utility_name,
)
from .spec import (
    COOLER,
    HEATER,
    FixedStructureSpec,
    RecoveryMatch,
    UtilityMatch,
)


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
    owner.utility_idle = _idle_utility_periods(owner)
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
    if not _has_duty(owner, f"{side}_utility", n, index):
        raise ValueError(
            f"segmented {side} utility {_utility_name(owner, side, index)} has no "
            f"targeted duty in period {n}, so its profile shape is unknown; "
            "target with a demand on this utility or give it a single "
            "temperature range."
        )
    profile = profile_from_solver_arrays(
        owner.solver_arrays,
        side=f"{side}_utility",
        parent_index=index,
        period_index=n,
    )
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


def utility_off(owner, n: int, e: int) -> bool:
    """Whether utility exchanger ``e`` carries nothing in period n: its stream
    is off, or its utility is out of reach of it."""

    return owner.utility_idle[n][e] is not None or stream_off(
        owner, n, owner.spec.utilities[e]
    )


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


def utility_free_components(owner) -> list[set[int]]:
    """Per period, one cold stream per utility-free group whose end is implied.

    Streams linked only by recovery (no heater or cooler anywhere in the
    group, or none in reach in the period) must balance exactly. Their target
    equations are then dependent, so one cold stream's end condition is
    dropped (energy balance implies it) to keep the system square for the NLP
    solver.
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
    units = {
        e: find(("cold", m.stream) if m.side == HEATER else ("hot", m.stream))
        for e, m in enumerate(owner.spec.utilities)
    }
    groups: dict[Any, list[tuple[str, int]]] = {}
    for node in parent:
        groups.setdefault(find(node), []).append(node)
    implied: list[set[int]] = [set() for _n in range(owner.N_periods)]
    for root, members in groups.items():
        colds = sorted(index for side, index in members if side == "cold")
        hots = sorted(index for side, index in members if side == "hot")
        own = [e for e, group in units.items() if group == root]
        for n in range(owner.N_periods):
            missed = [owner.utility_idle[n][e] for e in own]
            if None in missed or not (missed or (colds and hots)):
                continue
            imbalance = sum(owner.hot_load[n][i] for i in hots) - sum(
                owner.cold_load[n][j] for j in colds
            )
            if abs(imbalance) > max(owner.duty_tolerance, 1e-6):
                if missed:
                    raise ValueError(f"in period {n} the {missed[0]}")
                names = [_name(owner, "hot", i) for i in hots] + [
                    _name(owner, "cold", j) for j in colds
                ]
                raise ValueError(
                    "streams " + ", ".join(names) + " have no heater or cooler "
                    f"and their heat loads differ by {imbalance:g} kW in period "
                    f"{n}; add a utility exchanger."
                )
            if colds and hots:
                implied[n].add(colds[0])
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


def _idle_utility_periods(owner) -> list[list[str | None]]:
    """Per period, why each utility exchanger cannot run there, if so.

    An exchanger keeps its approach even at zero duty, so where its utility
    is too cold (or too hot) for its stream it is held idle, with no approach
    to keep, as the design models hold it. One that is out of reach in every
    period that its stream runs in cannot run at all and raises, and so does
    one in a period that a plant at hand runs it in (``utility_runs``).
    """

    periods = range(owner.N_periods)
    count = len(owner.spec.utilities)
    idle: list[list[str | None]] = [[None] * count for _n in periods]
    for members in owner.utility_chain.values():
        for position, e in enumerate(members):
            match = owner.spec.utilities[e]
            last = position == len(members) - 1
            missed = [_reach_missed(owner, n, e, last) for n in periods]
            runs = [n for n in periods if not stream_off(owner, n, match)] or periods
            if all(missed[n] for n in runs):
                raise ValueError(missed[runs[0]])
            for n in sorted(owner.spec.utility_runs.get(e, ())):
                if missed[n]:
                    raise ValueError(
                        f"{missed[n]} The given network runs it in period {n}."
                    )
            for n in periods:
                idle[n][e] = missed[n]
    return idle


def _reach_missed(owner, n: int, e: int, last: bool) -> str | None:
    """Why utility exchanger ``e``, ``last`` of its chain or not, can keep its
    approach at no duty in period ``n``; ``None`` when it can."""

    match = owner.spec.utilities[e]
    side, stream, k = match.side, match.stream, match.after_stage
    dt = owner.utility_dt[n][e]
    profile = stream_profile(owner, n, match)
    own = utility_profile(owner, n, match)
    if own is None:
        util_in, util_out = utility_side_temperatures(owner, n, e)
    else:
        util_in, util_out = own.supply, own.target
    last_at_end = last and (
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
        return (
            f"{label} cannot meet its {dt:g} K minimum approach at "
            "any duty; the utility is on the wrong side of the "
            "stream's temperature range."
        )
    if last_at_end and end_reach + owner.tol < dt:
        return (
            f"{label} is last at the stream end but cannot meet its "
            f"{dt:g} K minimum approach against the stream target."
        )
    return None
