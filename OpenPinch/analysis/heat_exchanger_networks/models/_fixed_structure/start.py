"""The initial point of the fixed-structure NLP."""

from __future__ import annotations

from typing import Any

from ..thermal_profiles import ThermalProfile
from .spec import (
    COOLER,
    HEATER,
    RecoveryMatch,
)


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
        given = 0.0 if owner.utility_idle[n][e] else spec.initial_utility_duties.get(e)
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
