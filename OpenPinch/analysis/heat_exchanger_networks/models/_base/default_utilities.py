"""How much of a default utility each stream may take beside given ones.

A design uses the default utility for what the given ones cannot serve. On a
network at hand each stream may take the heat no given utility reaches on it,
or what that network already takes (``default_heater_period`` and
``default_cooler_period`` of the solver arrays).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np

from . import approach as _approach
from . import piecewise as _piecewise
from . import utility_axis as _utility_axis


def held_defaults(owner, side: str) -> list[int]:
    """The default utilities of ``side`` that stand beside given ones."""

    rests = getattr(
        owner, "Q_hu_backup_period" if side == "hot" else "Q_cu_backup_period", None
    )
    if rests is None:
        return []
    return [int(u) for u in np.flatnonzero(np.isfinite(rests).any(axis=0))]


def held_to_the_rest(owner, side: str) -> bool:
    """Whether the defaults of ``side`` are held, over all its streams, to
    what the target leaves them.

    Only where a default and the given utilities can follow each other along
    every stream the given ones do not finish, which takes units between the
    stages: a stream with segments and a utility with segments have none, and
    there the default has to serve such a stream alone. Nor for a step on a
    network at hand (``default_per_stream``), which may take more already,
    or a free heat pump's model, whose streams change what is left.
    """

    if (
        not held_defaults(owner, side)
        or getattr(owner, "default_per_stream", None) is not None
        or getattr(owner, "free_streams", None)
        or not getattr(owner, "staged_utilities", False)
    ):
        return False
    utilities = owner.NHU if side == "hot" else owner.NCU
    return not any(
        _utility_axis._utility_is_segmented(owner, side, u) for u in range(utilities)
    ) and not any(served_by_defaults_alone(owner, side))


def stream_limits(owner, side: str) -> Iterator[tuple[list[int], int, float]]:
    """``limits_beside_given`` for the model's streams, on a side not
    ``held_to_the_rest``. A stream only a default can serve has no limit, nor
    has one that moves in the model (``free_streams``)."""

    if not held_defaults(owner, side) or held_to_the_rest(owner, side):
        return
    alone = served_by_defaults_alone(owner, side)
    moving = getattr(owner, "free_cold" if side == "hot" else "free_hot", {})
    yield from limits_beside_given(
        owner,
        side,
        (s for s in range(len(alone)) if not alone[s] and s not in moving),
    )


def limits_beside_given(
    owner, side: str, streams: Iterable[int]
) -> Iterator[tuple[list[int], int, float]]:
    """Yield the streams, the period and the most (kW) they may take from the
    defaults together, for ``streams`` a given utility serves too.

    Each may take the heat beyond the given utilities' reach on it. Where the
    target leaves the defaults more than that comes to, a given utility's
    outlet is in the way of recovered heat, and the streams share the rest.
    """

    streams = list(streams)
    hot = side == "hot"
    rests = owner.Q_hu_backup_period if hot else owner.Q_cu_backup_period
    most = owner.default_heater_period if hot else owner.default_cooler_period
    for n in range(owner.N_periods):
        rest = float(rests[n][held_defaults(owner, side)[0]])
        beyond = float(sum(most[n]))
        if rest > beyond + owner.tol * max(1.0, beyond):
            yield streams, n, rest
        else:
            yield from (([s], n, float(most[n][s])) for s in streams)


def match_feasibility(owner) -> tuple[list[list[int]], list[list[int]]]:
    """``approach.utility_match_feasibility`` less each default utility on a
    stream that may take nothing from it in any period."""

    flags = _approach.utility_match_feasibility(owner)
    for side, rows in zip(("hot", "cold"), flags):
        for s in streams_without_defaults(owner, side):
            for u in held_defaults(owner, side):
                rows[s][u] = 0
    return flags


def streams_without_defaults(owner, side: str) -> frozenset[int]:
    """The streams that may take nothing from a default in any period."""

    most: dict[int, float] = {}
    for streams, _n, limit in stream_limits(owner, side):
        for s in streams:
            most[s] = max(most.get(s, 0.0), limit)
    return frozenset(s for s, limit in most.items() if limit <= owner.tol)


def served_by_defaults_alone(owner, side: str) -> list[bool]:
    """Flag each stream no given utility can finish or serve between the
    stages, so the default takes all the utility duty it has."""

    ends = _approach.utility_match_feasibility(owner)[0 if side == "hot" else 1]
    held = held_defaults(owner, side)
    return [
        not any(
            end or staged_unit_fits(owner, side, s, u)
            for u, end in enumerate(row)
            if u not in held
        )
        for s, row in enumerate(ends)
    ]


def staged_unit_fits(owner, side: str, s: int, u: int) -> bool:
    """Whether utility ``u`` can serve stream ``s`` between the stages, with
    ``staged_utilities`` on, in some period that the stream runs.

    On a pinch side only heaters above the pinch and coolers below it can. A
    stream that runs in no period (one absent from a pinch side) has no
    staged unit, and nor does a pair ``HENS_FORBIDDEN_MATCHES`` names, as at
    the stream end (``approach.utility_match_feasibility``). Segmentation is
    read from the solver arrays: the model's own flags are set after the
    staged grids.
    """
    location = getattr(owner, "pinch_loc", None)
    if (
        not getattr(owner, "staged_utilities", False)
        or owner.S < 2
        or location not in (None, "above" if side == "hot" else "below")
    ):
        return False
    stream_side = "cold" if side == "hot" else "hot"
    forbidden = getattr(
        owner, "forbidden_hu" if side == "hot" else "forbidden_cu", None
    )
    if forbidden is not None and forbidden[u][s]:
        return False
    if _piecewise._solver_parent_is_segmented(
        owner, stream_side, s
    ) or _utility_axis._utility_is_segmented(owner, side, u):
        return False
    return any(staged_unit_runs(owner, side, s, u, n) for n in range(owner.N_periods))


def staged_unit_runs(owner, side: str, s: int, u: int, n: int) -> bool:
    """Whether stream ``s`` runs in period ``n`` and the inlet of utility
    ``u`` clears its supply there by its approach, so that some duty is
    possible. A staged unit carries nothing in the other periods."""
    if not _approach._stream_active(owner, "cold" if side == "hot" else "hot", n, s):
        return False
    if side == "hot":
        clearance = owner.T_hu_in_period[n][u] - owner.T_c_in_period[n][s]
        approach = _approach._hot_utility_inlet_approach_temperature(owner, s, u, n)
    else:
        clearance = owner.T_h_in_period[n][s] - owner.T_cu_in_period[n][u]
        approach = _approach._cold_utility_inlet_approach_temperature(owner, s, u, n)
    return bool(clearance > approach + owner.tol)


__all__ = [
    "held_defaults",
    "held_to_the_rest",
    "match_feasibility",
    "served_by_defaults_alone",
    "staged_unit_fits",
    "staged_unit_runs",
    "stream_limits",
    "streams_without_defaults",
]
