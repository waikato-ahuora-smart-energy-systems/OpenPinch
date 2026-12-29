"""How much heat each hot stream may give a chiller beside a limited cooler.

A chiller does not take over from cooling water, air or another cooler at its
``maximum_heat_flow`` (the user, 2026-12-27): the heat goes to the other
coolers, then to the default utility. Each stream may give the chillers what
no other given cooler reaches on it (``chiller_heat_period`` of the solver
arrays) or, where the target leaves them more than that comes to, all streams
together the target's duty (``chiller_rest_period``).
"""

from __future__ import annotations

from collections.abc import Collection, Iterator

import numpy as np

from . import approach as _approach
from . import default_utilities as _defaults

ChillerLimit = tuple[list[int], list[int], int, float]


def chiller_limits(owner) -> Iterator[ChillerLimit]:
    """``limits_on_streams`` for a model's streams. One that needs a chiller,
    and that no other given cooler can finish or serve between the stages, has
    no limit, as the chiller cannot stand behind another there; nor has one
    that moves in the model (``free_hot``)."""

    chills = getattr(owner, "cu_chiller_period", None)
    if chills is None:
        return
    heat = owner.chiller_heat_period
    held = {*np.flatnonzero(np.any(chills, axis=0))}
    held.update(_defaults.held_defaults(owner, "cold"))
    ends = _approach.utility_match_feasibility(owner)[1]
    moving = getattr(owner, "free_hot", {})
    yield from limits_on_streams(
        owner,
        [
            s
            for s, row in enumerate(ends)
            if s not in moving
            and (
                np.nanmax(np.where(chills.any(axis=1), heat[:, s], 0.0)) <= owner.tol
                or any(
                    end or _defaults.staged_unit_fits(owner, "cold", s, u)
                    for u, end in enumerate(row)
                    if u not in held
                )
            )
        ],
    )


def limits_on_streams(owner, streams: Collection[int]) -> Iterator[ChillerLimit]:
    """Yield the streams, the chillers, the period and the most (kW) that
    those of ``streams`` may give the chillers together."""

    for n, row in enumerate(getattr(owner, "cu_chiller_period", ())):
        chillers = [int(u) for u in np.flatnonzero(row)]
        if not chillers:
            continue
        rest = float(owner.chiller_rest_period[n])
        if np.isfinite(rest):
            yield list(streams), chillers, n, rest
        else:
            for s in streams:
                yield [s], chillers, n, float(owner.chiller_heat_period[n][s])


def idle_chillers(owner) -> frozenset[tuple[int, int]]:
    """The (stream, chiller) pairs that may carry nothing in any period."""

    held: dict[tuple[int, int], int] = {}
    for streams, chillers, _n, most in chiller_limits(owner):
        if most <= owner.tol:
            for pair in ((s, u) for s in streams for u in chillers):
                held[pair] = held.get(pair, 0) + 1
    return frozenset(p for p, count in held.items() if count == owner.N_periods)


__all__ = ["chiller_limits", "idle_chillers", "limits_on_streams"]
