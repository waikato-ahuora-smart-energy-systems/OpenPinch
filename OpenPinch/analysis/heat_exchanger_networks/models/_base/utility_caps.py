"""Hold each capped utility to its ``maximum_heat_flow``.

Targeting and the site utility balance honour a utility's cap; synthesis
did not, so a process design could take 440 kW of a utility capped at
50 kW, and a site design built on it then had no utility balance (review
finding 53). A utility's duty in a period, over every exchanger and every
slice it is cut into (stream-end and staged duties together), is at most
its cap. Only a finite cap adds an equation, so a model with none is built
exactly as before. A site model leaves caps to its utility balance, which
reads them as import capacity. A default utility offered for what the given
ones cannot serve is held to that duty by the same equations.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ...solver.utility_slices import utility_slices
from . import piecewise as _piecewise
from . import utility_axis as _utility_axis
from .utility_slices import _duty

# Relative slack on a cap, for the solver's own rounding.
_CAP_BAND = 1e-7


def set_utility_cap_equations(owner) -> None:
    """Add ``duty <= cap`` for each capped utility in each period."""

    for side, indices, n, cap in utility_limits(owner):
        duty = sum(_duty(owner, side, n, u) for u in indices)
        if isinstance(duty, int | float):
            continue
        owner.m.Equation(duty <= cap)


def utility_limits(owner) -> Iterator[tuple[str, list[int], int, float]]:
    """Yield each finite limit: its side, the utility's slices (or itself
    alone), the period and the most they may carry together, kW."""

    arrays = getattr(owner, "solver_arrays", None)
    if arrays is None:
        return
    # On a site a cap is the level's import capacity: the site utility
    # balance bounds imports apart from generation and use, and steam raised
    # by one process may run through the level to another's heaters
    # (raised by the review of #623).
    if getattr(owner, "site_utilities", None) is not None:
        return
    slices = utility_slices(arrays)
    limits = [
        ("hot", "hot_utilities", "Q_hu_max_period"),
        ("cold", "cold_utilities", "Q_cu_max_period"),
    ]
    # What the target leaves a default beside the given utilities.
    if _backup_limit_holds(owner, "hot"):
        limits.append(("hot", "hot_utilities", "Q_hu_backup_period"))
    if _backup_limit_holds(owner, "cold"):
        limits.append(("cold", "cold_utilities", "Q_cu_backup_period"))
    for side, axis, key in limits:
        caps = getattr(owner, key, None)
        if caps is None or not np.isfinite(np.asarray(caps, dtype=float)).any():
            continue
        groups: dict[str, list[int]] = {}
        for u, name in enumerate(arrays.utility_identities[axis]):
            parent = slices.get(axis, {}).get(name, [name])[0]
            groups.setdefault(parent, []).append(u)
        for indices in groups.values():
            for n in range(owner.N_periods):
                cap = float(caps[n][indices[0]])
                if np.isfinite(cap):
                    yield side, indices, n, cap + _CAP_BAND * max(1.0, cap)


def _backup_limit_holds(owner, side: str) -> bool:
    """Whether a default utility of ``side`` is held to what the given ones
    cannot serve.

    Only where the two can follow each other along every stream, which takes
    units between the stages: a stream with segments, a utility with segments
    and a step on a seed's matches have none, and there the default may have
    to serve a stream alone. Nor in a free heat pump's model, whose streams
    change what is left.
    """
    if getattr(owner, "free_streams", None) or not getattr(
        owner, "staged_utilities", False
    ):
        return False
    streams, utilities = (owner.J, owner.NHU) if side == "hot" else (owner.I, owner.NCU)
    stream_side = "cold" if side == "hot" else "hot"
    return not any(
        _piecewise._solver_parent_is_segmented(owner, stream_side, s)
        for s in range(streams)
    ) and not any(
        _utility_axis._utility_is_segmented(owner, side, u) for u in range(utilities)
    )


__all__ = ["set_utility_cap_equations", "utility_limits"]
