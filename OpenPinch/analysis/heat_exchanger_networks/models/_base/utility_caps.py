"""Hold each capped utility to its ``maximum_heat_flow``.

Targeting and the site utility balance honour a utility's cap; synthesis
did not, so a process design could take 440 kW of a utility capped at
50 kW, and a site design built on it then had no utility balance (review
finding 53). A utility's duty in a period, over every exchanger and every
slice it is cut into (stream-end and staged duties together), is at most
its cap. Only a finite cap adds an equation, so a model with none is built
exactly as before. A site model leaves caps to its utility balance, which
reads them as import capacity. A default utility offered for what the given
ones cannot serve is held to that duty by the same equations, and so is a
chiller beside a cooler with a cap (``chillers.py``).
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ...solver.utility_slices import utility_slices
from . import chillers as _chillers
from . import default_utilities as _defaults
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
    for side in ("hot", "cold"):
        defaults = _defaults.held_defaults(owner, side)
        ends = owner.Q_h_by_period if side == "hot" else owner.Q_c_by_period
        between = getattr(
            owner, "Q_hs_by_period" if side == "hot" else "Q_cs_by_period", None
        )
        limits = [
            (streams, defaults, n, most)
            for streams, n, most in _defaults.stream_limits(owner, side)
        ]
        if side == "cold":
            limits.extend(_chillers.chiller_limits(owner))
        for streams, utilities, n, most in limits:
            pairs = [(s, u) for s in streams for u in utilities]
            duty = sum(ends[n][s][u] for s, u in pairs if ends[n][s][u] is not None)
            if getattr(owner, "staged_utilities", False):
                duty += sum(q for s, u in pairs for q in between[n][s][u])
            if not isinstance(duty, int | float):
                owner.m.Equation(duty <= most + _CAP_BAND * max(1.0, most))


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
    if _defaults.held_to_the_rest(owner, "hot"):
        limits.append(("hot", "hot_utilities", "Q_hu_backup_period"))
    if _defaults.held_to_the_rest(owner, "cold"):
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


__all__ = ["set_utility_cap_equations", "utility_limits"]
