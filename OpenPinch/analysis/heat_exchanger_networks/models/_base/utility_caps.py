"""Hold each capped utility to its ``maximum_heat_flow``.

Targeting and the site utility balance honour a utility's cap; synthesis
did not, so a process design could take 440 kW of a utility capped at
50 kW, and a site design built on it then had no utility balance (review
finding 53). A utility's duty in a period, over every exchanger and every
slice it is cut into (stream-end and staged duties together), is at most
its cap. Only a finite cap adds an equation, so a model with none is built
exactly as before. A site model leaves caps to its utility balance, which
reads them as import capacity.
"""

from __future__ import annotations

import numpy as np

from ...solver.utility_slices import utility_slices
from .utility_slices import _duty

# Relative slack on a cap, for the solver's own rounding.
_CAP_BAND = 1e-7


def set_utility_cap_equations(owner) -> None:
    """Add ``duty <= cap`` for each capped utility in each period."""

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
    for side, axis, key in (
        ("hot", "hot_utilities", "Q_hu_max_period"),
        ("cold", "cold_utilities", "Q_cu_max_period"),
    ):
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
                if not np.isfinite(cap):
                    continue
                duty = sum(_duty(owner, side, n, u) for u in indices)
                if isinstance(duty, int | float):
                    continue
                owner.m.Equation(duty <= cap + _CAP_BAND * max(1.0, cap))


__all__ = ["set_utility_cap_equations"]
