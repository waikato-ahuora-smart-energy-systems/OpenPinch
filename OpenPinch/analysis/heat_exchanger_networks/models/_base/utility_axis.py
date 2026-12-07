"""Which utilities of a base HEN model are segmented, and how many there are.

A leaf of ``_base``: it imports nothing from the package.
"""

from __future__ import annotations

import numpy as np


def _utility_is_segmented(model, side: str, utility: int) -> bool:
    if not hasattr(model, "solver_arrays"):
        return False
    values = model.solver_arrays.arrays.get(f"{side}_utility_parent_segmented")
    return bool(values is not None and np.asarray(values, dtype=bool)[utility])


def _any_utility_segmented(model, side: str) -> bool:
    return any(
        _utility_is_segmented(model, side, u)
        for u in range(_utility_count(model, side))
    )


def _utility_count(model, side: str) -> int:
    """Return the number of hot or cold utilities on the model's utility axis."""
    temperatures = model.T_hu_in_period if side == "hot" else model.T_cu_in_period
    return int(np.shape(temperatures)[1])
