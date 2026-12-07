"""Number reading, sums and names that every stage of the fixed-structure model
uses.
"""

from __future__ import annotations

from typing import Any


def _sum(values):
    values = list(values)
    if not values:
        return 0.0
    total = values[0]
    for value in values[1:]:
        total = total + value
    return total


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
