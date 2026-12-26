"""Shared numerical helpers."""

from __future__ import annotations

import math
from typing import Any, Tuple

import numpy as np

from ..domain.configuration import heat_resolution
from ..domain.enums import PenaltyForm
from ..domain.value_coercion import coerce_period_index

__all__ = [
    "delta_vals",
    "delta_with_zero_at_start",
    "g_ineq_penalty",
    "get_period_index",
    "interp_with_plateaus",
    "is_finite_number",
    "linear_interpolation",
    "make_monotonic",
    "optional_float",
]


def optional_float(value: Any) -> float | None:
    """``float(value)``, or ``None`` when ``value`` is ``None`` or does not
    convert (a ``TypeError`` or ``ValueError``)."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def is_finite_number(value: Any) -> bool:
    """Whether ``value`` converts to a finite ``float``."""
    number = optional_float(value)
    return number is not None and math.isfinite(number)


def get_period_index(
    period_ids: dict[str, int] | None,
    args: dict | None,
) -> Tuple[int, str | None]:
    sid = None if not isinstance(args, dict) else args.get("period_id")
    sid = None if sid is None else str(sid)
    raw_idx = None if not isinstance(args, dict) else args.get("period_idx")
    try:
        explicit_idx = None if raw_idx is None else coerce_period_index(raw_idx)
    except IndexError as exc:
        raise ValueError("period_idx must be a non-negative integer.") from exc

    lookup = {} if period_ids is None else period_ids

    if sid is not None:
        if lookup and sid not in lookup:
            raise ValueError(
                f"period_id {sid!r} was not found on this collection. "
                f"Available periods: {', '.join(lookup)}."
            )
        resolved_idx = lookup.get(sid, 0)
        if explicit_idx is not None and explicit_idx != resolved_idx:
            raise ValueError(
                f"period_id {sid!r} resolves to period_idx {resolved_idx}, "
                f"but period_idx {explicit_idx} was also provided."
            )
        return resolved_idx, sid

    if explicit_idx is not None:
        if lookup and explicit_idx not in set(lookup.values()):
            raise ValueError(
                f"period_idx {explicit_idx} was not found on this collection. "
                f"Available indices: {', '.join(str(idx) for idx in lookup.values())}."
            )
        return explicit_idx, None

    return 0, None


def linear_interpolation(
    xi: float, x1: float, x2: float, y1: float, y2: float
) -> float:
    """Estimate ``y`` at ``xi`` using two known points and linear interpolation."""
    if x1 == x2:
        raise ValueError(
            "Cannot perform interpolation when x1 == x2 (undefined slope)."
        )
    m = (y1 - y2) / (x1 - x2)
    c = y1 - m * x1
    yi = m * xi + c
    return yi


def delta_with_zero_at_start(x: np.ndarray) -> np.ndarray:
    """Compute successive differences and prepend a zero entry."""
    return np.insert(delta_vals(x), 0, 0.0)


def delta_vals(x: np.ndarray, descending_vals: bool = True) -> np.ndarray:
    """Compute difference between successive entries in a column.

    A difference within ``heat_resolution`` of the column is rounding: 1e-6,
    or a millionth of its largest entry where that is less.
    """
    deltas = x[:-1] - x[1:] if descending_vals else x[1:] - x[:-1]
    deltas[np.abs(deltas) <= heat_resolution(x)] = 0.0
    return deltas


def interp_with_plateaus(
    h_vals: np.ndarray,
    t_vals: np.ndarray,
    targets: np.ndarray,
    side: str,
    tol: float = 1e-6,
) -> np.ndarray:
    """Interpolate temperatures while respecting vertical curve segments."""
    if side not in {"left", "right"}:
        raise ValueError("side must be 'left' or 'right'")

    h_vals = np.asarray(h_vals, dtype=float)
    t_vals = np.asarray(t_vals, dtype=float)
    targets = np.asarray(targets, dtype=float)

    if h_vals.size == 1:
        return np.full_like(targets, t_vals[0], dtype=float)

    h_monotonic = make_monotonic(h_vals, side, tol)
    return np.interp(targets, h_monotonic, t_vals)


def make_monotonic(h_vals: np.ndarray, side: str, tol: float = 1e-6) -> np.ndarray:
    """Adjust repeated values to become strictly increasing for interpolation."""
    adjusted = np.asarray(h_vals, dtype=float).copy()
    if adjusted.size <= 1:
        return adjusted

    eps = tol * 0.5
    # Identify the start of each strictly increasing block
    diff = np.abs(adjusted[1:] - adjusted[:-1]) > tol
    if diff.all():
        return adjusted
    starts = np.flatnonzero(np.concatenate(([True], diff)))
    n = adjusted.size
    lengths = np.diff(np.append(starts, n))

    # Compute position within each block using vectorised repetition
    within_block = np.arange(n) - np.repeat(starts, lengths)
    block_lengths = np.repeat(lengths, lengths)
    mask = block_lengths > 1

    offsets = np.zeros_like(adjusted)
    if side == "right":
        offsets[mask] = (block_lengths[mask] - 1 - within_block[mask]) * eps
        adjusted[mask] -= offsets[mask]
    else:  # side == "left"
        offsets[mask] = within_block[mask] * eps
        adjusted[mask] += offsets[mask]

    return adjusted


def g_ineq_penalty(
    g: float | list | np.ndarray,
    *,
    eta: float = 0.01,
    rho: float = 10,
    form: PenaltyForm = PenaltyForm.SQUARE,
) -> np.float64:
    """Return a penalty value for an inequality-constraint residual."""
    if not isinstance(form, PenaltyForm):
        raise TypeError("form must be a PenaltyForm value.")

    g = np.asarray(g, dtype=float)
    if form is PenaltyForm.SQUARE_ROOT_SMOOTHING:
        p = 0.5 * rho * (g + ((g) ** 2 + (eta) ** 2) ** 0.5)
    else:
        p = rho * (g**2)

    if isinstance(p, float):
        return np.float64(p)
    elif isinstance(p, np.ndarray):
        return p.sum()
    else:
        raise ValueError(
            "Return of the penalty function failed due to unrecognised type."
        )
