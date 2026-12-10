"""Helpers for attaching and preserving units on report-facing target results."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

import numpy as np

from ..domain.value import Value
from ..domain.value_resolution import get_period_value

_ARRAY_PAYLOAD_KEYS = {"kind", "values", "unit"}

__all__ = [
    "split_report_value",
]


def _is_numeric_array_like(value: Any) -> bool:
    if value is None or isinstance(value, (str, bytes, Mapping)):
        return False
    if isinstance(value, (bool, np.bool_)) or np.isscalar(value):
        return False
    try:
        np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return False
    return True


def _is_array_value_data(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("kind") == "array"
        and "values" in value
        and set(value).issubset(_ARRAY_PAYLOAD_KEYS)
    )


def _coerce_array_values(values: Any) -> list[float]:
    resolved = np.asarray(values, dtype=float).reshape(-1)
    if resolved.size == 0:
        raise ValueError("Report value arrays cannot be empty.")
    return [float(item) for item in resolved.tolist()]


def _missing_as_none(value: float | None) -> float | None:
    # A report shows a missing magnitude (NaN) as no value.
    return None if value is None or np.isnan(value) else value


def split_report_value(
    value: Any,
    *,
    period_idx: int | None = None,
) -> tuple[Any, Optional[str]]:
    """Return ``(value, unit)`` for scalar, multiperiod, or array report data.

    Scalar and period data resolve through
    :func:`OpenPinch.domain.value_resolution.get_period_value`; data it
    refuses (a boolean, period ids without values) reports no value.
    """
    if hasattr(value, "model_dump") and not isinstance(value, Mapping):
        value = value.model_dump(mode="python")
    if value is None:
        return None, None

    if isinstance(value, float | int):
        return value, None

    if isinstance(value, Value):
        if value.num_periods > 1 and period_idx is None:
            return [float(item) for item in value.period_values.tolist()], value.unit
        return _missing_as_none(
            get_period_value(value, period_idx=period_idx)
        ), value.unit

    if _is_array_value_data(value):
        return _coerce_array_values(value.get("values")), value.get("unit")

    unit = (
        value.get("unit")
        if isinstance(value, Mapping)
        else getattr(value, "unit", None)
    )
    if _is_numeric_array_like(value):
        return _coerce_array_values(value), unit

    try:
        return _missing_as_none(get_period_value(value, period_idx=period_idx)), unit
    except (KeyError, TypeError, ValueError):
        return None, unit
