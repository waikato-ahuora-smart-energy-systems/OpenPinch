"""Common schema primitives and shared type aliases."""

from __future__ import annotations

import math
from decimal import Decimal
from numbers import Real
from typing import Annotated, Optional, Union

import numpy as np
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from ..domain.frozen_model import StrictFrozenModel


def _not_boolean(value: object) -> object:
    """Refuse a boolean where a number is read: ``true`` read as 1.0 turned
    a hot stream cold (review finding 78)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("a boolean is not a number; give the value itself")
    return value


# A float that is not given as a boolean.
Number = Annotated[float, BeforeValidator(_not_boolean)]


class FiniteQuantity(StrictFrozenModel):
    """One finite magnitude with its unit, as result contracts report it.

    The value is a finite real number (not a boolean), with negative zero
    normalised to ``0.0``; the unit is non-empty text, stripped.
    """

    value: float
    unit: str

    @field_validator("value", mode="before")
    @classmethod
    def _validate_value(cls, value: object) -> float:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value,
            (Real, Decimal, np.integer, np.floating),
        ):
            raise ValueError("value must be a finite number")
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("value must be finite")
        return 0.0 if result == 0.0 else result

    @field_validator("unit", mode="before")
    @classmethod
    def _validate_unit(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("unit must be text")
        unit = value.strip()
        if not unit:
            raise ValueError("unit must not be empty")
        return unit


class ValueWithUnit(BaseModel):
    """Container storing a magnitude and its associated unit string."""

    model_config = ConfigDict(extra="forbid")

    value: Optional[Number] = Field(
        default=None, description="Numeric value (magnitude)."
    )
    unit: Optional[str] = Field(
        default=None, description="Shared unit string, e.g. 'degC' or 'kW'."
    )


class PeriodValueWithUnit(BaseModel):
    """Container storing multi-period magnitudes, weights, and a shared unit."""

    model_config = ConfigDict(extra="forbid")

    values: list[Number] = Field(..., description="Per-period magnitudes.")
    unit: Optional[str] = Field(
        default=None, description="Shared unit string, e.g. 'degC' or 'kW'."
    )


class PeriodValueWithUnitAndWeights(BaseModel):
    """Container storing multi-period magnitudes, weights, and a shared unit."""

    model_config = ConfigDict(extra="forbid")

    values: list[Number] = Field(..., description="Per-period magnitudes.")
    unit: Optional[str] = Field(
        default=None, description="Shared unit string, e.g. 'degC' or 'kW'."
    )
    weights: Optional[list[float]] = Field(
        default=None, description="Optional ordered period weights."
    )


class PeriodValueWithUnitAndIds(BaseModel):
    """Container storing magnitudes keyed to explicit operating-period identities."""

    model_config = ConfigDict(extra="forbid")

    values: list[Number] = Field(..., description="Per-period magnitudes.")
    period_ids: list[str] = Field(..., description="Ordered operating-period IDs.")
    unit: Optional[str] = Field(
        default=None, description="Shared unit string, e.g. 'degC' or 'kW'."
    )

    @model_validator(mode="after")
    def _validate_period_identity(self):
        if len(self.values) != len(self.period_ids):
            raise ValueError("period_ids must align with values")
        if not self.period_ids or any(
            not period_id.strip() for period_id in self.period_ids
        ):
            raise ValueError("period_ids must be non-empty")
        if len(set(self.period_ids)) != len(self.period_ids):
            raise ValueError("period_ids must be unique")
        return self


ScalarOrVU = Union[
    Number, ValueWithUnit, PeriodValueWithUnit, PeriodValueWithUnitAndWeights
]
MaybeVU = Union[
    Number, ValueWithUnit, PeriodValueWithUnit, PeriodValueWithUnitAndWeights, None
]
HPRMetric = Union[ValueWithUnit, None]


__all__ = [
    "FiniteQuantity",
    "Number",
    "HPRMetric",
    "MaybeVU",
    "ScalarOrVU",
    "PeriodValueWithUnit",
    "PeriodValueWithUnitAndIds",
    "PeriodValueWithUnitAndWeights",
    "ValueWithUnit",
]
