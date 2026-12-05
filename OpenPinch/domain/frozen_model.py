"""One strict, frozen Pydantic base for immutable records and results."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

__all__ = ["StrictFrozenModel"]


class StrictFrozenModel(BaseModel):
    """Immutable record: unknown keys, reassignment and non-finite floats fail."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
