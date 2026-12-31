"""Schema returned by the external OpenPinch analysis contract."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, PrivateAttr

from .graphs import GraphSet
from .reporting import TargetResults
from .synthesis.result import HeatExchangerNetworkSynthesisResult


class TargetOutput(BaseModel):
    """Top-level cached targeting output for :class:`PinchProblem`."""

    # Mutable, but an assigned value is validated as on construction.
    model_config = ConfigDict(validate_assignment=True)

    name: str = "Site"
    period_id: Optional[str] = None
    targets: List[TargetResults]
    graphs: Optional[Dict[str, GraphSet]] = None
    design: Optional[HeatExchangerNetworkSynthesisResult] = None
    # The scope, integration type and method of each target that failed when it
    # was last run in this period, so a year does not count the row that it
    # lacks as no machine.
    _unanswered: frozenset[tuple[str, str | None, str | None]] = PrivateAttr(
        default=frozenset()
    )


__all__ = ["TargetOutput"]


TargetOutput.model_rebuild()
