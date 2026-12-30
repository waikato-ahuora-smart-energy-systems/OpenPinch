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
    # The zones whose heat pump, refrigerator or ORC target failed in this
    # period, so a year does not count the row they lack as no machine.
    _unanswered: frozenset[str] = PrivateAttr(default=frozenset())
    # The other periods of the same call in which no zone had an answer.
    _periods_unanswered: tuple[str, ...] = PrivateAttr(default=())


__all__ = ["TargetOutput"]


TargetOutput.model_rebuild()
