"""Plain-JSON summaries of heat pump and refrigeration (HPR) targets."""

from __future__ import annotations

from typing import Any

from ...contracts.hpr import HPRTargetingError
from ...domain.targets import heat_pump_summary


def hpr_summary(target: Any, label: str | None = None) -> dict[str, Any]:
    """Return the headline results of a solved HPR target as plain JSON values.

    As the target's own ``summary(label)``: the backend, cycle, selected
    and achieved load, objective, period ids and weights, design vector,
    simulated loop count, the effective topology's label and each
    alternative design's label and objective gap.
    """
    return heat_pump_summary(target, label)


def hpr_failure_summary(error: HPRTargetingError) -> dict[str, Any]:
    """Return an HPR targeting failure and its bounded diagnostics as plain JSON."""
    return {
        "status": "typed infeasible",
        "reason": str(error),
        "diagnostics": error.diagnostics.model_dump(mode="json"),
    }


__all__ = ["hpr_failure_summary", "hpr_summary"]
