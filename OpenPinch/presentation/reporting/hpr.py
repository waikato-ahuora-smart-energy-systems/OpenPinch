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


def screen_heat_pump(method, label: str | None = None, **arguments) -> dict[str, Any]:
    """Run a heat pump target method in a screen: ``method(**arguments)``'s
    ``summary(label)`` (``label`` the method's name by default), or
    ``hpr_failure_summary`` of the ``HPRTargetingError`` it raises, so a
    screen keeps going. A method that cannot run here gives its reason and
    status ``"optional dependency unavailable"`` (``ImportError``) or
    ``"method unavailable"`` (``NotImplementedError``, a cycle under
    development)."""
    label = method.__name__ if label is None else label
    try:
        return method(**arguments).summary(label)
    except HPRTargetingError as error:
        return hpr_failure_summary(error)
    except ImportError as error:
        return _unavailable(label, "optional dependency unavailable", error)
    except NotImplementedError as error:
        return _unavailable(label, "method unavailable", error)


def _unavailable(label, status: str, error: Exception) -> dict[str, Any]:
    return {"name": label, "status": status, "reason": str(error)}


__all__ = ["hpr_failure_summary", "hpr_summary", "screen_heat_pump"]
