"""A heat pump or refrigeration target that has no machine: it is the case
without one, with an empty machine and the reason in words."""

from __future__ import annotations

import math

from ....contracts.hpr import HPRFailureCategory, HPRTargetingError
from ....domain.configuration import tol
from ....domain.stream_collection import StreamCollection
from .bundles import HeatPumpTargetOutputs

__all__ = ["is_nothing_paying", "no_machine", "nothing_pays", "nothing_to_serve"]


def no_machine() -> HeatPumpTargetOutputs:
    """The machine of a target without one: no duty, no work, no streams."""
    return HeatPumpTargetOutputs(
        utility_tot=0.0,
        w_net=0.0,
        Q_ext=0.0,
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
        # No design was ranked.
        obj=math.nan,
        success=False,
        hpr_hot_streams=StreamCollection(),
        hpr_cold_streams=StreamCollection(),
        amb_streams=StreamCollection(),
    )


def nothing_to_serve(place: str, *, is_heat_pumping: bool, needed: float = 0.0) -> str:
    """Why ``place`` has no machine: it needs no heating, or no cooling, or the
    call asks for none of the duty ``needed`` (kW)."""
    side = "heating" if is_heat_pumping else "cooling"
    if needed >= tol:
        return f"{place} is asked for 0 kW of its {needed:.6g} kW of {side}."
    return f"{place} has no {side} to serve (0 kW)."


def is_nothing_paying(error: HPRTargetingError) -> bool:
    """Whether a search ended because the case is cheapest without a machine."""
    nothing_pays = HPRFailureCategory.NO_BENEFICIAL_HEAT_PUMP
    return nothing_pays in error.diagnostics.category_counts


def nothing_pays(
    place: str, load: float, error: HPRTargetingError, *, is_heat_pumping: bool
) -> str:
    """Why ``place`` has no heat pump for its ``load`` (kW), in the words of the
    search; a search that failed for another reason is raised. A refrigerator
    that does not pay is a target all the same, so where its search found none
    no machine can do the work, which is raised too."""
    if not is_heat_pumping or not is_nothing_paying(error):
        raise error
    return f"{place}, with {load:.6g} kW of heating to serve: {error}"
