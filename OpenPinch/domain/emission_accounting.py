"""The emission factor a utility's duty is accounted at."""

from __future__ import annotations

# Where a cold utility's duty is accounted at another factor than its own
# (heat priced at the ambient price leaves through the ambient sink and
# emits as it), the utility holds that factor in each period here.
ACCOUNTED_EMISSION_FACTOR = "_accounted_emission_factor"


def accounted_emission_factor(utility, period_idx: int) -> float:
    """The emission factor (kg/kWh) ``utility``'s duty is accounted at in
    one period: its own, unless rejection pricing accounted it at another
    (``ACCOUNTED_EMISSION_FACTOR``)."""
    accounted = getattr(utility, ACCOUNTED_EMISSION_FACTOR, None)
    if accounted:
        return float(accounted[min(period_idx, len(accounted) - 1)])
    return float(getattr(utility, "emission_factor", 0.0))


__all__ = ["ACCOUNTED_EMISSION_FACTOR", "accounted_emission_factor"]
