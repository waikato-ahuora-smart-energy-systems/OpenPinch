"""The condenser and evaporator counts one target is searched with."""

from __future__ import annotations

from ...contracts.hpr import HPRTargetingError
from ...domain.enums import HeatPumpAndRefrigerationCycle
from .optimisation_adapter import objective_penalty, search_exhausted

_CASCADES = {
    HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
    HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
}


def cheapest_of_level_counts(search, args, free=(), *, only_if_none=False):
    """``search`` at the counts of ``args`` and, where the call left them
    ``free``, at one evaporator with as many condensers and fewer."""
    if not free:
        return search(args)
    evaporators = 1 if "evaporators" in free else args.n_evap
    fewest = 1 if "condensers" in free else args.n_cond
    counts = [(args.n_cond, args.n_evap)]
    counts += [(n, evaporators) for n in range(args.n_cond, fewest - 1, -1)]
    # Outside a cascade each condenser has an evaporator of its own.
    cascade = args.hpr_type in _CASCADES
    machines = {}
    for count in counts:
        machines.setdefault(count if cascade else max(count), count)
    results, errors = [], []
    for n_cond, n_evap in machines.values():
        fewer = args.model_copy(update={"n_cond": n_cond, "n_evap": n_evap})
        try:
            results.append(search(fewer))
        except HPRTargetingError as error:
            errors.append(error)
        if not errors and (only_if_none or not cascade):
            break
    if not results:
        raise errors[0]
    cheapest = min(
        results,
        key=lambda result: float(result.obj) + objective_penalty(result, args),
    )
    # A search cut short at another count, with a machine or without, may have
    # missed a cheaper one.
    exhausted = any(result.search_budget_exhausted for result in results) or any(
        map(search_exhausted, errors)
    )
    return cheapest.model_copy(update={"search_budget_exhausted": exhausted})
