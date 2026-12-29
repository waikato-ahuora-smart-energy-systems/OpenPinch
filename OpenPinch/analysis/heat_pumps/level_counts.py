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
    ``free``, at one evaporator with as many condensers and fewer.

    A cascade is searched from the fewest levels up, and a Carnot one starts
    from the cheapest machine found so far (``args.fewer_levels``)."""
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
    counts = list(machines.values())
    from_the_fewest = cascade and not only_if_none
    if from_the_fewest:
        counts.reverse()
    carnot = args.hpr_type == HeatPumpAndRefrigerationCycle.CascadeCarnot.value

    def cost(result):
        return float(result.obj) + objective_penalty(result, args)

    results, errors = [], []
    for n_cond, n_evap in counts:
        found = min(results, key=cost) if carnot and results else None
        at = {"n_cond": n_cond, "n_evap": n_evap, "fewer_levels": found}
        try:
            results.append(search(args.model_copy(update=at)))
        except HPRTargetingError as error:
            errors.append(error)
        if not errors and not from_the_fewest:
            break
    if from_the_fewest:
        # The counts asked for speak first, on a tie and for the error.
        results.reverse()
        errors.reverse()
    if not results:
        raise errors[0]
    cheapest = min(results, key=cost)
    # A search cut short at another count, with a machine or without, may have
    # missed a cheaper one.
    exhausted = any(result.search_budget_exhausted for result in results) or any(
        map(search_exhausted, errors)
    )
    return cheapest.model_copy(update={"search_budget_exhausted": exhausted})
