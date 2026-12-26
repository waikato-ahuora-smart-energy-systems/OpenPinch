"""The fluids of one machine shared by several periods.

A period designed alone chooses each stage's fluid by its temperatures
(``stage_refrigerants``). An installed machine keeps one fluid per stage, so
the shared machine is designed on the fluids the periods choose.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..common.bundles import HPRBackendResult, HPRPeriodCase

__all__ = ["keep_stage_fluids", "machine_fluids"]


def machine_fluids(
    own: Sequence[tuple[np.ndarray, HPRBackendResult]],
) -> list[tuple[str, ...]]:
    """The lists of stage fluids the periods' ``own`` designs run, in the
    order given; a period with no design of its own names none.

    A stage idle in a period may run any fluid, so periods share one list
    where the stages both work run the same fluids. A stage idle in all of
    them keeps the first period's fluid.
    """
    lists: list[tuple[list[str], set[int]]] = []
    for _, result in own:
        if not result.success or not result.refrigerants:
            continue
        fluids, working = list(result.refrigerants), _working_stages(result)
        for shared, settled in lists:
            if all(shared[i] == fluids[i] for i in settled & working):
                for i in working:
                    shared[i] = fluids[i]
                settled |= working
                break
        else:
            lists.append((fluids, working))
    return list(dict.fromkeys(tuple(shared) for shared, _ in lists))


def _working_stages(result: HPRBackendResult) -> set[int]:
    """The vapour compression stages a design uses; every one where the
    result does not say."""
    if result.effective_topology is None:
        return set(range(len(result.refrigerants)))
    return {
        stage.index
        for stage in result.effective_topology.active_stages
        if stage.role == "vapour_compression"
    }


def keep_stage_fluids(cases: Sequence[HPRPeriodCase], fluids: Sequence[str]) -> None:
    """Run every period's stages on ``fluids``, one per stage, whatever their
    temperatures (the periods' inputs are changed in place)."""
    for case in cases:
        case.args.refrigerant_ls = list(fluids)
        case.args.do_refrigerant_sort = False
