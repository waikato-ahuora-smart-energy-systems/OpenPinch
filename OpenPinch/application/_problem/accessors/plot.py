"""Application descriptor for optional graph presentation."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

if TYPE_CHECKING:
    from ....presentation.graphs.problem import PlotAccessor
    from ...problem import PinchProblem


class _PlotAccessorDescriptor:
    """Bind the presentation-owned graph accessor to one problem instance."""

    @overload
    def __get__(
        self, obj: None, owner: type | None = None
    ) -> _PlotAccessorDescriptor: ...
    @overload
    def __get__(self, obj: PinchProblem, owner: type | None = None) -> PlotAccessor: ...
    def __get__(
        self, obj: PinchProblem | None, owner: type | None = None
    ) -> PlotAccessor | _PlotAccessorDescriptor:
        if obj is None:
            return self
        from ....presentation.graphs.problem import PlotAccessor
        from ...workflows.hpr_selection import select_hpr_graphs

        return PlotAccessor(obj, select_hpr_graphs=select_hpr_graphs)
