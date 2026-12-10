from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Mapping, Optional, overload

if TYPE_CHECKING:
    from ....analysis.heat_pumps.process_mvr import ProcessMVRComponent
    from ...problem import PinchProblem


class ComponentAccessor:
    """Helper namespace for mutating prepared process models with components."""

    def __init__(self, problem: "PinchProblem") -> None:
        self._problem = problem

    @property
    def inventory(self) -> Mapping[str, "ProcessMVRComponent"]:
        """Return the current process components without exposing mutable storage."""
        return MappingProxyType(dict(self._problem._process_components))

    def add_process_mvr(
        self,
        source_streams,
        *,
        mvr_id: Optional[str] = None,
        n_stages: int = 1,
        liquid_injection: bool = True,
        mvr_stage_t_lift: Optional[float] = None,
        mvr_stage_pressure_ratio: Optional[float] = None,
        compressor_efficiency: Optional[float] = None,
        motor_efficiency: Optional[float] = None,
        options: Optional[dict[str, Any]] = None,
        period_id: Optional[str] = None,
    ) -> "ProcessMVRComponent":
        """Add a direct process MVR component to selected hot gas stream(s)."""
        from ....analysis.heat_pumps.process_mvr import (
            create_process_mvr_component,
        )

        return create_process_mvr_component(
            self._problem,
            source_streams=source_streams,
            mvr_id=mvr_id,
            n_stages=n_stages,
            liquid_injection=liquid_injection,
            mvr_stage_t_lift=mvr_stage_t_lift,
            mvr_stage_pressure_ratio=mvr_stage_pressure_ratio,
            eta_mvr_comp=compressor_efficiency,
            eta_motor=motor_efficiency,
            options=options,
            period_id=period_id,
        )


class _ComponentAccessorDescriptor:
    """Descriptor returning a problem-bound component accessor."""

    @overload
    def __get__(
        self, obj: None, owner: type | None = None
    ) -> _ComponentAccessorDescriptor: ...
    @overload
    def __get__(
        self, obj: PinchProblem, owner: type | None = None
    ) -> ComponentAccessor: ...
    def __get__(
        self, obj: PinchProblem | None, owner: type | None = None
    ) -> ComponentAccessor | _ComponentAccessorDescriptor:
        if obj is None:
            return self
        return ComponentAccessor(obj)
