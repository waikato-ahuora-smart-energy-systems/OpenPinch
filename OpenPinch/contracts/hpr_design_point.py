"""A heat pump's design point and its performance, as plain values.

The free heat pump in evolution moves a machine's temperatures and size and
checks each point on the actual cycle (review row 10.10). The check is an
interface: a ``HeatPumpDesignPoint`` in, a ``HeatPumpPerformance`` out, both
plain values that round-trip through JSON, so any model that can evaluate a
point (the cycle the target used, TESPy, a remote flowsheet) can stand
behind it. Temperatures are in degC, duties and work in kW.
"""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from .hpr_performance_map import JsonValue

__all__ = [
    "HeatPumpCompressor",
    "HeatPumpDesignLevel",
    "HeatPumpDesignPoint",
    "HeatPumpEvaluator",
    "HeatPumpPerformance",
    "HeatPumpStreamProfile",
]


class HeatPumpDesignLevel(BaseModel):
    """One condensing or evaporating level: its temperature and duty."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature: float
    duty: float = Field(ge=0.0)


class HeatPumpDesignPoint(BaseModel):
    """Where a machine is designed to run.

    ``cycle`` is the targeting model (``HPR_TYPE``). For a heat pump the
    condensers' duties are the machine's product and the evaporators'
    duties the most each level may draw; ``air_duty`` is the heat the
    evaporators draw from ambient air, part of their duty, air being on one
    side of a machine only. A refrigerator's ``air_duty`` is the heat its
    condensers reject to ambient air, part of their duty. ``state`` holds
    the cycle's own design variables beyond the levels (a vapour
    compression machine's subcooling, for instance), and ``options`` the
    configuration the machine was targeted under, by configuration key.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    cycle: str
    duty: Literal["heat_pump", "refrigeration"] = "heat_pump"
    condensers: tuple[HeatPumpDesignLevel, ...]
    evaporators: tuple[HeatPumpDesignLevel, ...]
    air_duty: float = Field(default=0.0, ge=0.0)
    state: dict[str, JsonValue] = Field(default_factory=dict)
    options: dict[str, JsonValue] = Field(default_factory=dict)


class HeatPumpStreamProfile(BaseModel):
    """A condenser, evaporator or air stream of a machine, as a process
    stream holds it; a segmented stream lists its segments in order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    supply_temperature: float
    target_temperature: float
    heat_flow: float
    heat_transfer_coefficient: float
    contribution: float
    segments: tuple[HeatPumpStreamProfile, ...] = ()


class HeatPumpCompressor(BaseModel):
    """One compression stage: its fluid, suction volume flow (m3/h), shaft
    power (kW) and pressure ratio (0 where unknown)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fluid: str
    volume_flow: float
    shaft_power: float
    pressure_ratio: float = 0.0


class HeatPumpPerformance(BaseModel):
    """A machine at a design point: its net work, each level's duty, its
    condenser and evaporator streams, and the air its evaporators draw on;
    and what its own capital is priced on, its compressors and the areas
    (m2) of its internal exchangers, empty for an evaluator that sizes
    none."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    work: float
    condensers: tuple[HeatPumpDesignLevel, ...]
    evaporators: tuple[HeatPumpDesignLevel, ...]
    condenser_streams: tuple[HeatPumpStreamProfile, ...]
    evaporator_streams: tuple[HeatPumpStreamProfile, ...]
    air_duty: float = 0.0
    air_streams: tuple[HeatPumpStreamProfile, ...] = ()
    compressors: tuple[HeatPumpCompressor, ...] = ()
    internal_areas: tuple[float, ...] = ()


class HeatPumpEvaluator(Protocol):
    """Anything that evaluates a design point."""

    def __call__(self, point: HeatPumpDesignPoint) -> HeatPumpPerformance: ...
