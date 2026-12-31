"""Schemas used by heat pump and refrigeration solvers."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .common import FiniteQuantity
from .hpr_performance_map import JsonValue


class HPREvaluationMode(str, Enum):
    """Artifact policy for one internal HPR candidate evaluation."""

    SEARCH = "search"
    FINAL = "final"


class HPRFailureCategory(str, Enum):
    """Stable high-level categories for bounded HPR diagnostics."""

    PREFLIGHT_REJECTION = "preflight_rejection"
    CANDIDATE_PHYSICAL_INFEASIBILITY = "candidate_physical_infeasibility"
    BUDGET_EXHAUSTION = "budget_exhaustion"
    NO_VIABLE_CANDIDATE = "no_viable_candidate"
    NO_BENEFICIAL_HEAT_PUMP = "no_beneficial_heat_pump"
    DIRECT_MVR_REQUIRED_STATE = "direct_mvr_required_state"
    FATAL_INTERNAL_BOUNDARY = "fatal_internal_boundary"


class HPRTopologyIdentifier(str, Enum):
    """Engine-neutral topology identifiers retained by accepted targets."""

    SINGLE_STAGE_VAPOUR_COMPRESSION = "single_stage_vapour_compression"
    CASCADE_VAPOUR_COMPRESSION = "cascade_vapour_compression"
    PARALLEL_VAPOUR_COMPRESSION = "parallel_vapour_compression"
    VAPOUR_COMPRESSION_MVR = "vapour_compression_mvr"


class HPRSearchBudget(BaseModel):
    """Resolved engine-neutral limits for one HPR optimisation request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    maximum_iterations: int = Field(default=300, strict=True, ge=1)
    maximum_evaluations: int = Field(default=1_000_000, strict=True, ge=1)

    @property
    def limits_evaluations(self) -> bool:
        """Whether the evaluations are fewer than the default."""
        default = type(self).model_fields["maximum_evaluations"].default
        return self.maximum_evaluations < default


class HPRFailureDiagnostic(BaseModel):
    """One detached, bounded HPR failure fact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    category: HPRFailureCategory
    reason_code: str = Field(min_length=1, max_length=128, pattern=r"^[a-z0-9_.-]+$")
    summary: str = Field(min_length=1, max_length=512)
    fluid: str | None = Field(default=None, min_length=1, max_length=256)
    stage_index: int | None = Field(default=None, ge=0)
    period_id: str | None = Field(default=None, min_length=1, max_length=256)
    candidate_index: int | None = Field(default=None, ge=0)
    topology: HPRTopologyIdentifier | None = None

    @field_validator("summary")
    @classmethod
    def _require_single_line_summary(cls, value: str) -> str:
        if "\n" in value or "\r" in value:
            raise ValueError("diagnostic summary must be a single line")
        return value


class HPRFailureSummary(BaseModel):
    """Bounded failure evidence attached to a public targeting error."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    simulation_backend: Literal["coolprop", "tespy"]
    cycle: str = Field(min_length=1, max_length=256)
    evaluated_count: int = Field(strict=True, ge=0)
    category_counts: dict[HPRFailureCategory, int]
    representative_failures: tuple[HPRFailureDiagnostic, ...] = Field(
        default=(), max_length=16
    )
    budget: HPRSearchBudget
    warm_start_evaluated: bool
    warm_start_viable: bool

    @field_validator("category_counts", mode="before")
    @classmethod
    def _validate_category_counts(
        cls,
        value: dict[HPRFailureCategory, int],
    ) -> dict[HPRFailureCategory, int]:
        if any(
            isinstance(count, bool) or not isinstance(count, int) or count < 0
            for count in value.values()
        ):
            raise ValueError("diagnostic category counts must be non-negative integers")
        return value

    @model_validator(mode="after")
    def _validate_warm_start_flags(self) -> Self:
        if self.warm_start_viable and not self.warm_start_evaluated:
            raise ValueError("warm_start_viable requires warm_start_evaluated")
        return self


class HPRTargetingError(ValueError):
    """Public HPR failure with bounded structured diagnostics.

    ``zone`` (its address) and ``period_id`` say where, once a call for a
    target has raised it.
    """

    zone: str | None = None
    period_id: str | None = None

    def __init__(self, message: str, *, diagnostics: HPRFailureSummary) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics

    def __reduce__(self):
        return (
            _restore_hpr_targeting_error,
            (str(self), self.diagnostics),
            {"zone": self.zone, "period_id": self.period_id},
        )


def _restore_hpr_targeting_error(message, diagnostics):
    return HPRTargetingError(message, diagnostics=diagnostics)


class HPRSimulationStageRecord(BaseModel):
    """Detached nominal facts for one accepted HPR stage."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    stage_id: str = Field(min_length=1, max_length=128)
    ordinal: int = Field(strict=True, ge=0)
    role: Literal["vapour_compression", "mvr", "evaporator", "condenser"]
    fluid_spec: str = Field(min_length=1, max_length=512)
    evaporating_or_suction_temperature: float | None = None
    condensing_or_discharge_temperature: float | None = None
    source_approach_temperature: float | None = Field(default=None, ge=0.0)
    sink_approach_temperature: float | None = Field(default=None, ge=0.0)
    compressor_isentropic_efficiency: float | None = Field(default=None, gt=0.0, le=1.0)
    motor_efficiency: float | None = Field(default=None, gt=0.0, le=1.0)
    useful_duty: float | None = Field(default=None, ge=0.0)
    compressor_work: float | None = Field(default=None, ge=0.0)
    assumptions: dict[str, JsonValue] = Field(default_factory=dict)


class HPRSimulationLoopRecord(BaseModel):
    """Ordered detached stage facts for one accepted HPR loop."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    loop_id: str = Field(min_length=1, max_length=128)
    ordinal: int = Field(strict=True, ge=0)
    loop_role: Literal["vapour_compression", "mvr"]
    fluid_spec: str = Field(min_length=1, max_length=512)
    nominal_duty: float = Field(ge=0.0)
    nominal_work: float = Field(ge=0.0)
    stages: tuple[HPRSimulationStageRecord, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_stage_order(self) -> Self:
        ordinals = [stage.ordinal for stage in self.stages]
        if ordinals != list(range(len(self.stages))):
            raise ValueError("stage ordinals must be contiguous from zero")
        identifiers = [stage.stage_id for stage in self.stages]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("stage identifiers must be unique within a loop")
        return self


class HprTargetSimulationRecord(BaseModel):
    """Detached nominal simulation facts retained by a successful HPR target."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    simulation_backend: Literal["coolprop", "tespy"]
    mode: Literal["heat_pump", "refrigeration"]
    cycle_id: Literal[
        "single_stage_vapour_compression",
        "cascade_vapour_compression",
        "parallel_vapour_compression",
        "vapour_compression_mvr",
    ]
    topology_id: HPRTopologyIdentifier = (
        HPRTopologyIdentifier.SINGLE_STAGE_VAPOUR_COMPRESSION
    )
    schema_version: str = Field(default="1.0", min_length=1, max_length=32)
    model_id: str
    refrigerant_spec: str
    nominal_evaporating_temperature: float
    nominal_condensing_temperature: float
    nominal_useful_duty: float = Field(gt=0.0)
    source_approach_temperature: float = Field(ge=0.0)
    sink_approach_temperature: float = Field(ge=0.0)
    compressor_isentropic_efficiency: float = Field(gt=0.0, le=1.0)
    superheat: float = Field(ge=0.0)
    subcooling: float = Field(ge=0.0)
    internal_hx_gas_temperature_change: float = Field(ge=0.0)
    # The IHX hot-end approach: the gas leaves at least this below the liquid.
    internal_hx_approach_temperature: float = Field(default=0.0, ge=0.0)
    evaporator_count: int = Field(ge=1)
    condenser_count: int = Field(ge=1)
    period_id: str | None = None
    engine_version: str
    power_boundary: Literal["compressor_only"] = "compressor_only"
    assumptions: dict[str, JsonValue]
    loops: tuple[HPRSimulationLoopRecord, ...] = ()

    @field_validator("model_id", "refrigerant_spec", "engine_version")
    @classmethod
    def _require_nonempty_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("simulation record text fields must not be empty")
        return value

    @field_validator("period_id")
    @classmethod
    def _validate_period_id(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("period_id must be nonempty when supplied")
        return value

    @model_validator(mode="after")
    def _validate_record(self) -> Self:
        if self.nominal_condensing_temperature <= self.nominal_evaporating_temperature:
            raise ValueError("nominal target must have positive temperature lift")
        if not self.assumptions:
            raise ValueError("assumptions must not be empty")
        if self.topology_id.value != self.cycle_id:
            raise ValueError("topology_id must match cycle_id")
        if (
            self.topology_id
            is not HPRTopologyIdentifier.SINGLE_STAGE_VAPOUR_COMPRESSION
        ):
            if not self.loops:
                raise ValueError("multi-loop topology requires loop evidence")
        if self.loops:
            ordinals = [loop.ordinal for loop in self.loops]
            if ordinals != list(range(len(self.loops))):
                raise ValueError("loop ordinals must be contiguous from zero")
            identifiers = [loop.loop_id for loop in self.loops]
            if len(set(identifiers)) != len(identifiers):
                raise ValueError("loop identifiers must be unique")
        return self


class HPRActiveStage(BaseModel):
    """One compressor stage a selected design uses; temperatures in degC."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int = Field(ge=0)
    role: Literal["vapour_compression", "mvr"]
    fluid: str
    evaporating_temperature: float
    condensing_temperature: float
    pressure_ratio: float | None = None
    work: float
    process_heat: float = 0.0
    process_cooling: float = 0.0


class HPREffectiveTopology(BaseModel):
    """The requested layout against the stages the design actually uses.

    A stage is active when it does more than a negligible share of the work
    and lifts at least the minimum stage lift.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    cycle: str
    condensers: int
    evaporators: int
    configured_stages: int
    active_stages: tuple[HPRActiveStage, ...] = ()
    label: str

    @classmethod
    def from_stages(
        cls,
        *,
        cycle: str,
        condensers: int,
        evaporators: int,
        configured_stages: int,
        active_stages: tuple[HPRActiveStage, ...],
    ) -> "HPREffectiveTopology":
        """Build the topology with its label, e.g. '... 3x2 requested; 1 of 4 ...'."""
        used = ", ".join(
            f"{stage.fluid} {stage.evaporating_temperature:.1f} -> "
            f"{stage.condensing_temperature:.1f} C"
            for stage in active_stages
        )
        label = (
            f"{cycle} {condensers}x{evaporators} requested; "
            f"{len(active_stages)} of {configured_stages} stages used"
            + (f": {used}" if used else "")
        )
        return cls(
            cycle=cycle,
            condensers=condensers,
            evaporators=evaporators,
            configured_stages=configured_stages,
            active_stages=tuple(active_stages),
            label=label,
        )


class HPRAlternativeDesign(BaseModel):
    """A distinct design (other stages or fluids) close in cost to the target.

    ``objective_gap`` is its objective's excess over the selected design's,
    as a fraction of the selected objective.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    topology: HPREffectiveTopology
    objective: float
    objective_gap: float


# -- Gateway request: target.heat_pump_and_refrigeration ---------------------


class _RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HprLoad(_RequestModel):
    """The heat pump or refrigeration load: exactly one form.

    ``fraction`` of the target load, a ``duty``, or ``period_loads`` by period
    id. A bare duty is in the case's ``INPUT_UNIT_HEAT_FLOW`` (kW by default);
    ``{"value": 0.4, "unit": "MW"}`` carries its own unit.
    """

    fraction: float | None = None
    duty: float | FiniteQuantity | None = None
    period_loads: dict[str, float | FiniteQuantity] | None = None

    @field_validator("duty", "period_loads", mode="before")
    @classmethod
    def _keep_the_unit(cls, given: Any) -> Any:
        """A ``Value`` with its unit, which reading it as a float drops."""
        if hasattr(given, "items"):
            return {key: cls._keep_the_unit(item) for key, item in given.items()}
        if hasattr(given, "value") and hasattr(given, "unit"):
            return {"value": given.value, "unit": given.unit}
        return given

    @model_validator(mode="after")
    def _exactly_one(self) -> Self:
        given = [
            name
            for name in ("fraction", "duty", "period_loads")
            if getattr(self, name) is not None
        ]
        if len(given) != 1:
            raise ValueError(
                "a load takes exactly one of fraction, duty or period_loads; "
                f"got {', '.join(given) or 'none'}."
            )
        return self


class HprLevels(_RequestModel):
    """Condenser and evaporator levels, and the cycle's minimum approach."""

    condensers: int | None = Field(default=None, ge=1)
    evaporators: int | None = Field(default=None, ge=1)
    minimum_approach_temperature: float | None = Field(default=None, ge=0.0)


class HprSearchLimits(_RequestModel):
    """Optimisation limits: multistart restarts (0 for the first start only),
    iterations and evaluations. A cascade vapour compression or MVR target
    refuses ``restarts`` and does not read ``iterations``."""

    # 0 runs the first start only, as HPR_MAX_MULTISTART does.
    restarts: int | None = Field(default=None, strict=True, ge=0)
    iterations: int | None = Field(default=None, strict=True, ge=1)
    evaluations: int | None = Field(default=None, strict=True, ge=1)

    @classmethod
    def screening(cls) -> "HprSearchLimits":
        """A bounded search for screening, for every cycle: 20 iterations and
        50 evaluations."""
        return cls(iterations=20, evaluations=50)


_Efficiency = Field(default=None, gt=0.0, le=1.0)
# 0 means no expander recovery, as HPR_ETA_EXP allows.
_ExpanderEfficiency = Field(default=None, ge=0.0, le=1.0)


class _CycleOptions(_RequestModel):
    """One cycle's own options. ``unused_options`` are options it once took
    and never read, each with what to give instead: they are refused."""

    unused_options: ClassVar[dict[str, str]] = {}

    @classmethod
    def refuse_unused(cls, given: Mapping[str, Any]) -> None:
        """Raise ``ValueError`` for an unused option that ``given`` sets."""
        for name, instead in cls.unused_options.items():
            if given.get(name) is not None:
                raise ValueError(f"{name} has no effect on this cycle; {instead}")

    @model_validator(mode="before")
    @classmethod
    def _without_unused(cls, given: Any) -> Any:
        """``given`` without the unused options a saved request left unset."""
        if not isinstance(given, Mapping):
            return given
        cls.refuse_unused(given)
        return {k: v for k, v in given.items() if k not in cls.unused_options}


_SECOND_LAW = (
    "give second_law_efficiency (HPR_ETA_II_CARNOT), the share of the cooling "
    "Carnot COP."
)
_NO_EXPANDER = (
    "it expands through a valve. Its efficiency is compressor_efficiency "
    "(HPR_ETA_COMP)."
)


class CarnotCycleOptions(_CycleOptions):
    """Carnot cycle options: the second-law efficiency, the share of the
    cooling Carnot COP a machine reaches (``HPR_ETA_II_CARNOT``)."""

    unused_options: ClassVar[dict[str, str]] = {
        "compressor_efficiency": _SECOND_LAW,
        "expander_efficiency": _SECOND_LAW,
    }

    cycle: Literal["carnot"] = "carnot"
    second_law_efficiency: float | None = _Efficiency


class VapourCompressionCycleOptions(_CycleOptions):
    """Vapour compression options.

    ``refrigerants`` is a list of fluids or a refrigerant screen result
    (one run per proposed fluid set). ``compressor_model`` may be a compressor
    efficiency function in a call; such a function is not stored.
    """

    unused_options: ClassVar[dict[str, str]] = {
        "expander_efficiency": _NO_EXPANDER,
        "allow_integrated_expander": _NO_EXPANDER,
    }

    cycle: Literal["vapour_compression"] = "vapour_compression"
    compressor_efficiency: float | None = _Efficiency
    refrigerants: Any = None
    initialize_from_carnot: bool | None = None
    sort_refrigerants: bool | None = None
    compressor_model: Any = None
    simulation_backend: str = "coolprop"


class MvrCycleOptions(_RequestModel):
    """Vapour compression with an MVR cascade: fluids, stages, efficiencies."""

    cycle: Literal["mvr"] = "mvr"
    refrigerants: Any = None
    mvr_fluids: Any = None
    mvr_compressor_efficiency: float | None = _Efficiency
    mvr_compressor_model: Any = None
    compressor_model: Any = None
    mvr_stages: int | None = Field(default=None, ge=1)
    motor_efficiency: float | None = _Efficiency


class BraytonCycleOptions(_RequestModel):
    """Brayton cycle options: compressor and expander efficiencies."""

    cycle: Literal["brayton"] = "brayton"
    compressor_efficiency: float | None = _Efficiency
    expander_efficiency: float | None = _ExpanderEfficiency


HprCycleOptions = Annotated[
    CarnotCycleOptions
    | VapourCompressionCycleOptions
    | MvrCycleOptions
    | BraytonCycleOptions,
    Field(discriminator="cycle"),
]


class HprTargetRequest(_RequestModel):
    """One heat pump or refrigeration target, for any registered cycle.

    ``placement`` is ``process`` (direct, against the process) or ``utility``
    (indirect); ``topology`` defaults to the cycle's own. ``cycle_options``
    are the cycle's own options, its ``cycle`` matching ``cycle``.
    """

    cycle: str = "carnot"
    duty: Literal["heat_pump", "refrigeration"] = "heat_pump"
    topology: str | None = None
    placement: Literal["process", "utility"] = "process"
    load: HprLoad | None = None
    levels: HprLevels | None = None
    # A mapping for a cycle registered beyond the four above; the gateway
    # validates it with that cycle's own options model.
    cycle_options: HprCycleOptions | dict[str, Any] | None = None
    search: HprSearchLimits | None = None
    zone: str | None = None
    include_subzones: bool = False
    period_id: str | None = None
    options: dict[str, Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _options_name_the_cycle(cls, data):
        options = data.get("cycle_options") if isinstance(data, dict) else None
        if isinstance(options, BaseModel) and type(options) not in (
            CarnotCycleOptions,
            VapourCompressionCycleOptions,
            MvrCycleOptions,
            BraytonCycleOptions,
        ):
            # A registered cycle's own options model: the gateway validates
            # its fields with that model.
            data = data | {"cycle_options": options.model_dump()}
        if isinstance(data, dict) and isinstance(data.get("cycle_options"), dict):
            options = dict(data["cycle_options"])
            options.setdefault("cycle", data.get("cycle", "carnot"))
            data = data | {"cycle_options": options}
        return data

    @model_validator(mode="after")
    def _options_match_the_cycle(self) -> Self:
        options = self.cycle_options
        named = (
            options.get("cycle")
            if isinstance(options, dict)
            else (None if options is None else options.cycle)
        )
        if named is not None and named != self.cycle:
            raise ValueError(
                f"cycle_options are for the {named} cycle, not {self.cycle}."
            )
        return self


class HprCycleInfo(BaseModel):
    """One registered heat pump and refrigeration cycle, for a client's form.

    ``options_schema`` is the JSON Schema of the cycle's options model.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    label: str
    duties: tuple[str, ...]
    topologies: tuple[str, ...]
    default_topology: str
    available: bool
    all_periods: bool
    dependencies: tuple[str, ...]
    options_schema: dict[str, Any]


class HprCycleCatalog(BaseModel):
    """Every registered cycle, in registration order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cycles: tuple[HprCycleInfo, ...]


__all__ = [
    "BraytonCycleOptions",
    "CarnotCycleOptions",
    "HprCycleCatalog",
    "HprCycleInfo",
    "HprCycleOptions",
    "HprLevels",
    "HprLoad",
    "HprSearchLimits",
    "HprTargetRequest",
    "MvrCycleOptions",
    "VapourCompressionCycleOptions",
    "HPRActiveStage",
    "HPRAlternativeDesign",
    "HPREffectiveTopology",
    "HPREvaluationMode",
    "HPRFailureCategory",
    "HPRFailureDiagnostic",
    "HPRFailureSummary",
    "HPRSearchBudget",
    "HPRSimulationLoopRecord",
    "HPRSimulationStageRecord",
    "HPRTargetingError",
    "HPRTopologyIdentifier",
    "HprTargetSimulationRecord",
]
