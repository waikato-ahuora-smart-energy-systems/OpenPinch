"""Schemas used by heat pump and refrigeration solvers."""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from typing import Annotated, Any, List, Literal, Optional, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..domain.stream_collection import StreamCollection
from ..domain.value import Value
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
    """Public HPR failure with bounded structured diagnostics."""

    def __init__(self, message: str, *, diagnostics: HPRFailureSummary) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics

    def __reduce__(self):
        return (_restore_hpr_targeting_error, (str(self), self.diagnostics))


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


class HeatPumpTargetInputs(BaseModel):
    """Parameter bundle for heat pump and refrigeration targeting routines."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    search_budget: HPRSearchBudget = Field(default_factory=HPRSearchBudget)
    hpr_type: str
    Q_hpr_target: float
    Q_heat_max: float
    Q_cool_max: float
    z_amb_hot: np.ndarray
    z_amb_cold: np.ndarray
    dt_range_max: float
    T_hot: np.ndarray
    H_hot: np.ndarray
    T_cold: np.ndarray
    H_cold: np.ndarray
    n_cond: int
    n_evap: int
    n_mvr: int
    # A constant isentropic efficiency, or a function of the compressor
    # conditions (analysis.heat_pumps.common.compressor_efficiency).
    eta_comp: float | Callable[[Any], float]
    eta_mvr_comp: float | Callable[[Any], float]
    eta_motor: float
    eta_mvr_motor: float
    eta_exp: float
    dtcont_hp: float
    dt_hp_ihx: float
    dt_cascade_hx: float
    dt_phase_change: float
    heat_to_power_ratio: float
    cooling_water_to_power_ratio: float
    refrigeration_to_power_ratio: float
    T_cooling_water: float
    dt_cooling_water: float
    ele_price: float
    annual_op_time: float
    discount_rate: float
    serv_life: float
    hpr_capital_recovery: bool = True
    utility_capital_recovery: bool = True
    hot_utility_capital_cost: float = 0.0
    refrigeration_capital_cost: float = 0.0
    is_heat_pumping: bool
    max_multi_start: int
    search_seed: int = 0
    T_env: float
    dt_env_cont: float
    ambient_air_enabled: bool = True
    eta_ii_hpr_carnot: float
    eta_ii_he_carnot: float
    refrigerant_ls: List[str]
    mvr_fluid_ls: List[str]
    do_refrigerant_sort: bool
    initialise_simulated_cycle: bool
    allow_integrated_expander: bool
    bckgrd_hot_streams: StreamCollection
    bckgrd_cold_streams: StreamCollection
    # True when the background is the utility levels, not the process.
    background_is_utility: bool = False
    # Refrigeration only: the default refrigeration that the cooling warmer
    # than the targeted coldest Q_hpr_target needs on its own.
    refrigeration_allowance: float | None = None
    # Heat pumps that must serve their whole target (enforce_heating_duty):
    # the hot utility the untargeted heating needs on its own.
    enforce_heating_duty: bool = False
    heating_allowance: float | None = None
    # Heat pumps: the heating outside the targeted coldest Q_hpr_target, which
    # hot utility serves; priced into every design's operating cost so a
    # target's costs cover the whole process at any load fraction.
    untargeted_heating: float = 0.0
    # An installed machine's running compressors move at least this share of
    # their installed suction volume flow, or are off.
    turndown_duty: float = 0.0
    # An installed machine's running stages keep at least this share of their
    # design (installed) pressure ratio.
    turndown_pressure_ratio: float = 0.0
    # Capital costing: overall heat transfer coefficients (W/m2K) by the heat
    # pump side's phase, the ambient air side's (in series with the heat pump
    # side's), and the process streams' own approach (K).
    u_two_phase: float = 2000.0
    u_liquid: float = 1000.0
    u_gas: float = 400.0
    u_air: float = 50.0
    process_dt_cont: float = 0.0
    bb_minimiser: str
    eta_penalty: float
    rho_penalty: float
    period_idx: int = 0
    max_pressure_ratio: float | None = None
    # Practical stage limits; pressures in Pa, temperatures in K.
    max_discharge_superheat: float | None = None
    max_discharge_pressure: float | None = None
    max_discharge_pressure_co2: float | None = None
    min_suction_pressure: float | None = None
    min_stage_lift: float = 0.0
    # The most a Carnot stage lifts (K); None: no limit (review finding 28).
    max_carnot_lift: float | None = None
    simulation_backend: Literal["coolprop", "tespy"] = "coolprop"
    debug: bool


class HPRPeriodCase(BaseModel):
    """Prepared single-period case evaluated by a shared HPR design vector."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    period_id: str
    period_idx: int
    weight: float
    args: HeatPumpTargetInputs


class MultiPeriodHPRTargetInputs(BaseModel):
    """Prepared all-period HPR optimisation inputs."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    search_budget: HPRSearchBudget = Field(default_factory=HPRSearchBudget)
    period_cases: List[HPRPeriodCase]
    # Schedule weight of the periods with no HPR load, which have no case: no
    # machine runs there, but they still count in the weighted operation.
    idle_period_weight: float = Field(default=0.0, ge=0.0)
    selected_period_id: str
    selected_period_idx: int
    hpr_type: str
    max_multi_start: int
    search_seed: int = 0
    bb_minimiser: str
    simulation_backend: Literal["coolprop", "tespy"] = "coolprop"
    debug: bool = False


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


class HeatPumpTargetOutputs(BaseModel):
    """Normalized output contract for HPR targeting routines."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    utility_tot: float
    w_net: float | list | np.ndarray
    w_hpr: Optional[float | list | np.ndarray] = None
    w_he: Optional[float | list | np.ndarray] = None
    heat_recovery: Optional[float | list | np.ndarray] = None
    Q_ext: float
    hpr_operating_cost: Optional[Any] = None
    hpr_capital_cost: Optional[Any] = None
    hpr_annualized_capital_cost: Optional[Any] = None
    hpr_hot_utility_annualized_capital_cost: Optional[Any] = None
    hpr_refrigeration_annualized_capital_cost: Optional[Any] = None
    hpr_utility_annualized_capital_cost: Optional[Any] = None
    hpr_total_annualized_cost: Optional[Any] = None
    hpr_machine_capital_costs: Optional[tuple[float, ...]] = None
    hpr_machine_annualized_capital_costs: Optional[tuple[float, ...]] = None
    # Each machine without its process and air exchangers, installed ($):
    # compressors, motors and internal (cascade, IHX) exchangers.
    hpr_machine_internal_capital_costs: Optional[tuple[float, ...]] = None
    Q_amb_hot: float
    Q_amb_cold: float
    cop_h: Optional[float | list | np.ndarray] = None
    eta_he: Optional[float | list | np.ndarray] = None
    obj: float
    success: bool
    # The search stopped at its evaluation budget, so the design may be short
    # of the best one in the search space (review finding 27).
    search_budget_exhausted: bool = False
    hpr_hot_streams: StreamCollection
    hpr_cold_streams: StreamCollection
    amb_streams: StreamCollection
    T_cond: Optional[np.ndarray] = None
    T_evap: Optional[np.ndarray] = None
    Q_cond: Optional[np.ndarray] = None
    Q_evap: Optional[np.ndarray] = None
    Q_cond_he: Optional[np.ndarray] = None
    Q_evap_he: Optional[np.ndarray] = None
    dT_subcool: Optional[np.ndarray] = None
    dT_superheat: Optional[np.ndarray] = None
    T_comp_out: Optional[np.ndarray] = None
    dT_gc: Optional[np.ndarray] = None
    dT_comp: Optional[np.ndarray] = None
    Q_heat: Optional[np.ndarray] = None
    Q_cool: Optional[np.ndarray] = None
    model: Optional[Any] = None
    period_outputs: Optional[dict[str, Any]] = None
    weighted_output: Optional[Any] = None
    design_vector: Optional[np.ndarray] = None
    period_ids: Optional[List[str]] = None
    period_weights: Optional[List[float]] = None
    simulation_backend: Literal["coolprop", "tespy"] = "coolprop"
    target_simulation_record: HprTargetSimulationRecord | None = None
    effective_topology: HPREffectiveTopology | None = None
    alternatives: tuple[HPRAlternativeDesign, ...] = ()


class SimulatedHPRAnnualizedCostAccounting(BaseModel):
    """Unit-aware annualized cost accounting for simulated HPR candidates."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    hpr_operating_cost: Value
    hpr_capital_cost: Value
    hpr_annualized_capital_cost: Value
    hpr_hot_utility_annualized_capital_cost: Value
    hpr_refrigeration_annualized_capital_cost: Value
    hpr_utility_annualized_capital_cost: Value
    hpr_total_annualized_cost: Value
    feasibility_penalty: Value
    # Per machine, in $ and $/y, so multiperiod designs can size each machine
    # for its own peak period.
    hpr_machine_capital_costs: tuple[float, ...] = ()
    hpr_machine_annualized_capital_costs: tuple[float, ...] = ()


class HPRParsedState(BaseModel):
    """Internal parsed optimisation-state data across HPR backends."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    Q_amb_hot: float = 0.0
    Q_amb_cold: float = 0.0
    Q_amb_hot_direct: float = 0.0
    Q_amb_cold_direct: float = 0.0
    Q_amb_hot_residual: float = 0.0
    Q_amb_cold_residual: float = 0.0
    T_cond: np.ndarray | None = None
    T_evap: np.ndarray | None = None
    dT_subcool: np.ndarray | None = None
    dT_superheat: np.ndarray | None = None
    dT_ihx_gas_side: np.ndarray | None = None
    T_comp_out: np.ndarray | None = None
    dT_gc: np.ndarray | None = None
    dT_comp: np.ndarray | None = None
    Q_heat: np.ndarray | None = None
    Q_cool: np.ndarray | None = None
    Q_heat_base: float | None = None
    Q_cool_base: float | None = None
    x_heat_split: np.ndarray | None = None
    x_cool_split: np.ndarray | None = None
    Q_heat_available: np.ndarray | None = None
    Q_cool_available: np.ndarray | None = None
    x_mvr_source_split: float | None = None
    x_mvr_process_split: np.ndarray | None = None


class HPRThermoArtifacts(BaseModel):
    """Optional solved thermodynamic artefacts attached to a backend result."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    hpr_streams: StreamCollection | None = None
    model: Any = None
    debug_figure: Any = None


ZERO_USEFUL_DUTY_REASON = "Candidate delivers zero useful duty (no heat pump)."
INFEASIBLE_REFRIGERATION_REASON = (
    "Refrigeration candidate carries a feasibility penalty, such as unserved cooling."
)
AIR_ON_BOTH_SIDES_REASON = (
    "Candidate has ambient air on both sides of the machine: its evaporators "
    "draw on air and its condensers reject to air."
)
INFEASIBLE_HEAT_PUMP_REASON = (
    "Heat pump candidate carries a feasibility penalty, such as a stage outside "
    "its limits."
)
"""Final-evaluation failure reason for a design equivalent to no heat pump.

During the search a zero-duty design is valid: it carries no penalty and its
cost is the external utility that supplies the heat instead. It is never
returned as a final target.
"""


class HPRBackendResult(BaseModel):
    """Internal backend result before public schema validation."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    obj: float
    utility_tot: float
    w_net: float | list | np.ndarray
    Q_ext_heat: float
    Q_ext_cold: float
    hpr_operating_cost: Any = None
    hpr_capital_cost: Any = None
    hpr_annualized_capital_cost: Any = None
    hpr_total_annualized_cost: Any = None
    hpr_hot_utility_annualized_capital_cost: Any = None
    hpr_refrigeration_annualized_capital_cost: Any = None
    hpr_utility_annualized_capital_cost: Any = None
    hpr_machine_capital_costs: tuple[float, ...] | None = None
    hpr_machine_annualized_capital_costs: tuple[float, ...] | None = None
    # Each machine without its process and air exchangers, installed ($):
    # compressors, motors and internal (cascade, IHX) exchangers.
    hpr_machine_internal_capital_costs: tuple[float, ...] | None = None
    # Each machine's compressors and exchanger areas (``MachineComponents``),
    # in fixed places, so a shared design is sized component by component.
    hpr_machine_components: tuple[Any, ...] | None = None
    feasibility_penalty: float = 0.0
    Q_cooling_water: float = 0.0
    Q_refrigeration: float = 0.0
    Q_amb_hot: float
    Q_amb_cold: float
    # Heat the machine draws from air and rejects to air (kW): air is on
    # one side of a machine only, so a final design with any is no target.
    Q_air_to_air: float = 0.0
    # Duty a Carnot design carries past ``HPR_MAX_CARNOT_LIFT``, times each
    # stage's relative excess (kW): the search penalises it and a final
    # design with any is no target.
    carnot_lift_excess: float = 0.0
    success: bool = True
    search_budget_exhausted: bool = False
    w_hpr: float | list | np.ndarray | None = None
    w_he: float | list | np.ndarray | None = None
    heat_recovery: float | list | np.ndarray | None = None
    cop_h: float | list | np.ndarray | None = None
    eta_he: float | list | np.ndarray | None = None
    amb_streams: StreamCollection | None = None
    T_cond: np.ndarray | None = None
    T_evap: np.ndarray | None = None
    Q_cond: np.ndarray | None = None
    Q_evap: np.ndarray | None = None
    Q_cond_he: np.ndarray | None = None
    Q_evap_he: np.ndarray | None = None
    dT_subcool: np.ndarray | None = None
    dT_superheat: np.ndarray | None = None
    T_comp_out: np.ndarray | None = None
    dT_gc: np.ndarray | None = None
    dT_comp: np.ndarray | None = None
    Q_heat: np.ndarray | None = None
    Q_cool: np.ndarray | None = None
    failure_reason: str | None = None
    artifacts: HPRThermoArtifacts | None = None
    period_outputs: dict[str, Any] | None = None
    weighted_output: Any = None
    design_vector: np.ndarray | None = None
    period_ids: list[str] | None = None
    period_weights: list[float] | None = None
    simulation_backend: Literal["coolprop", "tespy"] = "coolprop"
    target_simulation_record: HprTargetSimulationRecord | None = None
    effective_topology: HPREffectiveTopology | None = None
    alternatives: tuple[HPRAlternativeDesign, ...] = ()

    @property
    def Q_ext(self) -> float:
        return float(self.Q_ext_heat + self.Q_ext_cold)

    @property
    def hpr_streams(self) -> StreamCollection | None:
        return None if self.artifacts is None else self.artifacts.hpr_streams

    @property
    def hpr_hot_streams(self) -> StreamCollection | None:
        if self.hpr_streams is None:
            return None
        return self.hpr_streams.get_hot_utility_streams()

    @property
    def hpr_cold_streams(self) -> StreamCollection | None:
        return (
            None
            if self.hpr_streams is None
            else self.hpr_streams.get_cold_utility_streams()
        )

    @property
    def model(self) -> Any:
        return None if self.artifacts is None else self.artifacts.model

    def with_updates(self, **kwargs) -> "HPRBackendResult":
        return self.model_copy(update=kwargs)

    def to_output_fields(self) -> dict[str, Any]:
        """Return detached caller-facing fields without live engine artifacts."""
        output_values = {
            "utility_tot": self.utility_tot,
            "w_net": self.w_net,
            "w_hpr": self.w_hpr,
            "w_he": self.w_he,
            "heat_recovery": self.heat_recovery,
            "Q_ext": self.Q_ext,
            "hpr_operating_cost": self.hpr_operating_cost,
            "hpr_capital_cost": self.hpr_capital_cost,
            "hpr_annualized_capital_cost": self.hpr_annualized_capital_cost,
            "hpr_hot_utility_annualized_capital_cost": (
                self.hpr_hot_utility_annualized_capital_cost
            ),
            "hpr_refrigeration_annualized_capital_cost": (
                self.hpr_refrigeration_annualized_capital_cost
            ),
            "hpr_utility_annualized_capital_cost": (
                self.hpr_utility_annualized_capital_cost
            ),
            "hpr_total_annualized_cost": self.hpr_total_annualized_cost,
            "hpr_machine_capital_costs": self.hpr_machine_capital_costs,
            "hpr_machine_annualized_capital_costs": (
                self.hpr_machine_annualized_capital_costs
            ),
            "hpr_machine_internal_capital_costs": (
                self.hpr_machine_internal_capital_costs
            ),
            "Q_amb_hot": self.Q_amb_hot,
            "Q_amb_cold": self.Q_amb_cold,
            "cop_h": self.cop_h,
            "eta_he": self.eta_he,
            "obj": self.obj,
            "success": self.success,
            "search_budget_exhausted": self.search_budget_exhausted,
            "hpr_hot_streams": self.hpr_hot_streams,
            "hpr_cold_streams": self.hpr_cold_streams,
            "amb_streams": self.amb_streams,
            "T_cond": self.T_cond,
            "T_evap": self.T_evap,
            "Q_cond": self.Q_cond,
            "Q_evap": self.Q_evap,
            "Q_cond_he": self.Q_cond_he,
            "Q_evap_he": self.Q_evap_he,
            "dT_subcool": self.dT_subcool,
            "dT_superheat": self.dT_superheat,
            "T_comp_out": self.T_comp_out,
            "dT_gc": self.dT_gc,
            "dT_comp": self.dT_comp,
            "Q_heat": self.Q_heat,
            "Q_cool": self.Q_cool,
            "period_outputs": _detach_hpr_output_value(self.period_outputs),
            "weighted_output": _detach_hpr_output_value(self.weighted_output),
            "design_vector": self.design_vector,
            "period_ids": self.period_ids,
            "period_weights": self.period_weights,
            "simulation_backend": self.simulation_backend,
            "target_simulation_record": self.target_simulation_record,
            "effective_topology": self.effective_topology,
            "alternatives": self.alternatives,
        }
        return {key: value for key, value in output_values.items() if value is not None}

    @classmethod
    def failure(
        cls,
        *,
        reason: str | None = None,
        Q_amb_hot: float = 0.0,
        Q_amb_cold: float = 0.0,
    ) -> "HPRBackendResult":
        return cls(
            obj=float(np.inf),
            utility_tot=float(np.inf),
            w_net=0.0,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=Q_amb_hot,
            Q_amb_cold=Q_amb_cold,
            success=False,
            failure_reason=reason,
        )


def _detach_hpr_output_value(value: Any) -> Any:
    """Recursively remove internal HPR engine artifacts from nested outputs."""
    if isinstance(value, HPRBackendResult):
        return value.to_output_fields()
    if isinstance(value, HeatPumpTargetOutputs):
        fields = value.model_dump(mode="python", exclude={"model"})
        return _detach_hpr_output_value(fields)
    if isinstance(value, HPRThermoArtifacts):
        raise TypeError("HPR thermodynamic artifacts cannot enter public output.")
    if isinstance(value, dict):
        return {
            key: _detach_hpr_output_value(item)
            for key, item in value.items()
            if key not in {"artifacts", "debug_figure", "model"}
        }
    if isinstance(value, list):
        return [_detach_hpr_output_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_detach_hpr_output_value(item) for item in value)
    return value


# -- Gateway request: target.heat_pump_and_refrigeration ---------------------


class _RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)


class HprLoad(_RequestModel):
    """The heat pump or refrigeration load: exactly one form.

    ``fraction`` of the target load, a ``duty`` in kW, or ``period_loads`` in kW
    by period id.
    """

    fraction: float | None = None
    duty: float | None = None
    period_loads: dict[str, float] | None = None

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
    iterations and evaluations."""

    # 0 runs the first start only, as HPR_MAX_MULTISTART does.
    restarts: int | None = Field(default=None, strict=True, ge=0)
    iterations: int | None = Field(default=None, strict=True, ge=1)
    evaluations: int | None = Field(default=None, strict=True, ge=1)


_Efficiency = Field(default=None, gt=0.0, le=1.0)
# 0 means no expander recovery, as HPR_ETA_EXP allows.
_ExpanderEfficiency = Field(default=None, ge=0.0, le=1.0)


class CarnotCycleOptions(_RequestModel):
    """Carnot cycle options: second-law efficiencies."""

    cycle: Literal["carnot"] = "carnot"
    compressor_efficiency: float | None = _Efficiency
    expander_efficiency: float | None = _ExpanderEfficiency


class VapourCompressionCycleOptions(_RequestModel):
    """Vapour compression options.

    ``refrigerants`` is a list of fluids or a refrigerant screen result
    (one run per proposed fluid set). ``compressor_model`` may be a compressor
    efficiency function in a call; such a function is not stored.
    """

    cycle: Literal["vapour_compression"] = "vapour_compression"
    compressor_efficiency: float | None = _Efficiency
    expander_efficiency: float | None = _ExpanderEfficiency
    refrigerants: Any = None
    initialize_from_carnot: bool | None = None
    sort_refrigerants: bool | None = None
    allow_integrated_expander: bool | None = None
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
    "ZERO_USEFUL_DUTY_REASON",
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
    "HPRPeriodCase",
    "HPRSearchBudget",
    "HPRSimulationLoopRecord",
    "HPRSimulationStageRecord",
    "HPRTargetingError",
    "HPRTopologyIdentifier",
    "HprTargetSimulationRecord",
    "HeatPumpTargetInputs",
    "HeatPumpTargetOutputs",
    "MultiPeriodHPRTargetInputs",
    "SimulatedHPRAnnualizedCostAccounting",
    "HPRParsedState",
    "HPRThermoArtifacts",
    "HPRBackendResult",
]


HeatPumpTargetInputs.model_rebuild()
HPRPeriodCase.model_rebuild()
MultiPeriodHPRTargetInputs.model_rebuild()
HeatPumpTargetOutputs.model_rebuild()
SimulatedHPRAnnualizedCostAccounting.model_rebuild()
HPRParsedState.model_rebuild()
HPRThermoArtifacts.model_rebuild()
HPRBackendResult.model_rebuild()
