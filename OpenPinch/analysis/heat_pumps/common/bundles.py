"""Bundles the heat pump and refrigeration solvers pass between their stages.

Internal to ``analysis.heat_pumps``: inputs a target is solved from, the
parsed state and thermodynamic artifacts of one evaluation, and the backend
and output records of a solve. They hold numpy arrays, stream collections and
callables, so they have no JSON form and are not public contracts; the
public HPR records live in ``OpenPinch.contracts.hpr``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, List, Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ....contracts.hpr import (
    HPRAlternativeDesign,
    HPREffectiveTopology,
    HPRSearchBudget,
    HprTargetSimulationRecord,
)
from ....domain.stream_collection import StreamCollection
from ....domain.value import Value
from .bill import CaseBill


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
    # Every listed fluid: ``refrigerant_ls`` becomes one per stage before a
    # search, and a stage may take any listed fluid that can work there.
    refrigerant_candidates: List[str] | None = None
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
    # Refrigeration: serve the whole target, also what water or air could take.
    enforce_cooling_duty: bool = False
    # Refrigeration: serve all the cooling that neither air nor water can take,
    # under any objective (``operating_inputs`` sets it for payback, which asks
    # it of a design, as "least_work" does).
    enforce_cold_cooling: bool = False
    # Heat pumps that must serve their whole target (enforce_heating_duty):
    # the hot utility the untargeted heating needs on its own.
    enforce_heating_duty: bool = False
    heating_allowance: float | None = None
    # What ranks the designs (HPR_OBJECTIVE): "auto" is the cycle family's own.
    objective: str = "auto"
    # The most installed capital the heat pump may have, in $ (None: no limit).
    capital_budget: float | None = None
    # Emission factors (kg CO2/kWh): the hot utility the target draws, and
    # the electricity, cooling water and default refrigeration it uses.
    heat_emission_factor: float = 0.0
    ele_emission_factor: float = 0.0
    cooling_water_emission_factor: float = 0.0
    refrigeration_emission_factor: float = 0.0
    # The case's own utilities, which bill what each design leaves; None where a
    # profile has none, and the price ratios then do.
    bill: CaseBill | None = None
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
    # The cheapest machine a search with fewer levels found: a start of a
    # cascade Carnot search.
    fewer_levels: HPRBackendResult | None = None
    # A shared machine's outer size search: resized machines tried after the
    # peak one (0 keeps the peak machine).
    size_search_evaluations: int = 0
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
    # An MVR stage's own minimum lift (K, HPR_MIN_MVR_STAGE_LIFT).
    min_mvr_stage_lift: float = 0.0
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
    # machine runs there, but they still count in the weighted operation. What
    # they pay for utilities is added once the machine is chosen.
    idle_period_weight: float = Field(default=0.0, ge=0.0)
    selected_period_id: str
    selected_period_idx: int
    hpr_type: str
    max_multi_start: int
    search_seed: int = 0
    bb_minimiser: str
    simulation_backend: Literal["coolprop", "tespy"] = "coolprop"
    debug: bool = False


def fixes_heating_load(args: Any) -> bool:
    """Whether a heat pump must serve its whole targeted heating:
    ``HPR_ENFORCE_HEATING_DUTY``, or an objective that fixes the load
    ("least_work" and "payback", decided 2026-12-14)."""
    return bool(getattr(args, "enforce_heating_duty", False)) or (
        getattr(args, "objective", "auto") in ("least_work", "payback")
    )


def fixes_cold_cooling(args: Any) -> bool:
    """Whether a refrigerator must serve all the cooling that neither air nor
    cooling water can take: under an objective that compares designs of one
    service, or in the operation of a machine designed under one."""
    return bool(getattr(args, "enforce_cold_cooling", False)) or (
        getattr(args, "objective", "auto") in ("least_work", "payback")
    )


def operating_inputs(args: HeatPumpTargetInputs) -> HeatPumpTargetInputs:
    """A period's inputs to operate an installed machine on, and to judge that
    operation on. Under payback the capital is sunk in operation: a period runs
    on its costs, its load still fixed (a refrigerator's: the cooling only it
    can serve), and the year is judged on its summed saving. Its own payback
    failed a period that saves nothing alone (Codex review of #765)."""
    if getattr(args, "objective", "auto") != "payback":
        return args
    return args.model_copy(
        update={
            "objective": "total_annualised_cost",
            "enforce_heating_duty": True,
            "enforce_cold_cooling": True,
        }
    )


def electricity_basis(args: Any) -> tuple[float, float]:
    """The price ($/MWh) that one unit of a per-kW objective and of the price
    ratios stands for, and electricity's own in those units: its price and 1,
    or 1 $/MWh and 0 where it is free."""
    price = max(float(getattr(args, "ele_price", 1.0)), 0.0)
    return (price, 1.0) if price > 0.0 else (1.0, 0.0)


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
    # The CO2 the design's utilities emit (t/y).
    hpr_emissions: Optional[Any] = None
    hpr_machine_capital_costs: Optional[tuple[float, ...]] = None
    hpr_machine_annualized_capital_costs: Optional[tuple[float, ...]] = None
    # Each machine without its process and air exchangers, installed ($):
    # compressors, motors and internal (cascade, IHX) exchangers.
    hpr_machine_internal_capital_costs: Optional[tuple[float, ...]] = None
    Q_amb_hot: float
    Q_amb_cold: float
    # The part of Q_amb_cold the machine's condensers reject to air; the
    # rest is process heat cooled to air beside it (rows 10.7 and 10.9).
    Q_amb_cold_condenser: float = 0.0
    # The heat the condensers reject to the case's cooling water.
    Q_water_condenser: float = 0.0
    cop_h: Optional[float | list | np.ndarray] = None
    eta_he: Optional[float | list | np.ndarray] = None
    obj: float
    # The objective that ranked the design (HPR_OBJECTIVE, "auto" resolved)
    # and the unit of ``obj``.
    objective: Optional[str] = None
    objective_unit: Optional[str] = None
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
    # The vapour compression stages' internal heat exchanger gas-side
    # rise and fluids, so the design can be solved again (row 10.10).
    dT_ihx_gas_side: Optional[np.ndarray] = None
    refrigerants: tuple[str, ...] | None = None
    # A VC+MVR machine's share of the vapour compression condenser heat that
    # feeds the MVR stages, and each MVR stage's share to the process.
    mvr_source_split: float | None = None
    mvr_process_split: Optional[np.ndarray] = None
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
    # The load (kW) asked for: one period's, or that of each period with one.
    asked_loads: Optional[List[float]] = None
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
    # The fluid each vapour compression stage ran on, once solved.
    refrigerants: tuple[str, ...] | None = None


class HPRThermoArtifacts(BaseModel):
    """Optional solved thermodynamic artefacts attached to a backend result."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    hpr_streams: StreamCollection | None = None
    model: Any = None
    debug_figure: Any = None


# Years: a design that never pays back only for its penalty is ranked from here
# up, by how far the penalty is above its saving, and is no target.
LONGEST_PAYBACK = 1e3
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
    # The CO2 the design's utilities emit, t/y (electricity, the hot utility
    # left, cooling water and default refrigeration).
    hpr_emissions: Any = None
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
    # The part of Q_amb_cold the machine's condensers reject to air; the
    # rest is process heat cooled to air beside it (rows 10.7 and 10.9).
    Q_amb_cold_condenser: float = 0.0
    # The heat the condensers reject to the case's cooling water.
    Q_water_condenser: float = 0.0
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
    # The vapour compression stages' internal heat exchanger gas-side
    # rise and fluids, so the design can be solved again (row 10.10).
    dT_ihx_gas_side: np.ndarray | None = None
    refrigerants: tuple[str, ...] | None = None
    # A VC+MVR machine's share of the vapour compression condenser heat that
    # feeds the MVR stages, and each MVR stage's share to the process.
    mvr_source_split: float | None = None
    mvr_process_split: np.ndarray | None = None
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
            "hpr_emissions": self.hpr_emissions,
            "hpr_machine_capital_costs": self.hpr_machine_capital_costs,
            "hpr_machine_annualized_capital_costs": (
                self.hpr_machine_annualized_capital_costs
            ),
            "hpr_machine_internal_capital_costs": (
                self.hpr_machine_internal_capital_costs
            ),
            "Q_amb_hot": self.Q_amb_hot,
            "Q_amb_cold": self.Q_amb_cold,
            "Q_amb_cold_condenser": self.Q_amb_cold_condenser,
            "Q_water_condenser": self.Q_water_condenser,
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
            "dT_ihx_gas_side": self.dT_ihx_gas_side,
            "refrigerants": self.refrigerants,
            "mvr_source_split": self.mvr_source_split,
            "mvr_process_split": self.mvr_process_split,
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


__all__ = [
    "HeatPumpTargetInputs",
    "electricity_basis",
    "HPRPeriodCase",
    "MultiPeriodHPRTargetInputs",
    "HeatPumpTargetOutputs",
    "SimulatedHPRAnnualizedCostAccounting",
    "HPRParsedState",
    "HPRThermoArtifacts",
    "HPRBackendResult",
    "LONGEST_PAYBACK",
    "ZERO_USEFUL_DUTY_REASON",
    "INFEASIBLE_REFRIGERATION_REASON",
    "AIR_ON_BOTH_SIDES_REASON",
    "INFEASIBLE_HEAT_PUMP_REASON",
]


HeatPumpTargetInputs.model_rebuild()
HPRPeriodCase.model_rebuild()
MultiPeriodHPRTargetInputs.model_rebuild()
HeatPumpTargetOutputs.model_rebuild()
SimulatedHPRAnnualizedCostAccounting.model_rebuild()
HPRParsedState.model_rebuild()
HPRThermoArtifacts.model_rebuild()
HPRBackendResult.model_rebuild()
