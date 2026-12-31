"""Schemas for serialized summaries and report-facing data."""

from __future__ import annotations

from typing import Any, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..domain.analysis import AnalysisProvenance
from .domain_types import ReportStreamCollection, ReportValue, report_value
from .hpr import HprTargetSimulationRecord
from .report_metrics import report_field
from .turbine import TurbineSolveResult
from .workspace import ValidationReport

# Report results are mutable, but a value assigned to a field is validated
# (and coerced) as on construction.
_REPORT_RESULT_CONFIG = ConfigDict(validate_assignment=True)


class HeatUtility(BaseModel):
    """Report-friendly representation of a utility contribution."""

    model_config = _REPORT_RESULT_CONFIG

    name: str
    heat_flow: ReportValue

    @field_validator("heat_flow", mode="before")
    @classmethod
    def _coerce_heat_flow(cls, value):
        # Its display unit is the utility heat flow metric's.
        return report_value(value, metric_name="utility_heat_flow")


class PinchTemp(BaseModel):
    """Hot and cold pinch temperatures attached to a targeting record."""

    model_config = _REPORT_RESULT_CONFIG

    cold_temp: ReportValue | None = None
    hot_temp: ReportValue | None = None


class TargetResults(BaseModel):
    """Summary metrics for a single zone/target returned by the analysis."""

    model_config = _REPORT_RESULT_CONFIG

    scope: str = report_field("scope", "consensus", representation="structured")
    provenance: AnalysisProvenance | None = report_field(
        "provenance", "exclude", None, representation="structured"
    )
    zone_type: str = report_field("zone_type", "consensus", representation="structured")
    integration_type: str = report_field(
        "integration_type", "consensus", representation="structured"
    )
    target_method: str = report_field(
        "target_method", "consensus", representation="structured"
    )
    period_idx: Optional[int] = report_field(
        "period_idx", "exclude", None, representation="structured"
    )
    period_id: Optional[str] = report_field(
        "period_id", "derived", None, representation="structured"
    )
    degree_of_integration: ReportValue | None = report_field(
        "degree_of_integration", "derived", None, representation="quantity"
    )
    Qh: ReportValue = report_field("Qh", "weighted_mean", representation="quantity")
    Qc: ReportValue = report_field("Qc", "weighted_mean", representation="quantity")
    Qr: ReportValue = report_field("Qr", "weighted_mean", representation="quantity")
    # The heat recovery possible at zero dt_min: the degree of integration's
    # denominator, so a year's degree is weighted recovery over weighted limit.
    heat_recovery_limit: ReportValue | None = report_field(
        "heat_recovery_limit", "weighted_mean", None, representation="quantity"
    )
    utility_cost: ReportValue | None = report_field(
        "utility_cost", "weighted_mean", None, representation="quantity"
    )
    # The CO2 its utilities emit over the operating year, t/y.
    utility_emissions: ReportValue | None = report_field(
        "utility_emissions", "weighted_mean", None, representation="quantity"
    )
    row_type: Optional[str] = report_field(
        "row_type", "consensus", None, representation="structured"
    )
    # Why a target that was asked for a machine or a turbine has none; the year's
    # only where no period has one.
    no_machine_reason: Optional[str] = report_field(
        "no_machine_reason", "derived", None, representation="structured"
    )
    # The periods that a weighted average leaves out, as a sentence: the target
    # had no answer there.
    periods_left_out: Optional[str] = report_field(
        "periods_left_out", "exclude", None, representation="structured"
    )
    hot_utilities: List[HeatUtility] = report_field(
        "hot_utilities", "derived", default_factory=list, representation="structured"
    )
    cold_utilities: List[HeatUtility] = report_field(
        "cold_utilities", "derived", default_factory=list, representation="structured"
    )
    pinch_temp: PinchTemp = report_field(
        "pinch_temp", "derived", representation="structured"
    )
    work_target: ReportValue | None = report_field(
        "work_target", "weighted_mean", None, representation="quantity"
    )
    process_component_work_target: ReportValue | None = report_field(
        "process_component_work_target",
        "weighted_mean",
        None,
        representation="quantity",
    )
    turbine_efficiency_target: ReportValue | None = report_field(
        "turbine_efficiency_target", "derived", None, representation="quantity"
    )
    turbine_converged: Optional[bool] = report_field(
        "turbine_converged", "derived", None, representation="structured"
    )
    turbine_diagnostics: List[str] = report_field(
        "turbine_diagnostics",
        "derived",
        default_factory=list,
        representation="structured",
    )
    turbine_result: TurbineSolveResult | None = report_field(
        "turbine_result", "exclude", None, representation="structured"
    )
    # A turbine's value ($/y, positive when it earns) and CO2 change (t/y,
    # negative when it saves CO2) against no turbine; across periods each
    # is summed over the year at the period weights.
    power_value_change: ReportValue | None = report_field(
        "power_value_change", "weighted_mean", None, representation="quantity"
    )
    power_emissions_change: ReportValue | None = report_field(
        "power_emissions_change", "weighted_mean", None, representation="quantity"
    )
    area: ReportValue | None = report_field(
        "area", "maximum", None, representation="quantity"
    )
    num_units: Optional[float] = report_field(
        "num_units", "maximum", None, representation="scalar"
    )
    capital_cost: ReportValue | None = report_field(
        "capital_cost", "maximum", None, representation="quantity"
    )
    # Equipment is installed for the peak period, so the year carries the
    # largest annualised capital; total cost is that plus the period-weighted
    # annual utility cost.
    annualized_capital_cost: ReportValue | None = report_field(
        "annualized_capital_cost", "maximum", None, representation="quantity"
    )
    total_cost: ReportValue | None = report_field(
        "total_cost", "derived", None, representation="quantity"
    )
    exergy_sources: ReportValue | None = report_field(
        "exergy_sources", "weighted_mean", None, representation="quantity"
    )
    exergy_sinks: ReportValue | None = report_field(
        "exergy_sinks", "weighted_mean", None, representation="quantity"
    )
    # Exergy released by the hot Balanced Composite Curve: the ETE denominator.
    exergy_released: ReportValue | None = report_field(
        "exergy_released", "weighted_mean", None, representation="quantity"
    )
    ETE: ReportValue | None = report_field(
        "ETE", "derived", None, representation="quantity"
    )
    exergy_req_min: ReportValue | None = report_field(
        "exergy_req_min", "weighted_mean", None, representation="quantity"
    )
    exergy_des_min: ReportValue | None = report_field(
        "exergy_des_min", "weighted_mean", None, representation="quantity"
    )
    hpr_cycle: Optional[str] = report_field(
        "hpr_cycle", "consensus", None, representation="structured"
    )
    hpr_simulation_backend: Literal["coolprop", "tespy"] | None = report_field(
        "hpr_simulation_backend", "consensus", None, representation="structured"
    )
    hpr_target_simulation_record: HprTargetSimulationRecord | None = report_field(
        "hpr_target_simulation_record", "exclude", None, representation="structured"
    )
    hpr_utility_total: ReportValue | None = report_field(
        "hpr_utility_total", "weighted_mean", None, representation="quantity"
    )
    hpr_work: ReportValue | None = report_field(
        "hpr_work", "weighted_mean", None, representation="quantity"
    )
    hpr_external_utility: ReportValue | None = report_field(
        "hpr_external_utility", "weighted_mean", None, representation="quantity"
    )
    hpr_ambient_hot: ReportValue | None = report_field(
        "hpr_ambient_hot", "weighted_mean", None, representation="quantity"
    )
    hpr_ambient_cold: ReportValue | None = report_field(
        "hpr_ambient_cold", "weighted_mean", None, representation="quantity"
    )
    # The HPR service load selected from the available load, and the cycle
    # duty achieved for it.
    hpr_selected_load: ReportValue | None = report_field(
        "hpr_selected_load", "weighted_mean", None, representation="quantity"
    )
    hpr_achieved_load: ReportValue | None = report_field(
        "hpr_achieved_load", "weighted_mean", None, representation="quantity"
    )
    # The optimiser's objective; for a shared design, its weighted objective.
    hpr_objective: Optional[float] = report_field(
        "hpr_objective", "consensus", None, representation="scalar"
    )
    # The objective that ranked the design (HPR_OBJECTIVE, "auto" resolved)
    # and the unit of ``hpr_objective``.
    hpr_objective_name: Optional[str] = report_field(
        "hpr_objective_name", "consensus", None, representation="structured"
    )
    hpr_objective_unit: Optional[str] = report_field(
        "hpr_objective_unit", "consensus", None, representation="structured"
    )
    # One shared multi-period design: its decision vector, the periods it
    # covers with their weights, whether each period's evaluation succeeded,
    # and the weighted objective over the periods.
    hpr_design_vector: tuple[float, ...] | None = report_field(
        "hpr_design_vector", "consensus", None, representation="structured"
    )
    hpr_period_ids: tuple[str, ...] | None = report_field(
        "hpr_period_ids", "consensus", None, representation="structured"
    )
    hpr_period_weights: tuple[float, ...] | None = report_field(
        "hpr_period_weights", "consensus", None, representation="structured"
    )
    hpr_period_success: dict[str, bool] | None = report_field(
        "hpr_period_success", "consensus", None, representation="structured"
    )
    hpr_weighted_objective: Optional[float] = report_field(
        "hpr_weighted_objective", "consensus", None, representation="scalar"
    )
    hpr_cop: ReportValue | None = report_field(
        "hpr_cop", "derived", None, representation="quantity"
    )
    hpr_eta_he: ReportValue | None = report_field(
        "hpr_eta_he", "derived", None, representation="quantity"
    )
    hpr_operating_cost: ReportValue | None = report_field(
        "hpr_operating_cost", "weighted_mean", None, representation="quantity"
    )
    hpr_capital_cost: ReportValue | None = report_field(
        "hpr_capital_cost", "maximum", None, representation="quantity"
    )
    hpr_annualized_capital_cost: ReportValue | None = report_field(
        "hpr_annualized_capital_cost", "maximum", None, representation="quantity"
    )
    hpr_hot_utility_annualized_capital_cost: ReportValue | None = report_field(
        "hpr_hot_utility_annualized_capital_cost",
        "maximum",
        None,
        representation="quantity",
    )
    hpr_refrigeration_annualized_capital_cost: ReportValue | None = report_field(
        "hpr_refrigeration_annualized_capital_cost",
        "maximum",
        None,
        representation="quantity",
    )
    # Derived across periods: the sum of each utility's own peak capital.
    hpr_utility_annualized_capital_cost: ReportValue | None = report_field(
        "hpr_utility_annualized_capital_cost",
        "derived",
        None,
        representation="quantity",
    )
    hpr_total_annualized_cost: ReportValue | None = report_field(
        "hpr_total_annualized_cost", "derived", None, representation="structured"
    )
    # CO2 from the heat pump's electricity and the utilities it leaves, t/y.
    hpr_emissions: ReportValue | None = report_field(
        "hpr_emissions", "weighted_mean", None, representation="quantity"
    )
    # Installed and annualized capital of each heat-pump machine, in $ and $/y.
    # Across periods each machine takes its own peak, and the HPR capital
    # fields become the sum of those peaks.
    hpr_machine_capital_costs: tuple[float, ...] | None = report_field(
        "hpr_machine_capital_costs", "derived", None, representation="structured"
    )
    hpr_machine_annualized_capital_costs: tuple[float, ...] | None = report_field(
        "hpr_machine_annualized_capital_costs",
        "derived",
        None,
        representation="structured",
    )
    # Across periods: True only when every period that ran succeeded.
    hpr_success: Optional[bool] = report_field(
        "hpr_success", "derived", None, representation="structured"
    )
    # True when every period comes from one shared multi-period design, so the
    # same machine index is the same installed unit in every period.
    hpr_shared_design: Optional[bool] = report_field(
        "hpr_shared_design", "consensus", None, representation="structured"
    )
    hpr_hot_streams: Optional[ReportStreamCollection] = report_field(
        "hpr_hot_streams", "consensus", None, representation="structured"
    )
    hpr_cold_streams: Optional[ReportStreamCollection] = report_field(
        "hpr_cold_streams", "consensus", None, representation="structured"
    )
    orc_model: Optional[str] = report_field(
        "orc_model", "consensus", None, representation="structured"
    )
    orc_fluid: Optional[str] = report_field(
        "orc_fluid", "consensus", None, representation="structured"
    )
    orc_net_power: ReportValue | None = report_field(
        "orc_net_power", "weighted_mean", None, representation="quantity"
    )
    orc_heat_in: ReportValue | None = report_field(
        "orc_heat_in", "weighted_mean", None, representation="quantity"
    )
    orc_condenser_duty: ReportValue | None = report_field(
        "orc_condenser_duty", "weighted_mean", None, representation="quantity"
    )
    # Across periods: total net power over total heat taken in.
    orc_thermal_efficiency: ReportValue | None = report_field(
        "orc_thermal_efficiency", "derived", None, representation="quantity"
    )
    orc_capital_cost: ReportValue | None = report_field(
        "orc_capital_cost", "maximum", None, representation="quantity"
    )
    orc_annualized_capital_cost: ReportValue | None = report_field(
        "orc_annualized_capital_cost", "maximum", None, representation="quantity"
    )
    orc_power_value: ReportValue | None = report_field(
        "orc_power_value", "weighted_mean", None, representation="quantity"
    )
    orc_cooling_cost_change: ReportValue | None = report_field(
        "orc_cooling_cost_change", "weighted_mean", None, representation="quantity"
    )
    # Across periods: peak annualised capital, less mean power value, plus
    # mean cooling cost change.
    orc_total_annualized_cost_change: ReportValue | None = report_field(
        "orc_total_annualized_cost_change",
        "derived",
        None,
        representation="quantity",
    )
    # The CO2 change against no ORC, t/y (negative when it saves CO2).
    orc_emissions_change: ReportValue | None = report_field(
        "orc_emissions_change", "weighted_mean", None, representation="quantity"
    )
    # Per-unit design values, hottest unit first; each period has its own.
    orc_evaporating_temperatures: tuple[float, ...] | None = report_field(
        "orc_evaporating_temperatures", "exclude", None, representation="structured"
    )
    orc_condensing_temperature: Optional[float] = report_field(
        "orc_condensing_temperature", "consensus", None, representation="scalar"
    )
    orc_stage_net_power: tuple[float, ...] | None = report_field(
        "orc_stage_net_power", "exclude", None, representation="structured"
    )


class ReportMetric(BaseModel):
    """One numeric report metric resolved for a target and optional state."""

    scope: str
    zone_type: str
    integration_type: str
    target_method: str
    metric: str
    label: str
    value: Any = None
    unit: Optional[str] = None
    period_id: Optional[str] = None


class GraphAvailability(BaseModel):
    """One graph available from a solved report data."""

    graph_id: str
    graph_set_id: str
    target_name: str
    zone_name: Optional[str] = None
    zone_address: Optional[str] = None
    target_type: Optional[str] = None
    graph_type: Optional[str] = None
    graph_name: str
    index: int


class ProblemReport(BaseModel):
    """Typed report data for script, notebook, and export workflows."""

    project_name: str
    solved: bool
    validation: ValidationReport
    targets: List[TargetResults] = Field(default_factory=list)
    metrics: List[ReportMetric] = Field(default_factory=list)
    graph_catalog: List[GraphAvailability] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


__all__ = [
    "GraphAvailability",
    "HeatUtility",
    "ProblemReport",
    "ReportMetric",
    "TargetResults",
    "PinchTemp",
]


TargetResults.model_rebuild()
