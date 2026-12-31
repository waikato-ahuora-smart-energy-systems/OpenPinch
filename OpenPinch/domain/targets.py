"""Runtime target schemas used by OpenPinch analysis services."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, ClassVar, Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from .analysis import AnalysisProvenance
from .configuration import Configuration
from .configuration_fields import STEAM_PRICE_OPTION_KEYS
from .emission_accounting import accounted_emission_factor
from .enums import GraphType, IntegrationType, TargetMethod, TargetType, ZoneType
from .hpr import HPRLoadSummary, HPRResidualData
from .problem_table import ProblemTable
from .stream_collection import StreamCollection
from .value import Value


def _period_value(values, idx: int) -> float:
    """One period's value of a scalar or a value per period."""
    values = np.atleast_1d(np.asarray(values, float))
    return float(values[min(idx, values.size - 1)])


def _normalise_target_name(
    *,
    zone_name: Optional[str],
    target_type: Optional[str],
    name: Optional[str],
) -> str:
    if not target_type:
        raise ValueError("type is required.")
    if zone_name == "":
        raise ValueError("zone_name is required.")
    if not name and not zone_name:
        raise ValueError("zone_name or name is required.")
    if name:
        return str(name)
    suffix = f"/{target_type}"
    assert zone_name is not None
    return zone_name if str(zone_name).endswith(suffix) else f"{zone_name}{suffix}"


_JSON_ROUTE = (
    "A target is not JSON: it holds problem tables, stream collections, the "
    "configuration and solver details. Its JSON form is problem.results "
    "(problem.results.model_dump(mode='json'), or the results JSON export)."
)


# The settings only a machine, a turbine or a network reads, not its base.
_OWN_SETTINGS = ("HPR_", "ORC_", "POWER_", "HENS_")
# The figures of a base that the results on it are worked out from.
_BASE_VALUES = (
    "hot_utility_target",
    "cold_utility_target",
    "heat_recovery_target",
    "hot_pinch",
    "cold_pinch",
)


# What the exergy call writes on the base it stands on, besides its curves.
_EXERGY_VALUES = (
    "exergy_sinks",
    "exergy_sources",
    "exergy_released",
    "exergy_des_min",
    "exergy_req_min",
    "ETE",
)


def base_settings(config: Configuration) -> dict[str, Any]:
    """The settings a base target and what stands on it share, prices among
    them: all but those only a machine, a turbine or a network reads. In a case
    with a turbine the ones that price its steam are shared too."""
    shared = {"POWER_ELE_PRICE"}
    if config.power.turbine_work_enabled:
        shared |= STEAM_PRICE_OPTION_KEYS
    return {
        key: value
        for key, value in config._values.items()
        if key in shared or not key.startswith(_OWN_SETTINGS)
    }


class BaseTargetModel(BaseModel):
    """Shared metadata for all solved target objects."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        arbitrary_types_allowed=True,
    )

    target_types: ClassVar[tuple[str, ...]] = ()
    integration_route: ClassVar[str | None] = None
    analysis_method: ClassVar[str | None] = None
    prerequisite_target_types: ClassVar[tuple[str, ...]] = ()

    def prerequisite_types(self) -> tuple[str, ...]:
        return self.prerequisite_target_types

    @classmethod
    def _classification(cls, data):
        if cls.integration_route is not None and cls.analysis_method is not None:
            return cls.integration_route, cls.analysis_method
        family = _TARGET_FAMILIES.get(str(data.get("type", "")))
        if family is None:
            raise ValueError(
                f"No reporting classification for target type {data.get('type')!r}."
            )
        return family._classification(data)

    zone_name: Optional[str] = Field(default=None, exclude=True, repr=False)
    provenance: AnalysisProvenance | None = None
    scope: str
    zone_type: str = ZoneType.P.value
    integration_type: str
    target_method: str
    period_id: Optional[str] = None
    period_idx: Optional[int] = Field(default=None, exclude=True, repr=False)
    name: str
    type: str
    parent_zone: Any = None
    config: Configuration = Field(default_factory=Configuration)
    active: bool = True
    reportable: bool = Field(default=True, exclude=True, repr=False)
    # The target that a turbine was put on, for a cogeneration result, which
    # bills its steam at the turbine's inlet (``without_turbine``).
    _before_turbine: Any = PrivateAttr(default=None)

    def provenance_settings(self) -> dict[str, Any]:
        """Effective calculation settings, including family-owned runtime choices."""
        return dict(self.config._values)

    def is_same_base(self, other: "BaseTargetModel") -> bool:
        """Whether a result that stands on ``other`` also stands on this
        target: the same type and period, solved with the same settings
        (prices among them) to the same values.

        What the results on a base read for themselves is left out: a
        machine's own settings, and the area, work and exergy figures that a
        later call adds to the base. So is the process components' electricity,
        which a run charges once its targets are on their zones: a new target
        is compared before that, with a stored one that holds it.
        """
        return (
            (self.type, self.period_idx) == (other.type, other.period_idx)
            and base_settings(self.config) == base_settings(other.config)
            and getattr(self, "pt", None) == getattr(other, "pt", None)
            and all(
                np.array_equal(getattr(self, name, None), getattr(other, name, None))
                for name in _BASE_VALUES
            )
            and np.allclose(
                self._cost_and_emissions_without_components(),
                other._cost_and_emissions_without_components(),
                rtol=1e-9,
                atol=1e-9,
            )
        )

    def keep_exergy_of(self, other: "BaseTargetModel") -> None:
        """Take over the exergy figures and curves of ``other``, the same
        base: exergy is written on a base, not beside it."""
        if getattr(other, "ETE", None) is None or self.ETE is not None:
            return
        for name in _EXERGY_VALUES:
            setattr(self, name, getattr(other, name))
        for curve in (GraphType.GCC_X.value, GraphType.NLP_X.value):
            self.graphs[curve] = other.graphs[curve]

    def _cost_and_emissions_without_components(self) -> tuple[float, float]:
        """The utility cost ($/h) and emissions (t/y) without the electricity
        of ``process_component_work_target``, priced as it was charged."""
        costing = self.config.costing
        work = float(getattr(self, "process_component_work_target", None) or 0.0)
        co2 = work * float(costing.ele_emission_factor) / 1000.0
        electricity = work * float(costing.hpr_ele_price) / 1000.0
        cost = float(getattr(self, "utility_cost", None) or 0.0)
        emitted = getattr(self, "utility_emissions", None)
        return (
            cost - electricity - co2 * float(costing.carbon_price),
            0.0
            if emitted is None
            else float(Value(emitted).to("t/y").value)
            - co2 * float(costing.annual_op_time),
        )

    def model_dump(self, *, mode: str = "python", **kwargs) -> dict[str, Any]:
        """The target's fields; its JSON form is ``problem.results``.

        A target holds problem tables, stream collections, the configuration
        and solver details, none of them JSON (review finding 37).
        """
        if mode == "json":
            raise TypeError(_JSON_ROUTE)
        return super().model_dump(mode=mode, **kwargs)

    def model_dump_json(self, **kwargs) -> str:
        """Refused: a target's JSON form is ``problem.results``."""
        raise TypeError(_JSON_ROUTE)

    @model_validator(mode="before")
    @classmethod
    def _set_name(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        zone_name = data.get("zone_name")
        parent_zone = data.get("parent_zone")
        scope = data.get("scope")
        if not scope:
            if (
                parent_zone is not None
                and hasattr(parent_zone, "address")
                and zone_name
            ):
                scope = f"{parent_zone.address}/{zone_name}"
            else:
                scope = zone_name
        if not scope:
            raise ValueError("scope or zone_name is required.")
        data["scope"] = str(scope)
        if not data.get("type"):
            raise ValueError("type is required.")
        integration_type, target_method = cls._classification(data)
        data["integration_type"] = integration_type
        data["target_method"] = target_method
        data["name"] = _normalise_target_name(
            zone_name=data["scope"],
            target_type=data.get("type"),
            name=data.get("name"),
        )
        return data


class GraphBackedTarget(BaseTargetModel):
    """Target with graph data attached."""

    graphs: dict[str, Any] = Field(default_factory=dict)

    def add_graph(self, name: str, result: Any) -> None:
        """Attach one graph data under ``name`` for later export."""
        self.graphs[name] = result


class UtilitySummaryTarget(BaseTargetModel):
    """Target that returns utility duties and recovered-heat summaries."""

    hot_utilities: StreamCollection = Field(default_factory=StreamCollection)
    cold_utilities: StreamCollection = Field(default_factory=StreamCollection)
    hot_utility_target: float
    cold_utility_target: float
    heat_recovery_target: float
    heat_recovery_limit: Optional[float] = None
    degree_of_int: Optional[float] = None
    utility_cost: float = 0.0
    # The electricity in ``utility_cost`` ($/h): a heat pump target's
    # machine, and the process components' ``process_component_work_target``.
    machine_electricity_cost: float = 0.0
    # The heat a machine's streams reject to outside air, in ``utility_cost``
    # ($/h) and in ``utility_emissions`` (t/y); no utility carries it.
    rejected_heat_cost: float = 0.0
    rejected_heat_emissions: float = 0.0
    # The CO2 its utilities emit over the operating year (t/y).
    utility_emissions: Any = None
    hot_pinch: Optional[float] = None
    cold_pinch: Optional[float] = None
    process_component_work_target: Optional[float] = None
    exergy_sinks: Optional[float] = None
    exergy_sources: Optional[float] = None
    exergy_released: Optional[float] = None
    exergy_des_min: Optional[float] = None
    exergy_req_min: Optional[float] = None
    ETE: Optional[float] = None
    # Why a target that was asked for a machine or a turbine has none: it is then
    # the case without one.
    no_machine_reason: Optional[str] = None
    # The first period with a load, or a surplus, for a machine that the periods
    # share, on the target of a period without one.
    _shared_runs_in: Optional[str] = PrivateAttr(default=None)

    @property
    def utility_streams(self) -> StreamCollection:
        """Return hot and cold utilities as one combined collection."""
        return self.hot_utilities + self.cold_utilities

    def calc_utility_cost(self) -> float:
        """Calculate and cache the utility cost ($/h) of the attached
        utilities in the target's period, as targeting reports it: each
        utility's price on its duty plus its carbon (``COSTING_CARBON_PRICE``
        times the factor its duty is accounted at), the machines' electricity
        (``machine_electricity_cost``) and what their streams reject to
        outside air (``rejected_heat_cost``)."""
        idx = self.period_idx or 0
        carbon = float(self.config.costing.carbon_price)
        cost = float(self.machine_electricity_cost) + float(self.rejected_heat_cost)
        for utility in self.utility_streams:
            if utility.utility_cost is None:
                continue
            cost += _period_value(utility.utility_cost.to("$/h").value, idx)
            duty = _period_value(utility.heat_flow.to("kW").value, idx)
            cost += carbon * accounted_emission_factor(utility, idx) * duty / 1000.0
        self.utility_cost = cost
        return float(self.utility_cost)


class DirectIntegrationTarget(GraphBackedTarget, UtilitySummaryTarget):
    """Detailed direct-integration runtime target."""

    target_types = (
        TargetType.DI.value,
        TargetType.TL.value,
    )
    integration_route = IntegrationType.Process.value
    analysis_method = TargetMethod.HeatExchange.value

    pt: ProblemTable
    pt_real: ProblemTable
    utility_heat_recovery_target: Optional[float] = None
    area: Optional[float] = None
    num_units: Optional[float] = None
    capital_cost: Optional[float] = None
    annualized_capital_cost: Optional[float] = None
    total_cost: Optional[float] = None
    work_target: Optional[float] = None
    turbine_efficiency_target: Optional[float] = None
    turbine_converged: Optional[bool] = None
    turbine_diagnostics: list[str] = Field(default_factory=list)
    turbine_result: Any = None
    # The turbine's value ($/y, positive when it earns) and CO2 change (t/y,
    # negative when it saves CO2) against no turbine (``analysis/power``).
    power_value_change: Any = None
    power_emissions_change: Any = None


class ResidualUtilityTarget(DirectIntegrationTarget):
    """Utility allocation against a frozen HPR residual."""

    integration_route = IntegrationType.Residual.value


class SubzoneAggregateTarget(UtilitySummaryTarget):
    """Internal utility summary built from immediate solved subzones."""

    target_types = (TargetType.SA.value,)
    integration_route = IntegrationType.Utility.value
    analysis_method = TargetMethod.HeatExchange.value

    reportable: bool = Field(default=False, exclude=True, repr=False)


class IndirectIntegrationTarget(GraphBackedTarget, UtilitySummaryTarget):
    """Utility-mediated integration target for an aggregate Zone scope."""

    target_types = (TargetType.II.value,)
    prerequisite_target_types = (TargetType.DI.value, TargetType.SA.value)
    integration_route = IntegrationType.Utility.value
    analysis_method = TargetMethod.HeatExchange.value

    pt: ProblemTable
    work_target: Optional[float] = None
    turbine_efficiency_target: Optional[float] = None
    turbine_converged: Optional[bool] = None
    turbine_diagnostics: list[str] = Field(default_factory=list)
    turbine_result: Any = None
    # The turbine's value ($/y, positive when it earns) and CO2 change (t/y,
    # negative when it saves CO2) against no turbine (``analysis/power``).
    power_value_change: Any = None
    power_emissions_change: Any = None
    # The (hot, cold) utilities at what the site would take of each with no
    # limit on any (``wanted_of_the_mains``).
    _wanted: Any = PrivateAttr(default=None)
    # Those utilities of each side that its limits would settle otherwise from,
    # so that ``_wanted`` holds what the side buys instead, else None.
    _unlimited: Any = PrivateAttr(default=(None, None))
    # The shifted temperatures of each process, the heat (kW) it wants below and
    # offers above each of them, and its (hot, cold) utilities by temperature.
    _processes: Any = PrivateAttr(default=())


class EnergyTransferTarget(GraphBackedTarget, UtilitySummaryTarget):
    """Energy transfer diagram and heat-surplus/deficit table target."""

    target_types = (TargetType.ET.value,)

    def prerequisite_types(self) -> tuple[str, ...]:
        return (self.base_target_type,)

    integration_route = IntegrationType.Process.value
    analysis_method = TargetMethod.EnergyTransfer.value

    @classmethod
    def _classification(cls, data):
        base = _TARGET_FAMILIES.get(data.get("base_target_type"))
        route = base.integration_route if base is not None else cls.integration_route
        return route, cls.analysis_method

    pt: ProblemTable
    base_target_type: str
    base_target_name: str
    heat_surplus_deficit_table: list[dict[str, Any]] = Field(default_factory=list)
    energy_transfer_diagram: dict[str, Any] = Field(default_factory=dict)


class HeatPumpTargetBase(GraphBackedTarget, UtilitySummaryTarget):
    """Base contract for advanced HPR targets from explicit ``target_*`` methods."""

    pt: ProblemTable
    hot_utilities: StreamCollection = Field(default_factory=StreamCollection)
    cold_utilities: StreamCollection = Field(default_factory=StreamCollection)
    hot_utility_target: float = 0.0
    cold_utility_target: float = 0.0
    heat_recovery_target: float = 0.0
    heat_recovery_limit: Optional[float] = None
    degree_of_int: Optional[float] = None
    utility_cost: float = 0.0
    hot_pinch: Optional[float] = None
    cold_pinch: Optional[float] = None
    work_target: Optional[float] = None
    turbine_efficiency_target: Optional[float] = None
    turbine_converged: Optional[bool] = None
    turbine_diagnostics: list[str] = Field(default_factory=list)
    turbine_result: Any = None
    # The turbine's value ($/y, positive when it earns) and CO2 change (t/y,
    # negative when it saves CO2) against no turbine (``analysis/power``).
    power_value_change: Any = None
    power_emissions_change: Any = None
    hpr_cycle: str
    hpr_simulation_backend: Literal["coolprop", "tespy"] = "coolprop"
    hpr_utility_total: Any
    hpr_work: Any
    hpr_external_utility: Any
    hpr_ambient_hot: Any
    hpr_ambient_cold: Any
    hpr_cop: Any
    hpr_eta_he: Any
    hpr_operating_cost: Any = None
    hpr_capital_cost: Any = None
    hpr_annualized_capital_cost: Any = None
    hpr_hot_utility_annualized_capital_cost: Any = None
    hpr_refrigeration_annualized_capital_cost: Any = None
    hpr_utility_annualized_capital_cost: Any = None
    hpr_total_annualized_cost: Any = None
    hpr_emissions: Any = None
    hpr_machine_capital_costs: tuple[float, ...] | None = None
    hpr_machine_annualized_capital_costs: tuple[float, ...] | None = None
    hpr_success: bool
    hpr_shared_design: bool | None = None
    hpr_hot_streams: StreamCollection
    hpr_cold_streams: StreamCollection
    hpr_details: Any
    hpr_load: HPRLoadSummary | None = Field(default=None, frozen=True)
    hpr_residual: HPRResidualData | None = Field(default=None, frozen=True)

    def provenance_settings(self) -> dict[str, Any]:
        return {
            **super().provenance_settings(),
            "simulation_backend": self.hpr_simulation_backend,
        }

    def summary(self, label: str | None = None) -> dict[str, Any]:
        """The target's headline results as plain JSON values
        (``heat_pump_summary``)."""
        return heat_pump_summary(self, label)


def heat_pump_summary(target: Any, label: str | None = None) -> dict[str, Any]:
    """A heat pump or refrigeration target's headline results as plain JSON
    values: ``label`` (as ``name``), the backend, cycle, selected and
    achieved load, objective with its name and unit, period ids and
    weights, design vector,
    simulated loop count, the effective topology's label and each
    alternative design's label and objective gap. One without a machine has the
    status "no machine" and its reason, and no objective."""
    reason = getattr(target, "no_machine_reason", None)
    details = target.hpr_details
    record = details.target_simulation_record
    load = target.hpr_load

    def floats(values) -> list[float]:
        return [] if values is None else [float(value) for value in values]

    return {
        "name": label,
        "status": "feasible" if reason is None else "no machine",
        **({} if reason is None else {"reason": reason}),
        "backend": details.simulation_backend,
        "cycle": target.hpr_cycle,
        "selected_load": None if load is None else float(load.selected),
        "achieved_load": None if load is None else float(load.achieved),
        "objective": float(details.obj) if reason is None else None,
        "objective_name": getattr(details, "objective", None),
        "objective_unit": getattr(details, "objective_unit", None),
        "period_ids": [] if details.period_ids is None else list(details.period_ids),
        "period_weights": floats(details.period_weights),
        "design_vector": floats(details.design_vector),
        "loop_count": 0 if record is None else len(record.loops),
        "effective_topology": (
            None
            if details.effective_topology is None
            else details.effective_topology.label
        ),
        "alternatives": [
            {
                "design": alternative.topology.label,
                "objective_gap": alternative.objective_gap,
            }
            for alternative in details.alternatives
        ],
    }


class DirectHeatPumpTarget(HeatPumpTargetBase):
    """Direct heat pump targeting result."""

    target_types = (TargetType.DHP.value,)
    prerequisite_target_types = (TargetType.DI.value,)
    integration_route = IntegrationType.Process.value
    analysis_method = TargetMethod.HeatPump.value


class IndirectHeatPumpTarget(HeatPumpTargetBase):
    """Indirect heat pump targeting result."""

    target_types = (TargetType.IHP.value,)
    prerequisite_target_types = (TargetType.II.value,)
    integration_route = IntegrationType.Utility.value
    analysis_method = TargetMethod.HeatPump.value


class DirectRefrigerationTarget(HeatPumpTargetBase):
    """Direct refrigeration targeting result."""

    target_types = (TargetType.DR.value,)
    prerequisite_target_types = (TargetType.DI.value,)
    integration_route = IntegrationType.Process.value
    analysis_method = TargetMethod.Refrigeration.value


class IndirectRefrigerationTarget(HeatPumpTargetBase):
    """Indirect refrigeration targeting result."""

    target_types = (TargetType.IR.value,)
    prerequisite_target_types = (TargetType.II.value,)
    integration_route = IntegrationType.Utility.value
    analysis_method = TargetMethod.Refrigeration.value


class DirectOrcTarget(GraphBackedTarget, UtilitySummaryTarget):
    """Organic Rankine cycle on a zone's process surplus below the pinch.

    The utility fields are the residual utilities with the ORC in place. The
    ``orc_*`` fields describe the design: per-unit tuples run hottest unit
    first; temperatures are in degC, duties and power in kW, capital in $ and
    annual costs in $/y (a negative total means the ORC pays).
    """

    target_types = (TargetType.DORC.value,)
    prerequisite_target_types = (TargetType.DI.value,)
    integration_route = IntegrationType.Process.value
    analysis_method = TargetMethod.OrganicRankineCycle.value

    pt: ProblemTable
    orc_model: Literal["carnot", "simulated"] = "carnot"
    orc_fluid: Optional[str] = None
    orc_superheat: tuple[float, ...] = ()
    orc_n_stages: int
    orc_evaporating_temperatures: tuple[float, ...]
    orc_condensing_temperature: float
    orc_stage_heat_in: tuple[float, ...]
    orc_stage_net_power: tuple[float, ...]
    orc_heat_in: float
    orc_condenser_duty: float
    orc_net_power: float
    orc_thermal_efficiency: float
    orc_machine_capital_costs: tuple[float, ...]
    orc_capital_cost: float
    orc_annualized_capital_cost: float
    orc_power_value: float
    orc_cooling_cost_change: float
    orc_total_annualized_cost_change: float
    # The condensers' heat, and what the evaporators take along their profiles,
    # on real temperatures.
    orc_hot_streams: StreamCollection = Field(default_factory=StreamCollection)
    orc_cold_streams: StreamCollection = Field(default_factory=StreamCollection)
    # The CO2 change against no ORC (t/y): negative when it saves CO2.
    orc_emissions_change: Any = None


AnyTargetModel = (
    DirectIntegrationTarget
    | SubzoneAggregateTarget
    | IndirectIntegrationTarget
    | EnergyTransferTarget
    | DirectHeatPumpTarget
    | IndirectHeatPumpTarget
    | DirectRefrigerationTarget
    | IndirectRefrigerationTarget
    | DirectOrcTarget
)


__all__ = [
    "AnyTargetModel",
    "BaseTargetModel",
    "DirectHeatPumpTarget",
    "DirectIntegrationTarget",
    "DirectOrcTarget",
    "DirectRefrigerationTarget",
    "EnergyTransferTarget",
    "HeatPumpTargetBase",
    "IndirectHeatPumpTarget",
    "IndirectIntegrationTarget",
    "IndirectRefrigerationTarget",
    "SubzoneAggregateTarget",
    "UtilitySummaryTarget",
    "heat_pump_summary",
]


_TARGET_FAMILIES = MappingProxyType(
    {
        target_type: family
        for family in (
            DirectIntegrationTarget,
            SubzoneAggregateTarget,
            IndirectIntegrationTarget,
            EnergyTransferTarget,
            DirectHeatPumpTarget,
            IndirectHeatPumpTarget,
            DirectRefrigerationTarget,
            IndirectRefrigerationTarget,
            DirectOrcTarget,
        )
        for target_type in family.target_types
    }
)


def target_classification(target_type: str) -> tuple[str | None, str | None]:
    """The integration type and the method by which results name a target of
    ``target_type``."""
    family = _TARGET_FAMILIES[target_type]
    return family.integration_route, family.analysis_method
