"""Schemas accepted by the external OpenPinch analysis contract."""

from __future__ import annotations

import math
from typing import Annotated, Any, List, Literal, Optional, Self, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

import OpenPinch.domain.heat_exchanger_rules as _hx_rules

from ..domain.configuration_fields import (
    USER_CONFIG_FIELD_SPECS,
    validate_configuration_options,
)
from ..domain.enums import FluidPhase, HeatExchangerKind, StreamID, StreamType
from ..domain.heat_exchanger_network import NetworkHeatPump, NetworkOverdesign
from ..domain.hpr import HPRResidualSnapshot
from ..domain.validation import non_empty_str
from .common import PeriodValueWithUnitAndIds, ScalarOrVU

MaximumHeatFlowValue = Union[ScalarOrVU, PeriodValueWithUnitAndIds]


def _is_missing_value(value) -> bool:
    """Whether a raw value is absent: None, NaN, or a value object without data.

    A blank CSV cell arrives as NaN and a JSON ``{"value": null}`` as a value
    object whose magnitude is None; both mean the field was not given.
    """
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="python")
    if isinstance(value, dict):
        if value.get("values") is not None:
            return all(
                item is None or (isinstance(item, float) and math.isnan(item))
                for item in value["values"]
            )
        magnitude = value.get("value")
        return magnitude is None or (
            isinstance(magnitude, float) and math.isnan(magnitude)
        )
    return False


_SegmentAreaIdentity = Annotated[
    str, non_empty_str("segment area identities must not be empty")
]


class StreamSegmentSchema(BaseModel):
    """One ordered linear interval in a variable-CP stream profile."""

    name: Optional[str] = None
    t_supply: ScalarOrVU
    t_target: ScalarOrVU
    heat_flow: ScalarOrVU
    p_supply: Optional[ScalarOrVU] = None
    p_target: Optional[ScalarOrVU] = None
    h_supply: Optional[ScalarOrVU] = None
    h_target: Optional[ScalarOrVU] = None
    dt_cont: Optional[ScalarOrVU] = None
    htc: Optional[ScalarOrVU] = None
    price: Optional[ScalarOrVU] = None

    model_config = ConfigDict(
        use_enum_values=True,
        extra="forbid",
    )


class TemperatureHeatPointSchema(BaseModel):
    """One temperature and cumulative-heat coordinate in an ordered profile."""

    cumulative_heat: ScalarOrVU
    temperature: ScalarOrVU

    model_config = ConfigDict(extra="forbid")


class TemperatureHeatProfileSchema(BaseModel):
    """Ordered temperature-cumulative-heat data for one physical stream."""

    points: List[TemperatureHeatPointSchema]
    linearisation_tolerance: float = 0.1

    model_config = ConfigDict(extra="forbid")

    @field_validator("points")
    @classmethod
    def _require_two_points(
        cls,
        value: List[TemperatureHeatPointSchema],
    ) -> List[TemperatureHeatPointSchema]:
        if len(value) < 2:
            raise ValueError("A temperature-heat profile requires at least two points.")
        return value

    @field_validator("linearisation_tolerance")
    @classmethod
    def _positive_tolerance(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("linearisation_tolerance must be finite and positive.")
        return float(value)


class HeatPumpStreamSchema(BaseModel):
    """Marks a process stream as one side of a heat pump of a fixed size.

    ``machine`` names the heat pump; the streams of one machine share it.
    A condenser is a hot stream, an evaporator a cold stream, an ambient
    source the hot stream of the air an evaporator draws on, and an ambient
    sink the cold stream of the air a condenser rejects to (refrigeration;
    row 10.7). ``placement``
    says what the machine exchanges heat with: the process's streams
    (``"process"``) or the site's utility levels (``"utility"``).
    """

    machine: Annotated[str, non_empty_str("heat pump machine name must be non-empty")]
    role: Literal["condenser", "evaporator", "ambient_source", "ambient_sink"]
    placement: Literal["process", "utility"] = "process"
    # What the machine serves: heating (its condenser heat is the product)
    # or refrigeration (its evaporator duty is; its condenser heat is a
    # by-product it may reject to cold utility, row 10.8).
    duty: Literal["heat_pump", "refrigeration"] = "heat_pump"
    # The stream's index in its side's levels of the target's design point
    # (W12 row 12.1): the level whose temperature it spans. A target builds
    # streams for levels with duty alone and merges levels closer than the
    # phase change, so a stream's name does not give it. None for air and
    # for a mark written without it.
    level: Optional[int] = Field(default=None, ge=0)

    model_config = ConfigDict(extra="forbid")


class StreamSchema(BaseModel):
    """Process stream definition supplied to the targeting service."""

    zone: str
    name: str
    segments: Optional[List[StreamSegmentSchema]] = None
    profile: Optional[TemperatureHeatProfileSchema] = None
    t_supply: Optional[ScalarOrVU] = None
    t_target: Optional[ScalarOrVU] = None
    p_supply: Optional[ScalarOrVU] = None
    p_target: Optional[ScalarOrVU] = None
    h_supply: Optional[ScalarOrVU] = None
    h_target: Optional[ScalarOrVU] = None
    # Validated before heat_flow, which it can stand in for.
    heat_capacity_flowrate: Optional[ScalarOrVU] = None
    heat_flow: Optional[ScalarOrVU] = None
    # None means THERMAL_DT_CONT and THERMAL_HTC, filled in when the problem is
    # built.
    dt_cont: Optional[ScalarOrVU] = None
    htc: Optional[ScalarOrVU] = None
    fluid_name: Optional[str] = None
    fluid_phase: Optional[FluidPhase] = None
    active: bool = True
    # Set on the streams a heat pump target adds to a case.
    heat_pump: Optional[HeatPumpStreamSchema] = None

    model_config = ConfigDict(
        use_enum_values=True,
        validate_default=True,
        extra="forbid",
    )

    @field_validator("fluid_name")
    @classmethod
    def _validate_fluid_name(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @field_validator("fluid_phase", mode="before")
    @classmethod
    def _normalise_fluid_phase(cls, value):
        if value is None:
            return None
        text = str(value).strip()
        return FluidPhase.from_code_or_description(value) if text else None

    @field_validator("dt_cont", "htc", mode="before")
    @classmethod
    def _missing_stream_property_to_none(cls, value):
        # A null value object or blank cell means "not given". Stream
        # construction fills None with the default, as for an absent field.
        return None if _is_missing_value(value) else value

    @field_validator("t_supply", "t_target", "heat_flow")
    @classmethod
    def _require_ordinary_thermal_fields(
        cls,
        value: Optional[ScalarOrVU],
        info: ValidationInfo,
    ) -> Optional[ScalarOrVU]:
        has_nested = (
            info.data.get("segments") is not None
            or info.data.get("profile") is not None
        )
        if not _is_missing_value(value) or has_nested:
            return value
        if info.field_name == "heat_flow":
            if not _is_missing_value(info.data.get("heat_capacity_flowrate")):
                return value
            raise ValueError(
                "Ordinary streams require heat_flow or heat_capacity_flowrate."
            )
        raise ValueError(f"Ordinary streams require {info.field_name}.")

    @model_validator(mode="after")
    def _validate_thermal_definition(self) -> Self:
        if self.segments is not None and self.profile is not None:
            raise ValueError("Provide either segments or profile, not both.")
        has_nested = self.segments is not None or self.profile is not None
        if self.segments is not None and len(self.segments) == 0:
            raise ValueError("segments must contain at least one segment.")
        if has_nested and self.heat_capacity_flowrate is not None:
            raise ValueError(
                "heat_capacity_flowrate cannot be supplied with segments or profile."
            )
        return self


class UtilitySchema(BaseModel):
    """Utility definition including thermal and optional economic attributes."""

    name: str
    type: StreamType
    segments: Optional[List[StreamSegmentSchema]] = None
    profile: Optional[TemperatureHeatProfileSchema] = None
    t_supply: Optional[ScalarOrVU] = None
    t_target: Optional[ScalarOrVU] = None
    p_supply: Optional[ScalarOrVU] = None
    p_target: Optional[ScalarOrVU] = None
    h_supply: Optional[ScalarOrVU] = None
    h_target: Optional[ScalarOrVU] = None
    heat_flow: Optional[ScalarOrVU] = None
    maximum_heat_flow: Optional[MaximumHeatFlowValue] = None
    # None means THERMAL_DT_CONT and THERMAL_HTC, as for process streams;
    # both are filled in when the problem is built.
    dt_cont: Optional[ScalarOrVU] = None
    htc: Optional[ScalarOrVU] = None
    # None means COSTING_UTILITY_PRICE, filled in when the problem is built.
    price: Optional[ScalarOrVU] = None
    # CO2 per kWh delivered (kg/kWh); None means COSTING_UTILITY_EMISSION_FACTOR.
    emission_factor: Optional[ScalarOrVU] = None
    fluid_name: Optional[str] = None
    fluid_phase: Optional[FluidPhase] = None
    active: bool = True

    model_config = ConfigDict(
        use_enum_values=True,
        validate_default=True,
        extra="forbid",
    )

    @field_validator(
        "t_supply",
        "t_target",
        "p_supply",
        "p_target",
        "h_supply",
        "h_target",
        "heat_flow",
        "maximum_heat_flow",
        "dt_cont",
        "htc",
        "price",
        "emission_factor",
        mode="before",
    )
    @classmethod
    def _missing_utility_property_to_none(cls, value):
        # As for a stream: a blank cell means "not given".
        return None if _is_missing_value(value) else value

    @field_validator("emission_factor")
    @classmethod
    def _require_one_emission_factor(cls, value):
        if len(getattr(value, "values", ())) > 1:
            raise ValueError(
                "a utility's emission factor is one value for the year, not one "
                "per period; give {'value': ..., 'unit': 'kg/kWh'}."
            )
        return value

    @field_validator("type")
    @classmethod
    def _require_a_side(cls, value):
        # "" and "Neutral" were accepted and the utility ignored (review
        # finding 78).
        side = value.value if isinstance(value, StreamType) else value
        if side not in ("Hot", "Cold", "Both"):
            raise ValueError(
                f"a utility's type must be 'Hot', 'Cold' or 'Both'; got {side!r}."
            )
        return value

    @field_validator("t_supply")
    @classmethod
    def _require_ordinary_supply_temperature(
        cls,
        value: Optional[ScalarOrVU],
        info: ValidationInfo,
    ) -> Optional[ScalarOrVU]:
        has_nested = (
            info.data.get("segments") is not None
            or info.data.get("profile") is not None
        )
        if value is None and not has_nested:
            raise ValueError("Ordinary utilities require t_supply.")
        return value

    @model_validator(mode="after")
    def _validate_thermal_definition(self) -> Self:
        if self.segments is not None and self.profile is not None:
            raise ValueError("Provide either segments or profile, not both.")
        if self.segments is not None and len(self.segments) == 0:
            raise ValueError("segments must contain at least one segment.")
        return self

    @field_validator("fluid_name")
    @classmethod
    def _validate_fluid_name(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @field_validator("fluid_phase", mode="before")
    @classmethod
    def _normalise_fluid_phase(cls, value):
        if value is None:
            return None
        text = str(value).strip()
        return FluidPhase.from_code_or_description(value) if text else None


class ZoneTreeSchema(BaseModel):
    """Recursive description of the zone hierarchy for the analysis."""

    name: str
    type: str
    dt_cont_multiplier: Optional[float] = None
    children: Optional[List["ZoneTreeSchema"]] = None

    # Preparation made it for the streams of the zone above, and writes it so.
    made_for_streams: bool = Field(default=False, exclude_if=lambda made: not made)

    model_config = ConfigDict(extra="forbid")

    @field_validator("dt_cont_multiplier")
    @classmethod
    def _validate_dt_cont_multiplier(cls, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("dt_cont_multiplier must be a finite non-negative value.")
        return float(value)

    @field_validator("children")
    @classmethod
    def _validate_unique_child_names(
        cls, children: Optional[List["ZoneTreeSchema"]]
    ) -> Optional[List["ZoneTreeSchema"]]:
        # Zones are found by name, so a second sibling would merge into the first.
        names = set()
        for child in children or ():
            if child.name in names:
                raise ValueError(
                    f"Duplicate zone name {child.name!r}: sibling zones need "
                    "unique names."
                )
            names.add(child.name)
        return children


class HeatExchangerAreaSliceSchema(BaseModel):
    """JSON-visible area contribution for one exchanger segment pair."""

    model_config = ConfigDict(extra="forbid")

    period: _SegmentAreaIdentity
    hot_segment_identity: _SegmentAreaIdentity
    cold_segment_identity: _SegmentAreaIdentity
    duty: float
    hot_inlet_temperature: float
    hot_outlet_temperature: float
    cold_inlet_temperature: float
    cold_outlet_temperature: float
    hot_htc: float
    cold_htc: float
    overall_htc: float
    lmtd: float
    area: float

    @field_validator("duty", "hot_htc", "cold_htc", "overall_htc", "lmtd", "area")
    @classmethod
    def _validate_positive_finite(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("segment area values must be finite and positive")
        return float(value)

    @field_validator(
        "hot_inlet_temperature",
        "hot_outlet_temperature",
        "cold_inlet_temperature",
        "cold_outlet_temperature",
    )
    @classmethod
    def _validate_slice_temperature(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("segment area temperatures must be finite")
        return float(value)


class HeatExchangerPeriodStateSchema(BaseModel):
    """JSON-visible operating state for one exchanger and period."""

    model_config = ConfigDict(extra="forbid")

    period_id: str
    period_idx: int
    duty: float
    active: bool = True
    approach_temperatures: list[float] = Field(default_factory=list)
    source_split_fraction: float | None = None
    sink_split_fraction: float | None = None
    source_inlet_temperature: float | None = None
    source_outlet_temperature: float | None = None
    sink_inlet_temperature: float | None = None
    sink_outlet_temperature: float | None = None

    @field_validator("period_id")
    @classmethod
    def _validate_period_id(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("period_id must be a non-empty string")
        return value.strip()

    @field_validator("period_idx")
    @classmethod
    def _validate_period_idx(cls, value: int) -> int:
        if value < 0:
            raise ValueError("period_idx must be non-negative")
        return int(value)

    @field_validator("duty")
    @classmethod
    def _validate_duty(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("period duty must be finite and non-negative")
        return float(value)

    @field_validator("source_split_fraction", "sink_split_fraction")
    @classmethod
    def _validate_split_fraction(cls, value: float | None) -> float | None:
        if value is None:
            return value
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("split fractions must be finite values from zero to one")
        return float(value)

    @field_validator(
        "source_inlet_temperature",
        "source_outlet_temperature",
        "sink_inlet_temperature",
        "sink_outlet_temperature",
    )
    @classmethod
    def _validate_finite_temperature(cls, value: float | None) -> float | None:
        if value is None:
            return value
        if not math.isfinite(value):
            raise ValueError("temperatures must be finite values")
        return float(value)

    @field_validator("approach_temperatures")
    @classmethod
    def _validate_approach_temperatures(cls, value: list[float]) -> list[float]:
        for approach_temperature in value:
            if not math.isfinite(approach_temperature) or approach_temperature < 0.0:
                raise ValueError(
                    "approach temperatures must be finite non-negative values"
                )
        return [float(approach_temperature) for approach_temperature in value]


class HeatExchangerSchema(BaseModel):
    """JSON transport contract for one runtime heat exchanger dump."""

    model_config = ConfigDict(extra="forbid")

    exchanger_id: str | None = None
    kind: HeatExchangerKind
    source_stream: str
    sink_stream: str
    source_stream_role: StreamID
    sink_stream_role: StreamID
    stage: int | None = None
    period_states: list[HeatExchangerPeriodStateSchema] = Field(min_length=1)
    area: float | None = None
    match_allowed: bool = True
    capital_cost: float | None = None
    enhancement_factor: float = 1.0
    segment_area_contributions: list[HeatExchangerAreaSliceSchema] = Field(
        default_factory=list
    )

    @field_validator("enhancement_factor")
    @classmethod
    def _validate_enhancement_factor(cls, value: float) -> float:
        return _hx_rules.enhancement_factor(value)

    @field_validator("exchanger_id", "source_stream", "sink_stream")
    @classmethod
    def _validate_identity(cls, value: str | None) -> str | None:
        return _hx_rules.optional_identity(value, _hx_rules.EXCHANGER_IDENTITY_MESSAGE)

    @field_validator("stage")
    @classmethod
    def _validate_stage(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("stage must be a positive integer when supplied")
        return value

    @field_validator("area", "capital_cost")
    @classmethod
    def _validate_non_negative_finite(cls, value: float | None) -> float | None:
        return _hx_rules.optional_non_negative_finite(
            value, _hx_rules.EXCHANGER_NUMERIC_MESSAGE
        )

    @model_validator(mode="after")
    def _validate_period_states(self) -> Self:
        _hx_rules.check_period_states(self.period_states)
        return self

    @model_validator(mode="after")
    def _validate_direction_semantics(self) -> Self:
        _hx_rules.check_direction_semantics(
            kind=self.kind,
            source_stream=self.source_stream,
            sink_stream=self.sink_stream,
            source_stream_role=self.source_stream_role,
            sink_stream_role=self.sink_stream_role,
            stage=self.stage,
        )
        return self

    @model_validator(mode="after")
    def _validate_area_contributions(self) -> Self:
        totals: dict[str, float] = {}
        for contribution in self.segment_area_contributions:
            totals[contribution.period] = (
                totals.get(contribution.period, 0.0) + contribution.area
            )
        design_area = max(totals.values()) if totals else None
        if design_area is None:
            return self
        # An area above the slices' is an installed area (an overdesign),
        # kept as given; one below them cannot serve every period.
        if self.area is None or math.isclose(
            self.area, design_area, rel_tol=1e-4, abs_tol=1e-3
        ):
            object.__setattr__(self, "area", design_area)
        elif self.area < design_area:
            raise ValueError(
                "area must be at least the maximum period-total segment area "
                f"{design_area:.12g}"
            )
        return self


class HeatExchangerNetworkSchema(BaseModel):
    """JSON transport contract for a runtime heat exchanger network dump."""

    model_config = ConfigDict(extra="forbid")

    exchangers: list[HeatExchangerSchema] = Field(default_factory=list)
    run_id: str | None = None
    task_id: str | None = None
    period_id: str | None = None
    method: str | None = None
    stage_count: int | None = None
    objective_value: float | None = None
    total_annual_cost: float | None = None
    utility_cost: float | None = None
    capital_cost: float | None = None
    summary_metrics: dict[str, float | int | str | bool | None] = Field(
        default_factory=dict
    )
    # A rated network's overdesign margin, as the network records it.
    overdesign: NetworkOverdesign | None = None
    # The heat pumps whose streams the network serves, as it records them.
    heat_pumps: tuple[NetworkHeatPump, ...] = ()
    # Its process components' compressor work (kW) and electricity ($/y).
    process_component_work: float = 0.0
    process_component_electricity_cost: float = 0.0
    # A site network's site entries (utility balance, utility level targets,
    # process duties), as the network's JSON records them.
    site: dict[str, Any] | None = None

    @field_validator("run_id", "task_id", "period_id", "method")
    @classmethod
    def _validate_optional_identity(cls, value: str | None) -> str | None:
        return _hx_rules.optional_identity(value, _hx_rules.NETWORK_IDENTITY_MESSAGE)

    @field_validator("stage_count")
    @classmethod
    def _validate_stage_count(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("stage_count must be a positive integer when supplied")
        return value

    # A site network's net utility cost, and so its objective and total
    # annual cost, is negative where steam credits exceed purchases.
    @field_validator("objective_value", "total_annual_cost", "utility_cost")
    @classmethod
    def _validate_optional_signed_cost(cls, value: float | None) -> float | None:
        return _hx_rules.optional_finite(value, _hx_rules.NETWORK_COST_MESSAGE)

    @field_validator("capital_cost")
    @classmethod
    def _validate_optional_non_negative_finite(
        cls,
        value: float | None,
    ) -> float | None:
        return _hx_rules.optional_non_negative_finite(
            value, _hx_rules.NETWORK_NUMERIC_MESSAGE
        )

    @field_validator("summary_metrics")
    @classmethod
    def _validate_summary_metrics(
        cls,
        value: dict[str, float | int | str | bool | None],
    ) -> dict[str, float | int | str | bool | None]:
        _hx_rules.check_summary_metrics(value)
        return value

    @model_validator(mode="after")
    def _validate_period_state_alignment(self) -> Self:
        _hx_rules.check_period_alignment(
            tuple(state.period_id for state in exchanger.period_states)
            for exchanger in self.exchangers
        )
        return self


class PlantProfileDataSchema(BaseModel):
    """One precomputed plant heat-load profile used by site utility workflows."""

    T: List[float]
    H_net: Optional[List[float]] = None
    H_hot_net: Optional[List[float]] = None
    H_cold_net: Optional[List[float]] = None

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _validate_heat_load_profiles(self) -> Self:
        if self.H_net is None and (self.H_hot_net is None or self.H_cold_net is None):
            raise ValueError(
                "plant profile data requires H_net or both H_hot_net and H_cold_net"
            )
        expected = len(self.T)
        for name in ("H_net", "H_hot_net", "H_cold_net"):
            values = getattr(self, name)
            if values is not None and len(values) != expected:
                raise ValueError(f"{name} must have the same length as T")
        return self


class PlantProfileSchema(BaseModel):
    """Named plant heat-load profile retained with canonical problem input."""

    name: Annotated[str, non_empty_str("plant profile name must be non-empty")]
    data: PlantProfileDataSchema

    model_config = ConfigDict(extra="forbid")


class ProcessComponentSourceSchema(BaseModel):
    """The stream a saved process component replaces."""

    # Slash-separated path below the root zone, so a renamed project still resolves.
    zone: str
    name: Annotated[str, non_empty_str("source stream name must be non-empty")]

    model_config = ConfigDict(extra="forbid")


class ProcessComponentSchema(BaseModel):
    """Saved ``components.add_process_mvr`` call, re-solved when the case loads."""

    type: Literal["process_mvr"] = "process_mvr"
    id: Annotated[str, non_empty_str("process component id must be non-empty")]
    source_streams: Annotated[List[ProcessComponentSourceSchema], Field(min_length=1)]
    n_stages: int = 1
    liquid_injection: bool = True
    mvr_stage_t_lift: Optional[float] = None
    mvr_stage_pressure_ratio: Optional[float] = None
    # None takes the case's PROCESS_MVR_ETA_COMP and PROCESS_MVR_ETA_MOTOR.
    compressor_efficiency: Optional[float] = None
    motor_efficiency: Optional[float] = None
    active: bool = True

    model_config = ConfigDict(extra="forbid")


# The deepest zone tree accepted; a real site is a few levels deep.
MAX_ZONE_TREE_DEPTH = 100


def check_zone_tree_depth(tree) -> None:
    """Raise ``ValueError`` for a zone tree (dict or schema) deeper than
    ``MAX_ZONE_TREE_DEPTH``. Walked without recursion: 2,000 levels raised
    ``RecursionError`` (review finding 78)."""
    pending = [(tree, 1)]
    while pending:
        node, depth = pending.pop()
        if node is None:
            continue
        if depth > MAX_ZONE_TREE_DEPTH:
            raise ValueError(
                f"zone_tree is nested deeper than {MAX_ZONE_TREE_DEPTH} levels."
            )
        children = (
            node.get("children")
            if isinstance(node, dict)
            else getattr(node, "children", None)
        )
        if isinstance(children, (list, tuple)):
            pending.extend((child, depth + 1) for child in children)


class TargetInput(BaseModel):
    """Validated top-level input data for :class:`PinchProblem`."""

    streams: List[StreamSchema]
    residual_basis: HPRResidualSnapshot | None = None
    utilities: List[UtilitySchema] = Field(default_factory=list)
    # The published schema names the option keys, so a typed client refuses
    # an unknown one as Python does (review finding 78).
    options: Optional[dict] = Field(
        default=None,
        json_schema_extra={"propertyNames": {"enum": sorted(USER_CONFIG_FIELD_SPECS)}},
    )
    zone_tree: Optional[ZoneTreeSchema] = None
    network: HeatExchangerNetworkSchema | None = None
    plant_profile_data: List[PlantProfileSchema] = Field(default_factory=list)
    # Omitted from dumps when empty, so a case without components exports as before.
    process_components: List[ProcessComponentSchema] = Field(
        default_factory=list, exclude_if=lambda components: not components
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator("zone_tree", mode="before")
    @classmethod
    def _limit_zone_tree_depth(cls, value):
        check_zone_tree_depth(value)
        return value

    @model_validator(mode="after")
    def _validate_residual_basis(self):
        if self.residual_basis is not None and (
            self.streams
            or self.network
            or self.plant_profile_data
            or self.process_components
        ):
            raise ValueError(
                "Residual utility input cannot contain physical streams, "
                "networks, plant profiles or process components."
            )
        if self.residual_basis is not None:
            sid = self.residual_basis.data.period_id
            options = dict(self.options or {})
            if options.get("PROBLEM_PERIOD_IDS", [sid]) != [sid]:
                raise ValueError("Residual input must use exactly its frozen period.")
            if options.get("HPR_MULTIPERIOD_OPTIMIZATION_ENABLED", False):
                raise ValueError("A scalar residual cannot enable shared-period HPR.")
            options.setdefault("PROBLEM_PERIOD_IDS", [sid])
            options.setdefault("PROBLEM_PERIOD_WEIGHTS", [1.0])
            self.options = options
            if self.zone_tree is not None and (
                self.zone_tree.children
                or self.zone_tree.type not in (None, "Process Zone")
                or self.zone_tree.dt_cont_multiplier not in (None, 1.0)
            ):
                raise ValueError(
                    "Residual input requires one Process Zone "
                    "with fixed temperature shifts."
                )
        return self

    @field_validator("options")
    @classmethod
    def _validate_options(cls, value: Optional[dict]) -> Optional[dict]:
        if value is None:
            return value
        if not isinstance(value, dict):
            raise ValueError("TargetInput options must be provided as a dict.")
        return validate_configuration_options(value)


class NonLinearStream(BaseModel):
    """Nonlinear stream definition used by piecewise linearisation utilities."""

    t_supply: float
    t_target: float
    p_supply: float
    p_target: float
    h_supply: float
    h_target: float
    composition: list[tuple[str, float]]

    model_config = ConfigDict(extra="forbid")


__all__ = [
    "HeatExchangerAreaSliceSchema",
    "HeatExchangerNetworkSchema",
    "HeatExchangerPeriodStateSchema",
    "HeatExchangerSchema",
    "NonLinearStream",
    "PlantProfileDataSchema",
    "ProcessComponentSchema",
    "ProcessComponentSourceSchema",
    "PlantProfileSchema",
    "StreamSchema",
    "StreamSegmentSchema",
    "TargetInput",
    "TemperatureHeatPointSchema",
    "TemperatureHeatProfileSchema",
    "UtilitySchema",
    "ZoneTreeSchema",
]


ZoneTreeSchema.model_rebuild()
TargetInput.model_rebuild()
