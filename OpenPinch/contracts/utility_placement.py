"""Frozen contracts for utility-placement analysis."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal, Self

import pandas as pd
from pydantic import Field, field_validator, model_validator

from ..domain.analysis import AnalysisProvenance
from ..domain.frozen_model import StrictFrozenModel
from ..domain.validation import finite_float, non_empty_str, require_finite
from ..domain.value import Value
from .common import FiniteQuantity


class UtilityPlacementOptimisationMethod(StrEnum):
    """Existing solver-neutral methods accepted by placement options."""

    DUAL_ANNEALING = "dual_annealing"
    CMA_ES = "cmaes"
    BAYESIAN = "bo"
    RBF = "rbf_surrogate"


class UtilityPlacementLocalMethod(StrEnum):
    """scipy local methods that polish placement candidates inside the bounds."""

    SLSQP = "SLSQP"
    L_BFGS_B = "L-BFGS-B"
    TNC = "TNC"
    NELDER_MEAD = "Nelder-Mead"
    POWELL = "Powell"
    COBYLA = "COBYLA"
    COBYQA = "COBYQA"
    TRUST_CONSTR = "trust-constr"


class UtilityPlacementBaseTarget(StrEnum):
    """Targeting scopes available to the later application service."""

    AUTO = "auto"
    DIRECT = "direct"
    INDIRECT = "indirect"
    TOTAL_SITE = "total_site"


class UtilitySide(StrEnum):
    """Utility side relative to the process heat balance."""

    HOT = "hot"
    COLD = "cold"


class UtilityLevelKind(StrEnum):
    """Temperature behavior of a utility level."""

    ISOTHERMAL = "isothermal"
    SENSIBLE = "sensible"


class DecisionField(StrEnum):
    """Decision-coordinate field names."""

    SUPPLY_TEMPERATURE = "supply_temperature"
    TEMPERATURE_SPAN = "temperature_span"


def _strict_int(value: object) -> object:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("value must be an integer")
    return value


_FiniteInput = Annotated[float, finite_float(mode="before")]
_Unit = Annotated[str, non_empty_str("unit must not be empty")]
_Name = Annotated[str, non_empty_str("name must not be empty")]
_PeriodId = Annotated[str, non_empty_str("period_id must not be empty")]
_BaseTargetId = Annotated[str, non_empty_str("base_target_id must not be empty")]
_DiagnosticText = Annotated[str, non_empty_str("diagnostic text must not be empty")]
_TerminationText = Annotated[str, non_empty_str("termination text must not be empty")]
_EnvelopePeriodValue = Annotated[
    float,
    finite_float(
        ge=0.0, bound_message="period values must be non-negative", mode="before"
    ),
]
_Tolerance = Annotated[
    float, finite_float(ge=0.0, bound_message="tolerance must be non-negative")
]


class QuantityValue(FiniteQuantity):
    """One finite magnitude with explicit unit metadata."""


class QuantityInterval(StrictFrozenModel):
    """Finite inclusive bounds in one explicit unit."""

    lower: _FiniteInput
    upper: _FiniteInput
    unit: _Unit

    @model_validator(mode="after")
    def _validate_order(self) -> Self:
        if self.lower > self.upper:
            raise ValueError("lower must not exceed upper")
        return self


class PlacementTolerances(StrictFrozenModel):
    """Named numerical tolerances shared by all placement components."""

    absolute: _Tolerance = 1e-6
    relative: _Tolerance = 1e-9
    bounds: _Tolerance = 1e-6
    coverage: _Tolerance = 1e-6
    # The share of a duty that a site's target may miss by rounding, as the
    # returned case is held to.
    coverage_share: _Tolerance = 1e-5
    ordering: _Tolerance = 1e-6


class PlacementUnitSystem(StrictFrozenModel):
    """Units of a placement request's inputs and results.

    The analysis itself runs in degC and delta_degC; temperatures are converted
    on entry and reported back in these units.
    """

    absolute_temperature: str = "degC"
    temperature_difference: str = "delta_degC"
    heat_flow: str = "kW"
    entropy: str = "kW/K"
    exergy: str = "kW"

    @field_validator("absolute_temperature")
    @classmethod
    def _validate_absolute_temperature(cls, value: str) -> str:
        _require_convertible(value, "degC", "absolute_temperature")
        return value

    @field_validator("temperature_difference")
    @classmethod
    def _validate_temperature_difference(cls, value: str) -> str:
        _require_convertible(value, "delta_degC", "temperature_difference")
        return value


def _require_convertible(unit: str, reference: str, field: str) -> None:
    try:
        Value(1.0, unit).to(reference)
    except Exception as exc:
        raise ValueError(
            f"{field} must be a temperature unit convertible to {reference}; "
            f"got {unit!r}."
        ) from exc


class UtilityPlacementOptions(StrictFrozenModel):
    """Bounded optimizer-independent request options."""

    candidate_limit: int = 5
    iteration_limit: int = 500
    evaluation_limit: int = 5_000
    seed: int = 20260715
    method: UtilityPlacementOptimisationMethod = (
        UtilityPlacementOptimisationMethod.CMA_ES
    )
    run_count: int = 3
    cluster_tolerance: Annotated[
        float,
        finite_float(
            ge=0.0,
            bound_message="cluster_tolerance must be non-negative",
            mode="before",
        ),
    ] = 0.01
    local_method: UtilityPlacementLocalMethod = UtilityPlacementLocalMethod.SLSQP
    backend_options: tuple[tuple[str, str | int | float | bool | None], ...] = ()
    minimum_separation: QuantityValue = Field(
        default_factory=lambda: QuantityValue(value=0.01, unit="delta_degC")
    )
    minimum_sensible_span: QuantityValue = Field(
        default_factory=lambda: QuantityValue(value=0.01, unit="delta_degC")
    )
    default_isothermal_span: QuantityValue = Field(
        default_factory=lambda: QuantityValue(value=0.01, unit="delta_degC")
    )

    @field_validator(
        "candidate_limit",
        "iteration_limit",
        "evaluation_limit",
        "seed",
        "run_count",
        mode="before",
    )
    @classmethod
    def _validate_integer(cls, value: object) -> object:
        return _strict_int(value)

    @field_validator(
        "candidate_limit", "iteration_limit", "evaluation_limit", "run_count"
    )
    @classmethod
    def _validate_positive_limit(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("limit must be positive")
        return value

    @field_validator("backend_options", mode="before")
    @classmethod
    def _validate_backend_options(cls, value: Any):
        if value is None:
            return ()
        entries = tuple(value)
        normalized: list[tuple[str, str | int | float | bool | None]] = []
        names: set[str] = set()
        for entry in entries:
            if not isinstance(entry, tuple | list) or len(entry) != 2:
                raise ValueError("backend options must be name/value pairs")
            raw_name, raw_value = entry
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError("backend option name must not be empty")
            name = raw_name.strip()
            if name in names:
                raise ValueError("backend option names must be unique")
            names.add(name)
            if isinstance(raw_value, float):
                raw_value = require_finite(raw_value)
            elif raw_value is not None and not isinstance(raw_value, str | int | bool):
                raise ValueError("backend option values must be JSON-safe scalars")
            normalized.append((name, raw_value))
        return tuple(sorted(normalized))

    @field_validator(
        "minimum_separation",
        "minimum_sensible_span",
        "default_isothermal_span",
    )
    @classmethod
    def _validate_positive_temperature_difference(
        cls, value: QuantityValue
    ) -> QuantityValue:
        if value.value <= 0.0:
            raise ValueError("temperature-difference option must be positive")
        return value


class UtilityLevelTemplate(StrictFrozenModel):
    """Caller-declared or generated utility-level specification."""

    name: _Name
    side: UtilitySide
    kind: UtilityLevelKind
    placement_rank: int = 0
    supply_bounds: QuantityInterval | None = None
    fixed_span: QuantityValue | None = None
    span_bounds: QuantityInterval | None = None
    fluid: str | None = None

    @field_validator("placement_rank", mode="before")
    @classmethod
    def _validate_rank_type(cls, value: object) -> object:
        return _strict_int(value)

    @field_validator("placement_rank")
    @classmethod
    def _validate_rank(cls, value: int) -> int:
        if value < 0:
            raise ValueError("placement_rank must be non-negative")
        return value


class TemplateKey(StrictFrozenModel):
    """Stable side/name identity for one utility template."""

    side: UtilitySide
    name: _Name


class UtilityDutyLimit(StrictFrozenModel):
    """Canonical period-aware upper bounds for one named utility level."""

    name: _Name
    period_ids: tuple[str, ...]
    values: tuple[QuantityValue, ...]

    @field_validator("period_ids")
    @classmethod
    def _validate_period_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(period_id.strip() for period_id in value)
        if not normalized or any(not period_id for period_id in normalized):
            raise ValueError("period_ids must be non-empty")
        if len(set(normalized)) != len(normalized):
            raise ValueError("period_ids must be unique")
        return normalized

    @model_validator(mode="after")
    def _validate_values(self) -> Self:
        if len(self.period_ids) != len(self.values):
            raise ValueError("maximum-duty periods and values must align")
        if any(value.value < 0.0 for value in self.values):
            raise ValueError("maximum duties must be non-negative")
        if len({value.unit for value in self.values}) != 1:
            raise ValueError("maximum duties must use one canonical unit")
        return self

    def for_period(self, period_id: str) -> QuantityValue:
        """Return the limit for one selected period identity."""
        try:
            index = self.period_ids.index(period_id)
        except ValueError as exc:
            raise KeyError(period_id) from exc
        return self.values[index]


class UtilityTemplateBlueprint(StrictFrozenModel):
    """Canonical, identity-stable template before physical bounds exist."""

    key: TemplateKey
    kind: UtilityLevelKind
    placement_rank: int
    supply_bounds: QuantityInterval | None = None
    fixed_span: QuantityValue | None = None
    span_bounds: QuantityInterval | None = None
    fluid: str | None = None

    def as_template(self) -> UtilityLevelTemplate:
        """Return the equivalent normalized public template."""
        return UtilityLevelTemplate(
            name=self.key.name,
            side=self.key.side,
            kind=self.kind,
            placement_rank=self.placement_rank,
            supply_bounds=self.supply_bounds,
            fixed_span=self.fixed_span,
            span_bounds=self.span_bounds,
            fluid=self.fluid,
        )


class TemplateBlueprintSet(StrictFrozenModel):
    """Complete ordered hot/cold template blueprints."""

    hot: tuple[UtilityTemplateBlueprint, ...]
    cold: tuple[UtilityTemplateBlueprint, ...]

    @property
    def all(self) -> tuple[UtilityTemplateBlueprint, ...]:
        """Return every blueprint in side declaration order."""
        return self.hot + self.cold


class CoordinateKey(StrictFrozenModel):
    """Stable identity of one scalar decision coordinate."""

    template_key: TemplateKey
    field: DecisionField


class PhysicalCoordinateBound(StrictFrozenModel):
    """One period's physical interval and diagnostic provenance."""

    coordinate: CoordinateKey
    bounds: QuantityInterval
    reason: Annotated[str, non_empty_str("reason must not be empty")]


class PlacementPeriodEnvelope(StrictFrozenModel):
    """Complete coordinate bounds for one weighted period."""

    period_id: _PeriodId
    weight: _EnvelopePeriodValue
    coordinate_bounds: tuple[PhysicalCoordinateBound, ...]
    residual_hot_duty: _EnvelopePeriodValue = 0.0
    residual_cold_duty: _EnvelopePeriodValue = 0.0


class PlacementFeasibilityEnvelope(StrictFrozenModel):
    """Detached all-period physical feasibility supplied by Unit 2."""

    periods: tuple[PlacementPeriodEnvelope, ...]
    minimum_separation: QuantityValue
    approach_limits: tuple[tuple[str, str], ...] = ()
    scope: UtilityPlacementBaseTarget
    base_target_id: _BaseTargetId
    units: PlacementUnitSystem = Field(default_factory=PlacementUnitSystem)

    @model_validator(mode="after")
    def _validate_periods(self) -> Self:
        if not self.periods:
            raise ValueError("periods must not be empty")
        identifiers = [period.period_id for period in self.periods]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("period identifiers must be unique")
        if not any(period.weight > 0.0 for period in self.periods):
            raise ValueError("at least one period weight must be positive")
        if self.minimum_separation.value <= 0.0:
            raise ValueError("minimum_separation must be positive")
        return self


class EffectiveUtilityTemplate(StrictFrozenModel):
    """Canonical template with intersected and ordered effective bounds."""

    key: TemplateKey
    kind: UtilityLevelKind
    placement_rank: int
    supply_bounds: QuantityInterval
    fixed_span: QuantityValue | None = None
    span_bounds: QuantityInterval | None = None
    fluid: str | None = None
    supply_period_bounds: tuple[PhysicalCoordinateBound, ...] = ()
    span_period_bounds: tuple[PhysicalCoordinateBound, ...] = ()
    caller_supply_bounds: QuantityInterval | None = None
    caller_span_bounds: QuantityInterval | None = None


class UtilityTemplateSet(StrictFrozenModel):
    """Complete effective hot and cold template families."""

    hot: tuple[EffectiveUtilityTemplate, ...]
    cold: tuple[EffectiveUtilityTemplate, ...]

    @property
    def all(self) -> tuple[EffectiveUtilityTemplate, ...]:
        """Return every effective template in side declaration order."""
        return self.hot + self.cold


class DecisionCoordinate(StrictFrozenModel):
    """One ordered scalar coordinate in the optimizer-facing vector schema."""

    index: int
    coordinate: CoordinateKey
    bounds: QuantityInterval


class DecodedUtilityLevel(StrictFrozenModel):
    """One decoded utility level with canonical temperatures."""

    template_key: TemplateKey
    kind: UtilityLevelKind
    placement_rank: int
    supply_temperature: QuantityValue
    target_temperature: QuantityValue
    temperature_span: QuantityValue


class DecodedPlacement(StrictFrozenModel):
    """Decoded hot/cold levels plus the exact source coordinate tuple."""

    hot: tuple[DecodedUtilityLevel, ...]
    cold: tuple[DecodedUtilityLevel, ...]
    coordinates: tuple[float, ...]

    @field_validator("coordinates")
    @classmethod
    def _validate_coordinates(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        return tuple(require_finite(item) for item in value)


class CandidateDiagnostic(StrictFrozenModel):
    """Machine-readable ordinary candidate constraint failure."""

    code: _DiagnosticText
    constraint: _DiagnosticText
    message: _DiagnosticText
    side: UtilitySide | None = None
    template_key: TemplateKey | None = None
    period_id: str | None = None
    measured: QuantityValue | None = None
    limit: QuantityValue | None = None
    details: tuple[tuple[str, str | int | float | bool | None], ...] = ()


class CandidateVerification(StrictFrozenModel):
    """Independent feasibility result for an ordinary candidate."""

    feasible: bool
    diagnostics: tuple[CandidateDiagnostic, ...] = ()

    @model_validator(mode="after")
    def _validate_consistency(self) -> Self:
        if self.feasible == bool(self.diagnostics):
            raise ValueError("feasible must be true exactly when diagnostics are empty")
        return self


class UtilityPlacementModel(StrictFrozenModel):
    """Complete immutable pure model consumed by the Unit 2 optimizer."""

    request: UtilityPlacementRequest
    envelope: PlacementFeasibilityEnvelope
    templates: UtilityTemplateSet
    coordinates: tuple[DecisionCoordinate, ...]
    initial_points: tuple[tuple[float, ...], ...]

    @model_validator(mode="after")
    def _validate_schema(self) -> Self:
        if self.request.uses_generated_pairs:
            expected_dimension = (
                self.request.isothermal_level_count
                + 2 * self.request.sensible_level_count
            )
        else:
            expected_dimension = (
                2 * self.request.isothermal_level_count
                + 4 * self.request.sensible_level_count
            )
        if len(self.coordinates) != expected_dimension:
            raise ValueError("coordinate dimension does not match request counts")
        if [coordinate.index for coordinate in self.coordinates] != list(
            range(expected_dimension)
        ):
            raise ValueError("coordinate indices must be contiguous")
        if len({coordinate.coordinate for coordinate in self.coordinates}) != len(
            self.coordinates
        ):
            raise ValueError("coordinates must be unique")
        if not self.initial_points:
            raise ValueError("at least one initial point is required")
        if any(len(point) != expected_dimension for point in self.initial_points):
            raise ValueError("initial point dimension does not match coordinate schema")
        return self


class UtilityLevelPeriodResult(StrictFrozenModel):
    """Solved level allocation for one period."""

    template_key: TemplateKey
    kind: UtilityLevelKind
    placement_rank: int
    supply_temperature: QuantityValue
    target_temperature: QuantityValue
    temperature_span: QuantityValue
    allocated_duty: QuantityValue
    maximum_duty: QuantityValue | None = None
    is_fallback: bool = False
    diagnostics: tuple[CandidateDiagnostic, ...] = ()


class UtilityPlacementRetargetRow(StrictFrozenModel):
    """One placed utility level beside its duty when the placed case retargets."""

    period_id: _PeriodId
    side: UtilitySide
    utility: _Name
    kind: UtilityLevelKind
    placement_rank: int
    supply_temperature: QuantityValue
    target_temperature: QuantityValue
    optimizer_duty: QuantityValue
    retargeted_duty: QuantityValue
    is_fallback: bool = False


class ThermodynamicCostBreakdown(StrictFrozenModel):
    """Entropy and exergy terms for one result scope."""

    utility_entropy: QuantityValue
    process_entropy: QuantityValue
    total_entropy_generation: QuantityValue
    ambient_temperature: QuantityValue
    exergy_destruction: QuantityValue


class PlacementPeriodResult(StrictFrozenModel):
    """Complete utility placement and objective breakdown for one period.

    ``residual_hot_duty`` is the hot utility the process needs (kW),
    ``allocated_hot_duty`` what all levels carry, the default HU included,
    and ``fallback_hot_duty`` what the placed levels leave to that default;
    the cold duties likewise. A result recorded before 0.13.1 has no
    fallback duties.
    """

    period_id: _PeriodId
    weight: Annotated[
        float,
        finite_float(ge=0.0, bound_message="period weight must be non-negative"),
    ]
    hot_levels: tuple[UtilityLevelPeriodResult, ...]
    cold_levels: tuple[UtilityLevelPeriodResult, ...]
    allocated_hot_duty: QuantityValue
    allocated_cold_duty: QuantityValue
    residual_hot_duty: QuantityValue
    residual_cold_duty: QuantityValue
    fallback_hot_duty: QuantityValue | None = None
    fallback_cold_duty: QuantityValue | None = None
    hot_coverage_residual: QuantityValue
    cold_coverage_residual: QuantityValue
    coverage_tolerance: QuantityValue
    feasible: bool
    thermodynamic: ThermodynamicCostBreakdown | None = None
    fallback_penalty: QuantityValue = Field(
        default_factory=lambda: QuantityValue(value=0.0, unit="dimensionless")
    )
    selected_objective: QuantityValue
    diagnostics: tuple[CandidateDiagnostic, ...] = ()


class UtilityPlacementCandidate(StrictFrozenModel):
    """One feasible ranked candidate with nested period results."""

    coordinates: tuple[float, ...]
    hot_levels: tuple[DecodedUtilityLevel, ...]
    cold_levels: tuple[DecodedUtilityLevel, ...]
    period_results: tuple[PlacementPeriodResult, ...]
    aggregate_objective: QuantityValue
    thermodynamic_total: QuantityValue | None = None
    fallback_penalty: QuantityValue = Field(
        default_factory=lambda: QuantityValue(value=0.0, unit="dimensionless")
    )
    feasible: Literal[True] = True
    diagnostics: tuple[CandidateDiagnostic, ...] = ()

    @field_validator("coordinates")
    @classmethod
    def _validate_coordinates(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        return tuple(require_finite(item) for item in value)


class PlacementTermination(StrictFrozenModel):
    """Backend-independent termination metadata."""

    method: _TerminationText
    seed: int
    status: _TerminationText
    code: _TerminationText
    message: _TerminationText
    iterations: int | None = None
    evaluations: int | None = None
    candidate_count: int
    feasible_candidate_count: int
    iteration_limit: int
    evaluation_limit: int

    @field_validator(
        "seed",
        "iterations",
        "evaluations",
        "candidate_count",
        "feasible_candidate_count",
        "iteration_limit",
        "evaluation_limit",
        mode="before",
    )
    @classmethod
    def _validate_integer(cls, value: object) -> object:
        if value is None:
            return value
        return _strict_int(value)

    @field_validator(
        "iterations",
        "evaluations",
        "candidate_count",
        "feasible_candidate_count",
    )
    @classmethod
    def _validate_nonnegative(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError("termination count must be non-negative")
        return value

    @field_validator("iteration_limit", "evaluation_limit")
    @classmethod
    def _validate_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("termination limit must be positive")
        return value


class UtilityPlacementResult(StrictFrozenModel):
    """Complete detached result exposed by the later service and presentation."""

    provenance: AnalysisProvenance | None = None
    request: UtilityPlacementRequest
    scope: UtilityPlacementBaseTarget
    base_target_id: _BaseTargetId
    period_ids: tuple[str, ...]
    period_weights: tuple[float, ...]
    units: PlacementUnitSystem = Field(default_factory=PlacementUnitSystem)
    best: UtilityPlacementCandidate
    alternatives: tuple[UtilityPlacementCandidate, ...] = ()
    termination: PlacementTermination
    diagnostics: tuple[CandidateDiagnostic, ...] = ()
    # Each winning period's levels, hot then cold, with the retargeted duty.
    retarget_comparison: tuple[UtilityPlacementRetargetRow, ...] = ()

    @field_validator("period_ids")
    @classmethod
    def _validate_period_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(period_id.strip() for period_id in value)
        if not normalized or any(not period_id for period_id in normalized):
            raise ValueError("period_ids must be non-empty")
        if len(set(normalized)) != len(normalized):
            raise ValueError("period_ids must be unique")
        return normalized

    @field_validator("period_weights")
    @classmethod
    def _validate_weights(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        normalized = tuple(require_finite(weight) for weight in value)
        if any(weight < 0.0 for weight in normalized):
            raise ValueError("period weights must be non-negative")
        if not any(weight > 0.0 for weight in normalized):
            raise ValueError("at least one period weight must be positive")
        return normalized

    @model_validator(mode="after")
    def _validate_result_metadata(self) -> Self:
        if self.scope is UtilityPlacementBaseTarget.AUTO:
            raise ValueError("result scope must be resolved")
        if len(self.period_ids) != len(self.period_weights):
            raise ValueError("period identifiers and weights must align")
        return self

    def retarget_frame(self) -> pd.DataFrame:
        """One row per placed level of each winning period: its side, name,
        kind and rank, its temperatures (degC), its duty from the optimiser
        and when the placed case is targeted again (kW), their difference
        (retargeted less optimiser), and whether it is a fallback."""
        columns = [
            "period_id",
            "side",
            "utility",
            "kind",
            "placement_rank",
            "supply_degC",
            "target_degC",
            "optimizer_duty_kW",
            "retargeted_duty_kW",
            "difference_kW",
            "fallback",
        ]
        rows = []
        for row in self.retarget_comparison:
            optimizer = _in(row.optimizer_duty, "kW")
            retargeted = _in(row.retargeted_duty, "kW")
            rows.append(
                {
                    "period_id": row.period_id,
                    "side": str(row.side),
                    "utility": row.utility,
                    "kind": str(row.kind),
                    "placement_rank": row.placement_rank,
                    "supply_degC": _in(row.supply_temperature, "degC"),
                    "target_degC": _in(row.target_temperature, "degC"),
                    "optimizer_duty_kW": optimizer,
                    "retargeted_duty_kW": retargeted,
                    "difference_kW": retargeted - optimizer,
                    "fallback": row.is_fallback,
                }
            )
        return pd.DataFrame(rows, columns=columns)


def _in(quantity: QuantityValue, unit: str) -> float:
    """``quantity`` in ``unit``."""
    return float(Value(quantity.value, unit=quantity.unit).to(unit))


class UtilityPlacementRequest(StrictFrozenModel):
    """Detached normalized request for utility-placement analysis."""

    isothermal_level_count: int
    sensible_level_count: int = 0
    hot_templates: tuple[UtilityLevelTemplate, ...] | None = None
    cold_templates: tuple[UtilityLevelTemplate, ...] | None = None
    base_target: UtilityPlacementBaseTarget = UtilityPlacementBaseTarget.AUTO
    zone: str | None = None
    period_ids: tuple[str, ...] | None = None
    maximum_duties: tuple[UtilityDutyLimit, ...] = ()
    tolerances: PlacementTolerances = Field(default_factory=PlacementTolerances)
    options: UtilityPlacementOptions = Field(default_factory=UtilityPlacementOptions)
    units: PlacementUnitSystem = Field(default_factory=PlacementUnitSystem)

    @property
    def uses_generated_pairs(self) -> bool:
        """Return whether count-generated hot/cold levels share coordinates."""
        return self.hot_templates is None and self.cold_templates is None

    @field_validator(
        "isothermal_level_count",
        "sensible_level_count",
        mode="before",
    )
    @classmethod
    def _validate_count_type(cls, value: object) -> object:
        return _strict_int(value)

    @field_validator("isothermal_level_count")
    @classmethod
    def _validate_isothermal_count(cls, value: int) -> int:
        if value < 2:
            raise ValueError("isothermal_level_count must be at least 2")
        return value

    @field_validator("sensible_level_count")
    @classmethod
    def _validate_sensible_count(cls, value: int) -> int:
        if value < 0:
            raise ValueError("sensible_level_count must be non-negative")
        return value

    @field_validator("period_ids")
    @classmethod
    def _validate_period_ids(
        cls, value: tuple[str, ...] | None
    ) -> tuple[str, ...] | None:
        if value is None:
            return None
        normalized = tuple(period_id.strip() for period_id in value)
        if not normalized or any(not period_id for period_id in normalized):
            raise ValueError("period_ids must be non-empty")
        if len(set(normalized)) != len(normalized):
            raise ValueError("period_ids must be unique")
        return normalized

    @model_validator(mode="after")
    def _validate_maximum_duties(self) -> Self:
        names = tuple(limit.name for limit in self.maximum_duties)
        if len(set(names)) != len(names):
            raise ValueError("maximum-duty utility names must be unique")
        if self.period_ids is not None and any(
            limit.period_ids != self.period_ids for limit in self.maximum_duties
        ):
            raise ValueError("maximum-duty periods must match request periods")
        return self


__all__ = [
    "CandidateDiagnostic",
    "CandidateVerification",
    "CoordinateKey",
    "DecodedPlacement",
    "DecodedUtilityLevel",
    "DecisionField",
    "DecisionCoordinate",
    "EffectiveUtilityTemplate",
    "PhysicalCoordinateBound",
    "PlacementFeasibilityEnvelope",
    "PlacementPeriodResult",
    "PlacementPeriodEnvelope",
    "PlacementTermination",
    "PlacementTolerances",
    "PlacementUnitSystem",
    "QuantityInterval",
    "QuantityValue",
    "TemplateBlueprintSet",
    "TemplateKey",
    "ThermodynamicCostBreakdown",
    "UtilityLevelKind",
    "UtilityLevelPeriodResult",
    "UtilityLevelTemplate",
    "UtilityDutyLimit",
    "UtilityPlacementBaseTarget",
    "UtilityPlacementCandidate",
    "UtilityPlacementLocalMethod",
    "UtilityPlacementOptimisationMethod",
    "UtilityPlacementOptions",
    "UtilityPlacementRequest",
    "UtilityPlacementModel",
    "UtilityPlacementResult",
    "UtilityPlacementRetargetRow",
    "UtilitySide",
    "UtilityTemplateBlueprint",
    "UtilityTemplateSet",
]
