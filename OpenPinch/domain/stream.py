"""Data model representing process and utility streams."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

import OpenPinch.domain.stream_value_state as _stream_value_state

from ._stream import profile as _stream_profile
from ._stream import segments as _stream_segments
from ._stream import thermodynamics as _stream_thermodynamics
from .configuration import tol
from .enums import FluidPhase
from .fluids import validate_coolprop_fluid_name
from .value import Value

if TYPE_CHECKING:
    from .stream_segment import StreamSegment as _StreamSegment

_TEMPERATURE_EQUAL_TOL = 1e-12
MaybeVU = Any


def _segment_type() -> type["_StreamSegment"]:
    """Return the segment class, which subclasses ``Stream`` and imports it here."""
    from .stream_segment import StreamSegment

    return StreamSegment


class _ValueField(property):
    """Stream property backed by one stream-owned :class:`Value` attribute.

    The getter returns the stored value, or a detached copy when ``copy`` is set.
    Settable fields route assignment through :meth:`Stream.set_value_attr`, which
    owns unit conversion, period handling, segment rules and derived updates.
    """

    def __init__(
        self,
        internal_name: str,
        unit: str | None,
        doc: str,
        *,
        settable: bool = False,
        copy: bool = False,
    ):
        if copy:

            def getter(stream: Stream) -> Optional[Value]:
                return stream._copy_value(getattr(stream, internal_name))

        else:

            def getter(stream: Stream) -> Optional[Value]:
                return getattr(stream, internal_name)

        super().__init__(getter, self._set if settable else None, None, doc)
        # A property subclass would otherwise report its class docstring.
        self.__doc__ = doc
        self.internal_name = internal_name
        self.unit = unit
        self.settable = settable
        self.public_name: str | None = None

    def __set_name__(self, owner: type, name: str) -> None:
        super().__set_name__(owner, name)
        self.public_name = name

    def _set(self, stream: Stream, value: MaybeVU) -> None:
        stream.set_value_attr(self.public_name, value)


def _is_default_number(value, default: float) -> bool:
    """Whether a constructor argument is not given: ``None`` or its plain
    numeric default."""
    return value is None or (
        isinstance(value, (int, float)) and float(value) == default
    )


class Stream:
    """Generic thermal stream used for both process and utility duties.

    A :class:`Stream` stores supply/target states together with derived values
    such as hot/cold classification, shifted temperature bounds, heat-capacity
    flow rate, and simple economic attributes. The same class is reused for
    process streams, utilities, and derived net streams created during site-
    level aggregation.
    """

    # === Value fields ===
    # Each unit-bearing field is declared once; the lookup tables below derive
    # from these declarations.

    supply_temperature = _ValueField(
        "_t_supply", "degC", "Supply temperature (e.g., degC).", settable=True
    )
    target_temperature = _ValueField(
        "_t_target", "degC", "Target temperature (e.g., degC).", settable=True
    )
    supply_pressure = _ValueField(
        "_p_supply", "kPa", "Supply pressure (e.g., kPa).", settable=True
    )
    target_pressure = _ValueField(
        "_p_target", "kPa", "Target pressure (e.g., kPa).", settable=True
    )
    supply_enthalpy = _ValueField(
        "_h_supply", "kJ/kg", "Supply enthalpy (e.g., kJ/kg).", settable=True
    )
    target_enthalpy = _ValueField(
        "_h_target", "kJ/kg", "Target enthalpy (e.g., kJ/kg).", settable=True
    )
    delta_t_contribution = _ValueField(
        "_dt_cont",
        "delta_degC",
        "Preserved base delta-T contribution before any zone multiplier.",
        settable=True,
    )
    heat_flow = _ValueField(
        "_heat_flow",
        "kW",
        "Stream heat flow view over a scalar or multiperiod duty value.",
        settable=True,
    )
    maximum_heat_flow = _ValueField(
        "_maximum_heat_flow",
        "kW",
        "Optional scalar or period-aware upper bound on utility duty.",
        settable=True,
        copy=True,
    )
    heat_transfer_coefficient = _ValueField(
        "_htc",
        "kW/m^2/delta_degC",
        "Heat transfer coefficient (e.g., kW/m^2/K).",
        settable=True,
    )
    price = _ValueField(
        "_price", "$/MW/h", "Unit energy price (e.g., $/MWh).", settable=True, copy=True
    )
    effective_delta_t_contribution = _ValueField(
        "_dt_cont_act",
        "delta_degC",
        "Effective delta-T contribution used in shifted-temperature calculations.",
    )
    minimum_temperature = _ValueField(
        "_t_min",
        "degC",
        "Minimum temperature (supply or target depending on hot/cold).",
        copy=True,
    )
    maximum_temperature = _ValueField(
        "_t_max",
        "degC",
        "Maximum temperature (supply or target depending on hot/cold).",
        copy=True,
    )
    shifted_minimum_temperature = _ValueField(
        "_t_min_star", "degC", "Shifted minimum temperature.", copy=True
    )
    shifted_maximum_temperature = _ValueField(
        "_t_max_star", "degC", "Shifted maximum temperature.", copy=True
    )
    heat_capacity_flowrate = _ValueField(
        "_cp", "kW/delta_degC", "Heat capacity flowrate (e.g., kW/K).", copy=True
    )
    heat_transfer_resistance = _ValueField(
        "_htr",
        "m^2*delta_degC/kW",
        "Heat transfer resistance (e.g., m^2.K/kW).",
        copy=True,
    )
    utility_cost = _ValueField("_cost", "$/h", "Utility cost (e.g., $/y).", copy=True)
    resistance_capacity_product = _ValueField(
        "_rcp_prod",
        "m^2",
        "Resistance-capacity product (1/heat transfer rate).",
        copy=True,
    )
    entropic_mean_temperature = _ValueField(
        "_t_entr_mean",
        None,
        "Entropic mean temperature of supply and target temperatures.",
        copy=True,
    )

    _VALUE_FIELDS = {
        name: field
        for name, field in dict(locals()).items()
        if isinstance(field, _ValueField)
    }
    _VALUE_UNITS = {
        field.internal_name: field.unit
        for field in _VALUE_FIELDS.values()
        if field.unit is not None
    }
    _CORE_VALUE_ATTRS = tuple(
        field.internal_name for field in _VALUE_FIELDS.values() if field.settable
    )
    _DERIVED_VALUE_ATTRS = tuple(
        field.internal_name for field in _VALUE_FIELDS.values() if not field.settable
    )
    _PUBLIC_VALUE_ATTRS = {
        name: field.internal_name for name, field in _VALUE_FIELDS.items()
    }
    _PUBLIC_ATTRS = {
        **_PUBLIC_VALUE_ATTRS,
        "name": "_name",
        "is_process_stream": "_is_process_stream",
        "fluid_name": "_fluid_name",
        "fluid_phase": "_fluid_phase",
        "num_periods": "_num_periods",
        "stream_type": "_type",
        "is_active": "_active",
        "delta_t_contribution_multiplier": "_dt_cont_multiplier",
        "delta_t_contribution_multiplier_locked": "_dt_cont_multiplier_locked",
    }
    _RETIRED_PUBLIC_ATTRS = frozenset(
        {
            "t_supply",
            "t_target",
            "p_supply",
            "p_target",
            "h_supply",
            "h_target",
            "dt_cont",
            "dt_cont_act",
            "dt_cont_multiplier",
            "dt_cont_multiplier_locked",
            "htc",
            "htr",
            "ut_cost",
            "CP",
            "rCP",
            "t_min",
            "t_max",
            "t_min_star",
            "t_max_star",
            "t_entr_mean",
            "type",
            "active",
        }
    )

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._RETIRED_PUBLIC_ATTRS:
            raise AttributeError(
                f"Stream has no attribute {name!r}; use the descriptive runtime name."
            )
        super().__setattr__(name, value)

    def __deepcopy__(self, memo) -> Stream:
        """Copy the stored state directly, without re-deriving any property."""
        copied = object.__new__(type(self))
        memo[id(self)] = copied
        copied.__dict__ = {
            name: deepcopy(value, memo) for name, value in self.__dict__.items()
        }
        return copied

    def __init__(
        self,
        name: str = "Stream",
        supply_temperature: Optional[MaybeVU] = None,
        target_temperature: Optional[MaybeVU] = None,
        supply_pressure: Optional[MaybeVU] = None,
        target_pressure: Optional[MaybeVU] = None,
        supply_enthalpy: Optional[MaybeVU] = None,
        target_enthalpy: Optional[MaybeVU] = None,
        delta_t_contribution: MaybeVU = 0.0,
        delta_t_contribution_multiplier: float = 1.0,
        heat_flow: MaybeVU = 0.0,
        maximum_heat_flow: Optional[MaybeVU] = None,
        heat_transfer_coefficient: MaybeVU = 1.0,
        price: Optional[MaybeVU] = None,
        is_process_stream: bool = True,
        fluid_name: Optional[str] = None,
        fluid_phase: Optional[str | FluidPhase] = None,
        segments: list[object] | tuple[object, ...] | None = None,
        emission_factor: float = 0.0,
    ):
        """Initialise a stream and infer hot/cold classification."""
        arguments = locals()
        # CO2 per kWh a utility delivers (kg/kWh); a process stream has none.
        self._emission_factor = float(emission_factor)
        self._segments: tuple[_StreamSegment, ...] = ()
        self._segment_targeting_fractions: dict[int, tuple[float, ...]] = {}
        self._allow_targeting_segment_duties = False
        self._syncing_segments = False
        self._name = name
        self._is_process_stream = bool(is_process_stream)
        self._fluid_name = self._normalise_fluid_name(fluid_name)
        self._fluid_phase = self._normalise_fluid_phase(fluid_phase)
        self._active = True
        self._dt_cont_multiplier_locked = False
        # 0 is a valid multiplier (no shift); only a missing one defaults to 1.
        multiplier = (
            1.0
            if delta_t_contribution_multiplier is None
            else float(delta_t_contribution_multiplier)
        )
        if not math.isfinite(multiplier) or multiplier < 0.0:
            raise ValueError(
                "delta_t_contribution_multiplier must be finite and non-negative."
            )
        self._dt_cont_multiplier = multiplier
        self._numeric_revision = 0

        self._period_ids: dict[str, int] | None = None
        self._weights: np.ndarray | None = None

        self._num_periods: int | None = None
        self._type: str | None = None

        for attr_name in (*self._CORE_VALUE_ATTRS, *self._DERIVED_VALUE_ATTRS):
            setattr(self, attr_name, None)
        for public_name, field in self._VALUE_FIELDS.items():
            if field.settable:
                self.set_value_attr(
                    public_name, arguments[public_name], update_derived=False
                )
        self._validate_num_periods()
        self._calculate_missing_properties()
        self.update_derived_properties()
        if segments is not None:
            self.replace_segments(segments)
            if price is not None:
                self.price = price
            # The parent's contribution and coefficient, when given, apply to
            # every segment, as the price does; they were dropped, and the
            # segments came out at 0 and 1 (review finding 20).
            if not _is_default_number(delta_t_contribution, 0.0):
                self.delta_t_contribution = delta_t_contribution
            if not _is_default_number(heat_transfer_coefficient, 1.0):
                self.update_segments(
                    {
                        index: {"heat_transfer_coefficient": heat_transfer_coefficient}
                        for index in range(len(self._segments))
                    }
                )

    # === Core Properties ===

    @property
    def name(self) -> str:
        """Stream name."""
        return self._name

    @name.setter
    def name(self, value: str):
        """Set the display name used for reporting and graph labels."""
        self._name = value

    @property
    def emission_factor(self) -> float:
        """CO2 emitted per kWh a utility delivers (kg/kWh); 0 for a process
        stream."""
        return self._emission_factor

    @property
    def is_process_stream(self) -> bool:
        """Process or utility stream."""
        return self._is_process_stream

    @is_process_stream.setter
    def is_process_stream(self, value: bool):
        """Mark whether the stream is treated as process-side or utility-side."""
        self._is_process_stream = value
        for segment in self._segments:
            segment._is_process_stream = value

    @property
    def fluid_name(self) -> Optional[str]:
        """CoolProp fluid name or mixture specification."""
        return self._fluid_name

    @fluid_name.setter
    def fluid_name(self, value: Optional[str]):
        self._fluid_name = self._normalise_fluid_name(value)
        for segment in self._segments:
            segment._fluid_name = self._fluid_name

    @property
    def fluid_phase(self) -> Optional[str]:
        """Optional fluid-phase flag: sol, sle, liq, vle, sve, or gas."""
        return self._fluid_phase

    @fluid_phase.setter
    def fluid_phase(self, value: Optional[str | FluidPhase]):
        self._fluid_phase = self._normalise_fluid_phase(value)
        for segment in self._segments:
            segment._fluid_phase = self._fluid_phase

    @property
    def segments(self) -> tuple["_StreamSegment", ...]:
        """Ordered immutable view of the stream's piecewise thermal segments."""
        return self._segments

    @property
    def has_segments(self) -> bool:
        """Return whether this physical stream has an explicit thermal profile."""
        return bool(self._segments)

    @property
    def segment_count(self) -> int:
        """Return the number of explicit thermal segments."""
        return len(self._segments)

    @property
    def stream_type(self) -> Optional[str]:
        """Stream type (Hot, Cold, Both)."""
        return self._type

    @property
    def num_periods(self) -> Optional[int]:
        """Number of periods."""
        return self._num_periods

    @property
    def period_ids(self) -> dict[str, int] | None:
        return self._period_ids

    @property
    def weights(self) -> np.ndarray | None:
        return self._weights

    @property
    def delta_t_contribution_multiplier(self) -> float:
        """Effective delta-T contribution used in shifted-temperature calculations."""
        return self._dt_cont_multiplier

    @delta_t_contribution_multiplier.setter
    def delta_t_contribution_multiplier(self, value: float):
        """Set the effective shifted-temperature contribution in active use."""
        if not self._dt_cont_multiplier_locked:
            self._dt_cont_multiplier = float(value)
            for segment in self._segments:
                segment._dt_cont_multiplier = self._dt_cont_multiplier
                segment.update_derived_properties()
            self._bump_numeric_revision()
            self.update_derived_properties()
        else:
            warnings.warn(
                "Attempted to change delta_t_contribution_multiplier, but it is "
                "locked. "
                "No changes were made."
            )

    @property
    def delta_t_contribution_multiplier_locked(self) -> bool:
        """Whether the delta-T contribution multiplier is locked against changes."""
        return self._dt_cont_multiplier_locked

    @delta_t_contribution_multiplier_locked.setter
    def delta_t_contribution_multiplier_locked(self, value: bool):
        """Lock or unlock the delta-T contribution multiplier."""
        self._dt_cont_multiplier_locked = bool(value)

    @property
    def is_active(self) -> bool:
        """Whether the stream is active in analysis."""
        return self._active

    @is_active.setter
    def is_active(self, value: bool):
        """Activate or deactivate the stream for downstream analysis."""
        self._active = bool(value)
        for segment in self._segments:
            segment._active = self._active
            segment._bump_numeric_revision()
        self._bump_numeric_revision()

    # === Methods ===

    def set_value_attr(
        self,
        attr_name: str,
        value: float | Value | np.ndarray | Mapping | None,
        update_derived: bool = True,
    ) -> None:
        internal_name = self._resolve_attr_name(attr_name)
        if (
            self.has_segments
            and not self._syncing_segments
            and internal_name in {"_dt_cont", "_price"}
        ):
            self._update_all_segments_value_attr(attr_name, value)
            return
        if (
            self.has_segments
            and not self._syncing_segments
            and internal_name in {"_t_supply", "_t_target", "_heat_flow", "_htc"}
        ):
            raise ValueError(
                f"{attr_name!r} is derived for segmented stream {self.name!r}; "
                "update a segment or replace the complete profile instead."
            )
        if value is None:
            setattr(self, internal_name, None)
            self._bump_numeric_revision()
            if update_derived:
                self.update_derived_properties()
            return

        parsed = self._coerce_to_value(value, internal_name)
        if parsed.num_periods == 1 and self._num_periods not in (None, 0, 1):
            parsed = Value(
                np.full(int(self._num_periods), float(parsed.value), dtype=float),
                unit=parsed.unit,
            )
        if self._weights is None or (
            len(self._weights) == 1 and len(self._weights) != parsed.num_periods
        ):
            self._num_periods = parsed.num_periods
            self._period_ids = {str(i): i for i in range(self._num_periods)}
            self._weights = np.ones(self._num_periods, dtype=float)

        if len(self._weights) > 1 and len(self._weights) != parsed.num_periods:
            raise ValueError("Weights length must match the number of periods.")

        owned_value = parsed.to(self._VALUE_UNITS[internal_name])
        setattr(self, internal_name, self._read_only_value(owned_value))
        self._bump_numeric_revision()
        self._validate_num_periods()
        if update_derived:
            self.update_derived_properties()

    @classmethod
    def _normalise_fluid_name(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        if not text:
            return None
        validate_coolprop_fluid_name(text)
        return text

    @classmethod
    def _normalise_fluid_phase(cls, value: Optional[str | FluidPhase]) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip().lower()
        if not text:
            return None
        try:
            return FluidPhase.from_code_or_description(value).name
        except ValueError as exc:
            valid = ", ".join(phase.name for phase in FluidPhase)
            raise ValueError(f"fluid_phase must be one of: {valid}.") from exc

    def set_value_attr_at_idx(
        self,
        attr_name: str,
        value: float | Value | np.ndarray = None,
        idx: int = 0,
        update_derived: bool = True,
    ):
        internal_name = self._resolve_attr_name(attr_name)
        if (
            self.has_segments
            and not self._syncing_segments
            and internal_name in {"_dt_cont", "_price"}
        ):
            self._update_all_segments_value_attr(attr_name, value, idx=idx)
            return
        if (
            self.has_segments
            and not self._syncing_segments
            and internal_name in {"_t_supply", "_t_target", "_heat_flow", "_htc"}
        ):
            raise ValueError(
                f"{attr_name!r} is derived for segmented stream {self.name!r}; "
                "update a segment or replace the complete profile instead."
            )
        if internal_name not in self._CORE_VALUE_ATTRS:
            raise ValueError(
                f"Attribute '{attr_name}' is not a mutable state property of Stream."
            )

        current = getattr(self, internal_name)
        if current is None:
            current = Value(0.0, unit=self._VALUE_UNITS[internal_name])
        else:
            current = current.mutable_copy()

        target_size = max(self._period_vector_size(), self._num_periods or 1)
        if current.num_periods == 1 and target_size > 1:
            current = Value(
                np.full(target_size, float(current.value), dtype=float),
                unit=current.unit,
            )

        current[idx if current.num_periods > 1 else 0] = value
        self._set_internal_value_attr(
            internal_name,
            current,
            update_derived=update_derived,
        )

    def _coerce_to_value(self, value, attr_name: str) -> Value | None:
        return _stream_value_state.coerce_to_value(
            value,
            target_unit=self._VALUE_UNITS[attr_name],
        )

    def _calculate_missing_properties(self) -> None:
        """Calculate any missing core properties from available data."""
        completed = _stream_thermodynamics.complete_core_state(
            t_supply=self._t_supply,
            t_target=self._t_target,
            dt_cont=self._dt_cont,
            heat_flow=self._heat_flow,
            htc=self._htc,
            price=self._price,
            value_units=self._VALUE_UNITS,
            stream_name=self._name,
            state_size=self._period_vector_size(),
            temperature_equal_tol=_TEMPERATURE_EQUAL_TOL,
        )
        self._t_supply = completed.t_supply
        self._t_target = completed.t_target
        self._dt_cont = completed.dt_cont
        self._heat_flow = completed.heat_flow
        self._htc = completed.htc
        self._price = completed.price
        self._freeze_owned_values()

    def update_derived_properties(self) -> None:
        derived = _stream_thermodynamics.derive_stream_state(
            t_supply=self._t_supply,
            t_target=self._t_target,
            dt_cont=self._dt_cont,
            dt_cont_multiplier=self._dt_cont_multiplier,
            heat_flow=self._heat_flow,
            htc=self._htc,
            price=self._price,
            value_units=self._VALUE_UNITS,
            stream_name=self._name,
            state_size=self._period_vector_size(),
            temperature_equal_tol=_TEMPERATURE_EQUAL_TOL,
        )
        self._type = derived.stream_type
        self._dt_cont_act = derived.dt_cont_act
        self._t_min = derived.t_min
        self._t_max = derived.t_max
        self._t_min_star = derived.t_min_star
        self._t_max_star = derived.t_max_star
        self._t_entr_mean = derived.t_entr_mean
        self._cp = derived.cp
        self._htr = derived.htr
        self._rcp_prod = derived.rcp_prod
        self._cost = derived.cost
        self._freeze_owned_values()
        self._bump_numeric_revision()

    def _validate_num_periods(self):
        self._num_periods = _stream_value_state.validate_num_periods(
            (getattr(self, attr) for attr in self._CORE_VALUE_ATTRS),
            stream_name=self._name,
        )

    def invert(self) -> None:
        """Flip a utility stream into its generating process-stream analogue."""
        if self._is_process_stream:
            raise ValueError(
                "Logic error: Process streams cannot be inverted; only utility "
                "streams may be inverted for generation."
            )
        if self.has_segments:
            inverted_segments = []
            for segment in reversed(self._segments):
                candidate = self._detached_segment(segment)
                candidate._t_supply, candidate._t_target = (
                    candidate._t_target,
                    candidate._t_supply,
                )
                candidate._p_supply, candidate._p_target = (
                    candidate._p_target,
                    candidate._p_supply,
                )
                candidate._h_supply, candidate._h_target = (
                    candidate._h_target,
                    candidate._h_supply,
                )
                candidate._is_process_stream = True
                candidate.update_derived_properties()
                inverted_segments.append(candidate)
            self._is_process_stream = True
            # A utility may have no duty, in some period or in all.
            allowed = self._allow_targeting_segment_duties
            self._allow_targeting_segment_duties = True
            try:
                self.replace_segments(inverted_segments)
            finally:
                self._allow_targeting_segment_duties = allowed
            return
        self._t_supply, self._t_target = self._t_target, self._t_supply
        self._p_supply, self._p_target = self._p_target, self._p_supply
        self._h_supply, self._h_target = self._h_target, self._h_supply
        self._is_process_stream = True
        self._bump_numeric_revision()
        self.update_derived_properties()

    def get_period_index(self, period_id: str | None = None) -> int:
        if self._period_ids is None or period_id is None:
            return 0
        resolved_period_id = str(period_id)
        if resolved_period_id not in self._period_ids:
            raise ValueError(
                f"Unknown period_id {resolved_period_id!r}. "
                f"Available periods: {', '.join(self._period_ids.keys())}."
            )
        return int(self._period_ids[resolved_period_id])

    def resolve_attr(self, attr_name: str, period_id: str | None = None):
        value = getattr(self, self._resolve_attr_name(attr_name))
        if isinstance(value, Value):
            return float(value[self.get_period_index(period_id)].value)
        return value

    def set_attr_for_period(
        self,
        attr_name: str,
        value,
        *,
        period_id: str | None = None,
    ) -> None:
        self.set_value_attr_at_idx(
            attr_name,
            value,
            idx=self.get_period_index(period_id),
        )

    def _get_period_context(self) -> tuple[dict[str, int] | None, np.ndarray | None]:
        return self._period_ids, self._weights

    def set_period_context(
        self,
        period_ids: dict[str, int] | list[str] | tuple[str, ...] | None,
        weights: np.ndarray | list[float] | tuple[float, ...] | None,
        num_periods: int | None,
    ) -> None:
        self._period_ids = self._normalise_period_ids(period_ids)
        if self._period_ids is None:
            self._weights = None
            self._num_periods = None
            self._bump_numeric_revision()
            for segment in self._segments:
                segment.set_period_context(None, None, None)
            return
        self._weights = _stream_value_state.resolve_period_weights(
            self._period_ids,
            weights,
        )
        self._num_periods = len(self._period_ids)
        self._bump_numeric_revision()
        for segment in self._segments:
            segment.set_period_context(
                period_ids=period_ids,
                weights=weights,
                num_periods=num_periods,
            )

    def _update_all_segments_value_attr(
        self,
        attr_name: str,
        value: float | Value | np.ndarray | Mapping | None,
        *,
        idx: int | None = None,
    ) -> None:
        """Delegate an all-child value mutation to the transaction owner."""
        _stream_segments.update_all_value_attributes(self, attr_name, value, idx=idx)

    def _update_segments_transaction(
        self,
        updates: Mapping[int, Mapping[str, object]],
        *,
        idx: int | None = None,
    ) -> None:
        """Delegate sparse child updates to the transaction owner."""
        _stream_segments.update_transaction(self, updates, idx=idx)

    def _set_segmented_total_heat_flow_at_idx(
        self,
        value: float,
        *,
        idx: int | None,
    ) -> None:
        """Scale child duties so their aggregate equals one targeting duty."""
        _stream_segments.set_total_heat_flow_at_idx(self, value, idx=idx)

    def replace_segments(self, segments) -> None:
        """Normalize and atomically replace the piecewise profile."""
        _stream_segments.replace(self, segments, segment_type=_segment_type())

    def update_segment(self, index: int, **changes) -> None:
        """Apply one segment update transactionally and revalidate the profile."""
        self.update_segments({index: changes})

    def update_segments(self, updates: Mapping[int, Mapping[str, object]]) -> None:
        """Atomically apply sparse attribute changes to ordered child segments."""
        if not isinstance(updates, Mapping):
            raise TypeError("updates must map segment indexes to attribute mappings.")
        if not updates:
            return
        self._update_segments_transaction(updates)

    @classmethod
    def from_temperature_heat_profile(
        cls,
        *,
        name: str,
        points,
        heat_scale: float = 1.0,
        heat_unit: str = "kW",
        dt_diff_max: float | None = None,
        **stream_kwargs,
    ) -> "Stream":
        """Build one segmented stream from ordered ``[heat, temperature]`` points."""
        specs = _stream_profile.temperature_heat_segment_specs(
            name=name,
            points=points,
            heat_scale=heat_scale,
            heat_unit=heat_unit,
            dt_diff_max=dt_diff_max,
            tolerance=tol,
        )
        common = dict(stream_kwargs)
        segment_kwargs = {
            key: common[key]
            for key in (
                "supply_pressure",
                "target_pressure",
                "delta_t_contribution",
                "delta_t_contribution_multiplier",
                "heat_transfer_coefficient",
                "price",
                "is_process_stream",
                "fluid_name",
                "fluid_phase",
            )
            if key in common
        }
        segment_type = _segment_type()
        segments = [
            segment_type(
                name=spec.name,
                supply_temperature=spec.t_supply,
                target_temperature=spec.t_target,
                heat_flow=spec.heat_flow,
                segment_index=spec.segment_index,
                **segment_kwargs,
            )
            for spec in specs
        ]
        return cls(name=name, segments=segments, **common)

    @staticmethod
    def _detached_segment(segment: "_StreamSegment") -> "_StreamSegment":
        return _stream_segments.detached(segment, segment_type=_segment_type())

    def _validate_segments(self, segments: tuple["_StreamSegment", ...]) -> None:
        _stream_segments.validate(self, segments)

    def _sync_aggregate_from_segments(self) -> None:
        _stream_segments.sync_aggregate(self)

    def _bump_numeric_revision(self) -> None:
        self._numeric_revision = getattr(self, "_numeric_revision", 0) + 1

    def _period_vector_size(self) -> int:
        return _stream_value_state.period_vector_size(
            getattr(self, attr) for attr in self._CORE_VALUE_ATTRS
        )

    def _value_array(self, value: Value | None, *, size: int) -> np.ndarray:
        return _stream_value_state.value_array(
            value,
            size=size,
            stream_name=self._name,
        )

    def _build_value(self, magnitudes, *, unit: str) -> Value:
        return _stream_value_state.build_value(magnitudes, unit=unit)

    def _copy_value(self, value: Value | None) -> Value | None:
        return _stream_value_state.copy_value(value)

    @staticmethod
    def _read_only_value(value: Value | None) -> Value | None:
        if value is None:
            return None
        return value._make_read_only(
            "Stream-owned Value is read-only; assign the stream property, call "
            "set_value_attr_at_idx, or use update_segment(s)."
        )

    def _freeze_owned_values(self) -> None:
        for attr_name in (*self._CORE_VALUE_ATTRS, *self._DERIVED_VALUE_ATTRS):
            value = getattr(self, attr_name, None)
            if isinstance(value, Value):
                self._read_only_value(value)

    def _resolve_attr_name(self, attr_name: str) -> str:
        if attr_name in self._PUBLIC_ATTRS:
            return self._PUBLIC_ATTRS[attr_name]
        raise AttributeError(f"Stream has no attribute {attr_name!r}.")

    def _set_internal_value_attr(
        self,
        internal_name: str,
        value: float | Value | np.ndarray | Mapping | None,
        *,
        update_derived: bool = True,
    ) -> None:
        public_name = next(
            (
                name
                for name, candidate in self._PUBLIC_VALUE_ATTRS.items()
                if candidate == internal_name
            ),
            None,
        )
        if public_name is None:
            raise AttributeError(f"Stream has no mutable state {internal_name!r}.")
        self.set_value_attr(public_name, value, update_derived=update_derived)

    @staticmethod
    def _is_period_value_data(value: Mapping) -> bool:
        return _stream_value_state.is_period_value_data(value)

    @staticmethod
    def _normalise_period_ids(
        period_ids: dict[str, int] | list[str] | tuple[str, ...] | None,
    ) -> dict[str, int] | None:
        return _stream_value_state.normalise_period_ids(period_ids)

    @staticmethod
    def _normalise_weights(
        weights,
        *,
        expected_len: int,
    ) -> np.ndarray | None:
        return _stream_value_state.normalise_weights(
            weights,
            expected_len=expected_len,
        )


__all__ = ["Stream"]
