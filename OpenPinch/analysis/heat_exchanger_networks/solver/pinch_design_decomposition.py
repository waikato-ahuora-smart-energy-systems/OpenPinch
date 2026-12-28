"""Private pinch-design-method decomposition contract.

This module adapts an OpenPinch :class:`PinchProblem` into the validated
above-/below-pinch fields required by the migrated PDM equation model. It keeps
the solver-array ordering contract at the synthesis boundary, but delegates
pinch target arithmetic to the OpenPinch direct-integration service operating
on copied :class:`Zone` and :class:`Stream` objects.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import deepcopy
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ....analysis.targeting.direct import (
    compute_direct_integration_targets,
)
from ....domain.configuration import tol
from ....domain.enums import ProblemTableLabel
from ....domain.problem_table import ProblemTable
from ....domain.stream import Stream
from ....domain.stream_collection import StreamCollection
from ....domain.zone import Zone
from ..indexing import ordered_mapping_keys
from ..prepared_problem import PreparedProblem
from .arrays import (
    MINIMUM_PAIR_APPROACH,
    PreparedSolverArrays,
    _temperature_contribution,
    _value,
    heat_pump_stream_keys,
    problem_to_solver_arrays,
)

PinchLocation = Literal["above", "below"]
StageSelection = Literal["automated"] | tuple[int, int]

# Heat (kW) a case's cascade may carry at the process pinch and still be split
# there. A target sized to its pocket leaves its rounding, up to about 1e-4 kW.
PINCH_CROSSING_TOLERANCE = 1e-3

_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True, validate_assignment=True)


class PinchDesignTarget(BaseModel):
    """Semantic OpenPinch target values used by PDM decomposition."""

    model_config = _MODEL_CONFIG

    period_id: str
    period_idx: int
    hot_utility_target: float
    cold_utility_target: float
    heat_recovery_target: float
    hot_pinch: float | None
    cold_pinch: float | None
    shifted_pinch_temperature: float | None
    # Each utility's targeted duty (kW), in the decomposition's utility order.
    hot_utility_level_targets: tuple[float, ...] = ()
    cold_utility_level_targets: tuple[float, ...] = ()
    target_access_contract: tuple[str, ...] = Field(
        default=(
            "OpenPinch direct_heat_integration on copied Zone",
            "Zone.process_streams",
            "Stream.effective_delta_t_contribution times the dt_cont multiplier",
        )
    )

    @field_validator(
        "hot_utility_target",
        "cold_utility_target",
        "heat_recovery_target",
    )
    @classmethod
    def _finite_target(cls, value: float) -> float:
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("pinch target values must be finite")
        return value

    @field_validator("period_idx")
    @classmethod
    def _non_negative_period_idx(cls, value: int) -> int:
        value = int(value)
        if value < 0:
            raise ValueError("period_idx must be non-negative")
        return value

    @field_validator("period_id")
    @classmethod
    def _non_empty_period_id(cls, value: str) -> str:
        value = str(value).strip()
        if not value:
            raise ValueError("period_id must be non-empty")
        return value

    @field_validator("hot_pinch", "cold_pinch", "shifted_pinch_temperature")
    @classmethod
    def _optional_finite_target(cls, value: float | None) -> float | None:
        if value is None:
            return None
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("pinch temperatures must be finite when supplied")
        return value


class PinchDesignDecomposition(BaseModel):
    """OpenPinch-native PDM fields that shape downstream TDM/ESM tasks."""

    model_config = _MODEL_CONFIG

    pinch_location: PinchLocation
    period_targets: tuple[PinchDesignTarget, ...]
    z_i_active: tuple[int, ...]
    z_j_active: tuple[int, ...]
    z_i_active_by_period: tuple[tuple[int, ...], ...]
    z_j_active_by_period: tuple[tuple[int, ...], ...]
    clipped_hot_supply_temperatures_by_period: tuple[tuple[float, ...], ...]
    clipped_hot_target_temperatures_by_period: tuple[tuple[float, ...], ...]
    clipped_cold_supply_temperatures_by_period: tuple[tuple[float, ...], ...]
    clipped_cold_target_temperatures_by_period: tuple[tuple[float, ...], ...]
    S: int
    K: int
    manual_stage_selection: tuple[int, int] | None
    hot_stream_identities: tuple[str, ...]
    cold_stream_identities: tuple[str, ...]
    hot_utility_identities: tuple[str, ...] = ()
    cold_utility_identities: tuple[str, ...] = ()
    unit_conventions: dict[str, str]
    dt_cont_convention: str

    @field_validator(
        "z_i_active",
        "z_j_active",
        "z_i_active_by_period",
        "z_j_active_by_period",
    )
    @classmethod
    def _binary_flags(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        nested = bool(value and isinstance(value[0], tuple))
        rows = value if nested else (value,)
        flags = tuple(tuple(int(item) for item in row) for row in rows)
        if any(item not in {0, 1} for row in flags for item in row):
            raise ValueError("PDM active-stream flags must be binary")
        return flags if nested else flags[0]

    @field_validator(
        "clipped_hot_supply_temperatures_by_period",
        "clipped_hot_target_temperatures_by_period",
        "clipped_cold_supply_temperatures_by_period",
        "clipped_cold_target_temperatures_by_period",
    )
    @classmethod
    def _finite_temperature_tuple(
        cls,
        value: tuple[tuple[float, ...], ...],
    ) -> tuple[tuple[float, ...], ...]:
        temperatures = tuple(tuple(float(item) for item in row) for row in value)
        if any(not np.isfinite(item) for row in temperatures for item in row):
            raise ValueError("PDM clipped stream temperatures must be finite")
        return temperatures

    @model_validator(mode="after")
    def _consistent_stage_count(self) -> "PinchDesignDecomposition":
        if self.S < 0:
            raise ValueError("PDM stage count S must be non-negative")
        if self.K != self.S + 1:
            raise ValueError("PDM boundary count K must equal S + 1")
        if len(self.z_i_active) != len(self.hot_stream_identities):
            raise ValueError("hot active flags must match hot stream identities")
        if len(self.z_j_active) != len(self.cold_stream_identities):
            raise ValueError("cold active flags must match cold stream identities")
        period_count = len(self.period_targets)
        if period_count == 0:
            raise ValueError("PDM period_targets must be non-empty")
        period_fields = (
            self.z_i_active_by_period,
            self.z_j_active_by_period,
            self.clipped_hot_supply_temperatures_by_period,
            self.clipped_hot_target_temperatures_by_period,
            self.clipped_cold_supply_temperatures_by_period,
            self.clipped_cold_target_temperatures_by_period,
        )
        if any(len(field) != period_count for field in period_fields):
            raise ValueError("PDM period-indexed fields must match period_targets")
        if tuple(target.period_idx for target in self.period_targets) != tuple(
            range(period_count)
        ):
            raise ValueError("PDM period targets must be ordered by period_idx")
        if len({target.period_id for target in self.period_targets}) != period_count:
            raise ValueError("PDM period target identities must be unique")
        if any(
            len(row) != len(self.hot_stream_identities)
            for row in (
                *self.z_i_active_by_period,
                *self.clipped_hot_supply_temperatures_by_period,
                *self.clipped_hot_target_temperatures_by_period,
            )
        ):
            raise ValueError("hot period fields must match hot stream identities")
        if any(
            len(row) != len(self.cold_stream_identities)
            for row in (
                *self.z_j_active_by_period,
                *self.clipped_cold_supply_temperatures_by_period,
                *self.clipped_cold_target_temperatures_by_period,
            )
        ):
            raise ValueError("cold period fields must match cold stream identities")
        return self


def build_pinch_design_decomposition(
    problem: PreparedProblem,
    dTmin: float,
    *,
    pinch_location: PinchLocation,
    stage_selection: StageSelection = "automated",
) -> PinchDesignDecomposition:
    """Return PDM decomposition fields from OpenPinch-owned problem state.

    The stable contract is prepared ``PinchProblem`` in, copied and
    convention-normalized ``Zone`` targeting, and identity-preserving structural
    PDM fields out. The helper is private so it cannot become a public synthesis
    entry point or bypass the migration replacement gate.
    """

    if pinch_location not in {"above", "below"}:
        raise ValueError("pinch_location must be 'above' or 'below'.")

    arrays = problem_to_solver_arrays(problem, dTmin)
    period_targets = _calculate_openpinch_targets(
        problem,
        dTmin=float(dTmin),
        hot_utilities=tuple(arrays.utility_identities["hot_utilities"]),
        cold_utilities=tuple(arrays.utility_identities["cold_utilities"]),
    )
    return _build_decomposition(
        arrays=arrays,
        period_targets=period_targets,
        dTmin=float(dTmin),
        pinch_location=pinch_location,
        stage_selection=stage_selection,
        partner_leasts=_partner_leasts(problem.master_zone, dTmin=float(dTmin)),
    )


def _calculate_openpinch_targets(
    problem: PreparedProblem,
    *,
    dTmin: float,
    hot_utilities: tuple[str, ...] = (),
    cold_utilities: tuple[str, ...] = (),
) -> tuple[PinchDesignTarget, ...]:
    zone = _zone_with_hen_dt_contribution(problem, dTmin=dTmin)
    if zone.config.hens.utility_placement == "temperature":
        # The least valuable level first, whatever order the case's own
        # targets go in. The zone and its config are a detached copy.
        zone.config.update_values(DIRECT_UTILITY_ORDER="temperature")
    # A heat pump's condenser and evaporator, each sized to its pocket, make
    # pinches of their own. The case is split at the process pinch: the
    # pinch of the same zone without the heat pump's streams.
    process = _without_streams(zone, heat_pump_stream_keys(problem))
    period_ids = ordered_mapping_keys(zone.period_ids or {"0": 0})
    for utility in (*zone.hot_utilities, *zone.cold_utilities):
        for period_idx in range(len(period_ids)):
            if (
                utility.has_segments
                and _value(utility.heat_flow, "kW", period_idx=period_idx) <= tol
            ):
                # Its price is weighted by its segments' duties: one an
                # earlier target left unused would be free here.
                utility._set_segmented_total_heat_flow_at_idx(1.0, idx=period_idx)
    targets = []
    for period_idx, period_id in enumerate(period_ids):
        target = compute_direct_integration_targets(
            zone,
            args={"period_id": period_id},
        )
        split = (
            target
            if process is None
            else compute_direct_integration_targets(
                process, args={"period_id": period_id}
            )
        )
        shifted_pinch_temperature = _shifted_pinch_temperature(
            hot_utility_target=split.hot_utility_target,
            cold_utility_target=split.cold_utility_target,
            hot_pinch=split.hot_pinch,
            cold_pinch=split.cold_pinch,
        )
        if (
            process is not None
            and shifted_pinch_temperature is not None
            and target.cold_pinch is not None
            and _heat_crossing(target.pt, shifted_pinch_temperature)
            > PINCH_CROSSING_TOLERANCE
        ):
            # The heat pump's streams carry heat past the process pinch, a
            # refrigerator's condenser rejecting to outside air for example.
            # Neither side balances there, so split at the case's own pinch.
            shifted_pinch_temperature = float(target.cold_pinch) + 273.15
        if shifted_pinch_temperature is not None:
            shifted_pinch_temperature = _at_its_stream_end(
                zone, shifted_pinch_temperature, period_idx
            )
        targets.append(
            PinchDesignTarget(
                period_id=str(period_id),
                period_idx=period_idx,
                hot_utility_target=target.hot_utility_target,
                cold_utility_target=target.cold_utility_target,
                heat_recovery_target=target.heat_recovery_target,
                hot_pinch=target.hot_pinch,
                cold_pinch=target.cold_pinch,
                shifted_pinch_temperature=shifted_pinch_temperature,
                hot_utility_level_targets=_level_targets(
                    target.hot_utilities, hot_utilities, period_idx
                ),
                cold_utility_level_targets=_level_targets(
                    target.cold_utilities, cold_utilities, period_idx
                ),
            )
        )
    return _with_a_pinch_where_shut(targets, zone.weights)


def _nothing_runs(target) -> bool:
    """Whether no stream carries heat in ``target``'s period."""
    return (
        max(
            abs(target.hot_utility_target),
            abs(target.cold_utility_target),
            abs(target.heat_recovery_target),
        )
        <= tol
    )


def _with_a_pinch_where_shut(
    targets: Sequence[PinchDesignTarget], weights: Sequence[float]
) -> tuple[PinchDesignTarget, ...]:
    """``targets``, a period in which nothing runs taking the pinch of the
    heaviest period with one.

    Such a period has no pinch and nothing to split at it, but the design
    reads one in every period. A period in which streams run without a pinch
    is left as it is, and refused.
    """
    pinched = [
        (weight, target.shifted_pinch_temperature)
        for target, weight in zip(targets, weights, strict=True)
        if target.shifted_pinch_temperature is not None
    ]
    if not pinched:
        return tuple(targets)
    _, pinch = max(pinched, key=lambda item: item[0])
    return tuple(
        target.model_copy(update={"shifted_pinch_temperature": pinch})
        if target.shifted_pinch_temperature is None and _nothing_runs(target)
        else target
        for target in targets
    )


def _at_its_stream_end(
    zone: Zone, shifted_temperature: float, period_idx: int
) -> float:
    """The shifted pinch (K) at the stream end or segment corner it is.

    The problem table rounds its temperatures to ``tol``, so the pinch can lie
    a sliver past the end that makes it. Streams cut there would keep the
    sliver as a segment of its own.
    """
    ends = [
        _value(temperature, "K", period_idx=period_idx)
        + sign
        * _value(
            part.effective_delta_t_contribution, "delta_degC", period_idx=period_idx
        )
        for streams, sign in ((zone.hot_streams, -1.0), (zone.cold_streams, 1.0))
        for stream in streams
        for part in (stream.segments if stream.has_segments else (stream,))
        for temperature in (part.supply_temperature, part.target_temperature)
    ]
    end = min(ends, key=lambda value: abs(value - shifted_temperature))
    if math.isclose(end, shifted_temperature, rel_tol=1e-14):
        # The same temperature but for the arithmetic's last digits.
        return shifted_temperature
    if abs(end - shifted_temperature) > 1.001 * tol:
        return shifted_temperature
    return end


def _heat_crossing(table: ProblemTable, shifted_temperature: float) -> float:
    """Heat (kW) the cascade of ``table`` carries down past a temperature (K)."""
    # The table is in degrees C, hottest first; interpolation needs the reverse.
    return float(
        np.interp(
            shifted_temperature - 273.15,
            np.asarray(table[ProblemTableLabel.T], dtype=float)[::-1],
            np.asarray(table[ProblemTableLabel.H_NET], dtype=float)[::-1],
        )
    )


def _without_streams(zone: Zone, keys: frozenset[str]) -> Zone | None:
    """A copy of ``zone`` with the streams of ``keys`` switched off, which
    targeting then skips; ``None`` when there are none to switch off."""
    if not keys:
        return None
    copy = deepcopy(zone)
    for streams in (copy.hot_streams, copy.cold_streams):
        for key, stream in streams.items():
            if key in keys:
                stream.is_active = False
    return copy


def _level_targets(
    targeted: StreamCollection, identities: tuple[str, ...], period_idx: int
) -> tuple[float, ...]:
    """Each utility's targeted duty (kW) in ``identities`` order."""
    duties = {
        key: _value(utility.heat_flow, "kW", period_idx=period_idx)
        for key, utility in targeted.items()
    }
    return tuple(duties.get(key, 0.0) for key in identities)


def _zone_with_hen_dt_contribution(problem: PreparedProblem, *, dTmin: float) -> Zone:
    master_zone = problem.master_zone
    if master_zone is None:
        raise ValueError("PDM decomposition requires a prepared PinchProblem.")
    zone = deepcopy(master_zone)
    _apply_hen_dt_cont_convention(zone, dTmin=dTmin)
    return zone


def _apply_hen_dt_cont_convention(zone: Zone, *, dTmin: float) -> None:
    """Materialize effective contributions in a detached targeting zone."""

    # Capture every value before the zone setter changes inherited multipliers.
    leasts = _partner_leasts(zone, dTmin=dTmin)
    group_of = {
        id(stream): group for group in _PARTNERS for stream in getattr(zone, group)
    }
    prepared = []
    for stream in zone.all_streams:
        parts = stream.segments if stream.has_segments else (stream,)
        partner_least = leasts[group_of[id(stream)]]
        contributions = [
            _lifted_contribution(
                _stream_dt_cont_with_fallback(
                    part,
                    dTmin=dTmin,
                    reference_dt_cont=zone.config.thermal.dt_cont,
                    locked=stream.delta_t_contribution_multiplier_locked,
                ),
                partner_least,
            )
            for part in parts
        ]
        prepared.append(
            (stream, contributions, stream.delta_t_contribution_multiplier_locked)
        )

    # These are copied streams. Preserve their locks after baking the effective
    # values into base values with unit multipliers, including zero multipliers.
    for stream, _contributions, _locked in prepared:
        stream.delta_t_contribution_multiplier_locked = False
    zone.dt_cont_multiplier = 1.0
    for stream, contributions, locked in prepared:
        if stream.has_segments:
            stream.update_segments(
                {
                    index: {"delta_t_contribution": contribution}
                    for index, contribution in enumerate(contributions)
                }
            )
        else:
            stream.delta_t_contribution = contributions[0]
        stream.delta_t_contribution_multiplier_locked = locked

    # The baked values are already at the task's scale. Record that scale as the
    # zone's reference so applying the convention again leaves them unchanged.
    # The zone (and its config) is a detached copy, so the source is untouched.
    zone.config.update_values(THERMAL_DT_CONT=float(dTmin) / 2.0)


# The groups whose streams each group's streams can exchange heat with.
_PARTNERS = {
    "hot_streams": ("cold_streams", "cold_utilities"),
    "cold_streams": ("hot_streams", "hot_utilities"),
    "hot_utilities": ("cold_streams",),
    "cold_utilities": ("hot_streams",),
}


def _partner_leasts(zone: Zone, *, dTmin: float) -> dict[str, float]:
    """For each stream group of ``zone``, the least contribution (at the
    task's scale, over segments and periods) among the streams it can
    exchange heat with; infinite for a group with no partner."""

    def least(group: str) -> float:
        return min(
            (
                value
                for stream in getattr(zone, group)
                for part in (stream.segments if stream.has_segments else (stream,))
                for value in _contribution_values(
                    _stream_dt_cont_with_fallback(
                        part,
                        dTmin=dTmin,
                        reference_dt_cont=zone.config.thermal.dt_cont,
                        locked=stream.delta_t_contribution_multiplier_locked,
                    )
                )
            ),
            default=math.inf,
        )

    group_least = {group: least(group) for group in _PARTNERS}
    return {
        group: min(group_least[partner] for partner in partners)
        for group, partners in _PARTNERS.items()
    }


def _lift_for_pair_floor(values, partner_least: float):
    """Contributions that keep every pair at the pair floor in targeting.

    The models floor a pair's summed contributions at 0.1 K
    (``pair_minimum_approach``), but targeting shifts each stream by its own
    contribution, so a pair summing to less would be targeted closer than
    the models allow. Where a contribution and the least of its possible
    partners sum below the floor it is raised to half the floor, so the pair
    targets at the floor or wider; every other contribution is unchanged.
    """
    values = np.asarray(values, dtype=float)
    return np.where(
        values + partner_least < MINIMUM_PAIR_APPROACH,
        np.maximum(values, 0.5 * MINIMUM_PAIR_APPROACH),
        values,
    )


def _contribution_values(contribution: dict) -> list[float]:
    if "values" in contribution:
        return [float(value) for value in contribution["values"]]
    return [float(contribution["value"])]


def _lifted_contribution(contribution: dict, partner_least: float) -> dict:
    """``contribution`` (a value or period values) lifted for the pair floor."""
    lifted = _lift_for_pair_floor(_contribution_values(contribution), partner_least)
    if "values" in contribution:
        return {**contribution, "values": [float(value) for value in lifted]}
    return {**contribution, "value": float(lifted[0])}


def _stream_dt_cont_with_fallback(
    stream: Stream,
    *,
    dTmin: float,
    reference_dt_cont: float | None = None,
    locked: bool = False,
) -> dict[str, float | list[float] | str]:
    """Use the solver-array contribution policy for each effective period."""
    current = getattr(stream, "effective_delta_t_contribution", None)
    if current is None:
        return {"value": 0.0, "unit": "delta_degC"}

    values = [
        _temperature_contribution(
            stream,
            dTmin,
            period_idx=period_index,
            reference_dt_cont=reference_dt_cont,
            locked=locked,
        )
        for period_index in range(current.num_periods)
    ]
    if len(values) > 1:
        return {"values": values, "unit": "delta_degC"}
    return {"value": values[0], "unit": "delta_degC"}


def _shifted_pinch_temperature(
    *,
    hot_utility_target: float,
    cold_utility_target: float,
    hot_pinch: float | None,
    cold_pinch: float | None,
) -> float | None:
    if abs(hot_utility_target) <= tol:
        selected_pinch = cold_pinch
    elif abs(cold_utility_target) <= tol:
        selected_pinch = hot_pinch
    else:
        selected_pinch = hot_pinch
    if selected_pinch is None:
        return None
    return float(selected_pinch) + 273.15


def _build_decomposition(
    *,
    arrays: PreparedSolverArrays,
    period_targets: tuple[PinchDesignTarget, ...],
    dTmin: float,
    pinch_location: PinchLocation,
    stage_selection: StageSelection,
    partner_leasts: dict[str, float] | None = None,
) -> PinchDesignDecomposition:
    values = arrays.arrays
    period_count = len(period_targets)
    if period_count == 0:
        raise ValueError("PDM period_targets must be non-empty.")
    array_period_ids = tuple(str(value) for value in values["period_ids"])
    target_period_ids = tuple(target.period_id for target in period_targets)
    if target_period_ids != array_period_ids:
        raise ValueError("PDM period target identities must match solver arrays.")
    state_names = (
        "T_h_in_period",
        "T_h_out_period",
        "T_c_in_period",
        "T_c_out_period",
    )
    state_rows = {
        name: np.asarray(values[name], dtype=float).copy() for name in state_names
    }
    if any(rows.shape[0] != period_count for rows in state_rows.values()):
        raise ValueError("PDM period targets must match solver-array periods.")
    # Each stream meets the shifted pinch at its own contribution, so its real
    # pinch temperature is T* + dt_cont (hot) or T* - dt_cont (cold). The
    # targets were computed with contributions lifted for the pair floor
    # (``partner_leasts`` given), so the split uses the same ones.
    hot_contributions = np.asarray(values["T_h_cont_period"], dtype=float)
    cold_contributions = np.asarray(values["T_c_cont_period"], dtype=float)
    if partner_leasts is not None:
        hot_contributions = _lift_for_pair_floor(
            hot_contributions, partner_leasts["hot_streams"]
        )
        cold_contributions = _lift_for_pair_floor(
            cold_contributions, partner_leasts["cold_streams"]
        )
    z_i_active_period = []
    z_j_active_period = []
    for period_idx, target in enumerate(period_targets):
        if target.shifted_pinch_temperature is None:
            raise ValueError(
                f"Cannot build PDM fields without a shifted pinch temperature for "
                f"period_id {target.period_id!r}."
            )
        z_i_active, z_j_active = _clip_stream_temperatures(
            T_h_in=state_rows["T_h_in_period"][period_idx],
            T_h_out=state_rows["T_h_out_period"][period_idx],
            T_c_in=state_rows["T_c_in_period"][period_idx],
            T_c_out=state_rows["T_c_out_period"][period_idx],
            hot_contributions=hot_contributions[period_idx],
            cold_contributions=cold_contributions[period_idx],
            shifted_pinch_temperature=target.shifted_pinch_temperature,
            pinch_location=pinch_location,
        )
        z_i_active_period.append(z_i_active)
        z_j_active_period.append(z_j_active)
    z_i_active = tuple(
        int(any(row[index] for row in z_i_active_period))
        for index in range(len(z_i_active_period[0]))
    )
    z_j_active = tuple(
        int(any(row[index] for row in z_j_active_period))
        for index in range(len(z_j_active_period[0]))
    )
    manual_stage_selection = _manual_stage_selection(stage_selection)
    S = _stage_count(
        pinch_location=pinch_location,
        stage_selection=stage_selection,
        z_i_active=z_i_active,
        z_j_active=z_j_active,
    )

    return PinchDesignDecomposition(
        pinch_location=pinch_location,
        period_targets=period_targets,
        z_i_active=z_i_active,
        z_j_active=z_j_active,
        z_i_active_by_period=tuple(z_i_active_period),
        z_j_active_by_period=tuple(z_j_active_period),
        clipped_hot_supply_temperatures_by_period=tuple(
            tuple(row) for row in state_rows["T_h_in_period"]
        ),
        clipped_hot_target_temperatures_by_period=tuple(
            tuple(row) for row in state_rows["T_h_out_period"]
        ),
        clipped_cold_supply_temperatures_by_period=tuple(
            tuple(row) for row in state_rows["T_c_in_period"]
        ),
        clipped_cold_target_temperatures_by_period=tuple(
            tuple(row) for row in state_rows["T_c_out_period"]
        ),
        S=S,
        K=S + 1,
        manual_stage_selection=manual_stage_selection,
        hot_stream_identities=tuple(arrays.stream_identities["hot_process_streams"]),
        cold_stream_identities=tuple(arrays.stream_identities["cold_process_streams"]),
        hot_utility_identities=tuple(arrays.utility_identities["hot_utilities"]),
        cold_utility_identities=tuple(arrays.utility_identities["cold_utilities"]),
        unit_conventions={
            "process_temperatures": "K in solver arrays; degC in ProblemTable rows",
            "pinch_temperatures": (
                "hot_pinch/cold_pinch in degC; shifted_pinch_temperature in K"
            ),
            "utility_targets": "kW",
        },
        dt_cont_convention=(
            "Copied stream and explicit segment dt_cont values are the prepared "
            "effective contributions times the task's dt_cont multiplier "
            "(unscaled for a locked stream); a zero stays zero. "
            "The copied zone dt_cont_multiplier is then set to 1.0."
        ),
    )


def _clip_stream_temperatures(
    *,
    T_h_in: np.ndarray,
    T_h_out: np.ndarray,
    T_c_in: np.ndarray,
    T_c_out: np.ndarray,
    hot_contributions: np.ndarray,
    cold_contributions: np.ndarray,
    shifted_pinch_temperature: float,
    pinch_location: PinchLocation,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    hot_thresholds = shifted_pinch_temperature + np.asarray(hot_contributions)
    cold_thresholds = shifted_pinch_temperature - np.asarray(cold_contributions)
    # The problem table rounds the pinch to tol, so a stream that starts or ends
    # at the pinch can look a sliver past it. It is not active on that side.
    if pinch_location == "above":
        z_i_active = tuple(
            1 if value > threshold + tol else 0
            for value, threshold in zip(T_h_in, hot_thresholds)
        )
        z_j_active = tuple(
            1 if value > threshold + tol else 0
            for value, threshold in zip(T_c_out, cold_thresholds)
        )
        for index, is_active in enumerate(z_i_active):
            if is_active:
                T_h_out[index] = max(T_h_out[index], hot_thresholds[index])
            else:
                T_h_in[index] = 0.0
                T_h_out[index] = 0.0
        for index, is_active in enumerate(z_j_active):
            if is_active:
                T_c_in[index] = max(T_c_in[index], cold_thresholds[index])
            else:
                T_c_in[index] = 0.0
                T_c_out[index] = 0.0
    else:
        z_i_active = tuple(
            1 if value < threshold - tol else 0
            for value, threshold in zip(T_h_out, hot_thresholds)
        )
        z_j_active = tuple(
            1 if value < threshold - tol else 0
            for value, threshold in zip(T_c_in, cold_thresholds)
        )
        for index, is_active in enumerate(z_i_active):
            if is_active:
                T_h_in[index] = min(T_h_in[index], hot_thresholds[index])
            else:
                T_h_in[index] = 0.0
                T_h_out[index] = 0.0
        for index, is_active in enumerate(z_j_active):
            if is_active:
                T_c_out[index] = min(T_c_out[index], cold_thresholds[index])
            else:
                T_c_in[index] = 0.0
                T_c_out[index] = 0.0
    return z_i_active, z_j_active


def _stage_count(
    *,
    pinch_location: PinchLocation,
    stage_selection: StageSelection,
    z_i_active: tuple[int, ...],
    z_j_active: tuple[int, ...],
) -> int:
    manual_stage_selection = _manual_stage_selection(stage_selection)
    if manual_stage_selection is None:
        return max(sum(z_i_active), sum(z_j_active))
    return manual_stage_selection[0 if pinch_location == "above" else 1]


def _manual_stage_selection(
    stage_selection: StageSelection,
) -> tuple[int, int] | None:
    if stage_selection == "automated":
        return None
    if len(stage_selection) != 2:
        raise ValueError(
            "manual stage_selection must contain exactly two stage counts."
        )
    if any(type(stage) is not int or stage <= 0 for stage in stage_selection):
        raise ValueError(
            "manual stage_selection stage counts must be positive integers."
        )
    return tuple(stage_selection)


def _copy_state_row(
    values: dict[str, np.ndarray],
    key: str,
    period_idx: int = 0,
) -> np.ndarray:
    return np.asarray(values[key], dtype=float)[period_idx].copy()


__all__ = [
    "PinchDesignDecomposition",
    "PinchDesignTarget",
    "PinchLocation",
    "StageSelection",
    "build_pinch_design_decomposition",
]
