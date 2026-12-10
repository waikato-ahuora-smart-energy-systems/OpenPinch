"""Frozen public values for refrigerant screening of HPR layouts."""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum
from typing import Annotated, Literal, Self

import pandas as pd
from pydantic import Field, model_validator

from ..domain.analysis import AnalysisProvenance
from ..domain.frozen_model import StrictFrozenModel
from ..domain.validation import non_empty_str
from ..domain.value import Value
from .common import FiniteQuantity
from .hpr import HPRTopologyIdentifier

_Text = Annotated[str, non_empty_str("value must not be empty")]


class RefrigerantScreenVerdict(StrEnum):
    """Screening verdicts, in the order they are judged."""

    ABOVE_CRITICAL = "above critical"
    BELOW_TRIPLE_POINT = "below triple point"
    OVER_RATIO_LIMIT = "over ratio limit"
    DEEP_VACUUM_SUCTION = "deep vacuum suction"
    NEAR_CRITICAL = "near critical"
    PRACTICAL = "practical"


_FEASIBLE = frozenset(
    {RefrigerantScreenVerdict.PRACTICAL, RefrigerantScreenVerdict.NEAR_CRITICAL}
)
_UNSATURATED = frozenset(
    {
        RefrigerantScreenVerdict.ABOVE_CRITICAL,
        RefrigerantScreenVerdict.BELOW_TRIPLE_POINT,
    }
)


# Per stage, hottest first: the feasible (fluid, critical temperature) pairs.
FluidColumns = Sequence[Sequence[tuple[str, float]]]


def count_ordered_fluid_sets(columns: FluidColumns) -> int:
    """Count the sets, one fluid per stage, whose critical temperature never rises.

    Targeting sorts a refrigerant list hottest stage first by critical
    temperature, so a hotter stage never runs a lower-Tcrit fluid; the same
    fluid may repeat. Counted coldest stage first without listing the sets.
    """
    if not columns:
        return 1
    below = [1] * len(columns[-1])
    for upper, lower in zip(columns[-2::-1], columns[:0:-1]):
        below = [
            sum(n for (_, t), n in zip(lower, below) if t <= T_crit)
            for _, T_crit in upper
        ]
    return sum(below)


def ordered_fluid_sets(columns: FluidColumns) -> tuple[tuple[str, ...], ...]:
    """List the sets that :func:`count_ordered_fluid_sets` counts, in stage order."""

    def extend(stage: int, bound: float, prefix: tuple[str, ...]):
        if stage == len(columns):
            yield prefix
            return
        for fluid, T_crit in columns[stage]:
            if T_crit <= bound:
                yield from extend(stage + 1, T_crit, (*prefix, fluid))

    return tuple(extend(0, math.inf, ()))


class RefrigerantScreenQuantity(FiniteQuantity):
    """One finite magnitude with explicit unit metadata."""


class RefrigerantScreenTolerance(StrictFrozenModel):
    """Where a fluid that fails at a stage's levels passes within the tolerance.

    Each level is within the screen's ``level_tolerance`` of the stage's,
    and the lift is not below the minimum stage lift (or the stage's own
    lift, when that is less).
    """

    T_evap: RefrigerantScreenQuantity
    T_cond: RefrigerantScreenQuantity
    p_evap: RefrigerantScreenQuantity
    p_cond: RefrigerantScreenQuantity
    pressure_ratio: float
    suction_vhc: RefrigerantScreenQuantity
    verdict: RefrigerantScreenVerdict

    @model_validator(mode="after")
    def _validate_feasible(self) -> Self:
        if self.verdict not in _FEASIBLE:
            raise ValueError("a fluid passes within the tolerance only if feasible")
        return self


class RefrigerantScreenRow(StrictFrozenModel):
    """One fluid screened on one stage.

    Saturation pressures, the pressure ratio and the suction volumetric
    heating capacity are ``None`` for a fluid above critical or below its
    triple point. ``rank`` orders the feasible (practical or near critical)
    fluids of a stage, then those that fail at its levels but pass within
    the level tolerance, which carry ``within_tolerance``; the verdict is the
    one at the stage's levels.
    """

    fluid: _Text
    T_crit: RefrigerantScreenQuantity
    p_evap: RefrigerantScreenQuantity | None = None
    p_cond: RefrigerantScreenQuantity | None = None
    pressure_ratio: float | None = None
    suction_vhc: RefrigerantScreenQuantity | None = None
    verdict: RefrigerantScreenVerdict
    rank: int | None = None
    within_tolerance: RefrigerantScreenTolerance | None = None

    @model_validator(mode="after")
    def _validate_verdict_consistency(self) -> Self:
        if self.within_tolerance is not None and self.verdict in _FEASIBLE:
            raise ValueError("only a row failing at its levels passes within them")
        feasible = self.verdict in _FEASIBLE or self.within_tolerance is not None
        if feasible and self.rank is None:
            raise ValueError("feasible rows need a rank")
        if not feasible and self.rank is not None:
            raise ValueError("only feasible rows carry a rank")
        if self.rank is not None and self.rank < 1:
            raise ValueError("rank must be positive")
        properties = (self.p_evap, self.p_cond, self.pressure_ratio, self.suction_vhc)
        if self.verdict in _UNSATURATED:
            if any(value is not None for value in properties):
                raise ValueError(f"a fluid {self.verdict} has no saturation properties")
        elif any(value is None for value in properties):
            raise ValueError(
                f"a fluid judged {self.verdict} needs saturation properties"
            )
        return self


class RefrigerantScreenStage(StrictFrozenModel):
    """One compression stage of a layout, with every candidate screened.

    The feasible rows come first, ranked from 1; an MVR stage screens water
    only, since an MVR is an open cycle.
    """

    kind: Literal["vapour_compression", "mvr"]
    T_evap: RefrigerantScreenQuantity
    T_cond: RefrigerantScreenQuantity
    rows: tuple[RefrigerantScreenRow, ...] = Field(min_length=1)

    @property
    def feasible(self) -> tuple[str, ...]:
        """The feasible fluids, best ranked first."""
        return tuple(row.fluid for row in self.rows if row.rank is not None)

    @model_validator(mode="after")
    def _validate_rows(self) -> Self:
        ranks = [row.rank for row in self.rows]
        n_feasible = len(self.feasible)
        if ranks[:n_feasible] != list(range(1, n_feasible + 1)):
            raise ValueError("feasible rows come first, ranked 1, 2, ...")
        if self.kind == "mvr" and any(row.fluid != "Water" for row in self.rows):
            raise ValueError("an MVR stage screens water only")
        return self


class RefrigerantScreenLayout(StrictFrozenModel):
    """One targeting method on one choice of Carnot levels, hottest first.

    ``n_fluid_sets`` counts the fluid sets that can run every stage with
    the critical temperature never rising from the hottest stage down.
    ``added_levels`` are levels a split inserted between Carnot levels so no
    stage lifts more than the screen's ``max_stage_lift``.
    """

    method: HPRTopologyIdentifier
    T_cond_levels: tuple[RefrigerantScreenQuantity, ...] = Field(min_length=1)
    T_evap_levels: tuple[RefrigerantScreenQuantity, ...] = Field(min_length=1)
    stages: tuple[RefrigerantScreenStage, ...] = Field(min_length=1)
    n_fluid_sets: int
    added_levels: tuple[RefrigerantScreenQuantity, ...] = ()

    def _columns(self) -> list[list[tuple[str, float]]]:
        return [
            [
                (row.fluid, row.T_crit.value)
                for row in stage.rows
                if row.rank is not None
            ]
            for stage in self.stages
            if stage.kind == "vapour_compression"
        ]

    def _mvr_runs(self) -> bool:
        return all(stage.feasible for stage in self.stages if stage.kind == "mvr")

    @model_validator(mode="after")
    def _validate_count(self) -> Self:
        levels = (*self.T_cond_levels, *self.T_evap_levels)
        if any(level not in levels for level in self.added_levels):
            raise ValueError("added levels must be among the layout's levels")
        count = count_ordered_fluid_sets(self._columns()) if self._mvr_runs() else 0
        if self.n_fluid_sets != count:
            raise ValueError(
                f"n_fluid_sets must be {count}, the sets with Tcrit never rising"
            )
        return self

    def fluid_sets(self) -> tuple[tuple[str, ...], ...]:
        """Every vapour compression fluid set, one fluid per stage, hottest first.

        A set's critical temperature never rises down the stages. MVR stages
        always run on water and are left out of the sets.
        """
        return ordered_fluid_sets(self._columns()) if self._mvr_runs() else ()


class HprRefrigerantScreenResult(StrictFrozenModel):
    """Every layout a parallel or cascade Carnot target's levels allow.

    A row passing within the tolerance does so within ``level_tolerance``
    of its stage's levels.
    """

    provenance: AnalysisProvenance | None = None
    source: Literal["carnot_target", "explicit_levels"]
    topology: Literal["parallel", "cascade"]
    is_heat_pumping: bool
    T_evap_levels: tuple[RefrigerantScreenQuantity, ...]
    T_cond_levels: tuple[RefrigerantScreenQuantity, ...]
    dt_cont: RefrigerantScreenQuantity
    dt_cascade_hx: RefrigerantScreenQuantity
    max_pressure_ratio: float
    min_suction_pressure: RefrigerantScreenQuantity
    critical_margin: RefrigerantScreenQuantity
    max_stage_lift: RefrigerantScreenQuantity
    layouts: tuple[RefrigerantScreenLayout, ...]
    level_tolerance: RefrigerantScreenQuantity | None = None

    @model_validator(mode="after")
    def _validate_within_tolerance(self) -> Self:
        # A row admitted within the tolerance passes no further than the
        # tolerance from its stage's levels; with no tolerance, none is.
        tolerance = -1.0 if self.level_tolerance is None else self.level_tolerance.value
        for layout in self.layouts:
            for stage in layout.stages:
                for row in stage.rows:
                    point = row.within_tolerance
                    if point is None:
                        continue
                    shifts = (
                        point.T_evap.value - stage.T_evap.value,
                        point.T_cond.value - stage.T_cond.value,
                    )
                    if any(abs(shift) > tolerance + 1e-9 for shift in shifts):
                        raise ValueError(
                            f"{row.fluid} must pass within the level tolerance "
                            "of its stage's levels"
                        )
        return self

    @property
    def feasible_layouts(self) -> tuple[RefrigerantScreenLayout, ...]:
        """The layouts with at least one fluid set, in screening order."""
        return tuple(layout for layout in self.layouts if layout.n_fluid_sets)

    def frame(self) -> pd.DataFrame:
        """One row per fluid screened on each stage of each layout: the
        layout's method, the stage (from 0, hottest first) and its kind, the
        fluid, the stage's levels (degC), its pressure ratio and suction
        volumetric heating capacity (kJ/m3; none for a fluid with no
        saturation properties there), its verdict and its rank."""
        columns = [
            "method",
            "stage",
            "kind",
            "fluid",
            "T_evap_degC",
            "T_cond_degC",
            "pressure_ratio",
            "suction_vhc_kJ_per_m3",
            "verdict",
            "rank",
        ]
        return pd.DataFrame(
            [
                {
                    "method": layout.method.value,
                    "stage": index,
                    "kind": stage.kind,
                    "fluid": row.fluid,
                    "T_evap_degC": _in(stage.T_evap, "degC"),
                    "T_cond_degC": _in(stage.T_cond, "degC"),
                    "pressure_ratio": row.pressure_ratio,
                    "suction_vhc_kJ_per_m3": (
                        None
                        if row.suction_vhc is None
                        else _in(row.suction_vhc, "kJ/m^3")
                    ),
                    "verdict": row.verdict.value,
                    "rank": row.rank,
                }
                for layout in self.layouts
                for index, stage in enumerate(layout.stages)
                for row in stage.rows
            ],
            columns=columns,
        )


def _in(quantity: RefrigerantScreenQuantity, unit: str) -> float:
    """``quantity`` in ``unit``."""
    return float(Value(quantity.value, unit=quantity.unit).to(unit))


__all__ = [
    "FluidColumns",
    "HprRefrigerantScreenResult",
    "RefrigerantScreenLayout",
    "RefrigerantScreenQuantity",
    "RefrigerantScreenRow",
    "RefrigerantScreenStage",
    "RefrigerantScreenTolerance",
    "RefrigerantScreenVerdict",
    "count_ordered_fluid_sets",
    "ordered_fluid_sets",
]
