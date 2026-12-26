"""Prepare aligned period cases for one shared HPR design solve."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy

import numpy as np

from ....analysis.targeting.direct import compute_direct_integration_targets
from ....analysis.targeting.indirect import (
    compute_indirect_integration_targets,
    compute_subzone_aggregate_target,
)
from ....contracts.hpr import HPRSearchBudget
from ....domain.configuration import tol
from ....domain.enums import ProblemTableLabel, ZoneType
from ....domain.problem_table import ProblemTable
from ....domain.stream_value_state import resolve_period_weights
from ....domain.zone import Zone
from ...targeting.cascade import get_process_heat_cascade
from ...targeting.utilities import ambient_cooling
from ..common.bundles import HPRPeriodCase
from ..common.load_selection import resolve_hpr_target_load
from ..common.preprocessing import construct_HPRTargetInputs
from ..common.prices import period_heat_emission_factor, period_heat_price
from .state import _PreparedHPRPeriodCase


def build_multiperiod_hpr_cases(
    *,
    zone: Zone,
    is_heat_pumping: bool,
    is_direct: bool,
    args: dict | None = None,
) -> list[_PreparedHPRPeriodCase]:
    """Prepare aligned single-period HPR inputs for one shared design vector."""
    raw_cases = []
    weights = _canonical_period_weights(zone)
    # Each period's base targets are added to the zone tree only while the
    # period is prepared; the zones keep the targets they had before.
    with _preserved_zone_targets(zone):
        for period_id, period_idx in _canonical_period_items(zone):
            period_args = _period_args(args, period_id=period_id, period_idx=period_idx)
            base_target = _compute_hpr_base_target_for_period(
                zone=zone,
                period_args=period_args,
                is_direct=is_direct,
            )
            if base_target is None:
                raise ValueError(
                    "Multi-period HPR optimisation requires a valid base target "
                    f"for period {period_id!r}."
                )
            optimizer_pt = _optimizer_problem_table_for_hpr(
                zone=zone,
                base_target=base_target,
                is_direct=is_direct,
                period_idx=period_idx,
            )
            raw_cases.append(
                {
                    "period_id": period_id,
                    "period_idx": period_idx,
                    "weight": weights[period_id],
                    "base_target": base_target,
                    "optimizer_pt": optimizer_pt,
                }
            )

    _align_hpr_problem_tables([case["optimizer_pt"] for case in raw_cases])

    period_cases = []
    for case in raw_cases:
        pt = case["optimizer_pt"]
        period_id = case["period_id"]
        period_idx = case["period_idx"]
        target_load = resolve_hpr_target_load(
            H_net_cold=pt[ProblemTableLabel.H_NET_COLD],
            H_net_hot=pt[ProblemTableLabel.H_NET_HOT],
            is_heat_pumping=is_heat_pumping,
            is_refrigeration=not is_heat_pumping,
            config=zone.config,
            period_id=period_id,
            period_idx=period_idx,
        )
        if target_load < tol:
            # A period with no HPR load runs no heat pump, as a single-period
            # target would report, so it takes no part in the shared design.
            continue
        solver_case = HPRPeriodCase(
            period_id=period_id,
            period_idx=period_idx,
            weight=case["weight"],
            args=construct_HPRTargetInputs(
                Q_hpr_target=target_load,
                T_vals=pt[ProblemTableLabel.T],
                H_hot=np.abs(pt[ProblemTableLabel.H_NET_HOT]) * -1,
                H_cold=np.abs(pt[ProblemTableLabel.H_NET_COLD]),
                is_heat_pumping=is_heat_pumping,
                config=zone.config,
                period_idx=period_idx,
                debug=False,
                simulation_backend=(args or {}).get("simulation_backend", "coolprop"),
                search_budget=hpr_search_budget(args),
                background_is_utility=not is_direct,
                heat_price=period_heat_price(
                    case["base_target"],
                    period_idx,
                    len(zone.period_ids or ()),
                    carbon_price=zone.config.costing.carbon_price,
                ),
                heat_emission_factor=period_heat_emission_factor(
                    case["base_target"],
                    period_idx,
                    len(zone.period_ids or ()),
                    carbon_price=zone.config.costing.carbon_price,
                ),
                cooling=ambient_cooling(zone.cold_utilities, period_idx),
            ),
        )
        period_cases.append(
            _PreparedHPRPeriodCase(
                period_id=period_id,
                period_idx=period_idx,
                weight=case["weight"],
                solver_case=solver_case,
                base_target=case["base_target"],
                optimizer_pt=pt,
            )
        )
    return period_cases


def aligned_direct_profiles(
    zone: Zone,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Each period's direct-integration cascade of ``zone`` by period id:
    its shifted temperatures (degC, hottest first) and net hot and cold
    heat flows, every period on one temperature grid, as a profile target
    shared by the periods takes them. The zone keeps its targets."""
    tables = {}
    with _preserved_zone_targets(zone):
        for period_id, period_idx in _canonical_period_items(zone):
            base_target = _compute_hpr_base_target_for_period(
                zone=zone,
                period_args=_period_args(
                    None, period_id=period_id, period_idx=period_idx
                ),
                is_direct=True,
            )
            tables[period_id] = deepcopy(base_target.pt)
    _align_hpr_problem_tables(list(tables.values()))
    return {
        period_id: (
            np.asarray(pt[ProblemTableLabel.T], dtype=float),
            np.asarray(pt[ProblemTableLabel.H_NET_HOT], dtype=float),
            np.asarray(pt[ProblemTableLabel.H_NET_COLD], dtype=float),
        )
        for period_id, pt in tables.items()
    }


def hpr_search_budget(args: dict | None) -> HPRSearchBudget:
    """The HPR search budget from a call's runtime arguments, or the default."""
    runtime = args or {}
    return HPRSearchBudget(
        maximum_iterations=runtime.get("maximum_iterations", 300),
        maximum_evaluations=runtime.get("maximum_evaluations", 1_000_000),
    )


def period_id_for_index(zone: Zone, period_idx: int) -> str:
    for period_id, idx in (zone.period_ids or {"0": 0}).items():
        if int(idx) == int(period_idx):
            return str(period_id)
    raise ValueError(f"period_idx {period_idx!r} was not found on this zone.")


def period_case_by_id(
    period_cases: list[_PreparedHPRPeriodCase],
    period_id: str,
) -> _PreparedHPRPeriodCase:
    for case in period_cases:
        if str(case.period_id) == str(period_id):
            return case
    raise ValueError(f"period_id {period_id!r} was not prepared for HPR targeting.")


def _compute_hpr_base_target_for_period(
    *,
    zone: Zone,
    period_args: dict,
    is_direct: bool,
):
    if is_direct:
        return compute_direct_integration_targets(zone, period_args)
    _refresh_direct_targets_for_subtree(zone, period_args)
    for subzone in zone.subzones.values():
        _refresh_site_targets_for_subtree(subzone, period_args)
    zone.add_target(compute_subzone_aggregate_target(zone, period_args))
    return compute_indirect_integration_targets(zone, period_args)


@contextmanager
def _preserved_zone_targets(zone: Zone):
    saved = [(item, dict(item.targets)) for item in _zone_subtree(zone)]
    try:
        yield
    finally:
        for item, targets in saved:
            item.targets.clear()
            item.targets.update(targets)


def _zone_subtree(zone: Zone):
    yield zone
    for subzone in zone.subzones.values():
        yield from _zone_subtree(subzone)


def _refresh_direct_targets_for_subtree(zone: Zone, period_args: dict) -> None:
    for subzone in zone.subzones.values():
        _refresh_direct_targets_for_subtree(subzone, period_args)
    zone.add_target(compute_direct_integration_targets(zone, period_args))


def _refresh_site_targets_for_subtree(zone: Zone, period_args: dict) -> None:
    """Rebuild, for this period, the Total Site target of every Site,
    Community or Region below the base zone, innermost first: its parent
    takes part through it (raised by the review of #608)."""
    for subzone in zone.subzones.values():
        _refresh_site_targets_for_subtree(subzone, period_args)
    if zone.subzones and zone.type != ZoneType.P.value:
        zone.add_target(compute_subzone_aggregate_target(zone, period_args))
        target = compute_indirect_integration_targets(zone, period_args)
        if target is not None:
            zone.add_target(target)


def _optimizer_problem_table_for_hpr(
    *,
    zone: Zone,
    base_target,
    is_direct: bool,
    period_idx: int,
) -> ProblemTable:
    if is_direct:
        return deepcopy(base_target.pt)
    # The indirect target's duties, not the zone's own: see
    # ``service._compute_single_period_hpr_target``.
    return get_process_heat_cascade(
        hot_streams=base_target.cold_utilities.get_hot_streams(invert_utility=True),
        cold_streams=base_target.hot_utilities.get_cold_streams(invert_utility=True),
        is_shifted=True,
        is_full_analysis=True,
        period_idx=period_idx,
    )


def _align_hpr_problem_tables(tables: list[ProblemTable]) -> None:
    if not tables:
        raise ValueError("At least one HPR problem table is required.")
    for i, table in enumerate(tables):
        for other in tables[i + 1 :]:
            table.share_temperature_intervals(other)

    reference = tables[0][ProblemTableLabel.T]
    for table in tables[1:]:
        if len(table[ProblemTableLabel.T]) != len(reference) or not np.allclose(
            table[ProblemTableLabel.T],
            reference,
            rtol=0.0,
            atol=tol,
        ):
            raise ValueError(
                "Multi-period HPR optimisation requires aligned problem-table "
                "temperature grids."
            )


def _canonical_period_items(zone: Zone) -> list[tuple[str, int]]:
    period_ids = zone.period_ids or {"0": 0}
    return [(str(period_id), int(idx)) for period_id, idx in period_ids.items()]


def idle_period_weight(zone: Zone, period_cases) -> float:
    """The weight of the zone's periods without a prepared case (no HPR load)."""
    prepared = {str(case.period_id) for case in period_cases}
    return float(
        sum(
            weight
            for period_id, weight in _canonical_period_weights(zone).items()
            if period_id not in prepared
        )
    )


def idle_period_utilities(
    zone: Zone, period_cases, *, is_direct: bool, args: dict | None = None
) -> tuple[float, float]:
    """What the periods without a prepared case pay for their utilities
    ($/y) and emit with them (t/y), each at its share of the schedule: their
    base targets' cost and emissions."""
    prepared = {str(case.period_id) for case in period_cases}
    weights = _canonical_period_weights(zone)
    hourly = emissions = 0.0
    with _preserved_zone_targets(zone):
        for period_id, period_idx in _canonical_period_items(zone):
            if period_id in prepared:
                continue
            base_target = _compute_hpr_base_target_for_period(
                zone=zone,
                period_args=_period_args(
                    args, period_id=period_id, period_idx=period_idx
                ),
                is_direct=is_direct,
            )
            hourly += weights[period_id] * float(base_target.utility_cost)
            emissions += weights[period_id] * float(
                base_target.utility_emissions.to("t/y").value
            )
    hours = float(zone.config.costing.annual_op_time)
    year = sum(weights.values())
    return hourly * hours / year, emissions / year


def _canonical_period_weights(zone: Zone) -> dict[str, float]:
    items = _canonical_period_items(zone)
    flat_weights = resolve_period_weights(
        [period_id for period_id, _idx in items],
        getattr(zone, "weights", None),
    )
    return {
        period_id: float(flat_weights[period_idx]) for period_id, period_idx in items
    }


def _period_args(
    args: dict | None,
    *,
    period_id: str,
    period_idx: int,
) -> dict:
    period_args = dict(args or {})
    period_args["period_id"] = period_id
    period_args["period_idx"] = period_idx
    return period_args


__all__ = [
    "build_multiperiod_hpr_cases",
    "idle_period_weight",
    "period_case_by_id",
    "period_id_for_index",
]
