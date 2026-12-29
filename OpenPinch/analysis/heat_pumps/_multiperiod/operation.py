"""Operate an installed heat pump in one period (design-and-operate).

A shared multiperiod design is one machine, its sizes installed once. In a
period it runs at the operation that costs least to run, with every
compressor and exchanger needing no more than its installed size; its
capital is sunk, so the period's objective is its operating cost.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ..common.bundles import HeatPumpTargetInputs, HPRBackendResult
from ..common.capital import MachineComponents
from ..common.shared import hpr_penalty_cost_scale
from ..optimisation_adapter import (
    evaluate_hpr_candidate,
    reject_penalised_design,
    run_hpr_candidate_search,
    search_exhausted,
)

__all__ = [
    "DOES_NOT_FIT_REASON",
    "compressors_turndown_gap",
    "operate_installed_machine",
    "operate_within",
]

DOES_NOT_FIT_REASON = (
    "No operation of the installed heat pump found in this period fits its "
    "compressors, motors and exchangers, and its compressors' turndown."
)

# A component needing more than installed is priced, per unit of its
# relative excess, at this many times the no-heat-pump cost of the service.
_OVERSIZE_PENALTY = 10.0
# The summed relative shortfall an operation may leave and still fit.
_SHORTFALL_TOLERANCE = 1e-6
# HPR_OBJECTIVE values whose objective is per kW of the target, with no capital.
_PER_KW_OBJECTIVES = frozenset({"operating_cost", "least_work"})


def operate_installed_machine(
    installed: Sequence[MachineComponents],
    *,
    objective,
    initial_points: Sequence[float] | np.ndarray | None,
    bounds: Sequence[Sequence[float]],
    args: HeatPumpTargetInputs,
) -> HPRBackendResult:
    """Return the period's cheapest operation of ``installed``.

    ``objective`` is the cycle family's period objective; each candidate is
    ranked on its operating cost and feasibility penalty, plus a penalty for
    every component needing more than its installed size.
    """
    if getattr(args, "objective", "auto") == "payback":
        # The capital is sunk in operation: a period runs on its costs, its
        # load still fixed, and the year is judged on its summed saving. Its
        # own payback failed a period that saves nothing alone (Codex review
        # of #765).
        args = args.model_copy(
            update={"objective": "total_annualised_cost", "enforce_heating_duty": True}
        )
    turndown = float(getattr(args, "turndown_duty", 0.0) or 0.0)
    ratio_turndown = float(getattr(args, "turndown_pressure_ratio", 0.0) or 0.0)

    def shortfall(result: HPRBackendResult) -> float:
        needed = result.hpr_machine_components
        return _oversize(needed, installed) + compressors_turndown_gap(
            needed, installed, turndown, ratio_turndown
        )

    def cost(result: HPRBackendResult) -> float | None:
        if getattr(args, "objective", "auto") in _PER_KW_OBJECTIVES:
            # Ranked as a Carnot operation is: on its objective, per kW of
            # its target, its penalty included.
            return float(result.obj)
        if result.hpr_operating_cost is None:
            return None
        return float(result.hpr_operating_cost.to("$/y").value) + float(
            result.feasibility_penalty
        )

    return operate_within(
        objective=objective,
        initial_points=initial_points,
        bounds=bounds,
        args=args,
        cost=cost,
        shortfall=shortfall,
        scale=_oversize_scale(args),
        reason=DOES_NOT_FIT_REASON,
    )


def _oversize_scale(args: HeatPumpTargetInputs) -> float:
    """The no-heat-pump value of the service in the ranking's units: its
    price ratio (at least 1) for a per-kW objective, as for Carnot, else its
    annual cost in $/y."""
    if getattr(args, "objective", "auto") not in _PER_KW_OBJECTIVES:
        return hpr_penalty_cost_scale(args)
    service = (
        getattr(args, "heat_to_power_ratio", 0.0)
        if getattr(args, "is_heat_pumping", True)
        else getattr(args, "refrigeration_to_power_ratio", 0.0)
    )
    return max(float(service or 0.0), 1.0)


def operate_within(
    *,
    objective,
    initial_points: Sequence[float] | np.ndarray | None,
    bounds: Sequence[Sequence[float]],
    args: HeatPumpTargetInputs,
    cost: Callable[[HPRBackendResult], float | None],
    shortfall: Callable[[HPRBackendResult], float],
    scale: float,
    reason: str,
) -> HPRBackendResult:
    """Return the period's cheapest operation that fits an installed machine.

    Each candidate is ranked on ``cost`` plus ``_OVERSIZE_PENALTY`` times
    ``scale`` (the no-heat-pump cost, in ``cost``'s units) per unit of
    ``shortfall``; a candidate without a cost keeps its objective. The
    operation is the best candidate, re-evaluated with the plain objective,
    that is not a penalised design and leaves a ``shortfall`` of at most
    ``_SHORTFALL_TOLERANCE``, or a failure with ``reason``.
    """

    def operating(x, period_args, **kwargs) -> HPRBackendResult:
        result = objective(x, period_args, **kwargs)
        value = cost(result) if result.success else None
        if value is None:
            return result
        return result.with_updates(
            obj=value + _OVERSIZE_PENALTY * scale * shortfall(result)
        )

    candidates = run_hpr_candidate_search(
        objective=operating,
        initial_points=initial_points,
        bounds=bounds,
        args=args,
        # The starts are in order (the period's own design first): from the
        # cheapest, a low-duty start, a small search fell to the machine off
        # and missed the operation that fits.
        keep_start_order=True,
    )
    # The penalty guides the search; the operation is the best candidate that
    # fits the machine's sizes and turndown, or none.
    for candidate in sorted(candidates, key=lambda candidate: candidate.objective):
        # A candidate outside a cycle limit (still penalised) is no operation.
        result = reject_penalised_design(
            evaluate_hpr_candidate(
                objective=objective, point=candidate.point, args=args
            ),
            args,
        )
        if result.success and shortfall(result) <= _SHORTFALL_TOLERANCE:
            return result.with_updates(
                search_budget_exhausted=search_exhausted(candidates)
            )
    # A period left idle only because the search ran out still says so.
    return HPRBackendResult.failure(reason=reason).with_updates(
        search_budget_exhausted=search_exhausted(candidates)
    )


def compressors_turndown_gap(
    needed: Sequence[MachineComponents] | None,
    installed: Sequence[MachineComponents],
    turndown: float,
    ratio_turndown: float,
) -> float:
    """How far running compressors sit under what they turn down to: their
    share of the installed volume flow and of the design pressure ratio."""
    return _turndown_gap(needed, installed, turndown) + _pressure_ratio_gap(
        needed, installed, ratio_turndown
    )


def _turndown_gap(
    needed: Sequence[MachineComponents] | None,
    installed: Sequence[MachineComponents],
    turndown: float,
) -> float:
    """How far running compressors sit inside their turndown, as shares of
    their installed volume flow.

    A compressor runs at no less than ``turndown`` of its installed volume
    flow, or is off. The gap of each is its distance to the nearer of the
    two, so switching a compressor off is never penalised.
    """
    if not needed or turndown <= 0.0:
        return 0.0
    gap = 0.0
    for machine, limit in zip(needed, installed, strict=True):
        for need, have in zip(machine.compressors, limit.compressors, strict=True):
            if have.volume_flow <= 0.0:
                continue
            share = need.volume_flow / have.volume_flow
            if 0.0 < share < turndown:
                gap += min(share, turndown - share)
    return float(gap)


def _pressure_ratio_gap(
    needed: Sequence[MachineComponents] | None,
    installed: Sequence[MachineComponents],
    turndown: float,
) -> float:
    """How far running compressors sit below their pressure-ratio turndown,
    as shares of their design (installed) pressure ratio.

    A running compressor keeps at least ``turndown`` of its design pressure
    ratio; one moving no volume is off and has no gap.
    """
    if not needed or turndown <= 0.0:
        return 0.0
    gap = 0.0
    for machine, limit in zip(needed, installed, strict=True):
        for need, have in zip(machine.compressors, limit.compressors, strict=True):
            if need.volume_flow <= 0.0 or have.pressure_ratio <= 0.0:
                continue
            gap += max(turndown - need.pressure_ratio / have.pressure_ratio, 0.0)
    return float(gap)


def _oversize(
    needed: Sequence[MachineComponents] | None,
    installed: Sequence[MachineComponents],
) -> float:
    """The summed relative excess of each component over its installed size."""
    if not needed:
        return 0.0
    excess = 0.0
    for machine, limit in zip(needed, installed, strict=True):
        pairs = [
            pair
            for need, have in zip(machine.compressors, limit.compressors, strict=True)
            for pair in (
                (need.volume_flow, have.volume_flow),
                (need.shaft_power, have.shaft_power),
            )
        ] + list(zip(machine.exchanger_areas, limit.exchanger_areas, strict=True))
        for need, have in pairs:
            if need <= have:
                continue
            excess += need / have - 1.0 if have > 0.0 else 1.0 + need
    return float(excess)
