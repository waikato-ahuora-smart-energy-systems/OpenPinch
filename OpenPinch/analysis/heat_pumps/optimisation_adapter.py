"""Translate HPR objectives to the reusable scalar optimisation boundary."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from inspect import Parameter, signature
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from ...contracts.hpr import (
    HPRActiveStage,
    HPRAlternativeDesign,
    HPREffectiveTopology,
    HPREvaluationMode,
    HPRFailureCategory,
    HPRFailureDiagnostic,
    HPRFailureSummary,
    HPRSearchBudget,
    HPRSimulationLoopRecord,
    HPRSimulationStageRecord,
    HPRTargetingError,
    HprTargetSimulationRecord,
    HPRTopologyIdentifier,
)
from ...domain.enums import HeatPumpAndRefrigerationCycle
from ...domain.progress import emit as emit_progress
from ...domain.stream_collection import StreamCollection
from ...domain.value import Value
from ...optimisation.candidates import SWEEP_ROUNDS, sweep_coordinates
from ...optimisation.errors import NoOptimisationCandidatesError
from ...optimisation.models import (
    OptimisationCandidate,
    OptimisationMethod,
    OptimisationOptions,
    OptimisationProblem,
    OptimisationResult,
)
from ...optimisation.service import run_multistart_minimisation
from .common.air import water_sink_temperature
from .common.bill import UtilityCharge
from .common.bundles import (
    AIR_ON_BOTH_SIDES_REASON,
    INFEASIBLE_HEAT_PUMP_REASON,
    INFEASIBLE_REFRIGERATION_REASON,
    LONGEST_PAYBACK,
    ZERO_USEFUL_DUTY_REASON,
    HeatPumpTargetInputs,
    HeatPumpTargetOutputs,
    HPRBackendResult,
    MultiPeriodHPRTargetInputs,
    electricity_basis,
    fixes_cold_cooling,
    fixes_heating_load,
)
from .common.capital import installed_capital, installed_machine
from .common.fluid_limits import fluid_limit_breaches
from .common.streams import get_ambient_air_stream
from .cycles.registry import family_handlers

HPRObjective = Callable[..., HPRBackendResult]
HPRTargetInputs = HeatPumpTargetInputs | MultiPeriodHPRTargetInputs
HPRCandidateSearch = Callable[..., tuple[OptimisationCandidate, ...]]
OptimisationRunner = Callable[..., OptimisationResult]
# A revival hook gives one point, several points or ``None``.
HPRRevival = Callable[..., tuple[float, ...] | Sequence[tuple[float, ...]] | None]

_FAILED_CANDIDATE_OBJECTIVE = 1e30
# The share of a limited payback search's evaluations kept for the least-work
# start while no design serves the load. A small limit keeps what that search
# needs to find a design, up to the most it may take. No share suits every case:
# a refrigerator was still refused at up to 2,000 evaluations that the payback
# search alone would answer, and one was dearer at 3,000. From 3,000 on every
# case tried has an answer.
_HELD_FOR_LEAST_WORK = 0.3
_FEWEST_HELD = 300
_MOST_HELD = 0.7


class _HPRSearchBudgetExhausted(Exception):
    """Internal control flow; never translated into a physical failure."""


# A stage doing no more than this fraction of its design's work has no
# compressor: it is idle, is not charged capital and is not an active stage.
NEGLIGIBLE_STAGE_WORK_FRACTION = 1e-3

# Alternative designs reported beside a target: at most this many, each within
# this fraction of the target's objective.
MAX_ALTERNATIVE_DESIGNS = 3
ALTERNATIVE_DESIGN_GAP = 0.05


class _HPRSearchCandidates(tuple):
    """Tuple-compatible candidates carrying detached search evidence.

    ``designs`` holds the cheapest acceptable search point of each distinct
    design (its working stages and their fluids), cheapest first.
    """

    def __new__(cls, candidates, diagnostics, designs=()):
        value = super().__new__(cls, candidates)
        value.diagnostics = diagnostics
        value.designs = tuple(designs)
        return value

    def __getnewargs__(self):
        return tuple(self), self.diagnostics, self.designs


@dataclass
class _CachedHPRScalarObjective:
    """Pickle-safe exact-coordinate cache for one HPR search invocation."""

    objective: HPRObjective
    args: HPRTargetInputs
    cache: dict[tuple[float, ...], float] = dataclass_field(default_factory=dict)
    viable: dict[tuple[float, ...], OptimisationCandidate] = dataclass_field(
        default_factory=dict
    )
    # The cheapest acceptable point of each distinct design signature.
    designs: dict[tuple, OptimisationCandidate] = dataclass_field(default_factory=dict)
    exhausted: bool = False
    failure_count: int = 0
    failures: list[HPRFailureDiagnostic] = dataclass_field(default_factory=list)
    # Multistart runs finished of ``run_count``, while the search runs.
    runs_done: int | None = None
    run_count: int = 0
    # Added to a design's value this many times its feasibility penalty: a
    # search that follows a limit's edge then stops on its feasible side.
    penalty_weight: float = 0.0
    # Evaluations of the budget that an earlier search of the request used.
    spent: int = 0
    # Evaluations of the budget kept back until a design is acceptable.
    held: int = 0

    @property
    def evaluated(self) -> int:
        """Evaluations of the request so far."""
        return self.spent + len(self.cache)

    def report(self, stage: str, done: int, total: int, unit: str) -> None:
        """Report search progress with the best viable objective so far."""
        emit_progress(
            analysis="hpr_targeting",
            stage=stage,
            done=done,
            total=total,
            unit=unit,
            best_objective=min(
                (candidate.objective for candidate in self.viable.values()),
                default=None,
            ),
            detail=f"{self.evaluated} evaluations",
        )

    def _record_design(
        self, result: HPRBackendResult, key: tuple[float, ...], value: float
    ) -> None:
        signature = _design_signature(result, self.args)
        if signature is None or not reject_penalised_design(result, self.args).success:
            return
        best = self.designs.get(signature)
        if best is None or value < best.objective:
            self.designs[signature] = OptimisationCandidate(objective=value, point=key)

    def __call__(self, point: Sequence[float] | np.ndarray) -> float:
        key = tuple(
            float(value) for value in np.asarray(point, dtype=float).reshape(-1)
        )
        if not np.isfinite(key).all():
            raise ValueError("HPR candidate coordinates must be finite.")
        if key not in self.cache:
            budget = getattr(self.args, "search_budget", None) or HPRSearchBudget()
            held = 0 if self.designs else self.held
            if self.evaluated >= budget.maximum_evaluations - held:
                self.exhausted = True
                raise _HPRSearchBudgetExhausted
            result = evaluate_hpr_candidate(
                objective=self.objective,
                point=key,
                args=self.args,
                artifact_mode=HPREvaluationMode.SEARCH,
                debug=False,
            )
            value = float(result.obj)
            if self.penalty_weight:
                value += self.penalty_weight * float(result.feasibility_penalty)
            if result.success and np.isfinite(value):
                self.viable[key] = OptimisationCandidate(objective=value, point=key)
                self._record_design(result, key, value)
                # Keep bounded recovery candidates even if a backend discards minima.
                self.viable = {
                    item.point: item for item in sorted(self.viable.values())[:16]
                }
            else:
                value = _FAILED_CANDIDATE_OBJECTIVE
                self.failure_count += 1
                if len(self.failures) < 16:
                    self.failures.append(
                        HPRFailureDiagnostic(
                            category=HPRFailureCategory.CANDIDATE_PHYSICAL_INFEASIBILITY,
                            reason_code="candidate.no_viable_result",
                            summary=_bounded_failure_summary(result.failure_reason),
                            candidate_index=len(self.cache),
                            topology=_hpr_topology_identifier(self.args),
                        )
                    )
            self.cache[key] = value
        if self.runs_done is not None:
            self.report("search", self.runs_done, self.run_count, "runs")
        return self.cache[key]


def normalise_hpr_penalty_terms(value: object) -> tuple[float, ...]:
    """Return one stable finite tuple for a documented HPR penalty value."""
    if value is None:
        return ()
    if _contains_boolean(value):
        raise TypeError("HPR penalty terms must be numeric and may not be boolean.")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "HPR penalty terms must form a rectangular numeric array."
        ) from exc
    if raw.dtype.kind not in "iuf":
        raise TypeError("HPR penalty terms must form a rectangular numeric array.")
    try:
        flattened = np.asarray(value, dtype=float).reshape(-1, order="C")
    except (TypeError, ValueError) as exc:
        raise TypeError("HPR penalty terms must be numeric.") from exc
    if not np.isfinite(flattened).all():
        raise ValueError("HPR penalty terms must be finite.")
    return tuple(float(term) for term in flattened)


def initialise_hpr_seed(initialiser, args):
    """An optional screening failure must not rule out a physical cycle search.

    The seed is a starting point, not a Carnot target, so it is searched
    without ``max_carnot_lift``: refused for its lift, it would leave the
    vapour compression search unseeded.
    """
    if not args.initialise_simulated_cycle:
        return None
    try:
        seed_args = (
            args.model_copy(update={"max_carnot_lift": None})
            if hasattr(args, "model_copy")
            else args
        )
        return initialiser(seed_args)
    except HPRTargetingError:
        return None


def _contains_boolean(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        return np.issubdtype(value.dtype, np.bool_)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_contains_boolean(item) for item in value)
    return False


# A penalty below this fraction of the objective is solver tolerance.
PENALTY_TOLERANCE = 1e-6


def solve_hpr_placement(
    f_obj: HPRObjective,
    x0_ls: Sequence[float] | np.ndarray | float | None,
    bnds: Sequence[Sequence[float]],
    args: HeatPumpTargetInputs,
    *,
    candidate_search: HPRCandidateSearch | None = None,
    revive: HPRRevival | Sequence[HPRRevival] | None = None,
    refine: Callable[..., tuple[tuple[float, ...], float]] | None = None,
) -> HPRBackendResult:
    """Optimise one HPR case and translate the first successful candidate.

    ``revive`` and ``refine`` go to the search
    (``run_hpr_candidate_search``)."""
    search = run_hpr_candidate_search if candidate_search is None else candidate_search
    hooks = {
        name: hook
        for name, hook in (("revive", revive), ("refine", refine))
        if hook is not None
    }
    candidates = search(
        objective=f_obj,
        initial_points=x0_ls,
        bounds=bnds,
        args=args,
        **hooks,
    )
    if not candidates:
        raise_hpr_targeting_error(
            args=args,
            message=(
                "Heat pump and refrigeration targeting "
                f"({args.hpr_type}) failed to return any local minima."
            ),
            failures=(),
            evaluated_count=0,
            warm_start_evaluated=bool(normalise_initial_points(x0_ls)),
            search_diagnostics=getattr(candidates, "diagnostics", None),
        )

    failures: list[tuple[int, HPRBackendResult]] = []
    for checked, candidate in enumerate(candidates, start=1):
        result = evaluate_hpr_candidate(
            objective=f_obj,
            point=candidate.point,
            args=args,
        )
        result = reject_penalised_design(result, args)
        found = result.success and np.isfinite(float(result.obj))
        emit_progress(
            analysis="hpr_targeting",
            stage="candidates",
            done=checked,
            total=len(candidates),
            unit="candidates",
            best_objective=float(result.obj) if found else None,
        )
        if found:
            result = result.with_updates(
                alternatives=_alternative_designs(
                    f_obj, args, result, getattr(candidates, "designs", ())
                ),
                search_budget_exhausted=search_exhausted(candidates),
            )
            return translate_hpr_result(
                reported_objective(result, args), ambient_args=args
            )
        failures.append((len(failures), result))
        if result.failure_reason == ZERO_USEFUL_DUTY_REASON:
            # Candidates are ranked by objective: the best valid design is no
            # heat pump, so a worse heat pump further down is not a target.
            break

    raise_hpr_targeting_error(
        args=args,
        message=no_design_message(args, failures)
        + _budget_note(args, search_exhausted(candidates)),
        failures=failures,
        evaluated_count=len(candidates),
        warm_start_evaluated=bool(normalise_initial_points(x0_ls)),
        search_diagnostics=getattr(candidates, "diagnostics", None),
    )


def reported_objective(
    result: HPRBackendResult,
    args: HPRTargetInputs,
) -> HPRBackendResult:
    """``result`` with its objective less its feasibility penalty.

    The search minimises the objective with the penalty, which steers it to
    a feasible design; the target reports its cost ratio. A Carnot design
    keeps a penalty (vapour compression rejects a penalised design), and its
    ``obj`` reported both (review finding 75: a cold room's 3.51 was 0.47 of
    cost). The penalty itself stays in ``feasibility_penalty``.
    """
    penalty = objective_penalty(result, args)
    if penalty <= 0.0:
        return result
    return result.with_updates(obj=float(result.obj) - penalty)


def objective_penalty(result: HPRBackendResult, args: HPRTargetInputs) -> float:
    """``result``'s feasibility penalty in the units of its objective: what
    the search ranked it on above the cost the target reports."""
    penalty = max(float(getattr(result, "feasibility_penalty", 0.0) or 0.0), 0.0)
    if getattr(args, "objective", "auto") in ("total_annualised_cost", "payback"):
        # The objective and its penalty are in the same units ($/y, years).
        return penalty
    duty = float(getattr(args, "Q_hpr_target", 0.0) or 0.0)
    return penalty / duty if duty > 0.0 else 0.0


def reject_penalised_design(
    result: HPRBackendResult,
    args: HeatPumpTargetInputs,
) -> HPRBackendResult:
    """Return a failure for a final design that still carries a penalty.

    The penalty steers the search towards a feasible design (serving the
    duty, staying within the stage limits), but a design still outside them
    at the end is not a target. Carnot designs only seed or screen, and their
    objective is not a cost, so they are kept.
    """
    if not result.success:
        return result
    if _has_air_on_both_sides(result, args):
        return HPRBackendResult.failure(reason=AIR_ON_BOTH_SIDES_REASON)
    over_budget = _over_capital_budget(result, args)
    if over_budget:
        return HPRBackendResult.failure(reason=over_budget)
    if "Carnot" in str(args.hpr_type):
        if _lifts_past_the_maximum(result):
            return HPRBackendResult.failure(reason=CARNOT_LIFT_REASON)
        if (
            fixes_heating_load(args)
            and getattr(args, "is_heat_pumping", True)
            and _served_heating(result, args)
            < float(args.Q_hpr_target) * (1.0 - PENALTY_TOLERANCE)
        ):
            # A Carnot design keeps its other penalties, but one short of a
            # fixed load is no target (Codex review of #762).
            return _short_of_fixed_load(result, args)
        if (
            not getattr(args, "is_heat_pumping", True)
            and fixes_cold_cooling(args)
            and _unserved_cooling(result, args)
        ):
            # These two compare designs of the same service, so one that
            # leaves the cold cooling is none, however short its payback. The
            # warm cooling that water can take may be left (2026-11-27).
            return _refused_refrigerator(result, args)
        if (
            getattr(args, "objective", "auto") == "payback"
            and float(result.obj) >= LONGEST_PAYBACK
            and float(result.feasibility_penalty)
            > PENALTY_TOLERANCE * float(result.obj)
        ):
            # Its penalty takes the whole saving: it never pays back.
            return penalised_failure(result, args)
        return _reject_idle_carnot_design(result, args)
    allowed = PENALTY_TOLERANCE * abs(float(result.obj))
    penalty = float(result.feasibility_penalty)
    if getattr(args, "objective", "auto") in ("operating_cost", "least_work"):
        # The Carnot objective is a ratio over the targeted duty and its
        # penalty is in power, as reported_objective takes it: divided by
        # the duty itself, as calc_hpr_obj divides.
        duty = abs(float(args.Q_hpr_target))
        if duty > 0.0:
            penalty /= duty
    if penalty <= allowed:
        return result
    return penalised_failure(result, args)


def penalised_failure(
    result: HPRBackendResult, args: HeatPumpTargetInputs
) -> HPRBackendResult:
    """The failure of a design its penalty refuses, saying how much of a load
    it must serve it leaves."""
    if not getattr(args, "is_heat_pumping", True):
        return _refused_refrigerator(result, args)
    if fixes_heating_load(args):
        return _short_of_fixed_load(result, args)
    return HPRBackendResult.failure(reason=INFEASIBLE_HEAT_PUMP_REASON)


def _unserved_cooling(result: HPRBackendResult, args) -> float:
    """The cooling (kW) a refrigerator leaves that neither air nor cooling
    water can take, beyond what the rest of the cooling needs on its own;
    0.0 within the penalty's tolerance of the targeted duty."""
    allowance = float(getattr(args, "refrigeration_allowance", None) or 0.0)
    left = float(result.Q_refrigeration) - allowance
    return left if left > PENALTY_TOLERANCE * float(args.Q_hpr_target) else 0.0


def _refused_refrigerator(
    result: HPRBackendResult, args: HeatPumpTargetInputs
) -> HPRBackendResult:
    """The failure of a refrigerator outside its limits, saying how much
    cooling it leaves that only it can serve."""
    left = _unserved_cooling(result, args)
    reason = INFEASIBLE_REFRIGERATION_REASON
    if left:
        reason += (
            f" It leaves {_kw(left)} kW of cooling that neither air nor cooling "
            "water can take."
        )
    # Kept for the search's failure message (_enforced_duty_shortfall).
    return HPRBackendResult.failure(reason=reason).with_updates(
        Q_refrigeration=result.Q_refrigeration
    )


def _over_capital_budget(result: HPRBackendResult, args: HeatPumpTargetInputs) -> str:
    """Why a design is over ``HPR_CAPITAL_BUDGET``, or ``""`` within it (to
    the penalty's tolerance) or with no budget."""
    budget = getattr(args, "capital_budget", None)
    capital = result.hpr_capital_cost
    if budget is None or capital is None:
        return ""
    installed = float(capital.to("$").value)
    if installed <= float(budget) * (1.0 + PENALTY_TOLERANCE):
        return ""
    return (
        f"{INFEASIBLE_HEAT_PUMP_REASON} It has {installed:.4g} $ of installed "
        f"capital, over the {float(budget):.4g} $ HPR_CAPITAL_BUDGET."
    )


def _short_of_fixed_load(
    result: HPRBackendResult, args: HeatPumpTargetInputs
) -> HPRBackendResult:
    """The failure of a heat pump design short of its fixed heating load,
    saying how much of it the design serves."""
    served = _served_heating(result, args)
    reason = (
        f"{INFEASIBLE_HEAT_PUMP_REASON} It serves {_kw(served)} of the "
        f"{_kw(args.Q_hpr_target)} kW heating duty it must meet."
    )
    # Kept for the search's failure message (_enforced_duty_shortfall).
    return HPRBackendResult.failure(reason=reason).with_updates(
        Q_ext_heat=result.Q_ext_heat
    )


CARNOT_LIFT_REASON = (
    "The Carnot design lifts more than HPR_MAX_CARNOT_LIFT in a stage: a "
    "Carnot cycle has a COP at any lift, which no machine has."
)


def _lifts_past_the_maximum(result: HPRBackendResult) -> bool:
    """Whether a Carnot design carries duty past the maximum lift.

    A Carnot design keeps its penalty, so the lift limit is checked on its
    own, held to the penalty's tolerance of the condenser duty.
    """
    duty = float(np.sum(np.abs(result.Q_cond))) if result.Q_cond is not None else 0.0
    return float(result.carnot_lift_excess) > PENALTY_TOLERANCE * max(duty, 1.0)


def _has_air_on_both_sides(
    result: HPRBackendResult,
    args: HeatPumpTargetInputs,
) -> bool:
    """Whether a design draws on air and rejects to air.

    Air is on one side of a machine only. The heat taken from air to air
    is a penalty in the search; here it is a kW duty, held to the penalty's
    own tolerance of the targeted duty.
    """
    duty = max(1.0, abs(float(getattr(args, "Q_hpr_target", 0.0) or 0.0)))
    return float(result.Q_air_to_air) > PENALTY_TOLERANCE * duty


def _reject_idle_carnot_design(
    result: HPRBackendResult,
    args: HeatPumpTargetInputs,
) -> HPRBackendResult:
    """Return a failure for a Carnot design that serves no duty.

    A Carnot design keeps a penalty (it seeds and screens, and its objective
    is not a cost), but one whose condensers and evaporators all carry
    nothing is no heat pump: it fails as a vapour compression design of no
    duty does. A result that reports no stage duties is left alone.
    """
    duties = [
        np.asarray(stage, dtype=float)
        for stage in (result.Q_cond, result.Q_evap)
        if stage is not None
    ]
    if not duties:
        return result
    floor = 1e-9 * max(1.0, abs(float(getattr(args, "Q_hpr_target", 0.0) or 0.0)))
    if all(float(np.sum(np.abs(stage))) <= floor for stage in duties):
        return HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON)
    return result


def raise_hpr_targeting_error(
    *,
    args: HPRTargetInputs,
    message: str,
    failures: Sequence[tuple[int, HPRBackendResult]],
    evaluated_count: int,
    warm_start_evaluated: bool,
    search_diagnostics: HPRFailureSummary | None = None,
) -> None:
    """Raise one bounded public failure from detached candidate facts."""
    topology = _hpr_topology_identifier(args)
    representatives = tuple(
        HPRFailureDiagnostic(
            category=HPRFailureCategory.CANDIDATE_PHYSICAL_INFEASIBILITY,
            reason_code="candidate.no_viable_result",
            summary=_bounded_failure_summary(result.failure_reason),
            candidate_index=index,
            topology=topology,
        )
        for index, result in tuple(failures)[:16]
    )
    if _is_no_beneficial_heat_pump(failures):
        category = HPRFailureCategory.NO_BENEFICIAL_HEAT_PUMP
        index, result = tuple(failures)[-1]
        representatives = (
            *representatives[:15][: len(failures) - 1],
            HPRFailureDiagnostic(
                category=category,
                reason_code="candidate.no_beneficial_heat_pump",
                summary=_bounded_failure_summary(result.failure_reason),
                candidate_index=index,
                topology=topology,
            ),
        )
    elif failures:
        category = HPRFailureCategory.CANDIDATE_PHYSICAL_INFEASIBILITY
    else:
        category = HPRFailureCategory.NO_VIABLE_CANDIDATE
    diagnostics = HPRFailureSummary(
        simulation_backend=getattr(args, "simulation_backend", "coolprop"),
        cycle=str(args.hpr_type),
        evaluated_count=evaluated_count,
        category_counts={category: len(failures) if failures else 1},
        representative_failures=representatives,
        budget=getattr(args, "search_budget", None) or HPRSearchBudget(),
        warm_start_evaluated=warm_start_evaluated,
        warm_start_viable=False,
    )
    if search_diagnostics is not None:
        counts = dict(search_diagnostics.category_counts)
        if failures:
            counts[category] = counts.get(category, 0) + len(failures)
        diagnostics = search_diagnostics.model_copy(
            update={
                "evaluated_count": search_diagnostics.evaluated_count + evaluated_count,
                "category_counts": counts,
                "representative_failures": (
                    search_diagnostics.representative_failures + representatives
                )[:16],
            }
        )
    raise HPRTargetingError(message, diagnostics=diagnostics)


def _design_signature(result: HPRBackendResult, args: HPRTargetInputs) -> tuple | None:
    """Return which stages a design works and their fluids, or ``None``.

    Designs without per-stage work have no signature. Carnot screens share
    one, empty: the search keeps the best acceptable one, and none is an
    alternative to another.
    """
    if "Carnot" in str(getattr(args, "hpr_type", "")):
        return ()
    if result.w_hpr is None:
        return None
    works = np.abs(np.asarray(result.w_hpr, dtype=float).ravel())
    if not works.size:
        return None
    total = float(works.sum())
    fluids = list(result.refrigerants or getattr(args, "refrigerant_ls", None) or [""])
    return tuple(
        (index, str(fluids[min(index, len(fluids) - 1)]))
        for index, work in enumerate(works)
        if work > NEGLIGIBLE_STAGE_WORK_FRACTION * total
    )


def _alternative_designs(
    f_obj: HPRObjective,
    args: HPRTargetInputs,
    selected: HPRBackendResult,
    designs: Sequence[tuple[tuple, OptimisationCandidate]],
    *,
    reject: Callable[[HPRBackendResult, HPRTargetInputs], HPRBackendResult] = (
        reject_penalised_design
    ),
) -> tuple[HPRAlternativeDesign, ...]:
    """Return distinct designs within ``ALTERNATIVE_DESIGN_GAP`` of the target.

    Each is the cheapest search point of a design (working stages and fluids)
    other than the target's, re-evaluated in full; a design ``reject`` turns
    down then is left out.
    """
    objective = float(selected.obj)
    ceiling = objective + ALTERNATIVE_DESIGN_GAP * abs(objective)
    selected_signature = _design_signature(selected, args)
    alternatives = []
    scale = max(abs(objective), 1.0)
    for design, candidate in designs:
        if len(alternatives) >= MAX_ALTERNATIVE_DESIGNS:
            break
        if design == selected_signature or candidate.objective > ceiling:
            continue
        result = reject(
            evaluate_hpr_candidate(objective=f_obj, point=candidate.point, args=args),
            args,
        )
        if not result.success or result.effective_topology is None:
            continue
        alternatives.append(
            HPRAlternativeDesign(
                topology=result.effective_topology,
                objective=float(result.obj),
                objective_gap=(float(result.obj) - objective) / scale,
            )
        )
    return tuple(alternatives)


def no_design_message(
    args: HPRTargetInputs,
    failures: Sequence[tuple[int, HPRBackendResult]],
    *,
    multiperiod: bool = False,
) -> str:
    """The failure message of a search that found no target.

    When the best valid design runs no machine, it says so in heat pump or
    refrigeration words as the target is, and, when every candidate with
    duty failed to solve, names the fluids and one reason: a fluid that
    cannot work on the lift (water below 0.5 bar suction, CO2 above 140 bar)
    was reported as no design improving on the baseline (review finding 75).
    """
    scope = "Multi-period heat pump" if multiperiod else "Heat pump"
    head = f"{scope} and refrigeration targeting ({args.hpr_type})"
    shared = multiperiod and args.period_cases
    stages = [case.args for case in args.period_cases] if shared else [args]
    stage = stages[0]
    # A shared machine that one period can run is not ruled out by its fluid.
    breaches = [fluid_limit_breaches(period) for period in stages]
    fluid_reason = (
        f" No listed refrigerant can work at this load's levels: {breaches[0]}."
        if all(breaches)
        else ""
    )
    if not _is_no_beneficial_heat_pump(failures):
        # A shared design's rejection may come from any period, and ``stage``
        # is the first one's: the best one's rejection states its period and
        # its own shortfall.
        refused = failures[0][1] if failures else None
        if not multiperiod:
            shortfall = _enforced_duty_shortfall(stage, failures)
        elif refused is not None and refused.period_ids:
            shortfall = (
                f" In period {refused.period_ids[0]!r}: "
                f"{_bounded_failure_summary(refused.failure_reason)}"
            )
        else:
            shortfall = ""
        return (
            f"{head} failed to return an optimal result."
            + shortfall
            + fluid_reason
            + _no_air_hint(stage)
        )
    kind = "heat pump" if getattr(stage, "is_heat_pumping", True) else "refrigeration"
    if fluid_reason:
        return f"{head} found no {kind} design.{fluid_reason}"
    message = (
        f"{head} found no {kind} design that improves on the baseline without one."
    )
    unsolved = [result for _index, result in failures[:-1]]
    if unsolved:
        fluids = ", ".join(
            str(fluid) for fluid in getattr(stage, "refrigerant_ls", ()) or ()
        )
        reason = _bounded_failure_summary(unsolved[0].failure_reason)
        with_fluids = f" with {fluids}" if fluids else ""
        message += (
            f" {len(unsolved)} candidates with duty could not be solved{with_fluids}"
            f" (for example: {reason}); the fluid may not suit this lift."
        )
    return message


def _budget_note(args, exhausted: bool) -> str:
    """Why a search that found no target may have missed one: it stopped at
    its evaluation budget (review finding 17); ``""`` when it did not."""
    if not exhausted:
        return ""
    budget = getattr(args, "search_budget", None) or HPRSearchBudget()
    return (
        f" The search stopped at its {budget.maximum_evaluations} evaluation "
        "budget, so a design that pays may lie beyond it; a larger "
        "maximum_evaluations searches further."
    )


def _served_heating(result: HPRBackendResult, args) -> float:
    """The targeted heating a design serves: the duty less the hot utility
    it leaves beyond the heating allowance (what the penalty charges)."""
    target = float(args.Q_hpr_target)
    allowance = float(getattr(args, "heating_allowance", None) or 0.0)
    unserved = max(float(result.Q_ext_heat) - allowance, 0.0)
    return min(max(target - unserved, 0.0), target)


def _enforced_duty_shortfall(
    stage, failures: Sequence[tuple[int, HPRBackendResult]]
) -> str:
    """The most heating any design served, when the load was fixed and
    designs fell short of it (their rejections keep ``Q_ext_heat``); for a
    refrigerator, the least cooling any left that only it can serve."""
    if not getattr(stage, "is_heat_pumping", True):
        left = [
            _unserved_cooling(result, stage)
            for _index, result in failures
            if str(result.failure_reason or "").startswith(
                INFEASIBLE_REFRIGERATION_REASON
            )
        ]
        if not left or not min(left):
            return ""
        return (
            " A refrigerator must serve all the cooling that neither air nor "
            "cooling water can take: the least any design leaves is "
            f"{_kw(min(left))} kW."
        )
    if not fixes_heating_load(stage):
        return ""
    served = [
        _served_heating(result, stage)
        for _index, result in failures
        if str(result.failure_reason or "").startswith(INFEASIBLE_HEAT_PUMP_REASON)
    ]
    if not served:
        return ""
    # What fixed the load: the objective, or the enforce key.
    objective = getattr(stage, "objective", "auto")
    rule = (
        f"HPR_OBJECTIVE {objective!r}"
        if objective in ("least_work", "payback")
        else "HPR_ENFORCE_HEATING_DUTY"
    )
    if max(served) >= float(stage.Q_hpr_target) * (1.0 - PENALTY_TOLERANCE):
        return (
            f" Designs that serve the whole heating duty {rule} requires carry "
            "another feasibility penalty, such as a stage outside its limits."
        )
    target = float(stage.Q_hpr_target)
    return (
        f" No design serves the whole heating duty {rule} requires: the most "
        f"served is {_kw(max(served))} of {_kw(target)} kW, "
        f"{target - max(served):.6g} kW short."
    )


def _kw(duty: float) -> str:
    """A duty to 0.1 kW, a whole one without its decimal: four figures gave
    a large load and the part served as one number (D-22)."""
    return f"{round(float(duty), 1):.12g}"


def _no_air_hint(stage) -> str:
    """Why a refrigerator with ambient air off may find no design, or ``""``.

    Without cooling water in the case either, its condenser can reject only
    to the process's heat sinks, which may not take the heat its evaporators
    lift (review finding 75, E-HEN-14).
    """
    if (
        getattr(stage, "is_heat_pumping", True)
        or getattr(stage, "ambient_air_enabled", True)
        or water_sink_temperature(stage) is not None
    ):
        return ""
    return (
        " With ambient air off (HPR_AMBIENT_AIR_ENABLED False) and no cooling"
        " water near ambient in the case the condenser"
        " can reject only to the process's heat sinks, which may not take the"
        " heat; turn air on or lower the load."
    )


def _is_no_beneficial_heat_pump(
    failures: Sequence[tuple[int, HPRBackendResult]],
) -> bool:
    """Whether the best valid candidate was a zero-duty (no heat pump) design."""
    return bool(failures) and failures[-1][1].failure_reason == ZERO_USEFUL_DUTY_REASON


def _bounded_failure_summary(reason: str | None) -> str:
    summary = "candidate returned an unsuccessful or non-finite result"
    if reason:
        summary = " ".join(str(reason).split()) or summary
    return summary[:512]


def _hpr_topology_identifier(
    args: HPRTargetInputs,
) -> HPRTopologyIdentifier | None:
    hpr_type = args.hpr_type
    if hpr_type == HeatPumpAndRefrigerationCycle.CascadeVapourComp.value:
        stage_args: HeatPumpTargetInputs | None
        if isinstance(args, MultiPeriodHPRTargetInputs):
            selected_case = next(
                (
                    case
                    for case in args.period_cases
                    if str(case.period_id) == str(args.selected_period_id)
                ),
                None,
            )
            if selected_case is None:
                selected_case = next(
                    (
                        case
                        for case in args.period_cases
                        if int(case.period_idx) == int(args.selected_period_idx)
                    ),
                    None,
                )
            stage_args = selected_case.args if selected_case is not None else None
        else:
            stage_args = args
        if (
            stage_args is not None
            and int(stage_args.n_cond) == 1
            and int(stage_args.n_evap) == 1
        ):
            return HPRTopologyIdentifier.SINGLE_STAGE_VAPOUR_COMPRESSION
    try:
        return family_handlers(hpr_type).topology_identifier
    except ValueError:
        return None


def run_hpr_candidate_search(
    *,
    objective: HPRObjective,
    initial_points: Sequence[float] | np.ndarray | float | None,
    bounds: Sequence[Sequence[float]],
    args: HPRTargetInputs,
    optimiser: OptimisationRunner = run_multistart_minimisation,
    revive: HPRRevival | Sequence[HPRRevival] | None = None,
    refine: Callable[..., tuple[tuple[float, ...], float]] | None = None,
    keep_start_order: bool = False,
) -> tuple[OptimisationCandidate, ...]:
    """Return ranked backend and warm-start candidates for an HPR objective.

    The runs take the warm starts best first, or in the order given with
    ``keep_start_order`` (an installed machine's operation, whose starts
    are ordered).

    ``revive(point, args, objective)``, for a Carnot search, gives a point to
    descend again from after the final sweep, several points (the best is
    descended), or ``None``; ``revive`` may also be several hooks, tried in
    turn. ``refine(point,
    value, args, objective, descend)`` then returns a point and its
    objective, kept if better; ``descend(other_objective, start)`` sweeps and
    polishes ``other_objective`` from ``start`` within the search's budget.
    """
    starts = normalise_initial_points(initial_points)
    bound_array = np.asarray(bounds, dtype=float)
    if (
        bound_array.ndim != 2
        or bound_array.shape[1:] != (2,)
        or not len(bound_array)
        or not np.isfinite(bound_array).all()
        or np.any(bound_array[:, 0] > bound_array[:, 1])
    ):
        raise ValueError("HPR search requires finite ordered bounds.")
    for point in starts:
        if (
            len(point) != len(bound_array)
            or not np.isfinite(point).all()
            or np.any(point < bound_array[:, 0])
            or np.any(point > bound_array[:, 1])
        ):
            raise ValueError("HPR initial points must be finite and within bounds.")
    budget = getattr(args, "search_budget", None) or HPRSearchBudget()
    spent = 0
    # Few designs serve a fixed load within their limits, and the search for
    # the least work finds one easily; payback has many shallow basins. That
    # design is one more start (C-13), searched for with at most half of the
    # evaluations left, and what it uses is off the payback search's. Under a
    # limit the payback search goes first, since with few evaluations that
    # start's basin is all it would see, and has it with what is left. Until a
    # design serves the load it keeps some of them back (``_HELD_FOR_LEAST_WORK``).
    seeded = (
        "Carnot" in str(args.hpr_type)
        and getattr(args, "objective", "auto") == "payback"
        and budget.maximum_evaluations > 1
    )

    def least_work_start(evaluations: int) -> tuple[tuple[float, ...] | None, int]:
        """The least-work design and the evaluations its search used."""
        least_work = copy(args)
        least_work.objective = "least_work"
        least_work.search_budget = budget.model_copy(
            update={"maximum_evaluations": evaluations}
        )
        serving = run_hpr_candidate_search(
            objective=objective,
            initial_points=starts,
            bounds=bounds,
            args=least_work,
            optimiser=optimiser,
            revive=revive,
            refine=refine,
        )
        best = min(serving, key=lambda candidate: candidate.objective, default=None)
        used = serving.diagnostics.evaluated_count
        return (None if best is None else best.point), used

    if seeded and not budget.limits_evaluations:
        start, spent = least_work_start(budget.maximum_evaluations // 2)
        if start is not None:
            starts = (*starts, start)
    cached_scalar = _CachedHPRScalarObjective(
        objective=objective, args=args, spent=spent
    )
    if seeded and budget.limits_evaluations:
        limit = budget.maximum_evaluations
        fewest = min(_FEWEST_HELD, _MOST_HELD * limit)
        cached_scalar.held = int(max(_HELD_FOR_LEAST_WORK * limit, fewest))

    warm_start_candidates = []
    problem = OptimisationProblem(
        objective=cached_scalar,
        bounds=tuple((float(lower), float(upper)) for lower, upper in bounds),
        initial_points=starts,
        args=(),
    )
    options = OptimisationOptions(
        # A request-local counter/cache cannot be shared with process workers.
        # Execute restarts serially so the bound includes every restart/polish.
        n_runs=1,
        maxiter=budget.maximum_iterations,
        maxfun=budget.maximum_evaluations,
        local_method=None,
    )
    backend_candidates = []
    warm_start_viable = False
    method = _resolve_hpr_optimisation_method(args.bb_minimiser)
    run_count = max(1, int(args.max_multi_start))
    seed_offset = int(getattr(args, "search_seed", 0) or 0)
    # Each warm start seeds one restart, first; the rest explore from Latin
    # hypercube points, so the restarts do not all fall into one basin.
    n_warm_runs = min(len(starts), run_count)
    explore = _latin_hypercube_starts(
        bound_array, run_count - n_warm_runs, seed=seed_offset
    )
    try:
        for index, point in enumerate(starts, start=1):
            warm_start_candidates.append(
                OptimisationCandidate(
                    objective=cached_scalar(point),
                    point=point,
                )
            )
            warm_start_viable = warm_start_viable or point in cached_scalar.viable
            cached_scalar.report("warm_starts", index, len(starts), "starts")
        # The runs take the warm starts best first: a one-run search runs
        # from one only (basic_pinch's Carnot heat pump fell onto the machine
        # off from the first it was given, review finding 1).
        if not keep_start_order:
            starts = [
                candidate.point
                for candidate in sorted(
                    warm_start_candidates, key=lambda candidate: candidate.objective
                )
            ]
        cached_scalar.run_count = run_count
        for run in range(run_count):
            cached_scalar.runs_done = run
            cached_scalar.report("search", run, run_count, "runs")
            try:
                run_starts = (
                    starts[run:] + starts[:run]
                    if run < n_warm_runs
                    else [explore[run - n_warm_runs]]
                )
                run_problem = replace(problem, initial_points=run_starts)
                result = optimiser(
                    run_problem,
                    method=method,
                    options=replace(options, seed=run + seed_offset),
                )
                backend_candidates.extend(result.candidates)
                # The generic polishing pool owns private objective copies and
                # deliberately suppresses exceptions. HPR must share its budget
                # and propagate internal failures, so polish in this invocation.
                for candidate in result.candidates:
                    if not _can_finish_gradient(cached_scalar, budget, candidate.point):
                        break
                    minimize(
                        cached_scalar,
                        candidate.point,
                        method="SLSQP",
                        bounds=problem.bounds,
                        options={"maxiter": budget.maximum_iterations},
                    )
            except NoOptimisationCandidatesError:
                continue
        cached_scalar.runs_done = run_count
        cached_scalar.report("search", run_count, run_count, "runs")
        found = (*backend_candidates, *warm_start_candidates)
        if found and "Carnot" in str(args.hpr_type):
            # A Carnot objective costs milliseconds and has a kink at every
            # kink of the composite curves, with shallow basins between
            # them. The best point is swept one coordinate at a time and
            # what the sweep reaches is polished; a better level pays only
            # once the others have moved with it, which the polish does, so
            # the two alternate until a sweep finds nothing. Every point
            # tried is ranked with the rest (``cached_scalar.viable``).
            # A search of one run is swept too, within its budget: unswept,
            # the heat pump guide's one-run call on basic_pinch stopped on
            # the machine off (review finding 1).
            best = min(found)
            point, value = best.point, best.objective
            # One step of its own, not a run reported at every value tried.
            cached_scalar.runs_done = None
            cached_scalar.report("sweep", 0, 1, "sweeps")
            point, value = _sweep_and_polish(
                cached_scalar, point, value, problem.bounds, budget
            )

            # A design that stops with idle levels cannot use them again
            # (``revive``): it is descended again from the point with them
            # given duty, while that finds a better design. Then a descent in
            # other coordinates (``refine``), with this search's sweep, polish
            # and budget. Each revival hook in turn, each followed by the
            # refine: the search first takes the steps it takes with the
            # first hook alone, and every later step keeps only what is
            # better.
            def descend(other_objective, start):
                return _sweep_and_polish(
                    cached_scalar,
                    tuple(start),
                    float(other_objective(tuple(start))),
                    problem.bounds,
                    budget,
                    objective=other_objective,
                )

            if revive is None:
                revivals = ()
            else:
                revivals = (revive,) if callable(revive) else tuple(revive)
            for hook in revivals or (None,):
                for _revival in range(SWEEP_ROUNDS if hook is not None else 0):
                    start = _best_revival(cached_scalar, hook(point, args, objective))
                    if start is None:
                        break
                    revived, revived_value = _sweep_and_polish(
                        cached_scalar,
                        start,
                        float(cached_scalar(start)),
                        problem.bounds,
                        budget,
                    )
                    if not revived_value < value:
                        break
                    point, value = revived, revived_value
                if refine is not None:
                    refined, refined_value = refine(
                        point, value, args, cached_scalar, descend
                    )
                    if refined_value < value:
                        point, value = tuple(refined), float(refined_value)
            # Levels held at a profile corner by the minimum stage lift lie
            # in a kinked valley: the sweep moves one coordinate and SLSQP
            # stalls on the kink. Nelder-Mead follows it.
            point, value = _nelder_mead_polish(
                cached_scalar, point, value, problem.bounds, budget
            )
            cached_scalar.report("sweep", 1, 1, "sweeps")
    except _HPRSearchBudgetExhausted:
        pass
    cached_scalar.held = 0
    left = budget.maximum_evaluations - cached_scalar.evaluated
    if seeded and budget.limits_evaluations and left > 1:
        # Where no design serves the load yet, the search may have stopped
        # before the sweep of its own best point: that follows.
        own = [] if cached_scalar.designs else sorted(cached_scalar.viable.values())
        start, used = least_work_start(left // 2)
        cached_scalar.spent += used
        try:
            for point in (start, *(candidate.point for candidate in own[:1])):
                if point is not None:
                    _sweep_and_polish(
                        cached_scalar,
                        point,
                        cached_scalar(point),
                        problem.bounds,
                        budget,
                    )
        except _HPRSearchBudgetExhausted:
            pass
    return _ranked_search_candidates(
        cached_scalar,
        backend_candidates,
        warm_start_candidates,
        warm_start_viable=warm_start_viable,
    )


def collect_hpr_candidates(
    search: Callable[[Callable[[Sequence[float]], float]], object],
    *,
    objective: HPRObjective,
    args: HPRTargetInputs,
    penalty_weight: float = 0.0,
) -> tuple[OptimisationCandidate, ...]:
    """Run ``search(cost)`` and rank every point it costs, as
    ``run_hpr_candidate_search`` does its own.

    ``cost(point)`` is a point's objective plus ``penalty_weight`` times its
    feasibility penalty. The evaluation budget ends the search.
    """
    cached_scalar = _CachedHPRScalarObjective(
        objective=objective,
        args=args,
        runs_done=0,
        run_count=1,
        penalty_weight=penalty_weight,
    )
    try:
        search(cached_scalar)
        cached_scalar.report("search", 1, 1, "runs")
    except _HPRSearchBudgetExhausted:
        pass
    return _ranked_search_candidates(cached_scalar, (), ())


def _ranked_search_candidates(
    cached_scalar: _CachedHPRScalarObjective,
    backend_candidates: Sequence[OptimisationCandidate],
    warm_start_candidates: Sequence[OptimisationCandidate],
    *,
    warm_start_viable: bool = False,
) -> _HPRSearchCandidates:
    """A finished search's candidates, best first, and what it found out."""
    args = cached_scalar.args
    counts = {}
    if cached_scalar.failure_count:
        counts[HPRFailureCategory.CANDIDATE_PHYSICAL_INFEASIBILITY] = (
            cached_scalar.failure_count
        )
    if cached_scalar.exhausted:
        counts[HPRFailureCategory.BUDGET_EXHAUSTION] = 1
    if not cached_scalar.viable:
        counts[HPRFailureCategory.NO_VIABLE_CANDIDATE] = 1
    diagnostics = HPRFailureSummary(
        simulation_backend=getattr(args, "simulation_backend", "coolprop"),
        cycle=str(args.hpr_type),
        evaluated_count=cached_scalar.evaluated,
        category_counts=counts,
        representative_failures=tuple(cached_scalar.failures),
        budget=getattr(args, "search_budget", None) or HPRSearchBudget(),
        warm_start_evaluated=bool(warm_start_candidates),
        warm_start_viable=warm_start_viable,
    )
    return _HPRSearchCandidates(
        _merge_ranked_candidates(
            backend_candidates,
            (
                *warm_start_candidates,
                *cached_scalar.viable.values(),
                # The cheapest acceptable point of each design: slightly
                # penalised points can rank below it and fill ``viable``, and
                # a penalised design is no target.
                *cached_scalar.designs.values(),
            ),
        ),
        diagnostics,
        sorted(cached_scalar.designs.items(), key=lambda item: item[1]),
    )


def _sweep_and_polish(
    cached_scalar: _CachedHPRScalarObjective,
    point: tuple[float, ...],
    value: float,
    bounds,
    budget: HPRSearchBudget,
    *,
    objective: Callable | None = None,
) -> tuple[tuple[float, ...], float]:
    """Sweep ``point`` one coordinate at a time and polish what the sweep
    reaches with SLSQP, in turn, until a sweep finds nothing better.

    ``objective`` (default ``cached_scalar``) is what is minimised; the
    budget is ``cached_scalar``'s."""
    objective = cached_scalar if objective is None else objective
    for _pass in range(SWEEP_ROUNDS):
        swept, swept_value = sweep_coordinates(objective, point, bounds, rounds=1)
        if not swept_value < value:
            break
        point, value = swept, swept_value
        if not _can_finish_gradient(cached_scalar, budget, point):
            break
        polished = minimize(
            objective,
            point,
            method="SLSQP",
            bounds=bounds,
            options={"maxiter": budget.maximum_iterations},
        )
        if float(polished.fun) < value:
            point = tuple(
                float(np.clip(x, lower, upper))
                for x, (lower, upper) in zip(polished.x, bounds)
            )
            value = float(objective(point))
    return point, value


def _best_revival(
    cached_scalar: _CachedHPRScalarObjective, starts
) -> tuple[float, ...] | None:
    """The best of what a revival hook gives: one point, several, or none."""
    if starts is None:
        return None
    points = np.atleast_2d(np.asarray(starts, dtype=float))
    if not points.size:
        return None
    return min(
        (tuple(float(value) for value in point) for point in points),
        key=cached_scalar,
    )


NELDER_MEAD_EVALUATIONS = 1_000


def _nelder_mead_polish(
    cached_scalar: _CachedHPRScalarObjective,
    point: tuple[float, ...],
    value: float,
    bounds,
    budget: HPRSearchBudget,
) -> tuple[tuple[float, ...], float]:
    """Descend ``point`` with Nelder-Mead and, if that is better, sweep and
    polish what it reaches; the result is kept only if better."""
    result = minimize(
        cached_scalar,
        np.asarray(point, dtype=float),
        method="Nelder-Mead",
        bounds=bounds,
        options={
            "maxfev": NELDER_MEAD_EVALUATIONS,
            "xatol": 1e-7,
            "fatol": 1e-10,
            "adaptive": True,
        },
    )
    reached = tuple(
        float(np.clip(x, lower, upper)) for x, (lower, upper) in zip(result.x, bounds)
    )
    reached_value = float(cached_scalar(reached))
    if not reached_value < value:
        return point, value
    return _sweep_and_polish(cached_scalar, reached, reached_value, bounds, budget)


def search_exhausted(candidates) -> bool:
    """Whether the search that returned ``candidates`` stopped at its
    evaluation budget (its diagnostics count a budget exhaustion)."""

    diagnostics = getattr(candidates, "diagnostics", None)
    counts = getattr(diagnostics, "category_counts", None) or {}
    return HPRFailureCategory.BUDGET_EXHAUSTION in counts


def _latin_hypercube_starts(
    bounds: np.ndarray, count: int, *, seed: int
) -> list[tuple[float, ...]]:
    """Return ``count`` Latin hypercube points across ``bounds``."""
    if count <= 0:
        return []
    sample = qmc.LatinHypercube(d=len(bounds), rng=np.random.default_rng(seed)).random(
        count
    )
    # Scaled by hand: fixed coordinates (zero-width bounds) are allowed.
    points = bounds[:, 0] + sample * (bounds[:, 1] - bounds[:, 0])
    return [tuple(float(value) for value in point) for point in points]


def _can_finish_gradient(
    cached_scalar: _CachedHPRScalarObjective,
    budget: HPRSearchBudget,
    point: Sequence[float],
) -> bool:
    """Return whether the budget covers one SLSQP finite-difference gradient.

    SLSQP estimates each gradient from the point plus one step per coordinate,
    and needs at least one more evaluation to move. With fewer evaluations
    left, a polish only spends the budget on probes and cannot improve.
    """
    remaining = budget.maximum_evaluations - cached_scalar.evaluated
    return remaining >= len(point) + 2


def normalise_initial_points(
    values: Sequence[float] | np.ndarray | float | None,
) -> tuple[tuple[float, ...], ...]:
    """Normalise accepted HPR warm-start forms into immutable row vectors."""
    if values is None:
        return ()
    block = np.asarray(values, dtype=float)
    if block.size == 0:
        return ()
    if block.ndim == 0:
        block = block.reshape(1, 1)
    elif block.ndim == 1:
        block = block.reshape(1, -1)
    else:
        block = block.reshape(block.shape[0], -1)
    return tuple(tuple(float(value) for value in row) for row in block)


def _resolve_hpr_optimisation_method(method: Any) -> OptimisationMethod:
    """Resolve one exact configured optimiser identifier or enum value."""
    if isinstance(method, OptimisationMethod):
        return method
    if method is None:
        return OptimisationMethod.DUAL_ANNEALING
    raw_value = getattr(method, "value", method)
    if not isinstance(raw_value, str):
        raise TypeError(
            "Optimizer handle must be a string or enum value; "
            f"got {type(method).__name__}."
        )
    try:
        return OptimisationMethod(raw_value)
    except ValueError:
        supported = ", ".join(item.value for item in OptimisationMethod)
        raise ValueError(
            f"Unsupported optimiser identifier {method!r}. "
            f"Supported identifiers: {supported}."
        ) from None


def evaluate_hpr_candidate(
    *,
    objective: HPRObjective,
    point: Sequence[float] | np.ndarray,
    args: HPRTargetInputs,
    debug: bool | None = None,
    artifact_mode: HPREvaluationMode = HPREvaluationMode.FINAL,
) -> HPRBackendResult:
    """Evaluate and type-check one HPR candidate without hiding failures."""
    objective_kwargs = {"debug": args.debug if debug is None else debug}
    if _accepts_artifact_mode(objective):
        objective_kwargs["artifact_mode"] = artifact_mode
    result = objective(np.asarray(point, dtype=float), args, **objective_kwargs)
    if not isinstance(result, HPRBackendResult):
        raise TypeError(
            "Heat pump and refrigeration objective functions must return "
            "HPRBackendResult."
        )
    if artifact_mode is HPREvaluationMode.SEARCH:
        return result.with_updates(
            artifacts=None,
            target_simulation_record=None,
            period_outputs=_strip_search_period_artifacts(result.period_outputs),
        )
    return result


def _accepts_artifact_mode(objective: HPRObjective) -> bool:
    try:
        parameters = signature(objective).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == "artifact_mode" or parameter.kind is Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _strip_search_period_artifacts(
    period_outputs: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if period_outputs is None:
        return None
    return {
        period_id: (
            output.with_updates(artifacts=None, target_simulation_record=None)
            if isinstance(output, HPRBackendResult)
            else output
        )
        for period_id, output in period_outputs.items()
    }


def translate_hpr_result(
    result: HPRBackendResult,
    *,
    ambient_args: HeatPumpTargetInputs,
) -> HPRBackendResult:
    """Attach parent-level ambient streams to a successful backend result."""
    return result.with_updates(
        success=True,
        amb_streams=get_ambient_air_stream(
            result.Q_amb_hot,
            result.Q_amb_cold,
            ambient_args,
        ),
    )


def translate_hpr_output(
    result: HPRBackendResult,
    *,
    objective: tuple[str, str] | None = None,
    asked_loads: list[float] | None = None,
) -> HeatPumpTargetOutputs:
    """Validate one internal backend result as the caller-facing HPR contract.

    ``objective`` is the name of the objective that ranked the design and the
    unit of its ``obj``, as ``objective_label`` gives them, and
    ``asked_loads`` the load (kW) asked for in each period.
    """
    fields = result.to_output_fields() | {"asked_loads": asked_loads}
    if objective is not None:
        fields["objective"], fields["objective_unit"] = objective
    output = HeatPumpTargetOutputs.model_validate(fields)
    _validate_hpr_public_value(output, active=set())
    try:
        output = deepcopy(output)
    except Exception as exc:
        raise TypeError(
            "Public HPR output contains a non-detached runtime artifact."
        ) from exc
    return output


def _validate_hpr_public_value(value: Any, *, active: set[int]) -> None:
    """Fail closed for arbitrary copyable objects in permissive nested fields."""
    if value is None or isinstance(
        value, (str, bool, int, float, np.integer, np.floating, np.bool_)
    ):
        return
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise TypeError("Public HPR arrays must contain real numeric values.")
        return
    if isinstance(value, (Value, StreamCollection)):
        # These established domain containers have explicit reporting schemas;
        # their caches and unit registries are not public output fields.
        _validate_hpr_public_value(value.to_dict(), active=active)
        return
    identity = id(value)
    if identity in active:
        raise TypeError("Public HPR output must not contain reference cycles.")
    active.add(identity)
    try:
        if isinstance(
            value,
            (
                HeatPumpTargetOutputs,
                HprTargetSimulationRecord,
                HPRSimulationLoopRecord,
                HPRSimulationStageRecord,
                HPREffectiveTopology,
                HPRActiveStage,
                HPRAlternativeDesign,
            ),
        ):
            children = (getattr(value, name) for name in type(value).model_fields)
        elif isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise TypeError("Public HPR mappings require string keys.")
            children = value.values()
        elif isinstance(value, (list, tuple)):
            children = value
        else:
            raise TypeError(
                f"Public HPR output contains unsupported {type(value).__name__}."
            )
        for child in children:
            _validate_hpr_public_value(child, active=active)
    finally:
        active.remove(identity)


# Ratios rather than amounts: a period with no machine running does not dilute
# them.
_HPR_RATIO_FIELDS = frozenset({"cop_h", "eta_he"})


def aggregate_hpr_period_results(
    period_outputs: dict[str, HPRBackendResult],
    weights: Sequence[float] | np.ndarray,
    *,
    idle_weight: float = 0.0,
    duties: Sequence[float] | np.ndarray | None = None,
) -> tuple[HPRBackendResult, float]:
    """Apply HPR-specific weighted-operation and peak-capital policies.

    ``idle_weight`` is the schedule share of periods with no HPR load, which
    have no result: no machine runs there, so they add no operation (duties,
    work, operating cost, emissions, penalty) but dilute the loaded periods'
    share of it. What such a period pays and emits for its utilities is the
    zone's, added once the machine is chosen (``with_idle_period_utilities``).
    Ratios such as the COP and the peak capital do not change.

    ``duties`` are the periods' targeted duties. A per-kW objective (one
    without a cost breakdown, such as Carnot's) is then the year's cost over
    the year's targeted duty, not an average of each period's ratio.
    """
    ordered = list(period_outputs.values())
    if not ordered:
        raise ValueError("At least one HPR period result is required.")
    weights_array = np.asarray(weights, dtype=float)
    if (
        weights_array.shape != (len(ordered),)
        or not np.isfinite(weights_array).all()
        or float(weights_array.sum()) <= 0.0
    ):
        raise ValueError("Period weights must be finite and have a positive sum.")
    if not np.isfinite(idle_weight) or idle_weight < 0.0:
        raise ValueError("The idle period weight must be finite and non-negative.")
    loaded_share = float(weights_array.sum()) / (
        float(weights_array.sum()) + float(idle_weight)
    )

    updates: dict[str, Any] = {}
    for field in (
        "obj",
        "utility_tot",
        "w_net",
        "Q_ext_heat",
        "Q_ext_cold",
        "feasibility_penalty",
        "Q_amb_hot",
        "Q_amb_cold",
        "Q_amb_cold_condenser",
        "Q_water_condenser",
        "w_hpr",
        "w_he",
        "heat_recovery",
        "cop_h",
        "eta_he",
        "Q_cond",
        "Q_evap",
        "Q_cond_he",
        "Q_evap_he",
        "Q_heat",
        "Q_cool",
        "hpr_operating_cost",
        "hpr_emissions",
    ):
        weighted = _aggregate_result_field(
            ordered,
            field,
            weights=weights_array,
            reducer="weighted",
            share=1.0 if field in _HPR_RATIO_FIELDS else loaded_share,
        )
        if weighted is not None:
            updates[field] = weighted

    annual_cop = _annual_cop(ordered, weights_array)
    if annual_cop is not None:
        updates["cop_h"] = annual_cop

    # Capacity is sized for the peak period, so capital takes the maximum.
    for field in (
        "hpr_capital_cost",
        "hpr_annualized_capital_cost",
        "hpr_hot_utility_annualized_capital_cost",
        "hpr_refrigeration_annualized_capital_cost",
    ):
        maximum = _aggregate_result_field(
            ordered,
            field,
            weights=None,
            reducer="max",
        )
        if maximum is not None:
            updates[field] = maximum

    machine_peaks = _installed_machine_capital(ordered) or _peak_machine_capital(
        ordered
    )
    if machine_peaks is not None:
        machine_capital, machine_annualized_capital = machine_peaks
        updates["hpr_machine_capital_costs"] = machine_capital
        updates["hpr_machine_annualized_capital_costs"] = machine_annualized_capital
        updates["hpr_capital_cost"] = Value(sum(machine_capital), "$")
        updates["hpr_annualized_capital_cost"] = Value(
            sum(machine_annualized_capital), "$/y"
        )

    utility_capital = _peak_utility_capital(ordered)
    if utility_capital is not None:
        updates["hpr_utility_annualized_capital_cost"] = utility_capital

    operating = updates.get("hpr_operating_cost")
    annualized_capital = updates.get("hpr_annualized_capital_cost")
    if operating is not None and annualized_capital is not None:
        try:
            total = operating + annualized_capital
            if utility_capital is not None:
                total = total + utility_capital
            updates["hpr_total_annualized_cost"] = total
        except (TypeError, ValueError):
            pass
    if "hpr_total_annualized_cost" not in updates:
        weighted_total = _aggregate_result_field(
            ordered,
            "hpr_total_annualized_cost",
            weights=weights_array,
            reducer="weighted",
        )
        if weighted_total is not None:
            updates["hpr_total_annualized_cost"] = weighted_total

    topology = _shared_effective_topology(ordered)
    if topology is not None:
        updates["effective_topology"] = topology

    shared_objective = _shared_candidate_objective(
        ordered, weights_array, loaded_share=loaded_share, duties=duties
    )
    updates["obj"] = shared_objective
    return ordered[0].with_updates(**updates), shared_objective


def _shared_effective_topology(
    results: list[HPRBackendResult],
) -> HPREffectiveTopology | None:
    """Return one topology for a shared design: a stage working in any period.

    Each active stage is reported as it runs in the first period that uses it.
    """
    topologies = [r.effective_topology for r in results if r.effective_topology]
    if not topologies:
        return None
    stages: dict[int, HPRActiveStage] = {}
    for topology in topologies:
        for stage in topology.active_stages:
            stages.setdefault(stage.index, stage)
    first = topologies[0]
    return HPREffectiveTopology.from_stages(
        cycle=first.cycle,
        condensers=first.condensers,
        evaporators=first.evaporators,
        configured_stages=first.configured_stages,
        active_stages=tuple(stages[index] for index in sorted(stages)),
    )


def relative_feasibility_penalty(relative_violations, *, rho: float) -> float:
    """Return the dimensionless exact penalty rho * sum(r + r^2) over r > 0.

    ``r`` is each violation as a fraction of Q_hpr_target. The linear part makes
    the penalty exact: every unit of violation costs rho times the no-heat-pump
    cost of serving it, so a design never gains by leaving part of its duty
    unserved. The quadratic part steepens large violations for the search.
    """
    r = np.maximum(np.asarray(relative_violations, dtype=float).ravel(), 0.0)
    if not r.size:
        return 0.0
    return float(rho) * float(np.sum(r + r**2))


def build_hpr_accounting(
    *,
    work: float,
    Q_ext_heat: float,
    Q_ext_cold: float,
    args: HeatPumpTargetInputs,
    Q_cooling_water: float = 0.0,
    penalty_terms: object = None,
    penalise_external_cold_when_refrigerating: bool = False,
    refrigeration_allowance: float = 0.0,
    charge: UtilityCharge | None = None,
) -> tuple[float, float, float, float]:
    """Standardise HPR utility, feasibility-penalty, and objective semantics.

    ``Q_ext_cold`` is the external cold met by refrigeration and
    ``Q_cooling_water`` the part met by cooling water. The utilities cost their
    ``charge``, or without one their duties at the price ratios.
    """
    # Violations are relative to the targeted duty; the dimensionless penalty
    # is priced in power-equivalent units at the targeted service's no-heat-
    # pump value (Q_hpr_target x its price ratio, at least x1), matching the
    # power-equivalent objective below. It does not vanish with a zero ratio.
    duty_scale = max(abs(float(args.Q_hpr_target)), 1.0)
    is_heat_pumping = getattr(args, "is_heat_pumping", True)
    service_ratio = (
        float(args.heat_to_power_ratio)
        if is_heat_pumping
        else float(args.refrigeration_to_power_ratio)
    )
    power_scale = duty_scale * max(service_ratio, 1.0)
    positive_penalty_terms = np.maximum(
        np.asarray(normalise_hpr_penalty_terms(penalty_terms), dtype=float),
        0.0,
    )
    if penalise_external_cold_when_refrigerating and not is_heat_pumping:
        # Only default refrigeration beyond the untargeted rest's own need is
        # unserved; cooling water and air are free sinks.
        positive_penalty_terms = np.append(
            positive_penalty_terms,
            max(Q_ext_cold - float(refrigeration_allowance), 0.0),
        )
    penalty = (
        relative_feasibility_penalty(
            positive_penalty_terms / duty_scale, rho=args.rho_penalty
        )
        * power_scale
        if positive_penalty_terms.size
        else 0.0
    )
    if charge is not None:
        unit, electricity = electricity_basis(args)
        utilities = 1000.0 * charge.cost / unit
        objective = (work * electricity + utilities + penalty) / args.Q_hpr_target
        return float(Q_ext_heat), float(Q_ext_cold), penalty, float(objective)
    objective = calc_hpr_obj(
        work=work,
        Q_ext_heat=Q_ext_heat,
        Q_ext_cold=Q_ext_cold,
        Q_hpr_target=args.Q_hpr_target,
        heat_to_power_ratio=args.heat_to_power_ratio,
        cold_to_power_ratio=args.refrigeration_to_power_ratio,
        Q_cooling_water=Q_cooling_water,
        cooling_water_to_power_ratio=args.cooling_water_to_power_ratio,
        penalty=penalty,
    )
    return float(Q_ext_heat), float(Q_ext_cold), penalty, float(objective)


def calc_hpr_obj(
    work: float,
    Q_ext_heat: float,
    Q_ext_cold: float,
    Q_hpr_target: float,
    heat_to_power_ratio: float = 1.0,
    cold_to_power_ratio: float = 0.0,
    penalty: float = 0.0,
    Q_cooling_water: float = 0.0,
    cooling_water_to_power_ratio: float = 0.0,
) -> float:
    """Return the scalar screening objective used by HPR placement solvers."""
    return (
        work
        + (Q_ext_heat * heat_to_power_ratio)
        + (Q_ext_cold * cold_to_power_ratio)
        + (Q_cooling_water * cooling_water_to_power_ratio)
        + penalty
    ) / Q_hpr_target


def _scalar_hpr_objective(
    point: Sequence[float] | np.ndarray,
    objective: HPRObjective,
    args: HPRTargetInputs,
) -> float:
    result = evaluate_hpr_candidate(
        objective=objective,
        point=point,
        args=args,
        debug=False,
        artifact_mode=HPREvaluationMode.SEARCH,
    )
    if not result.success:
        return _FAILED_CANDIDATE_OBJECTIVE
    value = float(result.obj)
    return value if np.isfinite(value) else _FAILED_CANDIDATE_OBJECTIVE


def _merge_ranked_candidates(
    backend_candidates: Sequence[OptimisationCandidate],
    warm_start_candidates: Sequence[OptimisationCandidate],
) -> tuple[OptimisationCandidate, ...]:
    unique: dict[tuple[float, ...], OptimisationCandidate] = {}
    for candidate in (*backend_candidates, *warm_start_candidates):
        existing = unique.get(candidate.point)
        if existing is None or candidate.objective < existing.objective:
            unique[candidate.point] = candidate
    return tuple(sorted(unique.values()))


def _annual_cop(results: list[HPRBackendResult], weights: np.ndarray) -> float | None:
    """The year's heat delivered over its electricity, both in kWh: each
    period's COP times its work, weighted, over its weighted work. An idle
    period (no work) adds neither (review finding 75: the weighted mean
    counted it as COP 1.0). ``None`` when no period does work."""
    cops = [getattr(result, "cop_h", None) for result in results]
    works = [getattr(result, "w_net", None) for result in results]
    if any(value is None for value in cops + works):
        return None
    cops = np.asarray(cops, dtype=float)
    works = np.asarray(works, dtype=float)
    if cops.ndim != 1 or works.ndim != 1:
        return None
    electricity = float(np.sum(weights * works))
    if electricity <= 0.0:
        return None
    return float(np.sum(weights * cops * works)) / electricity


def _aggregate_result_field(
    results: list[HPRBackendResult],
    field: str,
    *,
    weights: np.ndarray | None,
    reducer: str,
    share: float = 1.0,
) -> Any:
    values = [getattr(result, field, None) for result in results]
    if any(value is None for value in values):
        return None
    return _aggregate_values(values, weights=weights, reducer=reducer, share=share)


def _aggregate_values(
    values: list[Any],
    *,
    weights: np.ndarray | None,
    reducer: str,
    share: float = 1.0,
) -> Any:
    """Weighted mean (times ``share``, the loaded periods' schedule share) or
    maximum of the period values."""
    first = values[0]
    if isinstance(first, Value):
        unit = first.unit
        magnitudes = []
        for value in values:
            if not isinstance(value, Value):
                return None
            magnitudes.append(float(value.to(unit).value))
        aggregate = (
            float(np.average(magnitudes, weights=weights)) * share
            if reducer == "weighted"
            else float(np.max(magnitudes))
        )
        return Value(aggregate, unit)

    try:
        arrays = [np.asarray(value, dtype=float) for value in values]
    except (TypeError, ValueError):
        return None
    if len({array.shape for array in arrays}) != 1:
        return None
    stacked = np.stack(arrays, axis=0)
    aggregate = (
        np.average(stacked, axis=0, weights=weights) * share
        if reducer == "weighted"
        else np.max(stacked, axis=0)
    )
    if aggregate.ndim == 0:
        return float(aggregate)
    return aggregate


def _shared_candidate_objective(
    results: list[HPRBackendResult],
    weights: np.ndarray,
    *,
    loaded_share: float = 1.0,
    duties: Sequence[float] | np.ndarray | None = None,
) -> float:
    has_cost_breakdown = any(
        result.hpr_operating_cost is not None
        or result.hpr_annualized_capital_cost is not None
        for result in results
    )
    if not has_cost_breakdown and duties is not None:
        # Each period's cost is its per-kW ratio times its duty; the loaded
        # share scales the year's cost and duty alike, so it cancels.
        duty = np.asarray(duties, dtype=float) * weights
        objectives = np.asarray([float(result.obj) for result in results])
        return float(np.sum(objectives * duty) / np.sum(duty))
    if not has_cost_breakdown:
        fallback = _aggregate_result_field(
            results,
            "obj",
            weights=weights,
            reducer="weighted",
            share=loaded_share,
        )
        if fallback is None:
            raise ValueError("Shared HPR candidates require finite objectives.")
        return float(fallback)

    if any(
        result.hpr_operating_cost is None or result.hpr_annualized_capital_cost is None
        for result in results
    ):
        raise ValueError(
            "Shared HPR candidates require a complete operating and annualized "
            "capital cost breakdown for every period."
        )

    operating = _aggregate_result_field(
        results,
        "hpr_operating_cost",
        weights=weights,
        reducer="weighted",
        share=loaded_share,
    )
    penalty = _aggregate_result_field(
        results,
        "feasibility_penalty",
        weights=weights,
        reducer="weighted",
        share=loaded_share,
    )
    machine_peaks = _installed_machine_capital(results) or _peak_machine_capital(
        results
    )
    annualized_capital = (
        Value(sum(machine_peaks[1]), "$/y")
        if machine_peaks is not None
        else _aggregate_result_field(
            results,
            "hpr_annualized_capital_cost",
            weights=None,
            reducer="max",
        )
    )
    utility_capital = _peak_utility_capital(results)
    return (
        _annual_cost_magnitude(operating)
        + float(penalty)
        + _annual_cost_magnitude(annualized_capital)
        + (0.0 if utility_capital is None else _annual_cost_magnitude(utility_capital))
    )


def _installed_machine_capital(
    results: list[HPRBackendResult],
) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
    """Price each machine installed for every period, component by component.

    Each compressor takes its peak volume flow and shaft power and each
    exchanger its peak area, whichever periods they peak in. The annualised
    capital takes the periods' own ratio of annualised to installed capital.
    Returns ``None`` when a result lacks its machines' components or the
    machine counts differ.
    """
    components = [result.hpr_machine_components for result in results]
    if any(not machines for machines in components):
        return None
    if len({len(machines) for machines in components}) != 1:
        return None
    capital, annualized = [], []
    for index, periods in enumerate(zip(*components, strict=True)):
        installed = installed_capital(installed_machine(periods))
        ratio = next(
            (
                result.hpr_machine_annualized_capital_costs[index]
                / result.hpr_machine_capital_costs[index]
                for result in results
                if result.hpr_machine_capital_costs
                and result.hpr_machine_annualized_capital_costs
                and result.hpr_machine_capital_costs[index] > 0.0
            ),
            0.0,
        )
        capital.append(float(installed))
        annualized.append(float(installed * ratio))
    return tuple(capital), tuple(annualized)


def _peak_machine_capital(
    results: list[HPRBackendResult],
) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
    """Size each heat-pump machine for its own peak period.

    A shared design keeps the same machines in every period, but parallel
    machines can peak in different periods. Taking the peak of the period
    totals would undersize them, so each machine's capital and annualized
    capital take their own maximum. Returns ``None`` when a result lacks the
    per-machine breakdown or the machine counts differ.
    """
    capital = [result.hpr_machine_capital_costs for result in results]
    annualized = [result.hpr_machine_annualized_capital_costs for result in results]
    if any(not value for value in (*capital, *annualized)):
        return None
    if len({len(value) for value in (*capital, *annualized)}) != 1:
        return None
    return (
        tuple(float(value) for value in np.max(np.asarray(capital), axis=0)),
        tuple(float(value) for value in np.max(np.asarray(annualized), axis=0)),
    )


def _peak_utility_capital(results: list[HPRBackendResult]) -> Any:
    """Sum each default utility's peak annualized capital across periods.

    The hot utility and the refrigeration plant are separate assets, each sized
    for its own peak period, so their maxima are taken separately and added.
    Results without the split fall back to the peak of the combined value.
    """
    parts = [
        _aggregate_result_field(results, field, weights=None, reducer="max")
        for field in (
            "hpr_hot_utility_annualized_capital_cost",
            "hpr_refrigeration_annualized_capital_cost",
        )
    ]
    if any(part is None for part in parts):
        return _aggregate_result_field(
            results,
            "hpr_utility_annualized_capital_cost",
            weights=None,
            reducer="max",
        )
    return parts[0] + parts[1]


def _annual_cost_magnitude(value: Any) -> float:
    if isinstance(value, Value):
        return float(value.to("$/y").value)
    return float(value)


__all__ = [
    "aggregate_hpr_period_results",
    "build_hpr_accounting",
    "calc_hpr_obj",
    "collect_hpr_candidates",
    "evaluate_hpr_candidate",
    "normalise_initial_points",
    "normalise_hpr_penalty_terms",
    "relative_feasibility_penalty",
    "raise_hpr_targeting_error",
    "run_hpr_candidate_search",
    "solve_hpr_placement",
    "translate_hpr_result",
    "translate_hpr_output",
]
