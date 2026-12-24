"""Test-owned configuration and pure helpers for the HPR/MVR benchmark."""

from __future__ import annotations

import json
import math
import pickle
import platform
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np

from OpenPinch.contracts.hpr import (
    HPREvaluationMode,
    HPRTargetingError,
)

HPRServiceName = Literal[
    "vapour_compression_heat_pump",
    "vapour_compression_refrigeration",
    "mvr_heat_pump",
]


@dataclass(frozen=True, slots=True)
class HPRProfile:
    """One immutable public-service configuration for a benchmark assignment."""

    profile_id: str
    service_name: HPRServiceName
    is_utility: bool
    is_cascade_cycle: bool | None
    objective_name: str
    condensers: int = 2
    evaporators: int = 1
    load_fraction: float = 0.25
    maximum_restarts: int = 1
    maximum_iterations: int = 3
    maximum_evaluations: int = 12
    maximum_search_observations: int = 24
    sentinel_maximum_evaluations: int | None = None
    sentinel_maximum_search_observations: int | None = None
    sentinel_maximum_iterations: int | None = None
    refrigerants: tuple[str, ...] = ("Water",)
    mvr_fluids: tuple[str, ...] = ()
    mvr_stages: int = 1

    def invocation_kwargs(
        self,
        *,
        maximum_evaluations: int | None = None,
        maximum_iterations: int | None = None,
        sentinel: bool = False,
    ) -> dict[str, Any]:
        """Build fresh explicit public kwargs without exposing mutable profile data."""
        kwargs: dict[str, Any] = {
            "load_fraction": self.load_fraction,
            "condensers": self.condensers,
            "evaporators": self.evaporators,
            "maximum_iterations": (
                self.maximum_iterations
                if maximum_iterations is None
                else maximum_iterations
            ),
            "maximum_evaluations": (
                self.maximum_evaluations
                if maximum_evaluations is None
                else maximum_evaluations
            ),
        }
        refrigerants = (
            HPR_SENTINEL_REFRIGERANTS
            if sentinel and self.profile_id in HPR_SENTINELS_WITH_AMMONIA
            else self.refrigerants
        )
        if self.is_cascade_cycle is False:
            # The others are searched from kink to kink, with no restarts.
            kwargs["maximum_restarts"] = self.maximum_restarts
        utility_key = (
            "is_utility_refrigeration"
            if self.service_name == "vapour_compression_refrigeration"
            else "is_utility_heat_pump"
        )
        kwargs[utility_key] = self.is_utility
        if self.service_name == "mvr_heat_pump":
            kwargs.update(
                mvr_fluids=list(self.mvr_fluids),
                mvr_stages=self.mvr_stages,
                options={"HPR_REFRIGERANTS": list(refrigerants)},
            )
        else:
            kwargs.update(
                refrigerants=list(refrigerants),
                is_cascade_cycle=self.is_cascade_cycle,
            )
        if sentinel and self.profile_id in HPR_SENTINELS_WITHOUT_PRESSURE_RATIO_LIMIT:
            kwargs["options"] = {
                **kwargs.get("options", {}),
                "HPR_MAX_PRESSURE_RATIO": 1e6,
            }
        if sentinel and self.profile_id in HPR_SENTINELS_WITHOUT_SUCTION_FLOOR:
            kwargs["options"] = {
                **kwargs.get("options", {}),
                "HPR_SCREEN_MIN_SUCTION_PRESSURE": 0.0,
            }
        if sentinel and self.profile_id in HPR_SENTINELS_WITHOUT_CAPITAL:
            kwargs["options"] = {
                **kwargs.get("options", {}),
                "HPR_ETA_MOTOR": 1.0,
                "COSTING_HPR_CAPITAL_RECOVERY_ENABLED": False,
                "COSTING_HPR_UTILITY_CAPITAL_RECOVERY_ENABLED": True,
            }
        return kwargs

    def search_limits(self, *, sentinel: bool) -> tuple[int, int]:
        """Return bounded search limits for an ordinary or sentinel assignment."""
        if not sentinel:
            return self.maximum_evaluations, self.maximum_search_observations
        return (
            self.sentinel_maximum_evaluations or self.maximum_evaluations,
            self.sentinel_maximum_search_observations
            or self.maximum_search_observations,
        )

    def iteration_limit(self, *, sentinel: bool) -> int:
        """Return the optimiser iteration cap for an ordinary or sentinel run."""
        if not sentinel:
            return self.maximum_iterations
        return self.sentinel_maximum_iterations or self.maximum_iterations


HPR_PROFILES = (
    HPRProfile(
        profile_id="direct-cascade-vc-heat-pump",
        service_name="vapour_compression_heat_pump",
        is_utility=False,
        is_cascade_cycle=True,
        objective_name="_compute_cascade_hp_system_obj",
        sentinel_maximum_evaluations=48,
        sentinel_maximum_search_observations=96,
    ),
    HPRProfile(
        profile_id="utility-parallel-vc-heat-pump",
        service_name="vapour_compression_heat_pump",
        is_utility=True,
        is_cascade_cycle=False,
        objective_name="_compute_parallel_hp_system_obj",
        sentinel_maximum_evaluations=48,
        sentinel_maximum_search_observations=96,
    ),
    HPRProfile(
        profile_id="direct-cascade-vc-refrigeration",
        service_name="vapour_compression_refrigeration",
        is_utility=False,
        is_cascade_cycle=True,
        objective_name="_compute_cascade_hp_system_obj",
        # Refrigerator capital makes small designs dearer than none, so the
        # search must cross from the zero-duty basin to large designs that
        # pay. At 48 evaluations and 3 iterations it often stays at zero duty.
        # At 192 of each, Gundersen et al. solves feasibly (zero penalty, 2.8-4
        # MW of cooling) at all eight seed shifts; Sun et al. left a penalty at
        # three of them under the exact feasibility penalty (Oct 2026 screen).
        sentinel_maximum_evaluations=192,
        sentinel_maximum_search_observations=384,
        sentinel_maximum_iterations=192,
    ),
    HPRProfile(
        profile_id="utility-parallel-vc-refrigeration",
        service_name="vapour_compression_refrigeration",
        is_utility=True,
        is_cascade_cycle=False,
        objective_name="_compute_parallel_hp_system_obj",
        # Ahmad (example 3) solves feasibly at all eight seed shifts with the
        # default 3 iterations (Oct 2026 screen), within 0.1% of the
        # 96-iteration optimum, once each refrigerator places all its
        # condenser heat.
        sentinel_maximum_evaluations=48,
        sentinel_maximum_search_observations=96,
    ),
    HPRProfile(
        profile_id="direct-optimized-vc-mvr-heat-pump",
        service_name="mvr_heat_pump",
        is_utility=False,
        is_cascade_cycle=None,
        objective_name="_compute_vc_mvr_system_obj",
        maximum_evaluations=20,
        maximum_search_observations=40,
        sentinel_maximum_evaluations=48,
        sentinel_maximum_search_observations=96,
    ),
    HPRProfile(
        profile_id="utility-optimized-vc-mvr-heat-pump",
        service_name="mvr_heat_pump",
        is_utility=True,
        is_cascade_cycle=None,
        objective_name="_compute_vc_mvr_system_obj",
        maximum_evaluations=16,
        maximum_search_observations=32,
        sentinel_maximum_evaluations=48,
        sentinel_maximum_search_observations=96,
    ),
)

HPR_SENTINEL_FILENAMES = {
    "direct-cascade-vc-heat-pump": "p_Perry et al.json",
    "utility-parallel-vc-heat-pump": "p_Martinez-Rodriguez (case study 1).json",
    "direct-cascade-vc-refrigeration": "p_Gundersen et al.json",
    "utility-parallel-vc-refrigeration": "p_Ahmad (example 3).json",
    "direct-optimized-vc-mvr-heat-pump": "p_Barbaro and Bagajewicz.json",
    "utility-optimized-vc-mvr-heat-pump": "p_Feng et al (case study 1).json",
}

# These sentinels prove the search succeeds on a solvable problem, and their
# lifts are beyond one compressor at the default pressure ratio limit.
HPR_SENTINELS_WITHOUT_PRESSURE_RATIO_LIMIT = frozenset(
    {
        "utility-parallel-vc-refrigeration",
        "direct-optimized-vc-mvr-heat-pump",
        "utility-optimized-vc-mvr-heat-pump",
    }
)

# These sentinels run water stages that evaporate below about 81 C, under the
# 0.5 bar suction pressure floor; they prove the search, not the fluid.
HPR_SENTINELS_WITHOUT_SUCTION_FLOOR = frozenset(
    {
        "direct-optimized-vc-mvr-heat-pump",
        "utility-optimized-vc-mvr-heat-pump",
    }
)

# Priced on its suction volume, a water stage evaporating below about 80 C is
# far too dear to pay at these sentinels' duties (a 50 kW water heat pump on
# Martinez-Rodriguez needs about 4,300 m3/h). Their closed stages run on
# ammonia to keep proving the search on a solvable problem.
HPR_SENTINEL_REFRIGERANTS = ("Ammonia",)
HPR_SENTINELS_WITH_AMMONIA = frozenset(
    {
        "direct-cascade-vc-heat-pump",
        "utility-parallel-vc-heat-pump",
        "direct-optimized-vc-mvr-heat-pump",
    }
)

# This sentinel's heat pump pays only on operating cost: its water stage needs
# about 155,000 m3/h of suction (1 MW of shaft power), and no heat pump pays
# its capital. Even then, with the default motor losses (HPR_ETA_MOTOR 0.95)
# or without credit for the hot utility capital it displaces, none improves on
# the baseline. It runs without heat pump capital, with an ideal motor and the
# credit on, to keep proving the search on a solvable problem.
HPR_SENTINELS_WITHOUT_CAPITAL = frozenset({"utility-optimized-vc-mvr-heat-pump"})

# A utility refrigerator must lift heat from below ambient to the hot-utility
# level. At such lifts no heat pump may pay, so these sentinels accept the
# typed "no beneficial heat pump" outcome as well as a solved target.
HPR_HIGH_LIFT_SENTINEL_PROFILES = frozenset({"utility-parallel-vc-refrigeration"})


@dataclass(frozen=True, slots=True)
class HPRBenchmarkAssignment:
    """A standard problem paired with exactly one HPR profile."""

    path: Path
    ordinal: int
    profile: HPRProfile

    @property
    def parameter_id(self) -> str:
        suffix = "::sentinel" if is_sentinel_assignment(self) else ""
        return f"{self.path.name}::{self.profile.profile_id}{suffix}"


def is_sentinel_assignment(assignment: HPRBenchmarkAssignment) -> bool:
    """Return whether an assignment is the declared sentinel for its profile."""
    return (
        HPR_SENTINEL_FILENAMES.get(assignment.profile.profile_id)
        == assignment.path.name
    )


def build_assignments(
    paths: Sequence[Path],
    profiles: Sequence[HPRProfile] = HPR_PROFILES,
) -> tuple[HPRBenchmarkAssignment, ...]:
    """Assign sorted unique paths to profiles by stable round-robin ordinal."""
    if not profiles:
        raise ValueError("At least one HPR benchmark profile is required.")
    ordered = tuple(sorted(paths, key=lambda path: path.name))
    if len(ordered) != len(set(ordered)):
        raise ValueError("HPR benchmark problem paths must be unique.")
    return tuple(
        HPRBenchmarkAssignment(
            path=path,
            ordinal=ordinal,
            profile=profiles[ordinal % len(profiles)],
        )
        for ordinal, path in enumerate(ordered)
    )


class HPROutcomeKind(str, Enum):
    """The complete public outcome vocabulary accepted by the benchmark."""

    SOLVED = "solved"
    NO_OP = "no_op"
    TYPED_FAILURE = "typed_failure"


@dataclass(frozen=True, slots=True)
class HPRBenchmarkOutcome:
    """One classified public HPR invocation result."""

    kind: HPROutcomeKind
    target: object | None = None
    error: HPRTargetingError | None = None


@dataclass(frozen=True, slots=True)
class ProblemStateSnapshot:
    """Stable public state before or after one benchmark invocation."""

    results_json: str | None
    target_count: int


def classify_hpr_outcome(
    *,
    target: object | None,
    error: BaseException | None = None,
) -> HPRBenchmarkOutcome:
    """Classify only the three approved public outcomes."""
    if target is not None and error is not None:
        raise ValueError("An HPR invocation cannot return both a target and an error.")
    if error is not None:
        if not isinstance(error, HPRTargetingError):
            raise TypeError("Only HPRTargetingError is an accepted failure outcome.")
        return HPRBenchmarkOutcome(
            kind=HPROutcomeKind.TYPED_FAILURE,
            error=error,
        )
    if target is None:
        return HPRBenchmarkOutcome(kind=HPROutcomeKind.NO_OP)
    return HPRBenchmarkOutcome(kind=HPROutcomeKind.SOLVED, target=target)


def snapshot_problem_state(problem: object) -> ProblemStateSnapshot:
    """Capture only the public result serialization and committed target count."""
    results = getattr(problem, "results")
    if results is None:
        return ProblemStateSnapshot(results_json=None, target_count=0)
    return ProblemStateSnapshot(
        results_json=results.model_dump_json(),
        target_count=len(results.targets),
    )


def assert_atomic_outcome(
    before: ProblemStateSnapshot,
    after: ProblemStateSnapshot,
    outcome: HPRBenchmarkOutcome,
) -> None:
    """Require unchanged failure/no-op state or an exact one-target commit."""
    if outcome.kind in {HPROutcomeKind.NO_OP, HPROutcomeKind.TYPED_FAILURE}:
        assert after == before, (
            "no-op and typed failure must leave public state unchanged"
        )
        return
    assert after.target_count == before.target_count + 1, (
        "a successful HPR invocation must commit exactly one target"
    )
    assert after.results_json is not None, "successful HPR results must serialize"


def assert_typed_failure_contract(
    error: HPRTargetingError,
    *,
    maximum_evaluations: int,
) -> None:
    """Validate bounded detached public failure evidence."""
    diagnostics = error.diagnostics
    assert diagnostics.budget.maximum_evaluations == maximum_evaluations, (
        "failure diagnostics must retain the configured evaluation allowance"
    )
    assert diagnostics.evaluated_count <= maximum_evaluations + 16, (
        "failure evaluation evidence exceeded the search allowance plus the "
        "bounded final-candidate reevaluation pool"
    )
    assert len(diagnostics.representative_failures) <= 16
    assert all(count >= 0 for count in diagnostics.category_counts.values())
    assert deepcopy(error).diagnostics == diagnostics
    assert pickle.loads(pickle.dumps(error)).diagnostics == diagnostics
    diagnostics.model_dump_json()


def assert_strict_success_contract(target: object, problem: object) -> None:
    """Validate the detached finite public contract for a solved HPR target."""
    assert getattr(target, "hpr_success") is True
    details = getattr(target, "hpr_details")
    assert details.success is True
    for field_name in (
        "obj",
        "utility_tot",
        "Q_ext",
        "Q_amb_hot",
        "Q_amb_cold",
        "w_net",
    ):
        values = np.asarray(getattr(details, field_name), dtype=float)
        assert values.size and np.isfinite(values).all(), (
            f"successful HPR accounting field {field_name!r} must be finite"
        )
    assert details.model is None, "public HPR details must not retain a live model"
    record = details.target_simulation_record
    assert record is not None, "successful CoolProp targets require simulation evidence"
    assert record.simulation_backend == "coolprop"
    assert math.isfinite(record.nominal_useful_duty)
    assert record.nominal_useful_duty > 0.0
    assert record.loops
    loop_duties = np.asarray([loop.nominal_duty for loop in record.loops], dtype=float)
    loop_work = np.asarray([loop.nominal_work for loop in record.loops], dtype=float)
    assert np.isfinite(loop_duties).all() and (loop_duties >= 0.0).all()
    assert np.isfinite(loop_work).all() and (loop_work >= 0.0).all()
    assert math.isclose(
        record.nominal_useful_duty,
        float(loop_duties.sum()),
        rel_tol=1e-8,
        abs_tol=1e-8,
    )
    copied = deepcopy(target)
    assert copied.hpr_details.model is None
    assert copied.hpr_details.target_simulation_record == record
    results = getattr(problem, "results")
    assert results is not None
    json.loads(results.model_dump_json())
    json.loads(record.model_dump_json())


def prepare_hpr_baseline(problem: object, profile: HPRProfile) -> None:
    """Materialize the public prerequisite target before the HPR transaction."""
    # Indirect targeting needs subzones; utility HPR on a single zone builds
    # its own indirect basis, so a direct target is the prerequisite there.
    if profile.is_utility and problem.master_zone.subzones:
        problem.target.indirect_heat_integration()
    else:
        problem.target.direct_heat_integration()


@dataclass(frozen=True, slots=True)
class SearchObservation:
    """Detached facts from one real search-mode candidate evaluation."""

    point: tuple[float, ...]
    success: bool
    objective: float | None
    objective_name: str | None = None
    warm_start: bool = False


def profile_search_observations(
    observations: Sequence[SearchObservation],
    profile: HPRProfile,
) -> tuple[SearchObservation, ...]:
    """Select the configured optimized-cycle objective, excluding seed searches."""
    return tuple(
        observation
        for observation in observations
        if observation.objective_name == profile.objective_name
    )


@dataclass(frozen=True, slots=True)
class ConvergenceWitness:
    """Pure evidence of bounded progress toward the best observed candidate."""

    distinct_evaluations: int
    maximum_evaluations: int
    viable_objectives: tuple[float, ...]
    incumbent_objectives: tuple[float, ...]
    first_viable_objective: float
    best_observed_objective: float
    selected_objective: float
    tolerance: float
    improvement: float
    selected_gap: float
    warm_start_objective: float | None = None
    warm_start_gap: float = 0.0


def build_convergence_witness(
    observations: Sequence[SearchObservation],
    *,
    selected_objective: float,
    maximum_evaluations: int,
) -> ConvergenceWitness:
    """Build a deterministic witness from first-seen exact search points."""
    if isinstance(maximum_evaluations, bool) or maximum_evaluations < 1:
        raise ValueError("maximum_evaluations must be a positive integer.")
    selected = float(selected_objective)
    if not math.isfinite(selected):
        raise ValueError("selected_objective must be finite.")

    seen: set[tuple[float, ...]] = set()
    distinct: list[SearchObservation] = []
    for observation in observations:
        point = tuple(float(value) for value in observation.point)
        if not point or not all(math.isfinite(value) for value in point):
            raise ValueError("Search observation points must be non-empty and finite.")
        if point not in seen:
            seen.add(point)
            distinct.append(observation)

    def is_viable(observation: SearchObservation) -> bool:
        return (
            observation.success
            and observation.objective is not None
            and math.isfinite(float(observation.objective))
        )

    viable_all = tuple(float(o.objective) for o in distinct if is_viable(o))
    if not viable_all:
        raise AssertionError("Convergence requires at least one viable search point.")
    # Progress is measured over points the search sampled itself; a good warm
    # start must not count as the search's first viable point.
    viable = tuple(
        float(o.objective) for o in distinct if is_viable(o) and not o.warm_start
    )
    if not viable:
        raise AssertionError(
            "Convergence requires at least one viable point sampled by the search."
        )
    warm = [float(o.objective) for o in distinct if is_viable(o) and o.warm_start]
    warm_start_objective = min(warm) if warm else None

    incumbent: list[float] = []
    best = float("inf")
    for objective in viable_all:
        best = min(best, objective)
        incumbent.append(best)
    first = viable[0]
    tolerance = 1e-8 * max(1.0, abs(first))
    return ConvergenceWitness(
        distinct_evaluations=len(distinct),
        maximum_evaluations=maximum_evaluations,
        viable_objectives=viable,
        incumbent_objectives=tuple(incumbent),
        first_viable_objective=first,
        best_observed_objective=best,
        selected_objective=selected,
        tolerance=tolerance,
        improvement=first - min(viable),
        selected_gap=abs(selected - best),
        warm_start_objective=warm_start_objective,
        warm_start_gap=(
            0.0
            if warm_start_objective is None
            else max(selected - warm_start_objective, 0.0)
        ),
    )


def _cpu_model() -> str:
    """Return the CPU model name, which can change floating-point results."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def format_search_trace(observations: Sequence[SearchObservation]) -> str:
    """Return every observed search point plus the numeric environment, for CI logs.

    Sentinel convergence depends on the exact floating-point path, so a failure
    on CI is only diagnosable with the library versions and the full trace.
    """
    import CoolProp
    import scipy

    cpu = _cpu_model()
    lines = [
        "numeric environment: "
        f"python {platform.python_version()}, numpy {np.__version__}, "
        f"scipy {scipy.__version__}, CoolProp {CoolProp.__version__}, "
        f"{platform.system()} {platform.machine()}, cpu {cpu}",
        f"search trace ({len(observations)} observations):",
    ]
    for index, observation in enumerate(observations):
        point = ", ".join(repr(float(value)) for value in observation.point)
        lines.append(
            f"  {index:3d} {'W' if observation.warm_start else ' '} "
            f"{observation.objective_name} "
            f"success={observation.success} objective={observation.objective!r} "
            f"point=({point})"
        )
    return "\n".join(lines)


def assert_bounded_convergence(witness: ConvergenceWitness) -> None:
    """Require material real-search progress and best-observed selection."""
    assert witness.distinct_evaluations <= witness.maximum_evaluations, (
        "distinct search evaluations exceeded the configured allowance: "
        f"{witness.distinct_evaluations} > {witness.maximum_evaluations}"
    )
    assert len(witness.viable_objectives) >= 2, (
        "bounded convergence requires at least two distinct viable points "
        "sampled by the search"
    )
    assert witness.improvement > witness.tolerance, (
        "search did not materially improve on its first sampled viable objective: "
        f"improvement={witness.improvement}, tolerance={witness.tolerance}"
    )
    assert witness.warm_start_gap <= witness.tolerance, (
        "selected final objective is worse than the warm start: "
        f"gap={witness.warm_start_gap}, tolerance={witness.tolerance}"
    )
    assert all(
        later <= earlier
        for earlier, later in zip(
            witness.incumbent_objectives,
            witness.incumbent_objectives[1:],
            strict=False,
        )
    ), "incumbent best objective must be non-increasing"
    assert witness.selected_gap <= witness.tolerance, (
        "selected final objective does not equal the best observed viable objective: "
        f"gap={witness.selected_gap}, tolerance={witness.tolerance}"
    )


@contextmanager
def observe_hpr_search() -> Iterator[list[SearchObservation]]:
    """Observe real search evaluations without changing arguments or results."""
    import OpenPinch.analysis.heat_pumps.optimisation_adapter as adapter

    original = adapter.evaluate_hpr_candidate
    original_starts = adapter.normalise_initial_points
    observations: list[SearchObservation] = []
    warm_points: set[tuple[float, ...]] = set()

    def recorded_starts(*args, **kwargs):
        starts = original_starts(*args, **kwargs)
        warm_points.update(tuple(float(v) for v in start) for start in starts)
        return starts

    def observed(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("artifact_mode") is HPREvaluationMode.SEARCH:
            point = tuple(
                float(value)
                for value in np.asarray(kwargs["point"], dtype=float).reshape(-1)
            )
            objective = float(result.obj)
            # Viable means a final target could be this point: a design still
            # carrying a penalty is rejected at the end, so it is not viable.
            accepted = adapter.reject_penalised_design(result, kwargs["args"])
            observations.append(
                SearchObservation(
                    point=point,
                    success=bool(accepted.success and math.isfinite(objective)),
                    objective=(
                        objective
                        if accepted.success and math.isfinite(objective)
                        else None
                    ),
                    objective_name=getattr(kwargs.get("objective"), "__name__", None),
                    warm_start=point in warm_points,
                )
            )
        return result

    adapter.evaluate_hpr_candidate = observed
    adapter.normalise_initial_points = recorded_starts
    try:
        yield observations
    finally:
        adapter.evaluate_hpr_candidate = original
        adapter.normalise_initial_points = original_starts


__all__ = [
    "ConvergenceWitness",
    "HPRBenchmarkAssignment",
    "HPRBenchmarkOutcome",
    "HPROutcomeKind",
    "HPRProfile",
    "HPR_PROFILES",
    "HPR_HIGH_LIFT_SENTINEL_PROFILES",
    "HPR_SENTINEL_FILENAMES",
    "ProblemStateSnapshot",
    "SearchObservation",
    "assert_atomic_outcome",
    "assert_bounded_convergence",
    "assert_strict_success_contract",
    "assert_typed_failure_contract",
    "build_assignments",
    "build_convergence_witness",
    "classify_hpr_outcome",
    "format_search_trace",
    "is_sentinel_assignment",
    "observe_hpr_search",
    "prepare_hpr_baseline",
    "profile_search_observations",
    "snapshot_problem_state",
]
