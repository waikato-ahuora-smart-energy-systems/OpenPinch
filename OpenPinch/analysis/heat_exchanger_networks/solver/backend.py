"""Lazy solver backend helpers for migrated heat exchanger network equation models."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import threading
import time
import warnings
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ....domain.solver_options import validate_solver_options
from ...numerics import optional_float
from .dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
    require_solver_binary,
    require_synthesis_dependency,
)

PYOMO_SOLVERS = frozenset({"couenne", "ipopt-pyomo", "highs", "mindtpy"})
# Solvers that keep integer variables integer; the others relax them.
INTEGER_SOLVERS = frozenset({"couenne", "highs", "mindtpy"})
# Executables a solver needs. MindtPy's outer approximation solves its NLP
# subproblems with Ipopt and its MILP masters with HiGHS.
PYOMO_SOLVER_BINARIES = {
    "couenne": "couenne",
    "ipopt-pyomo": "ipopt",
    "mindtpy": "ipopt",
}
# Python packages a solver needs, checked before any executable.
PYOMO_SOLVER_MODULES = {"highs": "highspy", "mindtpy": "highspy"}
# Solvers that take their options at solve time (in process, or on the
# command line) rather than from an option file in the working directory.
SOLVE_TIME_OPTION_SOLVERS = frozenset({"highs", "ipopt-pyomo", "mindtpy"})
# Solvers that can start a MIP from the model's current values.
WARM_START_SOLVERS = frozenset({"highs"})
# Solvers run through AMPL solution files. Pyomo clears a loaded solution
# from their results, so their solutions are loaded explicitly instead.
SOLUTION_FILE_SOLVERS = frozenset({"couenne", "ipopt-pyomo"})
# Each integer solver's wall-time limit option, in seconds.
TIME_LIMIT_OPTIONS = {
    "highs": "time_limit",
    "couenne": "time_limit",
    "mindtpy": "time_limit",
}
# Seconds allowed for a PDM side's fewest-units re-solve, which can find a
# sparse network long before it proves the fewest units.
FEWEST_UNITS_TIME_LIMIT = 60.0
# Seconds allowed for a PDM side's first, minimum-utility solve, unless the
# user sets a limit: with a utility choice it may not close its gap quickly.
# A HiGHS solve stopped there keeps its incumbent, as unconverged.
PDM_TIME_LIMIT = 600.0
# Seconds allowed for a heuristic side proposal's minimum-utility solve, a
# MIP over the proposal's matches, unless the user sets a limit. A side
# stopped there is dropped: its incumbent need not hold the minimum utility.
HEURISTIC_SIDE_TIME_LIMIT = 10.0
# Wall-clock seconds for a heuristic pinch design task. Past it, each side
# stops at its first realised proposal (a side holding its utility levels
# tries one more, then drops them) and the pairing at its first network.
HEURISTIC_STAGE_TIME_LIMIT = 300.0
# Seconds allowed for a thermal derivative task's MINLP, unless the user sets
# a limit: Couenne can otherwise run for hours on one parent network. A solve
# stopped there keeps its incumbent when it has one, and that network is
# verified like any other; a task without one fails.
TDM_TIME_LIMIT = 300.0
# Seconds allowed for an evolution (ESM) solve on a solver with a time-limit
# option, unless the user sets a limit: Ipopt's own CPU-time cap
# (DEFAULT_IPOPT_PYOMO_OPTIONS), so Couenne or MindtPy as the evolution
# solver stops too (review finding 42). A solve stopped there keeps its
# incumbent, verified as any.
EVOLUTION_TIME_LIMIT = 120.0
# Seconds allowed for the MILP that places a seeded site task's staged units
# before the task is relaxed, unless the user sets a limit: on three
# processes (34 streams) HiGHS had not finished it after 15 minutes. A solve
# stopped there gives its incumbent, which only starts the relaxed model.
PLACED_UNITS_TIME_LIMIT = 60.0
PYOMO_SOLVER_FACTORY_NAMES = {
    "couenne": "couenne",
    "ipopt-pyomo": "ipopt",
    "highs": "appsi_highs",
    "mindtpy": "mindtpy",
}
COUENNE_OPTION_FILE = "couenne.opt"
IPOPT_OPTION_FILE = "ipopt.opt"
# Couenne's bound tightening prunes feasible networks from small stage-wise
# models and reports them infeasible, or stalls, with a different model
# failing on each platform's build; only all three off solves them all.
DEFAULT_COUENNE_OPTIONS: dict[str, Any] = {
    "feasibility_bt": "no",
    "aggressive_fbbt": "no",
    "optimality_bt": "no",
}
# Ipopt pushes starting values off their bounds by 1e-2 relative to the bound
# (about 3.5 K at 350 K), which undoes warm starts from solved networks.
# Stopping at an error of 1e-4 held for 5 iterations converges evolution
# solves that stalled near the optimum, with the same networks; the
# CPU-time cap stops a solve that hangs. It is CPU time, not wall time: under
# load an eight-process site's evolution solves passed a 120 s wall-clock cap
# (121.8 and 123.1 s where they take 68 s alone) and ended unconverged, so a
# design depended on what else the machine ran (review finding 10, row 10.4).
# acceptable_iter needs Ipopt 3.14 or later (openpinch-solvers ships it).
# Ipopt's time limits: a user's either one replaces the default cap.
IPOPT_TIME_LIMIT_OPTIONS = ("max_wall_time", "max_cpu_time")
DEFAULT_IPOPT_PYOMO_OPTIONS: dict[str, Any] = {
    "bound_push": 1e-6,
    "bound_frac": 1e-6,
    "acceptable_tol": 1e-4,
    "acceptable_iter": 5,
    "max_cpu_time": EVOLUTION_TIME_LIMIT,
}
# Defaults under the given options: MindtPy runs outer approximation with
# HiGHS masters and Ipopt subproblems.
DEFAULT_SOLVER_OPTIONS: dict[str, dict[str, Any]] = {
    "couenne": DEFAULT_COUENNE_OPTIONS,
    "ipopt-pyomo": DEFAULT_IPOPT_PYOMO_OPTIONS,
    "mindtpy": {"strategy": "OA", "mip_solver": "appsi_highs", "nlp_solver": "ipopt"},
}
WARM_START_IPOPT_OPTIONS: dict[str, Any] = {"mu_init": 1e-4}
"""Ipopt options for a solve that starts at a network's own duties, and for the
second try of one that failed, under the user's ``HENS_SOLVER_OPTIONS_EVM``."""
IPOPT_RETRIES: tuple[dict[str, Any], ...] = (
    WARM_START_IPOPT_OPTIONS,
    {"mu_strategy": "adaptive", "bound_push": 1e-4, "bound_frac": 1e-4},
)
"""Ipopt options for each further try of a duty optimisation or an evolution's
first solve that failed, in order: Ipopt can fail on rounding alone, which
differs between processors."""
# Pyomo termination conditions of a converged solve. A solve that stops at
# an iteration or time limit, for example, still passes, but is not converged.
CONVERGED_TERMINATION_CONDITIONS = frozenset(
    {"optimal", "locallyOptimal", "globallyOptimal", "feasible"}
)
# Solver statuses and termination conditions a Pyomo solve accepts. The
# others, including "unbounded" and "noSolution", leave no solution to read.
PASSING_SOLVER_STATUSES = frozenset({"ok", "warning"})
PASSING_TERMINATION_CONDITIONS = CONVERGED_TERMINATION_CONDITIONS | frozenset(
    {
        "unknown",
        "maxTimeLimit",
        "maxIterations",
        "minFunctionValue",
        "minStepLength",
        "maxEvaluations",
        "other",
        "intermediateNonInteger",
    }
)

# The passing, unconverged terminations at an iteration, evaluation or time
# limit: only these may converge with a larger limit.
LIMIT_TERMINATION_CONDITIONS = frozenset(
    {"maxTimeLimit", "maxIterations", "maxEvaluations"}
)


@dataclass(frozen=True)
class SolverRun:
    """Serializable metadata for one local heat exchanger network solver attempt."""

    name: str
    extension: str | int | None = None
    status: int | None = None
    objective_value: float | None = None
    solve_time: float | None = None
    failure_reason: str | None = None
    solver_options: dict[str, Any] | None = None
    option_file: str | None = None
    termination_condition: str | None = None

    @property
    def converged(self) -> bool:
        """False when the solver stopped before converging, for example at its
        iteration limit. Solves without a recorded condition count as converged."""

        return (
            self.termination_condition is None
            or self.termination_condition in CONVERGED_TERMINATION_CONDITIONS
        )


def cleanup_model_run_directory(model: Any) -> None:
    """Remove a model's temporary run directory, once.

    Solved values stay on the model's variables, so this is safe once the
    results have been read. Models without a run directory, repeat calls and
    models whose directory is already gone are no-ops.
    """

    path = getattr(model, "_path", None)
    if isinstance(path, (str, os.PathLike)) and os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
        model._openpinch_cleaned_up = True


# Keeps integers and needs only HiGHS and Ipopt, which come with the
# synthesis extra, so it stands in for a stage's default solver that is not
# installed (Couenne, an optional extra). Outer approximation is exact only
# on convex models: on the non-convex thermal derivative it may stop at a
# worse network than Couenne, or report none.
FALLBACK_SOLVER = "mindtpy"


def stage_solver(solver_name: str, *, default: str) -> str:
    """Return a stage's solver, or MindtPy for a default that is not installed.

    Couenne is optional, so a stage on its default solver (left unset or set
    to it) falls back to MindtPy, with a warning, when that solver is missing
    and MindtPy is installed. Any other solver is kept, and a missing one
    fails when it is configured.
    """

    if solver_name != default:
        return solver_name
    try:
        require_solver_backend(solver_name)
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        try:
            require_solver_backend(FALLBACK_SOLVER)
        except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
            return solver_name
        warnings.warn(
            f"The default solver {solver_name!r} is not installed, so "
            f"{FALLBACK_SOLVER!r} solves this stage instead.",
            RuntimeWarning,
            stacklevel=2,
        )
        return FALLBACK_SOLVER
    return solver_name


def require_solver_backend(solver_name: str) -> str | None:
    """Validate optional Python packages and executables for one solver name.

    Returns the solver's executable, or None for a solver with none.
    """

    if solver_name in PYOMO_SOLVERS:
        if solver_name in PYOMO_SOLVER_MODULES:
            require_synthesis_dependency(
                PYOMO_SOLVER_MODULES[solver_name],
                purpose=f"{solver_name} heat exchanger network synthesis solves",
            )
        executable = None
        if solver_name in PYOMO_SOLVER_BINARIES:
            executable = require_solver_binary(
                PYOMO_SOLVER_BINARIES[solver_name],
                purpose=f"{solver_name} heat exchanger network synthesis solves",
            )
        require_synthesis_dependency(
            "pyomo.environ",
            package="pyomo",
            purpose=f"{solver_name} solver factory access",
        )
        return executable

    raise MissingSynthesisSolverError(
        "Unsupported heat exchanger network synthesis solver "
        f"{solver_name!r}. Supported solvers "
        f"are: {', '.join(sorted(PYOMO_SOLVERS))}."
    )


def configure_pyomo_solver(
    model: Any,
    solver_name: str,
    *,
    solver_options: Mapping[str, Any] | Sequence[str] | None = None,
) -> SolverRun:
    """Check a Pyomo solver and write its option file for a ``PyomoModel``.

    Couenne reads options from ``couenne.opt`` in the working directory, so
    its options go to a file in a run directory created for the model and
    removed by ``cleanup_model_run_directory``. HiGHS (in process),
    Ipopt (on its command line) and MindtPy (as solve arguments) take their
    options at solve time, with no file, over ``DEFAULT_SOLVER_OPTIONS``.
    """

    if solver_name not in PYOMO_SOLVERS:
        raise MissingSynthesisSolverError(
            f"{solver_name!r} cannot solve a native Pyomo model. Supported "
            f"solvers are: {', '.join(sorted(PYOMO_SOLVERS))}."
        )
    executable = require_solver_backend(solver_name)
    if executable is not None and solver_name in SOLUTION_FILE_SOLVERS:
        # Solved with this executable rather than whichever is first on PATH.
        model._openpinch_solver_executable = executable
    effective_options = _merge_solver_options(
        DEFAULT_SOLVER_OPTIONS.get(solver_name, {}), solver_options
    )
    option_file = None
    if solver_name in SOLVE_TIME_OPTION_SOLVERS:
        model._openpinch_solver_options = effective_options or None
    elif effective_options:
        if model._path is None:
            model._path = tempfile.mkdtemp(prefix="openpinch-pyomo-")
        option_file = _write_solver_option_file(
            model,
            COUENNE_OPTION_FILE if solver_name == "couenne" else IPOPT_OPTION_FILE,
            effective_options,
        )
    _require_pyomo_solver_available(
        solver_name, PYOMO_SOLVER_FACTORY_NAMES[solver_name]
    )
    return SolverRun(
        name=solver_name,
        extension="pyomo",
        solver_options=effective_options or None,
        option_file=option_file,
    )


def _require_pyomo_solver_available(solver_name: str, executable: str) -> None:
    pyomo = require_synthesis_dependency(
        "pyomo.environ",
        package="pyomo",
        purpose=f"{solver_name} solver factory availability checks",
    )
    if not pyomo.SolverFactory(executable).available(exception_flag=False):
        raise MissingSynthesisSolverError(
            f"The {executable!r} Pyomo solver is not available. Install the "
            "solver binary, confirm it is on PATH, and rerun the heat "
            "exchanger network synthesis solver tests."
        )


def _has_solution(results: Any) -> bool:
    return len(getattr(results, "solution", ())) > 0


def _has_incumbent(results: Any, model: Any) -> bool:
    """Whether a solve that stopped early returned a solution."""

    if _has_solution(results):
        return True
    problem = getattr(results, "problem", None)
    minimising = getattr(model.objective, "sense", 1) == 1
    bound = getattr(problem, "upper_bound" if minimising else "lower_bound", None)
    return bound is not None and math.isfinite(float(bound))


def _limit_named_by_message(termination: str, results: Any) -> str:
    """``termination``, or ``"maxTimeLimit"`` for a time stop Pyomo read as
    ``"maxIterations"``.

    Pyomo reads every limit stop of an ASL solver (result codes 400 to 499)
    as an iteration limit; Ipopt's message says when it was the wall-clock
    or CPU time (review finding 76).
    """

    message = str(getattr(results.solver, "message", None) or "").lower()
    if termination == "maxIterations" and "time exceeded" in message:
        return "maxTimeLimit"
    return termination


def solve_pyomo_model(
    model: Any,
    *,
    solver_name: str,
    disp: bool = False,
) -> SolverRun:
    """Solve a ``PyomoModel`` and normalise the result into a ``SolverRun``.

    Values are loaded onto the model's variables. A solver status outside
    ``PASSING_SOLVER_STATUSES`` or a termination condition outside
    ``PASSING_TERMINATION_CONDITIONS`` becomes the failure reason, with
    status 0.
    """

    pyomo = require_synthesis_dependency(
        "pyomo.environ",
        package="pyomo",
        purpose=f"{solver_name} heat exchanger network synthesis solves",
    )
    _restore_run_directory(model)
    start = time.time()
    status = 0
    objective_value = None
    termination_condition = None
    failure_reason = None
    try:
        with _solver_working_directory(model, "pyomo"):
            executable = getattr(model, "_openpinch_solver_executable", None)
            solver = (
                pyomo.SolverFactory(
                    PYOMO_SOLVER_FACTORY_NAMES[solver_name], executable=executable
                )
                if executable is not None
                else pyomo.SolverFactory(PYOMO_SOLVER_FACTORY_NAMES[solver_name])
            )
            options = getattr(model, "_openpinch_solver_options", None) or {}
            if solver_name == "mindtpy":
                # MindtPy takes its configuration as solve arguments.
                results = solver.solve(model.model, tee=disp, **options)
            else:
                if solver_name in SOLVE_TIME_OPTION_SOLVERS:
                    solver.options.update(options)
                solve_options = (
                    {"warmstart": True}
                    if getattr(model, "warm_start", False)
                    and solver_name in WARM_START_SOLVERS
                    else {}
                )
                if solver_name in SOLUTION_FILE_SOLVERS:
                    solve_options["load_solutions"] = False
                results = solver.solve(model.model, tee=disp, **solve_options)
                if solver_name in SOLUTION_FILE_SOLVERS and _has_solution(results):
                    model.model.solutions.load_from(results)
        solver_status = str(results.solver.status)
        termination_condition = _limit_named_by_message(
            str(results.solver.termination_condition), results
        )
        converged = termination_condition in CONVERGED_TERMINATION_CONDITIONS
        stopped_with_solution = (
            # HiGHS reports a time-limited solve as "aborted", even with an
            # incumbent loaded.
            solver_status == "aborted"
            and termination_condition in PASSING_TERMINATION_CONDITIONS
            and _has_incumbent(results, model)
        )
        if solver_status not in PASSING_SOLVER_STATUSES and not stopped_with_solution:
            failure_reason = f"Solver exited with status: {solver_status}"
        elif termination_condition not in PASSING_TERMINATION_CONDITIONS or not (
            converged or _has_incumbent(results, model)
        ):
            failure_reason = f"Solver termination condition: {termination_condition}"
        else:
            status = 1
            objective_value = optional_float(
                pyomo.value(model.objective, exception=False)
            )
            if objective_value is not None:
                objective_value *= getattr(model, "objective_unit", 1.0)
    except Exception as exc:  # Pyomo and solver exceptions become task metadata.
        failure_reason = str(exc) or exc.__class__.__name__

    return SolverRun(
        name=solver_name,
        extension="pyomo",
        status=status,
        objective_value=objective_value,
        solve_time=time.time() - start,
        failure_reason=failure_reason,
        solver_options=getattr(model, "_openpinch_solver_options", None),
        option_file=getattr(model, "_openpinch_solver_option_file", None),
        termination_condition=termination_condition,
    )


def _merge_solver_options(
    defaults: Mapping[str, Any],
    overrides: Mapping[str, Any] | Sequence[str] | None,
) -> dict[str, Any]:
    """Return solver options with user-provided values taking precedence.

    An Ipopt time limit the user gives (``max_wall_time`` or
    ``max_cpu_time``) replaces the default cap: a wall-clock limit given to
    extend a solve kept the default CPU cap beside it, which could stop the
    solve first (Codex review of #709).
    """

    given = _normalise_solver_options(overrides)
    merged = dict(defaults)
    if any(key in given for key in IPOPT_TIME_LIMIT_OPTIONS):
        for key in IPOPT_TIME_LIMIT_OPTIONS:
            merged.pop(key, None)
    merged.update(given)
    return merged


def _normalise_solver_options(
    solver_options: Mapping[str, Any] | Sequence[str] | None,
) -> dict[str, Any]:
    """Normalise mapping or ``["name value"]`` options into insertion order."""

    if solver_options is None:
        return {}
    if isinstance(solver_options, Mapping):
        return validate_solver_options(
            {
                str(name): value
                for name, value in solver_options.items()
                if value is not None
            }
        )
    if isinstance(solver_options, (str, bytes)) or not isinstance(
        solver_options,
        Sequence,
    ):
        raise ValueError("Solver options must be a mapping or a list of strings.")

    normalised: dict[str, Any] = {}
    for raw_option in solver_options:
        option = str(raw_option).strip()
        if not option or option.startswith("#"):
            continue
        name, sep, value = option.partition(" ")
        normalised[name] = value.strip() if sep else ""
    return validate_solver_options(normalised)


def _format_solver_option_lines(options: Mapping[str, Any]) -> list[str]:
    return [
        f"{name} {_format_solver_option_value(value)}"
        for name, value in validate_solver_options(options).items()
    ]


def _format_solver_option_value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _write_solver_option_file(
    model: Any,
    filename: str,
    options: Mapping[str, Any],
) -> str:
    model_path = getattr(model, "_path", None)
    if model_path is None:
        raise RuntimeError(
            f"Cannot write {filename}: the model does not expose a run path."
        )
    directory = Path(model_path)
    directory.mkdir(parents=True, exist_ok=True)
    option_path = directory / filename
    option_path.write_text(
        "\n".join(_format_solver_option_lines(options)) + "\n",
        encoding="utf-8",
    )
    model._openpinch_solver_options = dict(options)
    model._openpinch_solver_option_file = str(option_path)
    return str(option_path)


def _restore_run_directory(model: Any) -> None:
    """Recreate a cleaned-up run directory so a model can be solved again."""

    if not getattr(model, "_openpinch_cleaned_up", False):
        return
    path = model._path
    if os.path.isdir(path):
        return
    os.makedirs(path, exist_ok=True)
    options = getattr(model, "_openpinch_solver_options", None)
    option_file = getattr(model, "_openpinch_solver_option_file", None)
    if options and option_file is not None:
        _write_solver_option_file(model, Path(option_file).name, options)


# The working directory is process-wide. Pyomo solvers read their option file
# from it, so solves that need it are serialised: parallel evolution threads
# would otherwise change it under one another.
_WORKING_DIRECTORY_LOCK = threading.RLock()


@contextmanager
def _solver_working_directory(model: Any, extension: str | int | None):
    option_file = getattr(model, "_openpinch_solver_option_file", None)
    if extension != "pyomo" or option_file is None:
        yield
        return

    with _WORKING_DIRECTORY_LOCK:
        previous = Path.cwd()
        os.chdir(Path(option_file).parent)
        try:
            yield
        finally:
            os.chdir(previous)
