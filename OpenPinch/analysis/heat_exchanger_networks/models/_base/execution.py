"""Explicit-state solver execution for base HEN models."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar

from ...solver import backend
from ...solver.pyomo_model import PyomoModel
from . import piecewise as _piecewise

logger = logging.getLogger(__name__)

# Set while a model that expects failures (a trial topology) solves; per
# thread, so trials solved in a thread pool do not quiet each other.
_QUIET_LOAD_WARNINGS: ContextVar[bool] = ContextVar(
    "openpinch_quiet_pyomo_load_warnings", default=False
)
_PYOMO_LOAD_WARNING = "Loading a SolverResults object with a warning status"


class _ExpectedFailureLoadWarnings(logging.Filter):
    """Drops Pyomo's warning on loading a failed solve's results while a
    model that expects failures solves: each failed evolution trial printed
    it, flooding a design's console."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (
            _QUIET_LOAD_WARNINGS.get()
            and str(record.msg).startswith(_PYOMO_LOAD_WARNING)
        )


logging.getLogger("pyomo.core").addFilter(_ExpectedFailureLoadWarnings())


@contextmanager
def _quiet_if_failures_expected(model):
    """Quiet Pyomo's load warning for a model logging failures below WARNING."""
    expected = getattr(model, "failure_log_level", logging.ERROR) < logging.WARNING
    token = _QUIET_LOAD_WARNINGS.set(expected)
    try:
        yield
    finally:
        _QUIET_LOAD_WARNINGS.reset(token)


def optimise(model, print_output: bool) -> None:
    """Solve the concrete model and extract plain result data on success.

    The model's run directory is removed afterwards: post-processing has read
    the solved values onto the model's variables by then.
    """

    try:
        if getattr(model, "values_only", False):
            raise RuntimeError(
                f"{model.name} is a values-only model: it has no constraints or "
                "objective and cannot be solved."
            )
        _solve_and_post_process(model, print_output)
    finally:
        cleanup_model(model)


def _solve_and_post_process(model, print_output: bool) -> None:
    total_solve_time = 0.0
    piecewise_mappings = getattr(model, "_piecewise_active_mappings", [])
    active_mapping_stable = not piecewise_mappings or getattr(model, "integers", False)
    # Cuts added after the last solve were never solved: that solution breaks them.
    cuts_pending = False
    for _attempt in range(8):
        with _quiet_if_failures_expected(model):
            model.solver_run = backend.solve_pyomo_model(
                model.m, solver_name=model.solver
            )
        total_solve_time += float(model.solver_run.solve_time or 0.0)
        if model.solver_run.failure_reason is not None:
            break
        active_mapping_stable = (
            True
            if not piecewise_mappings
            else not _piecewise._update_piecewise_active_segments(model)
        )
        if not active_mapping_stable:
            continue
        # A model may check each solution and add constraints it breaks.
        add_cuts = getattr(model, "_add_lazy_cuts", None)
        cuts_pending = add_cuts is not None and bool(add_cuts())
        if not cuts_pending:
            break
        # The cut makes it another problem: a mapping back in a segment it
        # left before the cut is not cycling.
        for mapping in piecewise_mappings:
            mapping.pop("left_segments", None)
    model.solve_time = total_solve_time

    if (
        model.solver_run.failure_reason is not None
        and piecewise_mappings
        and not getattr(model, "integers", False)
    ):
        model.solver_run = backend.SolverRun(
            name=model.solver_run.name,
            extension=model.solver_run.extension,
            status=model.solver_run.status,
            objective_value=model.solver_run.objective_value,
            solve_time=total_solve_time,
            failure_reason=(
                f"{model.solver_run.failure_reason}; segmented-stream active "
                "interval solve was unresolved, so use Couenne or HiGHS"
            ),
        )

    if model.solver_run.failure_reason is None and cuts_pending:
        model.solver_run = backend.SolverRun(
            name=model.solver_run.name,
            extension=model.solver_run.extension,
            status=model.solver_run.status,
            objective_value=model.solver_run.objective_value,
            solve_time=total_solve_time,
            failure_reason=(
                "the last solution still broke a cut the model added after it "
                "(the solve ran out of attempts)"
            ),
        )

    if model.solver_run.failure_reason is None and not active_mapping_stable:
        model.solver_run = backend.SolverRun(
            name=model.solver_run.name,
            extension=model.solver_run.extension,
            status=model.solver_run.status,
            objective_value=model.solver_run.objective_value,
            solve_time=total_solve_time,
            failure_reason=(
                "piecewise active segments did not stabilise; use Couenne or "
                "HiGHS for interval-disjunctive segmented-stream solving"
            ),
        )

    status = model.solver_run.status
    path = getattr(model.m, "_path", None)
    # A caller that expects some solves to fail (trial topologies) lowers
    # the level those failures are logged at.
    failure_level = getattr(model, "failure_log_level", logging.ERROR)
    if model.solver_run.failure_reason is not None:
        model.mSuccess = 0
        logger.log(failure_level, "[Failed] [model: %s] [path: %s]", model.name, path)
    elif status == 1:
        objective = model.solver_run.objective_value
        # Steam credits can make a cost negative: in a site model's net
        # utility balance, or where a utility's own price is negative. No
        # other model's objective can be.
        signed = getattr(
            model, "site_utilities", None
        ) is not None or _piecewise._a_utility_pays(model)
        if objective is None or (not signed and objective + model.tol < 0):
            model.mSuccess = 0
            model.solver_run = backend.SolverRun(
                name=model.solver_run.name,
                extension=model.solver_run.extension,
                status=model.solver_run.status,
                objective_value=objective,
                solve_time=model.solver_run.solve_time,
                failure_reason=(
                    "solver returned no objective value"
                    if objective is None
                    else "negative objective value"
                ),
            )
            logger.log(
                failure_level, "[Failed] [model: %s] [path: %s]", model.name, path
            )
        elif not model.solver_run.converged:
            # The values are kept (evolution can start from them), but the
            # objective is not a converged optimum to compare against.
            model.mSuccess = status
            logger.warning(
                "[Unconverged] [model: %s] [path: %s] [termination: %s]",
                model.name,
                path,
                model.solver_run.termination_condition,
            )
        else:
            model.mSuccess = status
            logger.info("[Success] [model: %s] [path: %s]", model.name, path)
    else:
        model.mSuccess = status
        logger.log(
            failure_level,
            "[Failed] [model: %s] [path: %s] [status: %s]",
            model.name,
            path,
            status,
        )

    if model.mSuccess:
        model.settle_solution()
        model.get_post_process()
        if print_output:
            model.output_to_cmd_line()


def cleanup_model(model) -> None:
    """Remove the model's run directory; safe to call more than once."""

    backend.cleanup_model_run_directory(getattr(model, "m", None))


def setup_model(model) -> None:
    """Create a native Pyomo model and check its solver.

    The solver is checked first, so a missing binary is reported as such even
    where Pyomo itself is not installed.
    """

    backend.require_solver_backend(model.solver)
    model.m = (
        PyomoModel(constraints=False)
        if getattr(model, "values_only", False)
        else PyomoModel()
    )
    model.mSuccess: int = 0
    model.solver_run = backend.configure_pyomo_solver(
        model.m,
        model.solver,
        solver_options=model.solver_options,
    )


def output_to_cmd_line(model) -> None:
    """Emit the same solved-array diagnostics as the source base model."""

    if model.mSuccess != 1:
        return
    logger.info(
        "Successful Solve.Path %s name %s", getattr(model.m, "_path", None), model.name
    )
    logger.info("Objective 0: %s", model.solver_run.objective_value)
    logger.info("Objective 1: %s", model.TAC)
    logger.info("Total Units: %s", model.n_units)
    logger.info("Total Recovery Units: %s", model.n_recovery_units)
    logger.info("T hot: %s", model.T_h)
    logger.info("T cold: %s", model.T_c)
    logger.info("theta 1: %s", model.theta_1)
    logger.info("theta 2: %s", model.theta_2)
    logger.info("Heat recovery Q: %s", model.Q_r)
    logger.info("Heat recovery z: %s", model.z)
    logger.info("Heat recovery LMTD: %s", model.LMTD_r)
    logger.info("Heat recovery area: %s", model.area_r)
    logger.info("Q_r total: %s", model.Q_r_total)
    logger.info("Cold utility Q: %s", model.Q_c)
    logger.info("Cold utility z: %s", model.z_cu)
    logger.info("Cold utility LMTD: %s", model.LMTD_cu)
    logger.info("Cold utility area: %s", model.area_cu)
    logger.info("Q_cu total: %s", model.Q_cu_total)
    logger.info("Hot utility Q: %s", model.Q_h)
    logger.info("Hot utility z: %s", model.z_hu)
    logger.info("Hot utility LMTD: %s", model.LMTD_hu)
    logger.info("Hot utility area: %s", model.area_hu)
    logger.info("Q_hu total: %s", model.Q_hu_total)
