"""A solve that fails verification after a limit stop keeps its termination.

Review finding 76 (G-HENS-10a): a named ``network_evolution`` with
``max_iter: 1`` failed with "verification failed: temperature" alone. The
no-success error names the solver limit options only for outcomes that
carry the termination, and a failed verification dropped it.
"""

from __future__ import annotations

from types import SimpleNamespace

from OpenPinch.analysis.heat_exchanger_networks.execution.executor import (
    _solved_outcome,
)
from OpenPinch.analysis.heat_exchanger_networks.execution.settings import (
    workflow_settings_from_problem,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting.pinch_design_method import (
    build_pinch_design_method_tasks,
)
from tests.analysis.heat_exchanger_networks.test_full_sequence import _small_problem


def test_a_limit_stopped_solve_that_fails_verification_keeps_its_termination():
    task = build_pinch_design_method_tasks(
        workflow_settings_from_problem(_small_problem())
    )[0]
    internal = SimpleNamespace(solution_failure_reason=None)
    model = SimpleNamespace(
        verify=lambda: (False, ["temperature"]),
        solver_run=SimpleNamespace(
            converged=False, termination_condition="maxIterations"
        ),
    )

    outcome = _solved_outcome(task, internal, model)

    assert outcome.status == "failed"
    assert outcome.diagnostics == {"unconverged_termination": "maxIterations"}


def test_a_solve_that_ran_its_whole_time_limit_says_so_when_it_fails():
    # Review finding 76 (G-HENS-10f): Couenne stopped at time_limit 0.01
    # reports "Optimal" with a point of no heat, so the failure read
    # "verification failed: heat removed 0 ..." alone.
    task = build_pinch_design_method_tasks(
        workflow_settings_from_problem(_small_problem())
    )[0]
    internal = SimpleNamespace(solution_failure_reason=None)
    model = SimpleNamespace(
        verify=lambda: (False, ["heat removed 0"]),
        solver_run=SimpleNamespace(
            converged=True,
            termination_condition="optimal",
            solver_options={"time_limit": 0.01},
            solve_time=0.4,
        ),
    )

    outcome = _solved_outcome(task, internal, model)

    assert "time_limit of 0.01 s" in outcome.error
    assert outcome.diagnostics == {"unconverged_termination": "maxTimeLimit"}
