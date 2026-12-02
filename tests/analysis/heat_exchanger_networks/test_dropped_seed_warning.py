"""A seed whose evolution stopped before converging is dropped, and says so.

An unconverged outcome is demoted out of the result where it is assembled,
after the warnings that could report it had run. A site design whose
level-held seed's evolution stopped at a solver limit returned the other
seed's network alone, 43 % dearer, with no warning (review finding 10).
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.execution.fake_executor import (
    FakeSynthesisExecutor,
)
from OpenPinch.analysis.heat_exchanger_networks.execution.settings import (
    workflow_settings_from_problem,
)
from OpenPinch.analysis.heat_exchanger_networks.results.assembly import (
    build_synthesis_result,
    demote_infeasible_outcomes,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting.pinch_design_method import (
    build_pinch_design_method_tasks,
)
from tests.analysis.heat_exchanger_networks.test_full_sequence import _small_problem


def test_a_seed_dropped_for_stopping_before_converging_is_named() -> None:
    problem = _small_problem()
    settings = workflow_settings_from_problem(problem)
    tasks = build_pinch_design_method_tasks(settings)
    outcomes = FakeSynthesisExecutor().execute(
        tasks, problem=problem, parent_outcomes={}, max_parallel=1
    )
    first, *rest = outcomes
    seeded = first.model_copy(
        update={
            "task": first.task.model_copy(update={"seed_network_index": 1}),
            "diagnostics": {"unconverged_termination": "maxTimeLimit"},
        }
    )

    # Demoted first, as both production callers do (raised by the review of
    # #598: the warning required the success the demotion removes).
    demoted = demote_infeasible_outcomes((seeded, *rest))

    with pytest.warns(UserWarning, match="stopped before converging") as caught:
        build_synthesis_result(settings, tasks, demoted)

    (message,) = [
        str(w.message) for w in caught if "stopped before converging" in str(w.message)
    ]
    assert "seed 1" in message
    assert "maxTimeLimit" in message


def test_a_seeded_derivative_points_to_its_own_solver_options() -> None:
    # A seeded thermal derivative task was told to raise the evolution's
    # limit, HENS_SOLVER_OPTIONS_EVM (raised by the review of #598).
    from OpenPinch.domain.enums import HeatExchangerNetworkDesignMethod

    problem = _small_problem()
    settings = workflow_settings_from_problem(problem)
    tasks = build_pinch_design_method_tasks(settings)
    outcomes = FakeSynthesisExecutor().execute(
        tasks, problem=problem, parent_outcomes={}, max_parallel=1
    )
    first, *rest = outcomes
    seeded = first.model_copy(
        update={
            "task": first.task.model_copy(
                update={
                    "seed_network_index": 0,
                    "method": HeatExchangerNetworkDesignMethod.ThermalDerivative,
                }
            ),
            "diagnostics": {"unconverged_termination": "maxIterations"},
        }
    )

    with pytest.warns(UserWarning, match="stopped before converging") as caught:
        build_synthesis_result(settings, tasks, (seeded, *rest))

    (message,) = [
        str(w.message) for w in caught if "stopped before converging" in str(w.message)
    ]
    assert "HENS_SOLVER_OPTIONS_TDM" in message
    assert "EVM" not in message


def test_a_seed_stopped_for_another_reason_is_not_told_to_raise_a_limit() -> None:
    # Only a limit termination improves with a larger limit (raised by the
    # review of #598).
    problem = _small_problem()
    settings = workflow_settings_from_problem(problem)
    tasks = build_pinch_design_method_tasks(settings)
    first, *rest = FakeSynthesisExecutor().execute(
        tasks, problem=problem, parent_outcomes={}, max_parallel=1
    )
    seeded = first.model_copy(
        update={
            "task": first.task.model_copy(update={"seed_network_index": 0}),
            "diagnostics": {"unconverged_termination": "minStepLength"},
        }
    )

    with pytest.warns(UserWarning, match="stopped before converging") as caught:
        build_synthesis_result(settings, tasks, (seeded, *rest))

    (message,) = [
        str(w.message) for w in caught if "stopped before converging" in str(w.message)
    ]
    assert "minStepLength" in message
    assert "Raise the limit" not in message


def test_every_dropped_seed_warns_on_every_run() -> None:
    # Two tasks with one label gave one message, which Python's registry
    # showed once, and a second run not at all (raised by the review of
    # #598).
    import warnings

    problem = _small_problem()
    settings = workflow_settings_from_problem(problem)
    tasks = build_pinch_design_method_tasks(settings)
    first, *rest = FakeSynthesisExecutor().execute(
        tasks, problem=problem, parent_outcomes={}, max_parallel=1
    )
    seeded = [
        first.model_copy(
            update={
                "task": first.task.model_copy(
                    update={"seed_network_index": 0, "task_id": f"seeded-{n}"}
                ),
                "diagnostics": {"unconverged_termination": "maxTimeLimit"},
            }
        )
        for n in range(2)
    ]

    def messages():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("default")
            build_synthesis_result(settings, tasks, (*seeded, *rest))
        return [
            str(w.message)
            for w in caught
            if "stopped before converging" in str(w.message)
        ]

    assert len(messages()) == 2
    assert len(messages()) == 2
