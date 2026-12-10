"""A site design's time limit reaches each network evolution it starts.

``HENS_SITE_TIME_LIMIT`` bounded only the placed sweep's counts and moves,
and since #558 not the given-levels design after them; a given-levels
design had no limit at all (review finding 49). The call's deadline now
reaches every evolution task, which starts no step past it.
"""

from __future__ import annotations

from OpenPinch.analysis.heat_exchanger_networks.execution.executor import (
    _evolution_options,
    evolution_deadline,
)
from OpenPinch.analysis.heat_exchanger_networks.execution.settings import (
    workflow_settings_from_problem,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting.pinch_design_method import (
    build_pinch_design_method_tasks,
)
from tests.analysis.heat_exchanger_networks.test_full_sequence import _small_problem


def test_an_evolution_task_takes_the_calls_deadline():
    problem = _small_problem()
    (task, *_rest) = build_pinch_design_method_tasks(
        workflow_settings_from_problem(problem)
    )

    with evolution_deadline(1234.5):
        inside = _evolution_options(problem, task, max_parallel=1)
    outside = _evolution_options(problem, task, max_parallel=1)

    assert inside["deadline"] == 1234.5
    assert outside["deadline"] is None


def test_a_result_says_which_evolutions_stopped_at_the_time_limit():
    import pytest

    from OpenPinch.analysis.heat_exchanger_networks.execution.fake_executor import (
        FakeSynthesisExecutor,
    )
    from OpenPinch.analysis.heat_exchanger_networks.results.assembly import (
        build_synthesis_result,
    )

    problem = _small_problem()
    settings = workflow_settings_from_problem(problem)
    tasks = build_pinch_design_method_tasks(settings)
    first, *rest = FakeSynthesisExecutor().execute(
        tasks, problem=problem, parent_outcomes={}, max_parallel=1
    )
    stopped = first.model_copy(
        update={"diagnostics": {"evolution_stopped_at_deadline": True}}
    )

    with pytest.warns(UserWarning, match="HENS_SITE_TIME_LIMIT"):
        build_synthesis_result(settings, tasks, (stopped, *rest))


def test_a_solved_evolution_records_that_it_stopped_at_the_deadline():
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.execution.executor import (
        _solved_outcome,
    )
    from OpenPinch.analysis.heat_exchanger_networks.execution.fake_executor import (
        FakeSynthesisExecutor,
    )

    problem = _small_problem()
    task = build_pinch_design_method_tasks(workflow_settings_from_problem(problem))[0]
    (solved,) = FakeSynthesisExecutor().execute(
        (task,), problem=problem, parent_outcomes={}, max_parallel=1
    )
    internal = SimpleNamespace(
        extract_network=lambda run_id: solved.network,
        case=SimpleNamespace(solver_run=None),
    )
    model = SimpleNamespace(solver_run=None, evolution_stopped_at_deadline=True)

    outcome = _solved_outcome(task, internal, model)

    assert outcome.diagnostics == {"evolution_stopped_at_deadline": True}
