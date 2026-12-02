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

    with pytest.warns(UserWarning, match="stopped before converging") as caught:
        build_synthesis_result(settings, tasks, (seeded, *rest))

    (message,) = [
        str(w.message) for w in caught if "stopped before converging" in str(w.message)
    ]
    assert "seed 1" in message
    assert "maxTimeLimit" in message
