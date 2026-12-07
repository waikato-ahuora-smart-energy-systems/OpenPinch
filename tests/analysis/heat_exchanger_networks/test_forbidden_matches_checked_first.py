"""``HENS_FORBIDDEN_MATCHES`` names are checked before synthesis runs.

Review finding 76 (G-HENS-10c): an unknown or reversed name was refused
only by each evolution task, after the pinch design warned that it found no
network without the pairs and the run warned that every evolution failed.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.execution.settings import (
    workflow_settings_from_problem,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting.open_hens_method import (
    execute_open_hens_method,
)
from tests.analysis.heat_exchanger_networks.test_full_sequence import (
    _small_problem_with_options,
)


class _NoTasks:
    def execute(self, *_args, **_kwargs):
        raise AssertionError("no task should run")


def test_an_unknown_name_is_refused_before_any_task_runs():
    problem = _small_problem_with_options(
        {"HENS_FORBIDDEN_MATCHES": [["Nope", "CIP Water"]]}
    )

    with pytest.raises(ValueError, match="'Nope' is not a hot stream"):
        execute_open_hens_method(
            problem, workflow_settings_from_problem(problem), executor=_NoTasks()
        )
