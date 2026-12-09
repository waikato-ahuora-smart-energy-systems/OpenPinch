"""screen_heat_pump: a heat pump target in a screen, its failure summarised."""

from __future__ import annotations

import pytest

from OpenPinch.contracts.hpr import (
    HPRFailureSummary,
    HPRSearchBudget,
    HPRTargetingError,
)
from OpenPinch.presentation.reporting.hpr import screen_heat_pump


def _failure() -> HPRTargetingError:
    return HPRTargetingError(
        "no feasible cycle",
        diagnostics=HPRFailureSummary(
            simulation_backend="coolprop",
            cycle="vapour_compression",
            evaluated_count=3,
            category_counts={},
            budget=HPRSearchBudget(maximum_iterations=20, maximum_evaluations=50),
            warm_start_evaluated=False,
            warm_start_viable=False,
        ),
    )


def test_a_target_that_fails_returns_its_failure_summary():
    def failing_target(**arguments):
        raise _failure()

    summary = screen_heat_pump(failing_target, load_fraction=0.25)

    assert summary["status"] == "typed infeasible"
    assert summary["reason"] == "no feasible cycle"
    assert summary["diagnostics"]["evaluated_count"] == 3


class _Target:
    def summary(self, label=None):
        return {"name": label, "status": "feasible"}


def test_a_target_is_summarised_under_the_method_name_by_default():
    def carnot_heat_pump(**arguments):
        return _Target()

    assert screen_heat_pump(carnot_heat_pump)["name"] == "carnot_heat_pump"
    assert screen_heat_pump(carnot_heat_pump, "Carnot")["name"] == "Carnot"


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ImportError("TESPy is not installed"), "optional dependency unavailable"),
        (NotImplementedError("not available"), "method unavailable"),
    ],
)
def test_a_method_that_cannot_run_here_says_why(error, status):
    # A missing optional dependency and a method under development are
    # different statuses, as tutorial 09 reported them.
    def brayton_heat_pump(**arguments):
        raise error

    assert screen_heat_pump(brayton_heat_pump) == {
        "name": "brayton_heat_pump",
        "status": status,
        "reason": str(error),
    }
