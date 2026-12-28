"""A fixed-structure solve on segmented streams that Ipopt cannot finish is
tried again on the same network (findings V-40 and C-85 of the review of
2026-12-25): a plant that runs was refused because the solver missed it."""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.models.fixed_structure import (
    FixedStructureModel,
    FixedStructureSpec,
    RecoveryMatch,
    UtilityMatch,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from tests.analysis.heat_exchanger_networks.test_slice_area_in_solve import (
    _kinked_problem,
)


class _Recorded(FixedStructureModel):
    """Keeps, for each time the model is built, the first variable of each
    name as ``(start, lowest, highest)`` and the area that caps the match."""

    def set_preprocessing(self) -> None:
        self.builds = [*getattr(self, "builds", []), {}]
        self.caps = getattr(self, "caps", [])
        super().set_preprocessing()

    def _var(self, name, value, lb, ub):
        self.builds[-1].setdefault(name, (value, lb, ub))
        return super()._var(name, value, lb, ub)

    def _at_least(self, lhs, rhs):
        if isinstance(lhs, float) and lhs == pytest.approx(32.0, rel=1e-3):
            self.caps.append(lhs)
        return super()._at_least(lhs, rhs)


def _rating(solve, monkeypatch) -> _Recorded:
    """A rating of H1 (100 kW from 200 to 150 C, 300 kW on to 100 C) against
    C1 (60 to 160 C), solved by ``solve``."""

    monkeypatch.setattr(backend, "require_solver_backend", lambda _name: None)
    monkeypatch.setattr(backend, "solve_pyomo_model", solve)
    return _Recorded(
        name="rated",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(_kinked_problem(), 10.0),
        spec=FixedStructureSpec(
            stage_count=1,
            recovery=(RecoveryMatch(hot=0, cold=0, stage=0),),
            utilities=(
                UtilityMatch(side="cold", stream=0, utility=0, after_stage=0),
                UtilityMatch(side="hot", stream=0, utility=0, after_stage=0),
            ),
            recovery_areas={0: 32.0},
            utility_areas={0: 1000.0, 1: 1000.0},
        ),
        minimisation_goal="rating",
        default_approach=10.0,
    )


def _infeasible(_model, *, solver_name):
    return backend.SolverRun(
        name=solver_name,
        status=0,
        failure_reason="Solver termination condition: infeasible",
        termination_condition="infeasible",
    )


def test_a_failed_solve_is_tried_with_wider_limits_and_starts_and_then_slack(
    monkeypatch,
):
    model = _rating(_infeasible, monkeypatch)

    model.optimise(print_output=False)

    assert model.mSuccess == 0
    # C1's temperature at H1's kink, bounded by its own 60 to 160 C first,
    # 0.05 K wider in the second try and 0.5 K in the last two.
    limits = [build["bh0r0p0"][1:] for build in model.builds]
    assert limits == [
        pytest.approx((333.15 - margin, 433.15 + margin))
        for margin in (0.0, 0.05, 0.5, 0.5)
    ]
    # The kink's place along the duty starts at 0 kW, then where the start
    # temperatures put it (H1's first segment gives 100 kW at most).
    starts = [build["slice_position"][0] for build in model.builds]
    assert starts[0] == 0.0
    assert all(0.0 < start <= 100.0 for start in starts[1:])
    assert [round(cap / 32.0 - 1.0, 9) for cap in model.caps] == [
        1e-6,
        1e-6,
        1e-5,
        1e-4,
    ]


def test_a_solve_at_the_iteration_limit_is_tried_again_and_kept_if_none_converges(
    monkeypatch,
):
    solves = []

    def limited_then_infeasible(model, *, solver_name):
        solves.append(model)
        if len(solves) > 1:
            return _infeasible(model, solver_name=solver_name)
        return backend.SolverRun(
            name=solver_name,
            status=1,
            objective_value=1.0,
            termination_condition="maxIterations",
        )

    monkeypatch.setattr(_Recorded, "get_post_process", lambda self: None)
    model = _rating(limited_then_infeasible, monkeypatch)

    model.optimise(print_output=False)

    assert len(solves) == 4
    # The first try's values stay: its caller judges them.
    assert model.mSuccess == 1
    assert model.m is solves[0]
    assert model.solver_run.termination_condition == "maxIterations"


def test_a_solution_that_cannot_be_read_is_tried_again(monkeypatch):
    # A solved duty can lie past the end of a segmented stream's profile.
    read = []

    def second_can_be_read(self) -> None:
        read.append(self.m)
        if len(read) == 1:
            raise ValueError("Exchanger duty exceeds an available profile.")

    def solved(_model, *, solver_name):
        return backend.SolverRun(name=solver_name, status=1, objective_value=1.0)

    monkeypatch.setattr(_Recorded, "get_post_process", second_can_be_read)
    model = _rating(solved, monkeypatch)

    model.optimise(print_output=False)

    assert model.mSuccess == 1
    assert len(read) == 2


def test_a_rating_without_segments_is_tried_again_with_more_slack_only(monkeypatch):
    # The wider limits and starts are those of segment boundaries.
    monkeypatch.setattr(_Recorded, "_segmented", lambda self: False)
    model = _rating(_infeasible, monkeypatch)

    model.optimise(print_output=False)

    assert [round(cap / 32.0 - 1.0, 9) for cap in model.caps] == [1e-6, 1e-5, 1e-4]
