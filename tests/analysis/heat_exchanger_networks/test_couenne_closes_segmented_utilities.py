"""Couenne proves the optimum of a stage-wise model with a utility in segments.

It found these networks at once and then never cut its tree at them: the
solve went on without end, or said the problem was infeasible, with other
loads failing on each platform. On Linux one of these solves used up the
solver lane's 45 minutes.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.models.stagewise import (
    StageWiseModel,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.pyomo_model import PyomoModel
from OpenPinch.analysis.heat_transfer import chen_lmtd

from .test_segmented_streams import _binary_available, _segmented_problem


def _couenne_available() -> bool:
    return _binary_available("couenne")


def _owner(*, solver="couenne", segmented=True):
    """As much of a model as says whether it has a utility in segments."""
    return SimpleNamespace(
        solver=solver,
        T_hu_in_period=[[523.15]],
        T_cu_in_period=[[293.15]],
        solver_arrays=SimpleNamespace(
            arrays={"cold_utility_parent_segmented": [segmented]}
        ),
    )


def test_an_end_that_cannot_reach_zero_needs_no_smooth_maximum():
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.objectives import (
        _chen_mean,
        _smooth_positive,
        _unit_mean,
    )

    model = PyomoModel()
    warm = model.Var(value=50.0, lb=30.0, ub=100.0) - 5.0
    either = model.Var(value=50.0, lb=-30.0, ub=100.0) - 5.0

    # Couenne closes the plain form of a utility in segments; an end that may
    # cross keeps its smooth maximum, and so does every other model.
    assert str(_unit_mean(_owner(), (warm, 80.0))) == str(chen_lmtd(warm, 80.0))
    smooth = chen_lmtd(_smooth_positive(either), 80.0)
    assert str(_unit_mean(_owner(), (either, 80.0))) == str(smooth)
    usual = str(_chen_mean(warm, 80.0))
    for owner in (_owner(segmented=False), _owner(solver="ipopt-pyomo")):
        assert str(_unit_mean(owner, (warm, 80.0))) == usual


@pytest.mark.solver
@pytest.mark.skipif("not _couenne_available()", reason="needs couenne")
@pytest.mark.parametrize(
    ("side", "cold_second_duty", "total_cost"),
    [
        ("segmented_utility", 103.5, 26817.5),
        ("segmented_utility", 195.0, 40237.7),
        ("segmented_cold_utility", 69.0, 31472.9),
        ("segmented_cold_utility", 90.0, 28882.7),
    ],
)
def test_couenne_closes_a_model_with_a_utility_in_segments(
    side, cold_second_duty, total_cost
):
    model = StageWiseModel(
        name="closes-on-a-segmented-utility",
        framework="TDM",
        solver="couenne",
        solver_arrays=problem_to_solver_arrays(
            _segmented_problem(cold_second_duty=cold_second_duty, **{side: True}),
            10.0,
        ),
        stages=1,
        dTmin=10.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="total cost",
        non_isothermal_model=False,
        integers=True,
        tol=1e-6,
        # Ends the solve that would never end; it takes under 2 s.
        solver_options={"time_limit": 30},
    )

    model.optimise(False)

    assert model.solver_run.failure_reason is None
    assert model.solver_run.converged
    # In $/y, whatever unit the solver works in.
    assert model.TAC_model == pytest.approx(total_cost, abs=0.1)
