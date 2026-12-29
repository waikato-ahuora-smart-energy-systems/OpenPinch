"""The first solve of a network evolution is tried again when Ipopt fails it.

Ipopt can fail on rounding alone, which differs between processors: on a
runner with AVX-512 the first solve of tutorial 22's evolution failed once,
and its network was lost.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.models import (
    problem as problem_module,
)
from OpenPinch.analysis.heat_exchanger_networks.models.problem import (
    InternalHeatExchangerNetworkProblem,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import backend


class _Case:
    """A stage-wise model that solves only with ``solving_option`` set."""

    solving_option = "mu_init"
    solved_with: list = []

    def __init__(self, *, solver_options, stages, **_kwargs) -> None:
        self.solver_options = solver_options
        self.mSuccess = 0
        self.solver_run = SimpleNamespace(failure_reason="infeasible")

    def optimise(self, print_output=False) -> None:
        self.solved_with.append(self.solver_options)
        self.mSuccess = int(self.solving_option in self.solver_options)

    def get_net_benefit_evolution(self, **_kwargs):
        return self


def _evolved(factory=_Case, **fields):
    _Case.solved_with = []
    problem = InternalHeatExchangerNetworkProblem(
        solver_arrays=None,
        framework="ESM",
        stages=1,
        **({"solver": "ipopt-pyomo", "solver_options": {"max_iter": 50}} | fields),
    )
    return problem.get_solution(
        print_output=False, evolution=True, model_factories={"stagewise": factory}
    )


def test_an_evolution_whose_first_solve_fails_returns_a_network(monkeypatch):
    assert _evolved().mSuccess == 1
    monkeypatch.setattr(_Case, "solving_option", "mu_strategy")
    # The later solves of the evolution keep the task's own options.
    case = _evolved()
    assert (case.mSuccess, case.solver_options) == (1, {"max_iter": 50})
    # The tries are those of a duty optimisation, kept beside the solver.
    tries = ({}, *backend.IPOPT_RETRIES)
    assert _Case.solved_with == [{**options, "max_iter": 50} for options in tries]


@pytest.mark.parametrize("yours", [{}, {"mu_init": 0.1}])
def test_a_stream_in_segments_is_first_tried_again_from_its_seeds_heats(
    monkeypatch, yours
):
    # The model's own start spreads each stream's heat evenly over its stages.
    placed = []

    class Bent(_Case):
        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            self._piecewise_active_mappings = [{}]

        def optimise(self, print_output=False) -> None:
            self.solved_with.append(self.solver_options)
            self.mSuccess = int(self in placed)

    monkeypatch.setattr(problem_module, "start_heat_positions", placed.append)

    case = _evolved(factory=Bent, solver_options={"max_iter": 50, **yours})

    assert (case.mSuccess, case.solver_options) == (1, {"max_iter": 50, **yours})
    assert _Case.solved_with == [{"max_iter": 50, **yours}] * 2


def test_a_stream_in_segments_is_last_tried_from_the_even_spread(monkeypatch):
    # Three of 250 random cases solve only as they did before the seed's heats
    # were placed (review finding synthesis-1).
    placed = []

    class Bent(_Case):
        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            self._piecewise_active_mappings = [{}]

        def optimise(self, print_output=False) -> None:
            self.solved_with.append(self.solver_options)
            self.mSuccess = int(
                self not in placed and "mu_strategy" in self.solver_options
            )

    monkeypatch.setattr(problem_module, "start_heat_positions", placed.append)

    assert _evolved(factory=Bent).mSuccess == 1
    tries = ({}, {}, *backend.IPOPT_RETRIES, *backend.IPOPT_RETRIES)
    assert _Case.solved_with == [{**options, "max_iter": 50} for options in tries]


def test_only_a_failed_ipopt_solve_with_no_mu_init_of_yours_is_tried_again(
    monkeypatch,
):
    _evolved(solver="couenne")
    assert len(_Case.solved_with) == 1
    monkeypatch.setattr(_Case, "solving_option", "none")
    _evolved(solver_options={"mu_init": 0.1})
    assert len(_Case.solved_with) == 1
    # A first solve that succeeds is the only one.
    monkeypatch.setattr(_Case, "solving_option", "max_iter")
    assert _evolved().mSuccess == 1
    assert _Case.solved_with == [{"max_iter": 50}]
    # When every try fails the evolution fails, as after one.
    monkeypatch.setattr(_Case, "solving_option", "none")
    assert _evolved().mSuccess == 0
    assert len(_Case.solved_with) == 3
