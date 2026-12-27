"""A rating that ends dearer than the duties its network records is solved again.

The unit of the check is ``test_solved_no_dearer_than_recorded.py``, which
drives it through a retrofit's first solve; the overdesign margin rates its
network with the rating tested here.
"""

from __future__ import annotations

import json

import pytest

from OpenPinch.analysis.heat_exchanger_networks import duty_optimisation
from OpenPinch.application.problem import PinchProblem
from tests.analysis.heat_exchanger_networks import test_duty_optimisation as scripted
from tests.analysis.heat_exchanger_networks import test_retrofit_search as case
from tests.analysis.heat_exchanger_networks import (
    test_solved_no_dearer_than_recorded as returned,
)


def test_a_rating_dearer_than_the_recorded_duties_is_solved_from_the_other_start(
    monkeypatch,
):
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend

    monkeypatch.setattr(backend, "require_solver_backend", lambda _name: None)
    # The scripted temperatures are no consistent network.
    monkeypatch.setattr(duty_optimisation, "verify_solution", lambda *_args: ())
    problem = PinchProblem(json.loads(case.read_sample_case(case.CASE)))
    problem.target.direct_heat_integration()
    request = duty_optimisation.build_duty_optimisation_request(
        returned._returned_network(), objective="rating", min_approach_temperature=0.1
    )
    # The network records duties that cost 4,260,347 $/y at the case's
    # prices. From them the solve ends 5 % dearer, from the default start not.
    costs = {1e-4: 4_473_364.0, None: 4_250_000.0}
    seen = []

    class EndsDearer(scripted._ScriptedModel):
        def __init__(self, *, spec, solver_options, **settings) -> None:
            seen.append(solver_options.get("mu_init"))
            super().__init__(spec=spec, **settings)

        def optimise(self, print_output=False) -> None:
            super().optimise(print_output)
            self.utility_cost_value = costs[seen[-1]]

    EndsDearer.calls = []
    EndsDearer.zero_by_call = [set(), set()]

    (outcome,) = duty_optimisation.FixedStructureDutyExecutor(
        request, model_factory=EndsDearer
    ).execute(
        (scripted._scripted_task(request),),
        problem=problem,
        parent_outcomes={},
        max_parallel=1,
    )

    assert outcome.status == "success", outcome.error
    assert seen == [1e-4, None]
    assert outcome.network.utility_cost == pytest.approx(4_250_000.0)
