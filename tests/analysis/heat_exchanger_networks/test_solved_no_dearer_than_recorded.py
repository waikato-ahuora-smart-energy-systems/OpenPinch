"""A solve of an existing network is checked against the duties it records.

A network that ran at its duties can run at them again, so a rating or a
retrofit's first solve that ends more than 1 % dearer is solved again from
Ipopt's other start, and the cheaper of the two is kept.
"""

from __future__ import annotations

import json

import pytest

from OpenPinch.application.problem import PinchProblem
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from tests.analysis.heat_exchanger_networks import test_retrofit_search as case
from tests.support.paths import REPOSITORY_ROOT

STEP_3 = (
    REPOSITORY_ROOT
    / "tests/fixtures/retrofit/Five-stream-Ciric-and-Floudas-retrofit-step-3.json"
)
fake_solver = case.fake_solver


def _returned_network() -> HeatExchangerNetwork:
    return HeatExchangerNetwork.model_validate_json(STEP_3.read_text(encoding="utf-8"))


def test_a_base_dearer_than_the_recorded_duties_is_solved_from_the_other_start(
    fake_solver, monkeypatch
):
    from OpenPinch.analysis.heat_exchanger_networks.models import fixed_structure
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend

    monkeypatch.setattr(backend, "require_solver_backend", lambda _name: None)
    # The network records duties that cost 4,260,347 $/y at the case's
    # prices. From them the solve ends 5 % dearer, from the default start not.
    costs = {1e-4: 4_473_364.0, None: 4_250_000.0}
    seen = []

    class EndsDearer(fixed_structure.FixedStructureModel):
        def __init__(self, *, solver_options, **settings) -> None:
            seen.append(solver_options.get("mu_init"))
            super().__init__(solver_options=solver_options, **settings)

        def optimise(self, print_output: bool) -> None:
            super().optimise(print_output)
            self.utility_cost_value = costs[seen[-1]]

    monkeypatch.setattr(fixed_structure, "FixedStructureModel", EndsDearer)

    result = run_retrofit_search(
        PinchProblem(json.loads(case.read_sample_case(case.CASE))),
        _returned_network(),
        RetrofitSettings(max_modifications=0),
    )

    (base,) = result.frontier
    assert seen == [1e-4, None]
    assert (base.utility_cost, base.annual_savings) == pytest.approx((4_250_000.0, 0.0))
