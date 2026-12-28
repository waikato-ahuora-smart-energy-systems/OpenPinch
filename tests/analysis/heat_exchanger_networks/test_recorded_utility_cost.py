"""What the duties a network records cost at the case's own prices.

The rating and the retrofit judge a solve of an existing network by it, so
it takes the prices of the case, not those the network was designed at, and
only duties that bring the case's streams to their targets.
"""

from __future__ import annotations

import json

import pytest

from OpenPinch.application.problem import PinchProblem
from tests.analysis.heat_exchanger_networks import test_retrofit_search as case
from tests.analysis.heat_exchanger_networks import (
    test_solved_no_dearer_than_recorded as returned,
)

fake_solver = case.fake_solver


def _starts(monkeypatch, source, *, cost: float) -> list[float | None]:
    """The barrier starts of the first solves of the returned network on
    ``source``, each solve ending at ``cost`` ($/y)."""
    from OpenPinch.analysis.heat_exchanger_networks.models import fixed_structure
    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
        run_retrofit_search,
    )
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend

    monkeypatch.setattr(backend, "require_solver_backend", lambda _name: None)
    seen = []

    class EndsAt(fixed_structure.FixedStructureModel):
        def __init__(self, *, solver_options, **settings) -> None:
            seen.append(solver_options.get("mu_init"))
            super().__init__(solver_options=solver_options, **settings)

        def optimise(self, print_output: bool) -> None:
            super().optimise(print_output)
            self.utility_cost_value = cost

    monkeypatch.setattr(fixed_structure, "FixedStructureModel", EndsAt)
    run_retrofit_search(
        PinchProblem(source),
        returned._returned_network(),
        RetrofitSettings(max_modifications=0),
    )
    return seen


def test_the_recorded_duties_are_priced_at_the_cases_prices(fake_solver, monkeypatch):
    # The network cost 4,260,347 $/y where it was designed. At twice those
    # prices its duties cost twice as much, and a solve ending there is no
    # dearer than they are: it is not solved again.
    source = json.loads(case.read_sample_case(case.CASE))
    for utility in source["utilities"]:
        utility["price"]["value"] *= 2.0

    assert _starts(monkeypatch, source, cost=2.0 * 4_260_346.7) == [pytest.approx(1e-4)]
