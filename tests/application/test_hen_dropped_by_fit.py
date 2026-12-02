"""A network dropped because its fit or rating failed is reported.

On a derived design basis, or with an overdesign margin, every synthesised
network is fitted to the periods and rated before it is admitted. One whose
fit or rating raised was dropped with no message while others survived, so
the selected network could be dearer than one the search found (review
finding 47).
"""

from __future__ import annotations

import pytest

from tests.application.test_hen_design_basis import _available, _periods_problem

pytestmark = [
    pytest.mark.solver,
    pytest.mark.skipif(
        not (_available("highs") and _available("ipopt-pyomo")),
        reason="needs HiGHS and Ipopt",
    ),
]


def test_a_network_whose_rating_fails_is_reported(monkeypatch):
    from OpenPinch.application._problem.accessors.design import _DesignAccessor

    finalise = _DesignAccessor._finalise_network
    calls = []

    def first_fails(self, network, **arguments):
        calls.append(network)
        if len(calls) == 1:
            raise RuntimeError("rating infeasible at the margin")
        return finalise(self, network, **arguments)

    monkeypatch.setattr(_DesignAccessor, "_finalise_network", first_fails)
    problem = _periods_problem([1.0, 1.2], [0.5, 0.5])

    with pytest.warns(UserWarning, match="could not be fitted") as caught:
        problem.design.heat_exchanger_network(
            width=0, depth=0, design_basis="all", overdesign_percentage=10.0
        )

    (message,) = [
        str(w.message) for w in caught if "could not be fitted" in str(w.message)
    ]
    assert "1 synthesised network" in message
    assert "rating infeasible at the margin" in message
