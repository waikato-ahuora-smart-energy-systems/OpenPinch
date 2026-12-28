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
    from OpenPinch.application._problem.accessors.design import DesignAccessor

    finalise = DesignAccessor._finalise_network
    calls = []

    def first_fails(self, network, **arguments):
        calls.append(network)
        if len(calls) == 1:
            raise RuntimeError("rating infeasible at the margin")
        return finalise(self, network, **arguments)

    monkeypatch.setattr(DesignAccessor, "_finalise_network", first_fails)
    problem = _periods_problem([1.0, 1.2], [0.5, 0.5])

    # The "all" basis synthesises on every period, so its networks are
    # rated, not fitted (review finding 76).
    with pytest.warns(UserWarning, match="could not be rated") as caught:
        problem.design.heat_exchanger_network(
            width=0, depth=0, design_basis="all", overdesign_percentage=10.0
        )

    (message,) = [
        str(w.message) for w in caught if "could not be rated" in str(w.message)
    ]
    assert "1 synthesised network" in message
    assert "rating infeasible at the margin" in message


def test_a_single_period_design_whose_ratings_all_fail_says_rated(monkeypatch):
    # Review finding 76 (G-HENS-10e): one period has no fit, yet the error
    # said no network "could be fitted to every period and rated", and the
    # rating's own failure was only the exception's cause.
    from OpenPinch import PinchProblem
    from OpenPinch.analysis.heat_exchanger_networks.errors import (
        WorkflowContractError,
    )
    from OpenPinch.application._problem.accessors.design import DesignAccessor

    def fails(self, network, **arguments):
        raise RuntimeError("rating infeasible at the margin")

    monkeypatch.setattr(DesignAccessor, "_finalise_network", fails)
    problem = PinchProblem(
        "Four-stream-Yee-and-Grossmann-1990-1.json", project_name="one period"
    )

    with pytest.raises(WorkflowContractError) as raised:
        problem.design.heat_exchanger_network(
            width=0, depth=0, overdesign_percentage=10.0
        )

    assert "every period" not in str(raised.value)
    assert "rating infeasible at the margin" in str(raised.value)


def test_the_warning_names_a_dropped_network_and_its_cost(monkeypatch):
    # The cheapest network a design found was dropped with its cost unsaid, so
    # nobody could tell what the drop lost (review of 2026-12-25, C-85).
    from OpenPinch.application._problem.accessors.design import DesignAccessor

    finalise = DesignAccessor._finalise_network
    calls = []

    def first_fails(self, network, **arguments):
        calls.append(network)
        if len(calls) == 1:
            raise RuntimeError("rating infeasible at the margin")
        return finalise(self, network, **arguments)

    monkeypatch.setattr(DesignAccessor, "_finalise_network", first_fails)
    problem = _periods_problem([1.0, 1.2], [0.5, 0.5])

    with pytest.warns(UserWarning, match="could not be rated") as caught:
        problem.design.heat_exchanger_network(
            width=0, depth=0, design_basis="all", overdesign_percentage=10.0
        )

    (message,) = [
        str(w.message) for w in caught if "could not be rated" in str(w.message)
    ]
    dropped = calls[0]
    assert (
        f"network {dropped.task_id!r} of {len(dropped.exchangers)} exchangers, "
        f"{dropped.total_annual_cost:,.0f} $/y as synthesised"
    ) in message
