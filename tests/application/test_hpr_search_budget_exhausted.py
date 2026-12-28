"""A heat pump search stopped by its evaluation budget says so (review
finding 27): it returned success with no warning and no public trace, and
the guide's own example at 50 evaluations was 1.94 times the optimum."""

import json

import pytest

from OpenPinch import PinchProblem
from OpenPinch.resources import read_sample_case

# Heat pump mechanics with a small search: heat at the electricity price,
# the default before it was drawn from the case (tests/conftest.py).
pytestmark = pytest.mark.heat_at_electricity_price


def test_a_heat_pump_search_stopped_by_its_budget_says_so():
    problem = PinchProblem(
        json.loads(read_sample_case("basic_pinch.json")), project_name="basic"
    )

    with pytest.warns(UserWarning, match="evaluation budget"):
        target = problem.target.carnot_heat_pump(
            maximum_restarts=0, maximum_evaluations=3
        )

    assert target.hpr_details.search_budget_exhausted is True


def test_a_shared_multiperiod_search_stopped_by_its_budget_says_so():
    # The shared multiperiod placement ran its own search and dropped the
    # search's diagnostics, so its exhausted budget went unreported (raised
    # by the review of #589).
    problem = PinchProblem("crude_preheat_train_multiperiod.json", project_name="x")

    with pytest.warns(UserWarning, match="evaluation budget"):
        target = problem.target.carnot_heat_pump(
            period_id="base",
            load_fraction=0.25,
            options={"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True},
            maximum_restarts=0,
            # 3 until review row R1.1: a Carnot heat pump now has two warm
            # starts, and at 3 to 6 evaluations no period designs; at 8 the
            # search still stops at its budget.
            maximum_evaluations=8,
        )

    assert target.hpr_details.search_budget_exhausted is True


def test_a_designed_and_operated_search_stopped_by_its_budget_says_so():
    # A shared vapour compression machine is designed and operated per
    # period, each by its own search; their diagnostics were dropped too
    # (raised by the review of #589).
    problem = PinchProblem("crude_preheat_train_multiperiod.json", project_name="x")

    with pytest.warns(UserWarning, match="evaluation budget"):
        target = problem.target.vapour_compression_heat_pump(
            period_id="base",
            options={
                "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
                "HPR_SIZE_SEARCH_EVALUATIONS": 0,
            },
            refrigerants=["water"],
            load_fraction=0.25,
            condensers=1,
            evaporators=1,
            # At 10 evaluations a small change of the case leaves no period a
            # heat pump.
            maximum_evaluations=50,
        )

    assert target.hpr_details.search_budget_exhausted is True


def test_an_operation_that_ran_out_before_fitting_says_so(monkeypatch):
    # An operation search that runs out before any candidate fits the machine
    # returns a failure, and that period runs idle; the failure carried no
    # flag, so the target missed that the period may be idle only for want
    # of evaluations (raised by the review of #589).
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps import optimisation_adapter
    from OpenPinch.analysis.heat_pumps._multiperiod import operation
    from OpenPinch.contracts.hpr import HPRFailureCategory

    spent = SimpleNamespace(category_counts={HPRFailureCategory.BUDGET_EXHAUSTION: 1})
    monkeypatch.setattr(operation, "hpr_penalty_cost_scale", lambda args: 1.0)
    monkeypatch.setattr(
        operation,
        "run_hpr_candidate_search",
        lambda **kwargs: optimisation_adapter._HPRSearchCandidates((), spent),
    )

    result = operation.operate_installed_machine(
        (), objective=None, initial_points=None, bounds=[], args=SimpleNamespace()
    )

    assert result.success is False
    assert result.search_budget_exhausted is True


def test_an_operation_search_stopped_by_its_budget_says_so(monkeypatch):
    # Each period's operation of the installed machine is a search of its
    # own. Only the operations report a budget that ran out here: the periods'
    # own designs, whose searches may run out too, are made not to.
    from OpenPinch.analysis.heat_pumps import optimisation_adapter
    from OpenPinch.analysis.heat_pumps._multiperiod import design_and_operate, operation
    from OpenPinch.contracts.hpr import HPRFailureCategory

    search = operation.run_hpr_candidate_search

    def exhausted(**kwargs):
        candidates = search(**kwargs)
        counts = dict(candidates.diagnostics.category_counts)
        counts[HPRFailureCategory.BUDGET_EXHAUSTION] = 1
        diagnostics = candidates.diagnostics.model_copy(
            update={"category_counts": counts}
        )
        return optimisation_adapter._HPRSearchCandidates(
            tuple(candidates), diagnostics, candidates.designs
        )

    monkeypatch.setattr(operation, "run_hpr_candidate_search", exhausted)
    monkeypatch.setattr(design_and_operate, "search_exhausted", lambda _found: False)
    problem = PinchProblem("crude_preheat_train_multiperiod.json", project_name="x")

    with pytest.warns(UserWarning, match="evaluation budget"):
        target = problem.target.vapour_compression_heat_pump(
            period_id="base",
            options={
                "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
                "HPR_SIZE_SEARCH_EVALUATIONS": 0,
            },
            refrigerants=["water"],
            load_fraction=0.25,
            condensers=1,
            evaporators=1,
            maximum_evaluations=50,
        )

    assert target.hpr_details.search_budget_exhausted is True
