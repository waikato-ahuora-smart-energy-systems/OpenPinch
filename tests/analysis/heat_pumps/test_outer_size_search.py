"""The outer search over a shared heat pump's installed sizes.

A shared multiperiod design installs each size at the peak any period's own
design needs; resizing from there was not searched (review finding 34).
Decided 2026-12-08 (row 10.6): search it by default with a small budget, for
vapour compression and Carnot alike, never returning a dearer year than the
peak machine.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_pumps._multiperiod.size_search import search_sizes


def test_the_search_moves_each_size_towards_a_cheaper_year():
    # The year is cheapest with the first size at half its peak and the
    # second at 1.25 times it.
    def year(multipliers):
        return (multipliers[0] - 0.5) ** 2 + (multipliers[1] - 1.25) ** 2

    multipliers, cost = search_sizes(year, 2, start_cost=year((1.0, 1.0)), budget=24)

    assert multipliers == pytest.approx((0.5, 1.25))
    assert cost == pytest.approx(0.0)


def test_the_search_never_returns_a_dearer_year_than_the_peak_machine():
    calls = []

    def year(multipliers):
        calls.append(multipliers)
        return 100.0 + sum(abs(m - 1.0) for m in multipliers)

    multipliers, cost = search_sizes(year, 3, start_cost=100.0, budget=10)

    assert multipliers == (1.0, 1.0, 1.0)
    assert cost == pytest.approx(100.0)
    assert len(calls) == 10


def _shared_carnot(evaluations: int):
    from OpenPinch import PinchProblem

    problem = PinchProblem(
        "OpenPinch/tutorials/sample_cases/crude_preheat_train_multiperiod.json",
        project_name="Crude HPR",
    )
    return problem.target.carnot_heat_pump(
        period_id="base",
        load_fraction=0.25,
        condensers=1,
        evaporators=1,
        maximum_restarts=1,
        maximum_iterations=20,
        maximum_evaluations=50,
        options={
            "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
            "COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE": 1.0,
            "HPR_SIZE_SEARCH_EVALUATIONS": evaluations,
        },
    ).hpr_details


def test_a_resized_carnot_machine_is_never_dearer_than_the_peak_one(monkeypatch):
    # The periods alone are searched alike in both calls, so both start from
    # the same peak machine; a descent only keeps a cheaper year.
    from OpenPinch.analysis.heat_pumps._multiperiod import carnot
    from OpenPinch.analysis.heat_pumps._multiperiod.size_search import descend_periods

    budgets = []

    def spy(operations, year, options, *, budget):
        budgets.append(budget)
        return descend_periods(operations, year, options, budget=budget)

    monkeypatch.setattr(carnot, "descend_periods", spy)
    peak = _shared_carnot(0)
    resized = _shared_carnot(6)

    # From the peak machine, and from the medoid period's.
    assert budgets == [6, 6]
    assert float(resized.obj) <= float(peak.obj) + 1e-12


def _shared_vapour_compression(evaluations: int):
    from OpenPinch import PinchProblem

    problem = PinchProblem(
        "OpenPinch/tutorials/sample_cases/crude_preheat_train_multiperiod.json",
        project_name="Crude HPR",
    )
    return problem.target.vapour_compression_heat_pump(
        period_id="base",
        refrigerants=["water"],
        load_fraction=0.25,
        condensers=1,
        evaporators=1,
        maximum_evaluations=50,
        options={
            "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
            "COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE": 1.0,
            "HPR_SIZE_SEARCH_EVALUATIONS": evaluations,
        },
    ).hpr_details


def test_a_resized_vapour_compression_machine_is_never_dearer_than_the_peak_one(
    monkeypatch,
):
    from OpenPinch.analysis.heat_pumps._multiperiod import design_and_operate

    budgets = []

    def spy(year, count, *, start_cost, budget):
        budgets.append(budget)
        return search_sizes(year, count, start_cost=start_cost, budget=budget)

    monkeypatch.setattr(design_and_operate, "search_sizes", spy)
    peak = _shared_vapour_compression(0)
    resized = _shared_vapour_compression(4)

    # The peak machine and the periods' own machines are each searched from.
    assert len(budgets) > 1
    assert set(budgets) == {4}
    assert float(resized.obj) <= float(peak.obj) + 1e-9 * abs(float(peak.obj))


def test_a_trial_operates_each_period_with_a_small_search():
    # Each trial re-operated every period with the period's own search: 24
    # trials took Carnot 1x1 on the crude preheat train from 95 to 870 s, and
    # would have added hours to vapour compression. Decided 2026-12-09: a
    # trial re-operates with a small search, its year still the cost of a
    # feasible operation, so the result is never dearer than the peak.
    from OpenPinch.analysis.heat_pumps._multiperiod.size_search import (
        TRIAL_EVALUATIONS,
        trial_args,
    )
    from OpenPinch.contracts.hpr import HPRSearchBudget

    from .test_hpr_component_capital import _target_inputs

    args = _target_inputs({})
    args.max_multi_start = 10
    args.search_budget = HPRSearchBudget(maximum_evaluations=5000)

    trial = trial_args(args)

    assert trial.max_multi_start == 1
    assert trial.search_budget.maximum_evaluations == TRIAL_EVALUATIONS
    assert args.max_multi_start == 10
    assert args.search_budget.maximum_evaluations == 5000
