"""A retrofit with a heat pump picks its designs on HPR_OBJECTIVE.

Adoption row 5 (decision 3 of 2026-12-15): each number of steps keeps the
design best on the objective, the search's moves still made on net annual
benefit (as Q3 keeps a free heat pump's). "auto" and total annual cost keep
the best net annual benefit; "payback" takes a design's own payback, its
capital over its savings against the existing network; "operating_cost" its
utility cost a year (the machine's electricity included, user 2026-12-27);
"least_work" the machine's work over its condenser duty.
"""

from __future__ import annotations

import pytest

from OpenPinch.application.workflows.heat_pump_retrofit import retrofit_objective
from OpenPinch.contracts.synthesis.retrofit import HeatExchangerNetworkRetrofitDesign
from OpenPinch.domain.heat_exchanger_network import (
    HeatExchangerNetwork,
    NetworkHeatPump,
)


def _machine(**fields) -> NetworkHeatPump:
    return NetworkHeatPump(
        machine="HP",
        cycle="carnot",
        condenser_duty=500.0,
        evaporator_duty=350.0,
        work=150.0,
        cop=500.0 / 150.0,
        electricity_cost=120_000.0,
        capital_cost=400_000.0,
        annual_capital_cost=40_000.0,
    ).model_copy(update=fields)


def _design(*, utility, savings, capital, machine=None):
    annualised = 0.1 * capital
    return HeatExchangerNetworkRetrofitDesign(
        network=HeatExchangerNetwork(heat_pumps=() if machine is None else (machine,)),
        hot_utility=0.0,
        cold_utility=0.0,
        utility_cost=utility,
        annual_savings=savings,
        capital_cost=capital,
        annualised_capital_cost=annualised,
        net_annual_benefit=savings - annualised,
        payback_years=capital / savings if savings > 0.0 else None,
    )


@pytest.mark.parametrize(
    ("objective", "value"),
    [
        ("payback", 600_000.0 / 200_000.0),
        ("operating_cost", 300_000.0),
        ("least_work", 150.0 / 500.0),
    ],
)
def test_a_heat_pump_retrofit_design_is_scored_on_the_objective(objective, value):
    design = _design(
        utility=300_000.0, savings=200_000.0, capital=600_000.0, machine=_machine()
    )

    assert retrofit_objective(objective, design) == pytest.approx(value)


def _result(*frontier):
    from OpenPinch.contracts.synthesis.retrofit import (
        HeatExchangerNetworkRetrofitResult,
    )

    return HeatExchangerNetworkRetrofitResult(
        frontier=frontier, evaluated_designs=len(frontier), failed_solves=()
    )


def test_a_step_under_payback_keeps_the_design_that_pays_back_soonest():
    # One step: a match at 120,000 $/y net and 2 years' payback, or the heat
    # pump at 140,000 net and 3 years'. Net annual benefit took the pump.
    from OpenPinch.application.workflows.heat_pump_retrofit import joined

    existing = _design(utility=500_000.0, savings=0.0, capital=0.0)
    match = _design(utility=350_000.0, savings=150_000.0, capital=300_000.0)
    pumped = _design(
        utility=300_000.0, savings=200_000.0, capital=600_000.0, machine=_machine()
    )

    result = joined(_result(existing, match), _result(pumped), objective="payback")

    assert result.frontier[1].network == match.network


def test_a_retrofit_ranked_on_operating_cost_keeps_the_plain_searchs_design():
    # The heat pump's design costs 9,222 $/y less to run and loses 77,597 $/y
    # in all, the plain one gains 45,211. The step held the first alone, and
    # the existing network, the better of the two left in net benefit, was
    # selected (user 2026-12-27).
    from OpenPinch.application.workflows.heat_pump_retrofit import joined

    existing = _design(utility=200_000.0, savings=0.0, capital=0.0)
    match = _design(utility=112_990.0, savings=87_010.0, capital=417_990.0)
    pumped = _design(
        utility=103_768.0, savings=96_232.0, capital=1_738_290.0, machine=_machine()
    )

    result = joined(
        _result(existing, match), _result(pumped), objective="operating_cost"
    )

    assert [design.utility_cost for design in result.frontier] == [
        200_000.0,
        103_768.0,
        112_990.0,
    ]


def test_a_retrofit_ranked_on_operating_cost_selects_the_cheapest_to_run():
    # The rule that keeps each step's design selects among them too. A larger
    # heat pump costs less per kW of its duty and more to run.
    from OpenPinch.application.workflows.heat_pump_retrofit import joined

    existing = _design(utility=500_000.0, savings=0.0, capital=0.0)
    small = _design(
        utility=241_986.0,
        savings=258_014.0,
        capital=3_000_000.0,
        machine=_machine(condenser_duty=300.0),
    )
    large = _design(
        utility=261_250.0,
        savings=238_750.0,
        capital=1_000_000.0,
        machine=_machine(condenser_duty=750.0),
    )

    result = joined(
        _result(existing), _result(large), _result(small), objective="operating_cost"
    )

    assert result.selected.utility_cost == 241_986.0


def test_a_retrofits_table_counts_the_steps_of_each_design():
    # The first step holds two designs, the heat pump's and the plain
    # search's; the second, the plain search's alone.
    from OpenPinch.application.workflows.heat_pump_retrofit import joined

    existing = _design(utility=500_000.0, savings=0.0, capital=0.0)
    match = _design(utility=350_000.0, savings=150_000.0, capital=100_000.0)
    second = _design(utility=340_000.0, savings=160_000.0, capital=150_000.0)
    pumped = _design(
        utility=300_000.0, savings=200_000.0, capital=900_000.0, machine=_machine()
    )

    result = joined(
        _result(existing, match, second), _result(pumped), objective="least_work"
    )

    assert list(result.frame()["steps"]) == [0, 1, 1, 2]


def test_a_design_is_not_dominated_by_another_of_its_own_step():
    # The plain search's design gains less a year than the heat pump's of the
    # same step, not than one from an earlier step.
    from OpenPinch.application.workflows.heat_pump_retrofit import joined

    existing = _design(utility=500_000.0, savings=0.0, capital=0.0)
    match = _design(utility=350_000.0, savings=150_000.0, capital=400_000.0)
    pumped = _design(
        utility=300_000.0, savings=200_000.0, capital=500_000.0, machine=_machine()
    )

    result = joined(
        _result(existing, match), _result(pumped), objective="operating_cost"
    )

    assert [design.dominated for design in result.frontier] == [False, False, False]


def test_a_step_under_least_work_keeps_the_heat_pump_that_saves():
    # A design without a heat pump has no work per kW; a heat pump design
    # that costs less to run than it competes on its own (row 3's rule,
    # asked 2026-12-15). The match's net annual benefit is the better.
    from OpenPinch.application.workflows.heat_pump_retrofit import joined

    existing = _design(utility=500_000.0, savings=0.0, capital=0.0)
    match = _design(utility=350_000.0, savings=150_000.0, capital=100_000.0)
    pumped = _design(
        utility=300_000.0, savings=200_000.0, capital=900_000.0, machine=_machine()
    )

    result = joined(_result(existing, match), _result(pumped), objective="least_work")

    assert result.frontier[1].network == pumped.network


def test_of_two_retrofits_with_one_score_the_better_net_benefit_is_kept():
    # Two sizes at one lift do the same work per kW of heat but for the last
    # digits of their solves; the size tried first was kept.
    from OpenPinch.application.workflows.heat_pump_retrofit import joined

    existing = _design(utility=900_000.0, savings=0.0, capital=0.0)
    half = _design(
        utility=600_000.0,
        savings=300_000.0,
        capital=900_000.0,
        machine=_machine(condenser_duty=250.0, work=75.0),
    )
    full = _design(
        utility=500_000.0,
        savings=400_000.0,
        capital=900_000.0,
        machine=_machine(work=150.0 * (1 + 5e-13)),
    )

    result = joined(
        _result(existing), _result(half), _result(full), objective="least_work"
    )

    assert result.frontier[1].network == full.network


def _retrofit(
    monkeypatch,
    sizes=(1.0, 0.5),
    target_budgets=None,
    estimated=None,
    second_cost=None,
    **held,
):
    """A retrofit at heat pump ``sizes``, 1.0 and 0.5, whose machines cost
    800,000 and 400,000 $, held to ``held`` (its objective and budget): the
    sizes searched and what the join was asked. The budget each size is
    targeted once more within is added to ``target_budgets``, where its machine
    costs ``second_cost`` $ if given; a target puts its machine at
    ``estimated`` $."""
    from contextlib import nullcontext
    from dataclasses import replace
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
    )
    from OpenPinch.application.workflows import heat_pump_retrofit
    from OpenPinch.domain.value import Value
    from tests.application.heat_pump_stream_cases import step_of_no_size

    base = SimpleNamespace(frontier=(SimpleNamespace(network=object()),))
    searched, asked = [], {}
    budgets = [] if target_budgets is None else target_budgets

    def configured(_root, configuration):
        budgets.extend((configuration or {}).values())
        return nullcontext()

    def search(problem, existing, settings, **arguments):
        if "heat_pump" in arguments:
            searched.append(arguments["heat_pump"])
        return base

    def step(*args, load_fraction=None, **kwargs):
        plain = step_of_no_size(load_fraction)
        cost = 800_000.0 * load_fraction
        if budgets and second_cost is not None:
            cost = second_cost
        record = plain.record.model_copy(update={"capital_cost": cost})
        return replace(plain, record=record), SimpleNamespace(
            hpr_capital_cost=None if estimated is None else Value(estimated, "$")
        )

    case = SimpleNamespace(
        _build_execution_master_zone=lambda: object(),
        to_problem_json=lambda: {"streams": []},
    )
    monkeypatch.setattr(heat_pump_retrofit, "run_retrofit_search", search)
    monkeypatch.setattr(heat_pump_retrofit, "temporary_zone_configuration", configured)
    monkeypatch.setattr(heat_pump_retrofit, "heat_pump_step", step)
    monkeypatch.setattr(heat_pump_retrofit, "heat_pump_case", lambda *a, **k: case)
    monkeypatch.setattr(heat_pump_retrofit, "snapshot_problem", lambda p: p)
    monkeypatch.setattr(
        heat_pump_retrofit,
        "joined",
        lambda first, *rest, **kwargs: asked.update(kwargs),
    )
    heat_pump_retrofit.retrofit_with_heat_pump(
        SimpleNamespace(period_ids={"0": 0}, _require_prepared_root_zone=object),
        object(),
        RetrofitSettings(heat_pump_cycle="carnot"),
        sizes=sizes,
        **held,
    )
    return searched, asked


def test_a_heat_pump_size_over_the_capital_budget_is_not_searched(monkeypatch):
    with pytest.warns(UserWarning, match=r"800,000.*500,000"):
        searched, _asked = _retrofit(monkeypatch, capital_budget=500_000.0)

    assert [step.record.load_fraction for step in searched] == [0.5]


def test_a_size_over_the_budget_is_targeted_once_more_within_a_lower_one(monkeypatch):
    # The target spends the budget by its own estimate of the exchangers, and
    # the machine comes out 25 % dearer: the target's budget is lowered by that
    # share, and by the 2 % a free heat pump over its budget aims below it.
    budgets = []

    with pytest.warns(UserWarning, match="over the capital budget.*may fit"):
        _retrofit(
            monkeypatch,
            sizes=(1.0,),
            target_budgets=budgets,
            capital_budget=640_000.0,
        )

    assert budgets == [pytest.approx(0.98 * 640_000.0 / 1.25)]


def test_a_size_whose_second_try_is_kept_is_not_said_to_be_left_out(
    monkeypatch, recwarn
):
    # The machine of 800,000 $ is over the budget, and the same size targeted
    # within a lower one is searched: a warning that the size was left out misled
    # (recheck of S5, 2026-12-31).
    searched, _asked = _retrofit(
        monkeypatch, sizes=(1.0,), second_cost=600_000.0, capital_budget=640_000.0
    )

    assert [step.record.capital_cost for step in searched] == [600_000.0]
    assert [str(warned.message) for warned in recwarn] == []


def test_a_target_that_spent_less_than_the_budget_is_held_below_what_it_spent(
    monkeypatch,
):
    # A budget between what the target puts its machine at and what the
    # retrofit does would not bind on the target at 98 % of its share.
    budgets = []

    with pytest.warns(UserWarning, match="over the capital budget"):
        _retrofit(
            monkeypatch,
            sizes=(1.0,),
            target_budgets=budgets,
            estimated=500_000.0,
            capital_budget=640_000.0,
        )

    assert budgets == [pytest.approx(0.98 * 500_000.0 / 1.25)]


def test_a_retrofits_search_holds_the_heat_pump_to_the_capital_budget(monkeypatch):
    # With the new exchangers on its streams, whose cost only the search
    # knows.
    searched, _asked = _retrofit(monkeypatch, capital_budget=900_000.0)

    assert [step.capital_budget for step in searched] == [900_000.0, 900_000.0]


def test_design_retrofit_holds_the_heat_pump_to_the_calls_objective_and_budget(
    monkeypatch,
):
    from OpenPinch.application.workflows import heat_pump_retrofit
    from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
        EXISTING,
        levels_problem,
    )
    from tests.support.retrofit import empty_retrofit_result

    asked = {}

    def retrofit(problem, existing, settings, **arguments):
        # No solve: only what reaches the sweep matters here.
        asked.update(arguments)
        return empty_retrofit_result()

    monkeypatch.setattr(heat_pump_retrofit, "retrofit_with_heat_pump", retrofit)
    levels_problem().design.retrofit(
        EXISTING,
        max_modifications=0,
        heat_pump_cycle="carnot",
        heat_pump_cost=100.0,
        options={"HPR_OBJECTIVE": "payback", "HPR_CAPITAL_BUDGET": 1e5},
    )

    assert (asked["objective"], asked["capital_budget"]) == ("payback", 1e5)


def test_a_retrofit_whose_heat_pumps_are_left_out_is_still_on_the_objective(
    monkeypatch,
):
    with pytest.warns(UserWarning, match="over the capital budget"):
        searched, asked = _retrofit(
            monkeypatch, objective="operating_cost", capital_budget=1.0
        )

    assert not searched
    assert asked == {"objective": "operating_cost"}


def test_a_retrofit_joins_its_searches_on_the_objective_it_is_asked(monkeypatch):
    _searched, asked = _retrofit(monkeypatch, objective="payback")

    assert asked == {"objective": "payback"}
