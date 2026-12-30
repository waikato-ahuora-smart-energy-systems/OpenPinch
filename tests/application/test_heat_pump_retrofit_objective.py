"""A retrofit with a heat pump picks its designs on HPR_OBJECTIVE.

Adoption row 5 (decision 3 of 2026-12-15): each number of steps keeps the
design best on the objective, the search's moves still made on net annual
benefit (as Q3 keeps a free heat pump's). "auto" and total annual cost keep
the best net annual benefit; "payback" takes a design's own payback, its
capital over its savings against the existing network; "operating_cost" its
utility cost (the machine's electricity included) over the heat pump's
condenser duty; "least_work" the machine's work over that duty.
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
        ("operating_cost", 300_000.0 / 500.0),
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


def _retrofit(monkeypatch, **held):
    """A retrofit at heat pump sizes 1.0 and 0.5, whose machines cost
    800,000 and 400,000 $, held to ``held`` (its objective and budget): the
    sizes searched and what the join was asked."""
    from dataclasses import replace
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
        RetrofitSettings,
    )
    from OpenPinch.application.workflows import heat_pump_retrofit
    from tests.application.heat_pump_stream_cases import step_of_no_size

    base = SimpleNamespace(frontier=(SimpleNamespace(network=object()),))
    searched, asked = [], {}

    def search(problem, existing, settings, **arguments):
        if "heat_pump" in arguments:
            searched.append(arguments["heat_pump"])
        return base

    def step(*args, load_fraction=None, **kwargs):
        plain = step_of_no_size(load_fraction)
        record = plain.record.model_copy(
            update={"capital_cost": 800_000.0 * load_fraction}
        )
        return replace(plain, record=record), object()

    case = SimpleNamespace(
        _build_execution_master_zone=lambda: object(),
        to_problem_json=lambda: {"streams": []},
    )
    monkeypatch.setattr(heat_pump_retrofit, "run_retrofit_search", search)
    monkeypatch.setattr(heat_pump_retrofit, "heat_pump_step", step)
    monkeypatch.setattr(heat_pump_retrofit, "heat_pump_case", lambda *a, **k: case)
    monkeypatch.setattr(heat_pump_retrofit, "snapshot_problem", lambda p: p)
    monkeypatch.setattr(
        heat_pump_retrofit,
        "joined",
        lambda first, *rest, **kwargs: asked.update(kwargs),
    )
    heat_pump_retrofit.retrofit_with_heat_pump(
        SimpleNamespace(period_ids={"0": 0}),
        object(),
        RetrofitSettings(heat_pump_cycle="carnot"),
        sizes=(1.0, 0.5),
        **held,
    )
    return searched, asked


def test_a_heat_pump_size_over_the_capital_budget_is_not_searched(monkeypatch):
    with pytest.warns(UserWarning, match=r"800,000.*500,000"):
        searched, _asked = _retrofit(monkeypatch, capital_budget=500_000.0)

    assert [step.record.load_fraction for step in searched] == [0.5]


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


def test_a_retrofit_joins_its_searches_on_the_objective_it_is_asked(monkeypatch):
    _searched, asked = _retrofit(monkeypatch, objective="payback")

    assert asked == {"objective": "payback"}
