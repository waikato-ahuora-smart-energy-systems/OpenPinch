"""A site design whose evolution fails returns its process networks.

Each process is designed alone before the site evolution refines them as
one problem. When every evolution task failed, the design raised and the
verified process networks were thrown away. They are now joined into one
site network each, costed by the site utility balance of their own
utility use, and returned with a warning.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.errors import WorkflowContractError
from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
    verify_network_feasibility,
    verify_synthesis_result,
)
from OpenPinch.application._problem.accessors import design
from OpenPinch.domain.enums import HeatExchangerKind
from tests.application import test_site_heat_exchanger_network as site
from tests.support.search import GREEDY_EVOLUTION

pytestmark = [
    pytest.mark.synthesis,
    pytest.mark.solver,
    pytest.mark.skipif(not site._solvers_available(), reason="needs highspy and ipopt"),
]


def _failing_evolution(self, seeds, **arguments):
    raise WorkflowContractError(
        "heat exchanger network synthesis produced no successful task "
        "outcomes. Failed task details: network_evolution_method(dt_cont "
        "x1): solver did not return a successful heat exchanger network model"
    )


def _ten_times_dearer(outcome):
    network = outcome.network
    metrics = dict(network.summary_metrics or {})
    if "site_total_annual_cost" in metrics:
        metrics["site_total_annual_cost"] *= 10.0
    return outcome.model_copy(
        update={
            "network": network.model_copy(
                update={
                    "total_annual_cost": 10.0 * network.total_annual_cost,
                    "summary_metrics": metrics,
                }
            ),
            "objective_value": 10.0 * outcome.objective_value,
        }
    )


def test_a_site_design_selects_its_joined_process_networks_over_a_dearer_evolution(
    monkeypatch,
):
    # The joined process networks were returned only when every evolution
    # task failed; an evolution that ended dearer than them won (review
    # finding 51, answer 6: they start as the best networks).
    from OpenPinch.analysis.heat_exchanger_networks.results.selection import (
        select_network,
    )

    evolve = design.DesignAccessor.network_evolution

    def dearer_evolution(self, seeds, **arguments):
        view = evolve(self, seeds, **arguments)
        view.result.ranked_networks = tuple(
            _ten_times_dearer(outcome) for outcome in view.result.ranked_networks
        )
        select_network(view.result)
        return view

    monkeypatch.setattr(design.DesignAccessor, "network_evolution", dearer_evolution)

    view = site._site().design.total_site_heat_exchanger_network(
        width=0, depth=1, options=GREEDY_EVOLUTION
    )

    assert view.selected_network.method == "site_pinch_design"
    # Its run and task are the result's (raised by the review of #596).
    assert verify_synthesis_result(view.result) == ()


def test_a_site_design_whose_evolution_fails_returns_the_joined_process_networks(
    monkeypatch,
):
    monkeypatch.setattr(design.DesignAccessor, "network_evolution", _failing_evolution)

    with pytest.warns(UserWarning, match="site evolution failed"):
        view = site._site().design.total_site_heat_exchanger_network(width=0, depth=1)

    network = view.selected_network
    assert network.method == "site_pinch_design"
    assert verify_network_feasibility(network) == ()
    processes = {
        site._process(
            exchanger.sink_stream
            if exchanger.kind is HeatExchangerKind.HOT_UTILITY
            else exchanger.source_stream
        )
        for exchanger in network.exchangers
    }
    assert processes == {"Heating", "Cooling"}
    balance = network.source_metadata["site_utility_balance"]
    for row in balance.balances:
        inflow = row.generation + row.letdown_in + row.imported
        outflow = row.use + row.letdown_out + row.dump
        assert inflow == pytest.approx(outflow, abs=1e-6)
    assert network.total_annual_cost == pytest.approx(
        network.capital_cost + balance.operating_cost
    )
    assert network.summary_metrics["site_total_annual_cost"] == pytest.approx(
        network.total_annual_cost
    )


def test_the_joined_networks_record_names_the_cooler_of_the_call(monkeypatch):
    # At 0 degC outside the river, at 3, is a way out for heat; at 15 it is not.
    monkeypatch.setattr(design.DesignAccessor, "network_evolution", _failing_evolution)
    option = {"ENV_TEMPERATURE": 0.0}
    case = site._site().to_problem_json()
    case["utilities"].append(site._utility("River", "Cold", 3.0, 7.0, 1.0))
    called, stored = PinchProblem(case), PinchProblem(case)
    stored.update_options(option)

    sinks = []
    for problem, options in ((called, option), (stored, None)):
        with pytest.warns(UserWarning, match="site evolution failed"):
            view = problem.design.total_site_heat_exchanger_network(
                width=0, depth=1, options=options
            )
        settings = view.result.provenance.effective_settings
        sinks.append(settings.get("AMBIENT_SINK"))

    assert sinks[0] == sinks[1]


def test_a_joined_network_the_site_balance_cannot_close_is_left_out(monkeypatch):
    # A joined network beyond a level's import capacity raises when it is
    # priced; ranked beside a successful evolution, it aborted the design
    # (raised by the review of #596).
    from OpenPinch.analysis.heat_exchanger_networks.site import levels

    def unbalanced(network, system):
        raise ValueError("period 0 cannot be balanced")

    monkeypatch.setattr(levels, "priced_by_site_balance", unbalanced)

    view = site._site().design.total_site_heat_exchanger_network(
        width=0, depth=1, options=GREEDY_EVOLUTION
    )

    assert view.selected_network.method != "site_pinch_design"
