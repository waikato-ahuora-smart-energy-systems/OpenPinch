"""A standalone thermal derivative or evolution is never dearer than its seed.

The thermal derivative minimises hot utility, not total annual cost, so on
its own it can return a network dearer than the one it started from: 9 %
on the reviewer's four-stream case (review finding 29). Decided 2026-11-28:
it keeps that objective, its role before network evolution, but ranks its
seeds alongside its own networks.
"""

from __future__ import annotations

import pytest

import OpenPinch.analysis.heat_exchanger_networks.targeting.network_evolution_method as evm
import OpenPinch.analysis.heat_exchanger_networks.targeting.thermal_derivative_method as tdm
from OpenPinch.analysis.heat_exchanger_networks.costing import network_costs
from OpenPinch.analysis.heat_exchanger_networks.errors import WorkflowContractError
from OpenPinch.analysis.heat_exchanger_networks.execution.fake_executor import (
    FakeSynthesisExecutor,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from tests.analysis.heat_exchanger_networks.test_full_sequence import (
    _small_problem,
    _use_fake_default_executor,
)


def test_a_standalone_thermal_derivative_is_never_dearer_than_its_seed(monkeypatch):
    # The seed is ranked at the call's costing (row 10.2, review finding 41),
    # so "its seed" is the seed priced there: the fake executor records
    # 1,530 $/y on it, which the network costing law puts at 43,938 for its
    # areas and duties, against the derivative network's 1,606.5.
    _use_fake_default_executor(monkeypatch)
    problem = _small_problem()
    seed = problem.design.pinch_design().selected_network
    priced_seed = network_costs(
        seed,
        problem_to_solver_arrays(problem, 10.0),
        problem.master_zone.config.costing,
    )

    view = problem.design.thermal_derivative((seed,))

    assert view.selected_network.total_annual_cost <= priced_seed.total_annual_cost


def test_the_cheapest_of_several_seeds_wins_on_the_task_run_for_it(monkeypatch):
    # Two pinch design seeds at multipliers 1.0 (1,650) and 0.2 (1,530),
    # each with its own task; the second is the cheapest. Its outcome named
    # a task rebuilt for it alone, numbered as the first seed's and never
    # run (Codex review on #570). The seeds keep the costs the fake executor
    # records: priced again at the call (row 10.2) no fake seed beats a fake
    # derivative network, and this test is about the task a seed names. The
    # fake seeds' duties are not the case's; here they count as designed for it.
    monkeypatch.setattr(tdm, "dearer_than_recorded", lambda *_: True)
    _use_fake_default_executor(monkeypatch)
    monkeypatch.setattr(tdm, "priced_network", lambda network, *_: network)
    problem = _small_problem()
    seeds = tuple(
        problem.design.pinch_design(
            options={"HENS_DT_CONT_MULTIPLIERS": [multiplier]}
        ).selected_network
        for multiplier in (1.0, 0.2)
    )

    view = problem.design.thermal_derivative(seeds)

    assert view.selected_network.total_annual_cost == seeds[1].total_annual_cost
    assert view.selected_network.task_id in view.result.manifest.task_ids


def test_a_seed_that_wins_is_ranked_under_its_own_method(monkeypatch):
    """Review G-HENS-6: a seed returned unchanged was labelled with the
    thermal derivative's method in the ranking, hiding that the seed won."""
    # The fake seed counts as designed for the case, as above.
    monkeypatch.setattr(tdm, "dearer_than_recorded", lambda *_: True)
    _use_fake_default_executor(monkeypatch)
    monkeypatch.setattr(tdm, "priced_network", lambda network, *_: network)
    problem = _small_problem()
    seed = problem.design.pinch_design(
        options={"HENS_DT_CONT_MULTIPLIERS": [0.2]}
    ).selected_network

    view = problem.design.thermal_derivative((seed,))
    top = view.ranking().iloc[0]

    assert view.selected_network.total_annual_cost == seed.total_annual_cost
    assert top["method"] == str(seed.method)


def _at_cost(network, total_annual_cost):
    """``network`` with a utility cost that brings it to this total."""
    return network.model_copy(
        update={
            "utility_cost": total_annual_cost - network.capital_cost,
            "total_annual_cost": total_annual_cost,
        }
    )


def _evolved_at(total_annual_cost):
    """A fake executor whose networks all have this total annual cost."""

    class Executor(FakeSynthesisExecutor):
        def execute(self, tasks, **arguments):
            return tuple(
                outcome.model_copy(
                    update={
                        "network": _at_cost(outcome.network, total_annual_cost),
                        "objective_value": total_annual_cost,
                    }
                )
                for outcome in super().execute(tasks, **arguments)
            )

    return Executor


def test_network_evolution_is_never_dearer_than_its_seed(monkeypatch):
    # Evolution starts from the seed's matches, not from the seed, so it can
    # end dearer: at 210,044 $/y from a design of 115,063 $/y. The fake
    # seed's duties are not the case's; here it counts as designed for it.
    monkeypatch.setattr(tdm, "dearer_than_recorded", lambda *_: True)
    _use_fake_default_executor(monkeypatch)
    monkeypatch.setattr(tdm, "priced_network", lambda network, *_: network)
    problem = _small_problem()
    seed = _at_cost(problem.design.pinch_design().selected_network, 115_063.0)
    monkeypatch.setattr(evm, "LocalSynthesisExecutor", _evolved_at(210_044.0))

    view = problem.design.network_evolution((seed,))

    assert view.selected_network.total_annual_cost == 115_063.0
    assert problem.results.design.network.total_annual_cost == 115_063.0


def test_an_evolution_does_not_return_a_seed_designed_for_other_duties(monkeypatch):
    # The seed carries 1,020 of the first hot stream's 2,800 kW: a network of
    # a smaller case. It gives its matches, and its cost is not ranked.
    _use_fake_default_executor(monkeypatch)
    monkeypatch.setattr(tdm, "priced_network", lambda network, *_: network)
    problem = _small_problem()
    seed = _at_cost(problem.design.pinch_design().selected_network, 115_063.0)
    monkeypatch.setattr(evm, "LocalSynthesisExecutor", _evolved_at(210_044.0))

    with pytest.warns(UserWarning, match=f"{seed.task_id}.* not a design of this"):
        view = problem.design.network_evolution((seed,))

    assert view.selected_network.total_annual_cost == 210_044.0

    # Nor one that names a utility the case has not got.
    exchangers = tuple(
        exchanger.model_copy(update={"source_stream": "Other.Steam"})
        if exchanger.kind.value == "hot_utility"
        else exchanger
        for exchanger in seed.exchangers
    )
    foreign = seed.model_copy(update={"exchangers": exchangers})
    with pytest.warns(UserWarning, match="Other.Steam.* is not a hot utility"):
        view = problem.design.network_evolution((foreign,))
    assert view.selected_network.total_annual_cost == 210_044.0


def test_a_thermal_derivative_does_not_return_a_seed_designed_for_other_duties(
    monkeypatch,
):
    # The seed carries 1,020 of the first hot stream's 2,800 kW, as above.
    _use_fake_default_executor(monkeypatch)
    monkeypatch.setattr(tdm, "priced_network", lambda network, *_: network)
    problem = _small_problem()
    seed = _at_cost(problem.design.pinch_design().selected_network, 115_063.0)
    monkeypatch.setattr(tdm, "LocalSynthesisExecutor", _evolved_at(210_044.0))

    with pytest.warns(UserWarning, match=f"{seed.task_id}.* not a design of this"):
        view = problem.design.thermal_derivative((seed,))

    assert view.selected_network.total_annual_cost == 210_044.0


def test_an_evolution_whose_every_task_failed_does_not_pass_its_seed_off(monkeypatch):
    # With the seed ranked, a step that evolved nothing would look like one
    # that found nothing cheaper.
    _use_fake_default_executor(monkeypatch)
    problem = _small_problem()
    seed = problem.design.pinch_design().selected_network

    class Failing(FakeSynthesisExecutor):
        def execute(self, tasks, **arguments):
            self.failures = {task.task_id for task in tasks}
            return super().execute(tasks, **arguments)

    monkeypatch.setattr(evm, "LocalSynthesisExecutor", Failing)

    with pytest.raises(WorkflowContractError, match="configured fake executor failure"):
        problem.design.network_evolution((seed,))


def test_an_evolution_that_fails_its_checks_does_not_pass_its_seed_off(monkeypatch):
    # The solver succeeded, but the network's costs do not add up: the
    # feasibility check after the solve fails every evolved network.
    _use_fake_default_executor(monkeypatch)
    problem = _small_problem()
    seed = problem.design.pinch_design().selected_network

    class Inconsistent(FakeSynthesisExecutor):
        def execute(self, tasks, **arguments):
            return tuple(
                outcome.model_copy(
                    update={
                        "network": outcome.network.model_copy(
                            update={"total_annual_cost": 210_044.0}
                        )
                    }
                )
                for outcome in super().execute(tasks, **arguments)
            )

    monkeypatch.setattr(evm, "LocalSynthesisExecutor", Inconsistent)

    with pytest.raises(WorkflowContractError, match="post-solve feasibility check"):
        problem.design.network_evolution((seed,))


def test_evolution_ranks_a_site_seed_on_its_site_cost_and_says_so(monkeypatch):
    # The site's utility balance makes the seed cheaper than its own total;
    # its site cost is not priced again, and the call names the step.
    monkeypatch.setattr(tdm, "dearer_than_recorded", lambda *_: True)
    _use_fake_default_executor(monkeypatch)
    problem = _small_problem()
    seed = _at_cost(problem.design.pinch_design().selected_network, 300_000.0)
    site_seed = seed.model_copy(
        update={
            "summary_metrics": {
                **seed.summary_metrics,
                "site_total_annual_cost": 115_063.0,
            }
        }
    )
    monkeypatch.setattr(evm, "LocalSynthesisExecutor", _evolved_at(210_044.0))

    with pytest.warns(UserWarning, match="seeds this network evolution at the site"):
        view = problem.design.network_evolution((site_seed,))

    assert view.selected_network.total_annual_cost == 300_000.0
