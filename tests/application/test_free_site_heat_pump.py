"""The free heat pump on a site: a utility machine freed in site evolution.

W12 rows 12.11 and 12.12. A site design's utility heat pump heats and cools
the site's levels; the user chose on 2026-12-17 that its levels' duties
are free with their temperatures held at the levels, under placed levels
and held level duties too, and that each point the loop reaches is
checked by the site task at that point, priced by the site balance.
"""

from __future__ import annotations

import pytest

from OpenPinch.application.workflows.heat_pump_design import heat_pump_design_case
from tests.analysis.heat_pumps.two_level_site import recovering_two_level_site

ONE_EVALUATION = {"restarts": 0, "evaluations": 1}

pytestmark = pytest.mark.carnot_lift_unlimited


def _site_run():
    return heat_pump_design_case(
        recovering_two_level_site(),
        1.0,
        placement="utility",
        load={"fraction": 1.0},
        levels={"condensers": 1, "evaporators": 1},
        search=ONE_EVALUATION,
        cost_per_kw=200.0,
    )


def test_a_site_design_frees_its_utility_machine(monkeypatch):
    from OpenPinch.application.workflows import heat_pump_design

    run, view = _site_run(), object()
    freed = (object(), object())
    monkeypatch.setattr(
        "OpenPinch.application.workflows.heat_pump_free.free_site_heat_pump",
        lambda run, view, *, arguments, capital_budget=None: (*freed, None),
    )

    assert heat_pump_design._freed(run, view, arguments={}, site=True) == freed


def _stub_site_loop(monkeypatch, topology):
    """Stub the view's ranking with ``topology`` and the outer loop with
    one that records what it was given and keeps nothing."""
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    given = {}
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=topology)],
    )

    def loop(start, incumbent, *, evaluate, solve_free, solve_fixed, settings):
        given.update(
            start=start,
            incumbent=incumbent,
            solve_free=solve_free,
            solve_fixed=solve_fixed,
            settings=settings,
        )
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", loop)
    return given


def _site_network(cost: float = 1000.0):
    from types import SimpleNamespace

    return SimpleNamespace(
        exchangers=[],
        stage_count=1,
        total_annual_cost=cost + 1.0,
        summary_metrics={"site_total_annual_cost": cost},
        source_metadata={},
    )


def test_a_site_machine_moves_its_duties_with_its_temperatures_held(monkeypatch):
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    run = _site_run()
    given = _stub_site_loop(monkeypatch, _site_network())

    kept = heat_pump_free.free_site_heat_pump(
        run, SimpleNamespace(result=None), arguments={}
    )

    assert kept[2] is None
    assert given["settings"].temperature_range == 0.0


def test_a_site_machine_frees_each_level_when_asked(monkeypatch):
    # Its streams are placed on the utility system, one per level.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    run = _site_run()
    given = _stub_site_loop(monkeypatch, _site_network())

    heat_pump_free.free_site_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_LEVELS": "each"}},
    )

    assert given["settings"].levels == "each"


def test_a_site_machine_is_freed_on_the_case_its_network_was_designed_on(
    monkeypatch,
):
    # With placed levels (HENS_SITE_LEVELS "placed") the network names the
    # placed case's utilities, which the view keeps as its designed case.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    run = _site_run()
    source = run.case.to_problem_json()
    for utility in source["utilities"]:
        if utility["name"] == "MPS":
            utility["price"] = {"value": 99.0, "unit": "$/MWh"}
    placed = type(run.case)(source, project_name=run.case.project_name)
    given = _stub_site_loop(monkeypatch, _site_network())
    asked = {}

    def point(problem, network, **kwargs):
        asked["problem"] = problem
        return None

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", point)
    heat_pump_free.free_site_heat_pump(
        run, SimpleNamespace(result=None, designed_case=placed), arguments={}
    )
    start = given["start"]

    given["solve_free"](
        start, heat_pump_free.evaluated(start), _local_model(), 0.0, 0.5
    )

    prices = {
        utility["name"]: utility["price"]["value"]
        for utility in asked["problem"].to_problem_json()["utilities"]
    }
    assert prices["MPS"] == pytest.approx(99.0)


def _local_model():
    from OpenPinch.analysis.heat_pumps.local_model import LocalHeatPumpModel

    return LocalHeatPumpModel(
        condensing_temperature=160.0,
        evaporating_temperature=95.0,
        work_per_heat=0.3,
        d_condensing=0.002,
        d_evaporating=-0.002,
    )


def test_a_site_machine_is_freed_on_its_sites_process_levels(monkeypatch):
    # Each process holds its levels as the site task does; the machine's
    # own zones hold none, so its duties are free whatever the site holds
    # (user 2026-12-17: free under placed levels and held holds too).
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    run = _site_run()
    given = _stub_site_loop(monkeypatch, _site_network())
    asked = {}

    def point(problem, network, **kwargs):
        asked.update(kwargs)
        return None

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", point)
    heat_pump_free.free_site_heat_pump(run, SimpleNamespace(result=None), arguments={})
    start = given["start"]

    given["solve_free"](
        start, heat_pump_free.evaluated(start), _local_model(), 0.0, 0.5
    )

    processes = asked["site_processes"]
    assert set(processes) == {"A", "B", "HP condenser", "HP evaporator"}
    assert processes["HP condenser"] == {} and processes["HP evaporator"] == {}
    assert processes["B"]["Hot Utility.MPS"] == pytest.approx([800.0])


def test_a_site_point_is_checked_by_its_site_task_at_its_site_cost(monkeypatch):
    # User 2026-12-17: the check evolves the site task from the network's
    # seed at the point (each process's levels re-targeted there), and the
    # point costs the site's total with the machine's annual cost.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    run = _site_run()
    given = _stub_site_loop(monkeypatch, _site_network(1000.0))
    seeds = []

    def evolve(self, initial_networks=None, **kwargs):
        seeds.extend(initial_networks)
        return SimpleNamespace(result=None)

    monkeypatch.setattr(type(run.case.design), "network_evolution", evolve)
    heat_pump_free.free_site_heat_pump(run, SimpleNamespace(result=None), arguments={})
    start = given["start"]

    checked = given["solve_fixed"](start, heat_pump_free.evaluated(start))

    assert len(seeds) == 1
    assert "site_processes" in seeds[0].source_metadata
    moved_run, _view = checked.network
    assert checked.cost == pytest.approx(1000.0 + moved_run.record.annual_cost)


def test_a_site_design_with_a_heat_pump_ranks_its_freed_machine(monkeypatch):
    from OpenPinch.application.workflows import heat_pump_design

    problem = recovering_two_level_site()
    freed, ranked = ("freed run", "freed view"), {}

    monkeypatch.setattr(
        type(problem.design),
        "total_site_heat_exchanger_network",
        lambda self, **kwargs: "site view",
    )
    monkeypatch.setattr(
        heat_pump_design,
        "_freed",
        lambda run, view, *, arguments, capital_budget=None, site=False: (
            freed if site else (run, view)
        ),
    )

    def view(problem, plain, runs, **kwargs):
        ranked["runs"] = list(runs)

    monkeypatch.setattr(heat_pump_design, "heat_pump_design_view", view)

    heat_pump_design.design_with_heat_pump(
        problem,
        {
            "cycle": "carnot",
            "load": {"fraction": 1.0},
            "levels": {"condensers": 1, "evaporators": 1},
            "search": ONE_EVALUATION,
        },
        cost_per_kw=200.0,
        multipliers=[1.0],
        arguments={},
        placement="utility",
    )

    assert ranked["runs"] == [freed]
