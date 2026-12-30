"""The free heat pump on a site: a utility machine freed in site evolution.

W12 rows 12.11 and 12.12. A site design's utility heat pump heats and cools
the site's levels; the user chose on 2026-12-17 that its levels' duties
are free with their temperatures held at the levels, under placed levels
and held level duties too. Since 2026-12-18 ("Yes, evolve once", review
row R10) each point the loop reaches is checked by re-solving the site
network's duties there, priced by the site balance, and the site task is
evolved once, at the point kept.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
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


def test_a_site_machine_that_is_off_in_a_period_keeps_its_streams(monkeypatch):
    """The target holds no point for the period that wants no steam, and the
    loop, which moves the machine in each, stopped on it: the design lost its
    machine with "zip() argument 2 is shorter than argument 1", at 366,788 $/y
    for 287,343 with it fixed (recheck of S5, 2026-12-31)."""
    from OpenPinch.application.workflows import heat_pump_design

    source = recovering_two_level_site().to_problem_json()
    for stream in source["streams"]:
        duty = stream["heat_flow"]["value"]
        in_summer = 0.0 if stream["name"] == "B cold" else duty
        stream["heat_flow"] = {"values": [duty, in_summer], "unit": "kW"}
    source["options"] |= {"PROBLEM_PERIOD_IDS": ["winter", "summer"]}
    run = heat_pump_design_case(
        PinchProblem(source, project_name="two level site"),
        1.0,
        placement="utility",
        load={"fraction": 1.0},
        levels={"condensers": 1, "evaporators": 1},
    )
    view, asked = object(), []

    def loop(run, view, **_arguments):
        # The loop is not to be entered: it would stop on such a machine.
        asked.append(run)
        return run, view, None

    monkeypatch.setattr(
        "OpenPinch.application.workflows.heat_pump_free.free_site_heat_pump", loop
    )

    kept = heat_pump_design._freed(run, view, arguments={}, site=True)

    assert asked == []
    assert kept == (run, view)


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

    def loop(
        start, incumbent, *, evaluate, solve_free, solve_fixed, settings, **kwargs
    ):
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
        start, heat_pump_free.evaluated(start), _local_model(start), 0.0, 0.5
    )

    prices = {
        utility["name"]: utility["price"]["value"]
        for utility in asked["problem"].to_problem_json()["utilities"]
    }
    assert prices["MPS"] == pytest.approx(99.0)


def _local_model(point):
    # The loop's one model since the user's 2026-12-18 one way to move.
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    return local_levels_model(point)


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
        start, heat_pump_free.evaluated(start), _local_model(start), 0.0, 0.5
    )

    processes = asked["site_processes"]
    assert set(processes) == {"A", "B", "HP condenser", "HP evaporator"}
    assert processes["HP condenser"] == {} and processes["HP evaporator"] == {}
    assert processes["B"]["Hot Utility.MPS"] == pytest.approx([800.0])


def test_a_site_point_is_checked_by_its_site_duties_at_its_site_cost(monkeypatch):
    # User 2026-12-18 ("Yes, evolve once"): the check re-solves the site
    # network's duties at the point, each process's levels re-targeted
    # there, and the point costs the site's total with the machine's
    # annual cost.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    run = _site_run()
    topology = _site_network(1000.0)
    given = _stub_site_loop(monkeypatch, topology)
    asked = {}

    def duties(problem, network, **kwargs):
        asked.update(kwargs, network=network)
        return _site_network(900.0)

    monkeypatch.setattr(heat_pump_free, "site_duty_network", duties)
    heat_pump_free.free_site_heat_pump(run, SimpleNamespace(result=None), arguments={})
    start = given["start"]

    checked = given["solve_fixed"](start, heat_pump_free.evaluated(start))

    assert asked["network"] is topology
    assert asked["site_processes"]["B"]["Hot Utility.MPS"] == pytest.approx([800.0])
    moved_run, _network = checked.network
    assert checked.cost == pytest.approx(900.0 + moved_run.record.annual_cost)


def test_a_site_point_over_the_budget_with_its_machines_exchangers_is_refused(
    monkeypatch,
):
    # The machine alone is within the budget; an exchanger on its condenser's
    # level in the re-solved network takes it past.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    run = _site_run()
    given = _stub_site_loop(monkeypatch, _site_network(1000.0))
    solved = _site_network(900.0)
    solved.exchangers.append(
        SimpleNamespace(
            source_stream="HP condenser.HP_H1",
            sink_stream="B.C",
            area=1e4,
        )
    )
    monkeypatch.setattr(heat_pump_free, "site_duty_network", lambda *a, **k: solved)
    heat_pump_free.free_site_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={},
        capital_budget=1.5 * run.record.capital_cost,
    )
    start = given["start"]

    assert given["solve_fixed"](start, heat_pump_free.evaluated(start)) is None


def test_a_site_check_over_the_budget_sizes_the_next_pass(monkeypatch):
    # The start's network gives the machine no exchangers to pay for; the
    # checked one takes it past the budget, so the next pass may not grow it.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    run = _site_run()
    given = _stub_site_loop(monkeypatch, _site_network(1000.0))
    solved = _site_network(900.0)
    solved.exchangers.append(
        SimpleNamespace(source_stream="HP condenser.HP_H1", sink_stream="B.C", area=1e4)
    )
    monkeypatch.setattr(heat_pump_free, "site_duty_network", lambda *a, **k: solved)
    boxes = []
    monkeypatch.setattr(
        heat_pump_free,
        "free_heat_pump_point",
        lambda *args, condenser, **kwargs: boxes.append(condenser[2]),
    )
    heat_pump_free.free_site_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={},
        capital_budget=1.5 * run.record.capital_cost,
    )
    start = given["start"]

    given["solve_fixed"](start, heat_pump_free.evaluated(start))
    given["solve_free"](
        start, heat_pump_free.evaluated(start), _local_model(start), 0.0, 0.5
    )

    assert boxes[0][1] < 1.0


def test_a_site_run_re_solves_duties_each_pass_and_evolves_once(monkeypatch):
    # User 2026-12-18 ("Yes, evolve once", review row R10): each pass on a
    # site machine is checked by re-solving the moved site network's duties,
    # priced by the site balance; the site is evolved once, at the end,
    # from the point kept.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    run = heat_pump_design_case(
        recovering_two_level_site(),
        1.0,
        placement="utility",
        load={"fraction": 0.5},
        levels={"condensers": 1, "evaporators": 1},
        search=ONE_EVALUATION,
        cost_per_kw=200.0,
    )
    topology = _site_network(1000.0)
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=topology)],
    )

    def grown(problem, network, *, condenser, evaporator, **kwargs):
        # Each pass grows both sides by a tenth, within their boxes.
        return {
            key: ((0.0, min(1.1, box[1])),)
            for key, _shift, box in (condenser, evaporator)
        }

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", grown)
    calls = {"duties": 0, "evolution": 0}

    def duties(problem, network, **kwargs):
        # Each moved point is cheaper than the last by more than its
        # machine costs: every pass kept.
        calls["duties"] += 1
        return _site_network(-1.0e7 * calls["duties"])

    def evolve(self, initial_networks=None, **kwargs):
        calls["evolution"] += 1
        return SimpleNamespace(result=None)

    monkeypatch.setattr(heat_pump_free, "site_duty_network", duties, raising=False)
    monkeypatch.setattr(type(run.case.design), "network_evolution", evolve)

    heat_pump_free.free_site_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_PASSES": 3}},
    )

    assert calls == {"duties": 3, "evolution": 1}


def test_a_site_run_keeps_its_start_when_the_final_evolution_is_dearer(
    monkeypatch,
):
    # Codex review of #823: the one evolution at the point kept starts from
    # the network's seed, not from the duty re-solve that kept the point,
    # so it may cost more than the design the loop started from; then that
    # design is kept.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    run = heat_pump_design_case(
        recovering_two_level_site(),
        1.0,
        placement="utility",
        load={"fraction": 0.5},
        levels={"condensers": 1, "evaporators": 1},
        search=ONE_EVALUATION,
        cost_per_kw=200.0,
    )
    topology, dear = _site_network(1000.0), _site_network(1.0e9)
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [
            SimpleNamespace(network=dear if result == "evolved" else topology)
        ],
    )

    def grown(problem, network, *, condenser, evaporator, **kwargs):
        return {
            key: ((0.0, min(1.1, box[1])),)
            for key, _shift, box in (condenser, evaporator)
        }

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", grown)
    monkeypatch.setattr(
        heat_pump_free,
        "site_duty_network",
        lambda problem, network, **kwargs: _site_network(-1.0e7),
    )
    monkeypatch.setattr(
        type(run.case.design),
        "network_evolution",
        lambda self, initial_networks=None, **kwargs: SimpleNamespace(result="evolved"),
    )
    view = SimpleNamespace(result=None)

    kept = heat_pump_free.free_site_heat_pump(
        run, view, arguments={"options": {"HENS_HEAT_PUMP_PASSES": 1}}
    )

    assert kept == (run, view, None)


def test_a_site_run_keeps_its_start_when_the_final_evolution_is_over_the_budget(
    monkeypatch,
):
    # It is cheaper to run, but the exchangers it puts on the machine's levels
    # take it past HPR_CAPITAL_BUDGET, and the design would leave it out.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    run = heat_pump_design_case(
        recovering_two_level_site(),
        1.0,
        placement="utility",
        load={"fraction": 0.5},
        levels={"condensers": 1, "evaporators": 1},
        search=ONE_EVALUATION,
        cost_per_kw=200.0,
    )
    topology, evolved = _site_network(1000.0), _site_network(-2.0e7)
    evolved.exchangers.append(
        SimpleNamespace(source_stream="HP condenser.HP_H1", sink_stream="B.C", area=1e4)
    )
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [
            SimpleNamespace(network=evolved if result == "evolved" else topology)
        ],
    )
    monkeypatch.setattr(
        heat_pump_free,
        "free_heat_pump_point",
        lambda problem, network, *, condenser, evaporator, **kwargs: {
            key: ((0.0, min(1.1, box[1])),)
            for key, _shift, box in (condenser, evaporator)
        },
    )
    monkeypatch.setattr(
        heat_pump_free,
        "site_duty_network",
        lambda problem, network, **kwargs: _site_network(-1.0e7),
    )
    monkeypatch.setattr(
        type(run.case.design),
        "network_evolution",
        lambda self, initial_networks=None, **kwargs: SimpleNamespace(result="evolved"),
    )
    view = SimpleNamespace(result=None)

    kept = heat_pump_free.free_site_heat_pump(
        run,
        view,
        arguments={"options": {"HENS_HEAT_PUMP_PASSES": 1}},
        capital_budget=2.0 * run.record.capital_cost,
    )

    assert kept == (run, view, None)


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
