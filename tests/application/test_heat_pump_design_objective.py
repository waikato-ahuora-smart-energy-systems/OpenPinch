"""A design's heat pump networks are ranked on HPR_OBJECTIVE.

Decision 3 of 2026-12-15 and Q2 of the adoption work plan: total annual
cost ranks on the network's total annual cost; "operating_cost" on the
network's operating cost a year (user 2026-12-27); "least_work" on the heat
pump's work over its duty; "payback" on its installed capital over the
network's annual saving against the network without a heat pump.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.application.workflows.heat_pump_design import network_objective
from OpenPinch.domain.heat_exchanger_network import (
    HeatExchangerNetwork,
    NetworkHeatPump,
)


def _record(**fields) -> NetworkHeatPump:
    return NetworkHeatPump(
        machine="HP",
        cycle="vapour_compression",
        condenser_duty=500.0,
        evaporator_duty=350.0,
        work=150.0,
        cop=500.0 / 150.0,
        electricity_cost=120_000.0,
        capital_cost=400_000.0,
        annual_capital_cost=40_000.0,
    ).model_copy(update=fields)


def test_payback_is_the_machines_capital_over_the_networks_saving():
    # The network runs at 300,000 $/y against 400,000 without a heat pump:
    # 400,000 $ of machine pays back in 4 years.
    network = HeatExchangerNetwork(utility_cost=300_000.0, total_annual_cost=500_000.0)

    value = network_objective(
        "payback", network, _record(), baseline_operating=400_000.0
    )

    assert value == pytest.approx(4.0)


@pytest.mark.parametrize("refrigeration", [False, True])
def test_operating_cost_is_the_networks_a_year(refrigeration):
    network = HeatExchangerNetwork(utility_cost=300_000.0, total_annual_cost=500_000.0)

    value = network_objective(
        "operating_cost",
        network,
        _record(),
        baseline_operating=400_000.0,
        refrigeration=refrigeration,
    )

    assert value == pytest.approx(300_000.0)


def test_least_work_is_the_heat_pumps_work_over_its_duty():
    network = HeatExchangerNetwork(utility_cost=300_000.0, total_annual_cost=500_000.0)

    value = network_objective(
        "least_work", network, _record(), baseline_operating=400_000.0
    )

    assert value == pytest.approx(150.0 / 500.0)


def test_heat_pump_networks_rank_on_their_objective_ahead_of_plain_ones():
    # Under "payback" a heat pump network ranks on its payback, a site
    # network's site cost notwithstanding; the networks without a heat pump
    # rank after every heat pump network that saves (row 3, asked
    # 2026-12-15), among themselves on their cost.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.reporting.ranking import (
        outcome_ranking_key,
    )

    def outcome(task_id, **metrics):
        network = HeatExchangerNetwork(
            total_annual_cost=metrics.pop("cost"), summary_metrics=metrics
        )
        return SimpleNamespace(
            network=network,
            objective_value=network.total_annual_cost,
            task=SimpleNamespace(task_id=task_id),
        )

    outcomes = [
        outcome("plain-dear", cost=200_000.0, ranked_after_heat_pumps=True),
        outcome("plain-cheap", cost=100_000.0, ranked_after_heat_pumps=True),
        outcome(
            "pump-slow",
            cost=300_000.0,
            heat_pump_objective=6.0,
            site_total_annual_cost=250_000.0,
        ),
        outcome("pump-fast", cost=500_000.0, heat_pump_objective=4.0),
    ]

    ranked = sorted(outcomes, key=outcome_ranking_key)

    assert [o.task.task_id for o in ranked] == [
        "pump-fast",
        "pump-slow",
        "plain-cheap",
        "plain-dear",
    ]


# 1 $/m2 of exchanger, installed.
A_DOLLAR_A_M2 = SimpleNamespace(hx_unit_cost=0.0, hx_area_coeff=1.0, hx_area_exp=1.0)


# The view of a design that found no network.
NO_VIEW = SimpleNamespace(result=SimpleNamespace(ranked_networks=(), method=None))


def _exchangers(installed):
    """Two exchangers on the streams of machine HP, of ``installed`` $ in all."""
    return tuple(
        SimpleNamespace(
            source_stream=source,
            sink_stream=sink,
            area=installed / 2.0,
            period_states=(),
        )
        for source, sink in (("P.H1", "P.HP_C1"), ("P.HP_H1", "P.C1"))
    )


def _outcome(task_id, *, utility, total, exchangers=()):
    import dataclasses
    from types import SimpleNamespace

    @dataclasses.dataclass
    class Outcome:
        network: HeatExchangerNetwork
        task: SimpleNamespace
        objective_value: float | None = None
        status: str = "success"

        def model_copy(self, update):
            return dataclasses.replace(self, **update)

    network = HeatExchangerNetwork(
        utility_cost=utility, total_annual_cost=total
    ).model_copy(update={"exchangers": exchangers})
    return Outcome(
        network=network, task=SimpleNamespace(task_id=task_id), objective_value=total
    )


def _ranked_view(
    monkeypatch, objective, runs, plain_total=450_000.0, more_plain=(), **kwargs
):
    """The view of a design without a heat pump (400,000 $/y to run, at a
    total of ``plain_total``, and ``more_plain``'s networks, each a (utility,
    total)) and ``runs``' heat pump networks, each a
    (record, utility, total) before its machine and, where given, the
    installed cost of the exchangers on it, ranked on ``objective``;
    with ranking and selection by the real ranking key."""
    from types import SimpleNamespace

    import OpenPinch.analysis.heat_exchanger_networks.results.selection as selection
    import OpenPinch.application.workflows.heat_pump_design as design
    from OpenPinch.analysis.heat_exchanger_networks.reporting.ranking import (
        outcome_ranking_key,
    )

    def ranked(result, n=None):
        return tuple(sorted(result.ranked_networks, key=outcome_ranking_key))

    def select(result, solution_rank=1):
        result.network = ranked(result)[0].network
        return result

    monkeypatch.setattr(selection, "ranked_networks", ranked)
    monkeypatch.setattr(selection, "select_network", select)
    monkeypatch.setattr(design, "capped_heat_pump_streams", lambda case: set())
    plain = SimpleNamespace(
        result=SimpleNamespace(
            ranked_networks=(
                _outcome("plain", utility=400_000.0, total=plain_total),
                *(
                    _outcome(f"plain-{index}", utility=utility, total=total)
                    for index, (utility, total) in enumerate(more_plain)
                ),
            )
        )
    )
    pairs = [
        (
            SimpleNamespace(case=None, record=record),
            SimpleNamespace(
                result=SimpleNamespace(
                    ranked_networks=(
                        _outcome(
                            f"pump-{index}",
                            utility=utility,
                            total=total,
                            exchangers=_exchangers(*installed) if installed else (),
                        ),
                    )
                )
            ),
        )
        for index, (record, utility, total, *installed) in enumerate(runs)
    ]
    return design.heat_pump_design_view(
        None, plain, pairs, objective=objective, **kwargs
    ).result


def test_a_design_selects_the_heat_pump_network_that_pays_back_soonest(monkeypatch):
    # Each machine draws 120,000 $/y of electricity. The first runs its
    # network at 270,000 $/y for 400,000 $ of machine (3.1 years, 560,000
    # $/y in all); the second at 220,000 for 900,000 $ (5 years, 460,000 in
    # all). Ranked on total annual cost the design took the second.
    cheap = _record(capital_cost=400_000.0, annual_capital_cost=40_000.0)
    dear = _record(capital_cost=900_000.0, annual_capital_cost=90_000.0)

    result = _ranked_view(
        monkeypatch,
        "payback",
        [(cheap, 150_000.0, 400_000.0), (dear, 100_000.0, 250_000.0)],
    )

    assert result.network.heat_pumps == (cheap,)


def test_operating_cost_selects_the_network_that_costs_least_to_run(monkeypatch):
    # 261,250 $/y with 750 kW of heat pump, 241,986 $/y with 300 kW, each
    # machine's 120,000 $/y of electricity in it. Over the machines' duty the
    # first scored better (348 against 807 $/(kW y)) and won, though the plant
    # costs more to run (user 2026-12-27).
    large = _record(condenser_duty=750.0)
    small = _record(condenser_duty=300.0)

    result = _ranked_view(
        monkeypatch,
        "operating_cost",
        [(large, 141_250.0, 400_000.0), (small, 121_986.0, 400_000.0)],
    )

    assert result.network.heat_pumps == (small,)


def test_operating_cost_ranks_the_networks_without_a_heat_pump_on_theirs(monkeypatch):
    # No heat pump network saves: the dearer of the two without one, 10,000
    # $/y more in all, costs 20,000 $/y less to run.
    with pytest.warns(UserWarning, match="do not save"):
        result = _ranked_view(
            monkeypatch,
            "operating_cost",
            [(_record(), 300_000.0, 400_000.0)],
            more_plain=[(380_000.0, 460_000.0)],
        )

    assert result.network.utility_cost == 380_000.0


@pytest.mark.parametrize(
    ("objective", "unit"),
    [("payback", "y"), ("operating_cost", "$/y"), ("least_work", "kW/kW")],
)
def test_a_ranked_heat_pump_network_names_its_objective_and_unit(
    monkeypatch, objective, unit
):
    result = _ranked_view(monkeypatch, objective, [(_record(), 150_000.0, 400_000.0)])

    metrics = result.network.summary_metrics
    assert (
        metrics["heat_pump_objective_name"],
        metrics["heat_pump_objective_unit"],
    ) == (
        objective,
        unit,
    )


def test_a_refrigerators_networks_rank_on_its_evaporator_duty(monkeypatch):
    # 150 kW of work over the refrigerator's 350 kW of evaporator duty.
    result = _ranked_view(
        monkeypatch,
        "least_work",
        [(_record(), 150_000.0, 400_000.0)],
        refrigeration=True,
    )

    assert result.network.summary_metrics["heat_pump_objective"] == pytest.approx(
        150.0 / 350.0
    )


def _view_asked(
    monkeypatch,
    heat_pump,
    config_options=None,
    multipliers=None,
    call_options=None,
    ranked=None,
):
    """The keyword arguments a design with ``heat_pump`` hands its view, on
    a problem whose stored configuration takes ``config_options``, at
    ``multipliers`` (none, so no heat pump network is designed), the call's
    ``options`` ``call_options``; its runs go into the list ``ranked``."""
    from types import SimpleNamespace

    import OpenPinch.application.workflows.heat_pump_design as design
    from OpenPinch.domain.configuration import Configuration
    from OpenPinch.domain.zone import Zone

    asked = {}

    def view(_problem, _plain, runs, **kwargs):
        asked.update(kwargs)
        if ranked is not None:
            ranked.extend(runs)

    monkeypatch.setattr(design, "_require_heat_pump_stream_support", lambda p: None)
    monkeypatch.setattr(design, "heat_pump_design_view", view)
    root = Zone(name="P", config=Configuration(options=config_options or {}))
    problem = SimpleNamespace(
        design=SimpleNamespace(heat_exchanger_network=lambda **_kwargs: None),
        _require_prepared_root_zone=lambda: root,
        period_ids={"a": 0, "b": 1, "c": 2},
    )
    design.design_with_heat_pump(
        problem,
        heat_pump,
        cost_per_kw=200.0,
        multipliers=multipliers or [],
        arguments={"options": call_options},
    )
    return asked


def test_a_design_ranks_on_the_objective_and_budget_its_heat_pump_asks(monkeypatch):
    asked = _view_asked(
        monkeypatch,
        {
            "duty": "refrigeration",
            "options": {"HPR_OBJECTIVE": "payback", "HPR_CAPITAL_BUDGET": 1e5},
        },
    )

    assert (asked["objective"], asked["capital_budget"], asked["refrigeration"]) == (
        "payback",
        1e5,
        True,
    )


def test_a_design_ranks_on_the_objective_and_budget_its_call_asks(monkeypatch):
    # HPR_* keys in the design call's options were ignored without a word.
    asked = _view_asked(
        monkeypatch,
        "carnot",
        call_options={"HPR_OBJECTIVE": "payback", "HPR_CAPITAL_BUDGET": 1e5},
    )

    assert (asked["objective"], asked["capital_budget"]) == ("payback", 1e5)


def test_a_design_prices_the_exchangers_of_its_heat_pumps_at_its_own_costing(
    monkeypatch,
):
    # The networks' costing: the call's settings, not those of the machine.
    asked = _view_asked(
        monkeypatch,
        {"options": {"COSTING_SERVICE_LIFE": 5}},
        call_options={"COSTING_SERVICE_LIFE": 10},
    )

    assert asked["costing"].service_life == 10


def test_a_design_frees_each_heat_pump_within_the_budget_it_asks(monkeypatch):
    # The free heat pump grows the machine no further than HPR_CAPITAL_BUDGET
    # (adoption row 4): the design hands it the budget its heat pump asks.
    import OpenPinch.application.workflows.heat_pump_design as design

    budgets = []

    def freed(run, view, *, arguments, capital_budget=None):
        budgets.append(capital_budget)
        return run, view

    monkeypatch.setattr(design, "heat_pump_design_case", lambda *a, **k: object())
    monkeypatch.setattr(design, "_design_or_trimmed", lambda d, run, *_: (run, NO_VIEW))
    # The stub run has no case to collect failed fits on (W12 row 12.0).
    monkeypatch.setattr(design, "_fixed_because", lambda run, arguments: "")
    monkeypatch.setattr(design, "_freed", freed)
    monkeypatch.setattr(design, "_scaled", lambda problem, multiplier: problem)
    monkeypatch.setattr(design, "_load_fractions", lambda *a, **k: [0.5])
    _view_asked(
        monkeypatch,
        {"options": {"HPR_CAPITAL_BUDGET": 2e5}},
        multipliers=[1.0],
    )

    assert budgets == [2e5]


def _run_asked_for(loads: dict[str, float], **machine):
    """A run whose target was asked for ``loads`` (kW) in its periods and whose
    record has the fields of ``machine``."""
    details = SimpleNamespace(
        asked_loads=list(loads.values()), period_outputs=dict.fromkeys(loads)
    )
    return SimpleNamespace(
        record=_record(asked_load=max(loads.values()), **machine),
        target=SimpleNamespace(hpr_details=details),
    )


def test_a_heat_pump_over_the_budget_is_designed_once_more_at_a_smaller_load(
    monkeypatch,
):
    # The machine freed at 500 of 625 kW, 0.8 of the load, costs 400,000 $,
    # exchangers and all: at half of that load it may fit a budget of 200,000. It
    # is over again there, and is not tried a third time.
    import OpenPinch.analysis.heat_exchanger_networks.results.selection as selection
    import OpenPinch.application.workflows.heat_pump_design as design

    loads = []

    def case(*_args, load=None, **_kwargs):
        loads.append(load)
        return _run_asked_for(
            {"a": 625.0},
            capital_cost=100_000.0,
            load_fraction=0.8,
            streams=tuple(
                {"zone": "Site/P", "name": name} for name in ("HP_H1", "HP_C1")
            ),
        )

    def designed(_design, run, **_kwargs):
        network = _outcome(
            "HP", utility=0.0, total=0.0, exchangers=_exchangers(300_000.0)
        )
        return [(run, SimpleNamespace(result=(network,)))]

    monkeypatch.setattr(selection, "ranked_networks", lambda result: result)
    monkeypatch.setattr(design, "heat_pump_design_case", case)
    monkeypatch.setattr(design, "_designed", designed)
    monkeypatch.setattr(design, "_scaled", lambda problem, multiplier: problem)
    monkeypatch.setattr(design, "_load_fractions", lambda *a, **k: [1.0])
    prices = {
        "COSTING_HX_UNIT_COST": 0.0,
        "COSTING_HX_AREA_COEFF": 1.0,
        "COSTING_HX_AREA_EXP": 1.0,
    }
    _view_asked(
        monkeypatch,
        {"options": {"HPR_CAPITAL_BUDGET": 2e5}},
        multipliers=[1.0],
        call_options=prices,
    )

    assert loads == [{"fraction": 1.0}, {"fraction": pytest.approx(0.4)}]


@pytest.mark.parametrize(
    ("asked", "smaller"),
    [
        ({"duty": 700.0}, {"duty": pytest.approx(280.0)}),
        (
            {"period_loads": {"a": 700.0, "b": {"value": 0.04, "unit": "MW"}}},
            {
                "period_loads": {
                    "a": pytest.approx(280.0),
                    "b": {"value": pytest.approx(0.016), "unit": "MW"},
                }
            },
        ),
    ],
)
def test_a_smaller_load_is_given_in_the_form_the_load_was(monkeypatch, asked, smaller):
    # A machine asked for 700 kW and freed to 560 costs 200,000 $: half of that,
    # 280 kW, may fit a budget of 100,000. A second try at a fraction of the
    # whole load ran the machine at 230 kW in a period asked for 40 (recheck
    # of S5, 2026-12-31).
    import OpenPinch.analysis.heat_exchanger_networks.results.selection as selection
    import OpenPinch.application.workflows.heat_pump_design as design

    loads = []
    run = _run_asked_for(
        {"a": 700.0, "b": 40.0},
        capital_cost=200_000.0,
        condenser_duty=560.0,
        load_fraction=0.7,
    )
    view = SimpleNamespace(result=(_outcome("HP", utility=0.0, total=0.0),))
    monkeypatch.setattr(selection, "ranked_networks", lambda result: result)
    monkeypatch.setattr(
        design,
        "heat_pump_design_case",
        lambda *_a, load, **_k: loads.append(load) or run,
    )
    monkeypatch.setattr(design, "_designed", lambda *_a, **_k: [(run, view)])

    _view_asked(
        monkeypatch,
        {"load": asked, "options": {"HPR_CAPITAL_BUDGET": 1e5}},
        multipliers=[1.0],
    )

    assert loads == [asked, smaller]


@pytest.mark.parametrize(
    ("given", "smaller"),
    [
        ({"duty": 1000.0}, {"duty": pytest.approx(250.0)}),
        (
            {"duty": {"value": 1.0, "unit": "MW"}},
            {"duty": {"value": pytest.approx(0.25), "unit": "MW"}},
        ),
        (
            {"period_loads": {"a": 2000.0, "b": 40.0, "c": 30.0}},
            {
                "period_loads": {
                    "a": pytest.approx(250.0),
                    "b": pytest.approx(20.0),
                    "c": 0.0,
                }
            },
        ),
        (
            {"period_loads": {"0": 2000.0, "1": 40.0, "2": 30.0}},
            {
                "period_loads": {
                    "0": pytest.approx(250.0),
                    "1": pytest.approx(20.0),
                    "2": 0.0,
                }
            },
        ),
    ],
)
def test_a_load_beyond_what_the_plant_takes_is_made_smaller_from_that(
    monkeypatch, given, smaller
):
    # The plant takes 500 kW in a, 40 in b and nothing in c, whatever more is
    # asked, and the machine that serves it costs twice the budget. Half of the
    # 1,000 kW given was that machine again: 72,138 $/y for 50,637 (recheck of
    # S5, 2026-12-31).
    import OpenPinch.analysis.heat_exchanger_networks.results.selection as selection
    import OpenPinch.application.workflows.heat_pump_design as design

    loads = []
    run = _run_asked_for({"a": 500.0, "b": 40.0}, capital_cost=200_000.0)
    view = SimpleNamespace(result=(_outcome("HP", utility=0.0, total=0.0),))
    monkeypatch.setattr(selection, "ranked_networks", lambda result: result)
    monkeypatch.setattr(
        design,
        "heat_pump_design_case",
        lambda *_a, load, **_k: loads.append(load) or run,
    )
    monkeypatch.setattr(design, "_designed", lambda *_a, **_k: [(run, view)])

    _view_asked(
        monkeypatch,
        {"load": given, "options": {"HPR_CAPITAL_BUDGET": 1e5}},
        multipliers=[1.0],
    )

    assert loads == [given, smaller]


@pytest.mark.parametrize("load_fraction", [0.72, 0.0])
def test_a_machine_off_in_the_period_its_target_reports_is_tried_again(
    monkeypatch, load_fraction
):
    # The record's load fraction is that of the period listed first with a load.
    # Where the machine is off then, it was 0 and there was no second try: the
    # same plant cost 58,369 $/y listed one way and 47,862 the other (recheck of
    # S5, 2026-12-31). It serves 500 of the 625 kW asked for, 0.8 of 0.9 of the load,
    # and half of that may fit.
    import OpenPinch.analysis.heat_exchanger_networks.results.selection as selection
    import OpenPinch.application.workflows.heat_pump_design as design

    loads = []
    run = _run_asked_for(
        {"a": 625.0, "b": 1.0}, capital_cost=200_000.0, load_fraction=load_fraction
    )
    view = SimpleNamespace(result=(_outcome("HP", utility=0.0, total=0.0),))
    monkeypatch.setattr(selection, "ranked_networks", lambda result: result)
    monkeypatch.setattr(
        design,
        "heat_pump_design_case",
        lambda *_a, load, **_k: loads.append(load) or run,
    )
    monkeypatch.setattr(design, "_designed", lambda *_a, **_k: [(run, view)])

    _view_asked(
        monkeypatch,
        {"load": {"fraction": 0.9}, "options": {"HPR_CAPITAL_BUDGET": 1e5}},
        multipliers=[1.0],
    )

    assert loads == [{"fraction": 0.9}, {"fraction": pytest.approx(0.36)}]


@pytest.mark.parametrize("cost", [280_000.0, 280_000.0 * (1.0 + 1e-10)])
def test_a_smaller_load_is_the_same_whatever_the_noise_in_a_cost(monkeypatch, cost):
    # The first machine's cost is a solver's, and ends in other digits where the
    # periods are listed in another order. A second try 3e-11 smaller found
    # another network: 53,404 $/y for 47,862 (2026-12-31). The share is rounded as
    # the sizes that a design tries by itself are.
    import OpenPinch.analysis.heat_exchanger_networks.results.selection as selection
    import OpenPinch.application.workflows.heat_pump_design as design

    loads = []
    run = _run_asked_for({"a": 500.0}, capital_cost=cost)
    view = SimpleNamespace(result=(_outcome("HP", utility=0.0, total=0.0),))
    monkeypatch.setattr(selection, "ranked_networks", lambda result: result)
    monkeypatch.setattr(
        design,
        "heat_pump_design_case",
        lambda *_a, load, **_k: loads.append(load) or run,
    )
    monkeypatch.setattr(design, "_designed", lambda *_a, **_k: [(run, view)])

    _view_asked(
        monkeypatch,
        {"load": {"fraction": 1.0}, "options": {"HPR_CAPITAL_BUDGET": 1e5}},
        multipliers=[1.0],
    )

    assert loads == [{"fraction": 1.0}, {"fraction": 0.357143}]


def test_a_network_over_the_exchanger_limit_does_not_stop_a_smaller_load(monkeypatch):
    # The machine of 90,000 $ fits a budget of 100,000, but its condenser has
    # three exchangers of the two allowed: that network is never selected. The
    # one that may be costs 200,000, and was left out with no smaller load tried
    # (Codex on #878, 2026-12-31).
    from functools import partial

    import OpenPinch.analysis.heat_exchanger_networks.results.selection as selection
    import OpenPinch.application.workflows.heat_pump_design as design

    loads = []
    exchanger = SimpleNamespace(
        source_stream="P.HP_H1",
        sink_stream="P.C1",
        period_states=(SimpleNamespace(duty=100.0),),
    )
    designed = [
        (
            _run_asked_for({"a": 500.0}, capital_cost=cost),
            SimpleNamespace(
                result=(
                    _outcome(
                        "HP", utility=0.0, total=0.0, exchangers=(exchanger,) * count
                    ),
                )
            ),
        )
        for cost, count in ((90_000.0, 3), (200_000.0, 2))
    ]
    for run, _view in designed:
        run.case = None
    monkeypatch.setattr(selection, "ranked_networks", lambda result: result)
    monkeypatch.setattr(design, "capped_heat_pump_streams", lambda case: {"P.HP_H1"})
    monkeypatch.setattr(
        design,
        "heat_pump_design_case",
        lambda *_a, load, **_k: loads.append(load) or designed[1][0],
    )
    monkeypatch.setattr(design, "_designed", lambda *_a, **_k: designed)
    monkeypatch.setattr(
        design,
        "design_with_heat_pump",
        partial(design.design_with_heat_pump, max_exchangers=2),
    )

    _view_asked(
        monkeypatch,
        {"load": {"fraction": 1.0}, "options": {"HPR_CAPITAL_BUDGET": 1e5}},
        multipliers=[1.0],
    )

    assert loads == [{"fraction": 1.0}, {"fraction": 0.5}]


@pytest.mark.parametrize("second_cost", [90_000.0, 150_000.0])
def test_a_machine_brought_within_the_budget_is_not_left_out(monkeypatch, second_cost):
    # A machine of 200,000 $ is over a budget of 100,000 and is tried once more
    # at a smaller load, for the load that was asked. Within the budget there, it
    # is the machine of that load, and a warning that the first was left out
    # misled (recheck of S5, 2026-12-31). Still over, both are warned about.
    import OpenPinch.analysis.heat_exchanger_networks.results.selection as selection
    import OpenPinch.application.workflows.heat_pump_design as design

    tries = []

    def case(*_args, asked=None, **_kwargs):
        cost = second_cost if tries else 200_000.0
        run = _run_asked_for({"a": 500.0}, capital_cost=cost, load_fraction=0.8)
        tries.append((run.record, asked))
        return run

    def designed(_design, run, **_kwargs):
        network = _outcome("HP", utility=0.0, total=0.0)
        return [(run, SimpleNamespace(result=(network,)))]

    ranked = []
    monkeypatch.setattr(selection, "ranked_networks", lambda result: result)
    monkeypatch.setattr(design, "heat_pump_design_case", case)
    monkeypatch.setattr(design, "_designed", designed)
    _view_asked(
        monkeypatch,
        {"load": {"fraction": 0.8}, "options": {"HPR_CAPITAL_BUDGET": 1e5}},
        multipliers=[1.0],
        ranked=ranked,
    )

    (first, no_one), (second, asked) = tries
    assert (no_one, asked) == (None, first)
    assert [run.record for run, _view in ranked] == (
        [second] if second_cost < 1e5 else [first, second]
    )


def test_a_heat_pump_is_targeted_with_the_calls_settings_under_its_own(monkeypatch):
    # The target never saw the call's options=. A key in both places is the
    # heat pump's own; a key of the network's search is not the target's.
    import OpenPinch.application.workflows.heat_pump_design as design

    targeted = []

    def case(*_args, options=None, **_kwargs):
        targeted.append(options)
        return object()

    monkeypatch.setattr(design, "heat_pump_design_case", case)
    monkeypatch.setattr(design, "_design_or_trimmed", lambda d, run, *_: (run, NO_VIEW))
    monkeypatch.setattr(design, "_fixed_because", lambda run, arguments: "")
    monkeypatch.setattr(design, "_scaled", lambda problem, multiplier: problem)
    monkeypatch.setattr(design, "_load_fractions", lambda *a, **k: [0.5])
    asked = _view_asked(
        monkeypatch,
        {"options": {"HPR_CAPITAL_BUDGET": 5e4}},
        multipliers=[1.0],
        call_options={
            "HPR_MAX_CARNOT_LIFT": 60.0,
            "HPR_CAPITAL_BUDGET": 1e5,
            "HENS_SEARCH_DEPTH": 0,
        },
    )

    assert targeted == [{"HPR_MAX_CARNOT_LIFT": 60.0, "HPR_CAPITAL_BUDGET": 5e4}]
    assert asked["capital_budget"] == 5e4


def test_a_network_without_a_heat_pump_ranks_after_one_that_saves(monkeypatch):
    # A site network's total can be negative where steam credits exceed
    # purchases; its cost is not a work ratio, so it must not outrank the
    # heat pump network that saves on least work (row 3, asked 2026-12-15).
    machine = _record()

    result = _ranked_view(
        monkeypatch,
        "least_work",
        [(machine, 150_000.0, 400_000.0)],
        plain_total=-10_000.0,
    )

    assert result.network.heat_pumps == (machine,)


def test_a_heat_pump_network_that_saves_nothing_is_left_out(monkeypatch):
    # 300,000 $/y of utilities plus 120,000 of electricity against 400,000
    # without a heat pump: it saves nothing to run, so it does not compete,
    # and the network without one is designed (row 3, asked 2026-12-15).
    with pytest.warns(UserWarning, match="save"):
        result = _ranked_view(
            monkeypatch, "least_work", [(_record(), 300_000.0, 500_000.0)]
        )

    assert result.network.heat_pumps == ()
    assert len(result.ranked_networks) == 1


def test_a_heat_pump_over_the_capital_budget_is_not_designed(monkeypatch):
    # Under any objective, total annual cost included: the 900,000 $ machine
    # gives the cheapest network (310,000 $/y in all against 360,000, and
    # 450,000 without a heat pump) but is over a 500,000 $ budget.
    cheap = _record(capital_cost=400_000.0, annual_capital_cost=40_000.0)
    dear = _record(capital_cost=900_000.0, annual_capital_cost=90_000.0)

    with pytest.warns(UserWarning, match=r"900,000.*500,000"):
        result = _ranked_view(
            monkeypatch,
            "auto",
            [(cheap, 150_000.0, 200_000.0), (dear, 100_000.0, 100_000.0)],
            capital_budget=500_000.0,
        )

    assert result.network.heat_pumps == (cheap,)


def test_a_heat_pump_over_the_budget_names_a_smaller_load_as_the_way_out(monkeypatch):
    dear = _record(capital_cost=900_000.0)

    with pytest.warns(UserWarning, match="smaller load.*may fit"):
        _ranked_view(
            monkeypatch,
            "auto",
            [(dear, 100_000.0, 100_000.0)],
            capital_budget=500_000.0,
        )


def test_a_heat_pump_pays_back_the_exchangers_on_its_streams_too(monkeypatch):
    # 400,000 $ of machine and 80,000 of exchangers on its streams, over a
    # saving of 130,000 $/y.
    streams = tuple({"zone": "Site/P", "name": name} for name in ("HP_H1", "HP_C1"))

    result = _ranked_view(
        monkeypatch,
        "payback",
        [(_record(streams=streams), 150_000.0, 400_000.0, 80_000.0)],
        costing=A_DOLLAR_A_M2,
    )

    assert result.network.summary_metrics["heat_pump_objective"] == pytest.approx(
        480_000.0 / 130_000.0
    )


def test_a_budget_holds_the_exchangers_on_the_heat_pumps_streams_too(monkeypatch):
    # As a target counts it (user 2026-12-27): 211,381 $ of machine and
    # 211,477 of exchangers on its streams are over 330,000.
    streams = tuple({"zone": "Site/P", "name": name} for name in ("HP_H1", "HP_C1"))
    machine = _record(
        capital_cost=211_381.0, annual_capital_cost=21_138.0, streams=streams
    )

    def ranked(budget):
        return _ranked_view(
            monkeypatch,
            "auto",
            [(machine, 150_000.0, 200_000.0, 211_477.0)],
            capital_budget=budget,
            costing=A_DOLLAR_A_M2,
        )

    with pytest.warns(UserWarning, match=r"422,858.*330,000"):
        over = ranked(330_000.0)
    within = ranked(430_000.0)

    assert over.network.heat_pumps == ()
    assert within.network.heat_pumps[0].installed_capital_cost == pytest.approx(
        422_858.0
    )
