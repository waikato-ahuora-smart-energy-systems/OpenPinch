"""A design uses a default utility for what the given ones cannot serve.

Input preparation adds a default HU or CU where no given utility reaches
the process's limit, and targeting puts on it the duty no given utility can
take. Synthesis dropped it beside a given utility, so a case with a target
had no network: steam at 640 K, a stream to 650 K and 200 kW on the default
(finding G-HENS-10d; the user's answer to C-52 of 2026-12-27).
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.execution.executor import (
    LocalSynthesisExecutor,
)
from OpenPinch.analysis.heat_exchanger_networks.period_fit import (
    with_stream_end_utilities,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
    require_solver_binary,
)
from OpenPinch.contracts.synthesis.task import HeatExchangerNetworkSynthesisTask
from OpenPinch.domain.enums import HeatExchangerKind
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork


def _highs_available() -> bool:
    try:
        backend.require_solver_backend("highs")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _evolution_available() -> bool:
    try:
        require_solver_binary("ipopt", purpose="network evolution")
    except MissingSynthesisSolverError:
        return False
    return _highs_available()


def _kelvin(value):
    return {"value": value, "unit": "K"}


def _stream(name, supply, target, cp):
    return {
        "zone": "Site/Process A",
        "name": name,
        "t_supply": _kelvin(supply),
        "t_target": _kelvin(target),
        "heat_capacity_flowrate": {"value": cp, "unit": "kW/delta_degC"},
        "htc": {"value": 1.0, "unit": "kW/m^2/K"},
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": _kelvin(supply),
        "t_target": _kelvin(target),
        "price": {"value": price, "unit": "$/MWh"},
        "htc": {"value": 1.0, "unit": "kW/m^2/K"},
    }


def _steam_too_cold(steam=640.0, price=80.0) -> PinchProblem:
    # The target at 10 K, steam at 640 K: 250 kW of steam, 200 kW of the
    # default HU (at COSTING_UTILITY_PRICE, 100 $/MWh) and 2,100 kW of
    # cooling water.
    return PinchProblem(
        source={
            "streams": [
                _stream("Raw Milk", 650.0, 370.0, 10.0),
                _stream("HT Flash", 590.0, 370.0, 20.0),
                _stream("Milk Concentrate", 410.0, 650.0, 15.0),
                _stream("CIP Water", 350.0, 500.0, 13.0),
            ],
            "utilities": [
                _utility("HPS", "Hot", steam, steam, price),
                _utility("CW", "Cold", 300.0, 320.0, 15.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [{"name": "Process A", "type": "Process Zone"}],
            },
        },
        project_name="too cold",
    )


def test_a_default_utility_the_target_uses_is_offered_after_the_given_ones():
    axes = problem_to_solver_arrays(_steam_too_cold(), 10.0).axis_maps

    assert axes["hot_utilities"] == {"Hot Utility.HPS": 0, "Hot Utility.HU": 1}
    assert axes["cold_utilities"] == {"Cold Utility.CW": 0}


def test_a_step_at_a_smaller_approach_offers_the_defaults_of_its_design():
    # Evolution holds a quarter of the pairs' approach, at which this steam
    # would reach every target; it runs on the network designed at 10 K,
    # which heats Milk Concentrate's last 75 kW with the default.
    task = HeatExchangerNetworkSynthesisTask(
        run_id="run",
        method="network_evolution_method",
        dt_cont_multiplier=1.0,
        stage_count=2,
    )

    built = LocalSynthesisExecutor()._build_problem(
        task, problem=_steam_too_cold(steam=655.0), parent_outcomes={}
    )

    assert list(built.solver_arrays.axis_maps["hot_utilities"]) == [
        "Hot Utility.HPS",
        "Hot Utility.HU",
    ]


def test_a_task_offers_the_default_a_process_of_its_site_takes():
    # At a quarter of the approach this steam reaches every target, so the
    # target of the pooled streams puts nothing on the default; a process of
    # the site that takes 75 kW of it needs it all the same.
    task = HeatExchangerNetworkSynthesisTask(
        run_id="run",
        method="network_evolution_method",
        dt_cont_multiplier=0.25,
        stage_count=2,
        settings={"site_processes": {"Process A": {"Hot Utility.HU": [75.0]}}},
    )

    built = LocalSynthesisExecutor()._build_problem(
        task, problem=_steam_too_cold(steam=655.0), parent_outcomes={}
    )

    assert "Hot Utility.HU" in built.solver_arrays.axis_maps["hot_utilities"]


def test_a_step_on_a_network_may_put_steam_before_the_default():
    # In its seed the two follow each other along Milk Concentrate. Without
    # units between the stages the step leaves all of it to the default.
    task = HeatExchangerNetworkSynthesisTask(
        run_id="run",
        method="network_evolution_method",
        dt_cont_multiplier=1.0,
        stage_count=2,
    )

    built = LocalSynthesisExecutor()._build_problem(
        task, problem=_steam_too_cold(), parent_outcomes={}
    )

    assert built.staged_utilities is True


def test_a_step_that_cannot_place_units_between_its_stages_offers_none(monkeypatch):
    # A relaxed model runs every unit it is offered, so one the units could
    # not be picked for (no HiGHS, or no solution) is built without them.
    task = HeatExchangerNetworkSynthesisTask(
        run_id="run",
        method="network_evolution_method",
        dt_cont_multiplier=1.0,
        stage_count=2,
    )
    built = LocalSynthesisExecutor()._build_problem(
        task, problem=_steam_too_cold(), parent_outcomes={}
    )
    monkeypatch.setattr(type(built), "_placed_staged_units", lambda *_args: None)
    offered = []

    built.load_model(
        model_factories={
            "stagewise": lambda **args: offered.append("staged_utilities" in args)
        }
    )

    assert offered == [True, False]


def test_a_seeded_step_may_keep_what_its_seed_takes_from_the_default():
    # 40 kW on CIP Water, which steam can serve to its end.
    task = HeatExchangerNetworkSynthesisTask(
        run_id="run",
        method="network_evolution_method",
        dt_cont_multiplier=1.0,
        stage_count=2,
        settings={
            "default_utilities": {"Hot Utility.HU": {"Process A.CIP Water": (40.0,)}}
        },
    )

    built = LocalSynthesisExecutor()._build_problem(
        task, problem=_steam_too_cold(), parent_outcomes={}
    )

    most = built.solver_arrays.arrays["default_heater_period"]
    assert most.tolist() == [pytest.approx([300.0, 40.0])]


def test_a_step_on_a_network_knows_what_the_default_may_give_each_stream():
    # At the design's 10 K steam at 640 K heats Milk Concentrate to 630 K,
    # which leaves 300 kW, and CIP Water to its end. The network at hand
    # gives CIP Water 40 kW of the default all the same: it may keep them.
    arrays = problem_to_solver_arrays(
        _steam_too_cold(),
        2.5,
        target_approach=10.0,
        taken={"Hot Utility.HU": {"Process A.CIP Water": [40.0]}},
    ).arrays

    assert arrays["default_heater_period"].tolist() == [pytest.approx([300.0, 40.0])]


def test_a_fit_puts_a_default_only_on_an_end_no_given_utility_reaches():
    # Steam is dearer than the default and reaches CIP Water's end.
    milk, water = "Process A.Milk Concentrate", "Process A.CIP Water"
    network = HeatExchangerNetwork.from_structure(
        recovery=[("Process A.Raw Milk", milk, 1)], stage_count=1
    )

    fitted = with_stream_end_utilities(_steam_too_cold(price=120.0), network)

    assert {
        e.sink_stream: e.source_stream
        for e in fitted.exchangers
        if e.kind is HeatExchangerKind.HOT_UTILITY
    } == {milk: "Hot Utility.HU", water: "Hot Utility.HPS"}


def _heater_duties(network) -> dict[str, float]:
    duties = {}
    for exchanger in network.exchangers:
        if exchanger.kind is HeatExchangerKind.HOT_UTILITY:
            name = exchanger.source_stream.rsplit(".", 1)[-1]
            duties[name] = duties.get(name, 0.0) + float(exchanger.state().duty)
    return duties


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_default_cheaper_than_the_given_utility_takes_only_the_rest():
    # Steam at 120 $/MWh is dearer than the default at 100: the design takes
    # no more of the default than the 200 kW steam cannot serve.
    network = (
        _steam_too_cold(price=120.0)
        .design.pinch_design(dt_cont_multipliers=[1.0])
        .selected_network
    )

    assert _heater_duties(network) == pytest.approx({"HPS": 250.0, "HU": 200.0})


@pytest.mark.solver
@pytest.mark.skipif("not _evolution_available()", reason="needs highspy and ipopt")
def test_an_evolution_moves_no_heat_to_a_default_cheaper_than_the_given_utility():
    # The seed takes 200 kW of the default; its evolution, which knew no
    # limit, took all the heat from it and dropped the steam. Milk
    # Concentrate has 300 kW that steam cannot serve at the design's 10 K.
    source = _steam_too_cold(price=120.0).to_problem_json()
    seed = PinchProblem(source=source).design.pinch_design(dt_cont_multipliers=[1.0])

    duties = _heater_duties(
        PinchProblem(source=source)
        .design.network_evolution([seed.selected_network])
        .selected_network
    )

    assert duties["HU"] <= 300.0 * (1.0 + 1e-6)


@pytest.mark.solver
@pytest.mark.skipif("not _evolution_available()", reason="needs highspy and ipopt")
def test_a_duty_optimisation_moves_no_heat_to_a_cheaper_default():
    # The design has 250 kW of steam and 200 kW of the default in series on
    # Milk Concentrate. The least utility cost took 416 kW of the default.
    source = _steam_too_cold(price=120.0).to_problem_json()
    design = PinchProblem(source=source).design.pinch_design(dt_cont_multipliers=[1.0])

    duties = _heater_duties(
        PinchProblem(source=source)
        .design.optimise_duties(design.selected_network)
        .selected_network
    )

    assert duties["HU"] <= 300.0 * (1.0 + 1e-3)


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_the_rest_is_what_the_given_utilities_leave_at_the_steps_multiplier():
    # At 1.5 the target is 525 kW, and the default, placed at 1, falls short
    # of Milk Concentrate's end there: it takes 200 kW of the 275 kW steam
    # leaves. A design moves it up to the end, so it can take them all.
    network = (
        _steam_too_cold()
        .design.pinch_design(dt_cont_multipliers=[1.5])
        .selected_network
    )

    assert _heater_duties(network) == pytest.approx({"HPS": 250.0, "HU": 275.0})


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_design_that_takes_a_default_utility_says_so():
    # The target of the first call warns of its own duty; the design warns of
    # the network's, whatever ran before it.
    problem = _steam_too_cold()
    problem.design.pinch_design(dt_cont_multipliers=[1.0])

    with pytest.warns(
        UserWarning,
        match=r"takes 275 kW from the default hot utility HU at 100 \$/MWh .*HPS",
    ):
        problem.design.pinch_design(dt_cont_multipliers=[1.5])


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_a_stream_with_segments_takes_its_heat_from_the_default_alone():
    # A stream with segments is offered no unit between its stages, so steam
    # and the default cannot follow each other along it: held to the 200 kW
    # steam cannot serve, the default would leave the case without a network.
    source = _steam_too_cold().to_problem_json()
    (milk,) = [s for s in source["streams"] if s["name"] == "Milk Concentrate"]
    for key in ("t_supply", "t_target", "heat_capacity_flowrate", "heat_flow"):
        milk.pop(key, None)
    milk["segments"] = [
        {
            "t_supply": _kelvin(supply),
            "t_target": _kelvin(target),
            "heat_flow": {"value": 15.0 * (target - supply), "unit": "kW"},
        }
        for supply, target in ((410.0, 520.0), (520.0, 650.0))
    ]

    network = (
        PinchProblem(source=source)
        .design.pinch_design(dt_cont_multipliers=[1.0])
        .selected_network
    )

    assert _heater_duties(network) == pytest.approx({"HU": 450.0})


@pytest.mark.synthesis
@pytest.mark.skipif("not _highs_available()", reason="needs highspy")
def test_segments_of_a_stream_steam_can_finish_free_no_more_of_the_default():
    # Steam heats CIP Water to its end, so its segments matter to nobody:
    # the cheaper default took all 450 kW (review of #874).
    source = _steam_too_cold(price=120.0).to_problem_json()
    (water,) = [s for s in source["streams"] if s["name"] == "CIP Water"]
    for key in ("t_supply", "t_target", "heat_capacity_flowrate", "heat_flow"):
        water.pop(key, None)
    water["segments"] = [
        {
            "t_supply": _kelvin(supply),
            "t_target": _kelvin(target),
            "heat_flow": {"value": 13.0 * (target - supply), "unit": "kW"},
        }
        for supply, target in ((350.0, 420.0), (420.0, 500.0))
    ]

    network = (
        PinchProblem(source=source)
        .design.pinch_design(dt_cont_multipliers=[1.0])
        .selected_network
    )

    assert _heater_duties(network) == pytest.approx({"HPS": 250.0, "HU": 200.0})


def test_a_process_that_only_needs_heat_takes_the_rest_from_the_default_too():
    # Such a process has one network, set by its targets, and needs no
    # solver. At a 10 K approach steam at 640 K heats Milk Concentrate to
    # 630 K: 3,300 kW of its 3,600, and all 1,950 kW of CIP Water.
    source = _steam_too_cold().to_problem_json()
    source["streams"] = [
        s for s in source["streams"] if s["name"] in ("Milk Concentrate", "CIP Water")
    ]

    network = PinchProblem(source=source).design.pinch_design().selected_network

    assert _heater_duties(network) == pytest.approx({"HPS": 5250.0, "HU": 300.0})
