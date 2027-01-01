"""A network designed with a refrigerator does not lose its machine.

The refrigerator is searched at the bill it causes, so it may give its heat to
the case's cooling water and take all the cooling there is. Two of its designs
then came back without a machine (join check J1 of S4): one whose condenser had
an exchanger too many, and one with no network at all.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.errors import WorkflowContractError
from OpenPinch.analysis.heat_pumps import optimisation_adapter
from OpenPinch.analysis.heat_pumps._multiperiod import carnot
from OpenPinch.analysis.heat_pumps.design_point import (
    design_point,
    evaluate_design_point,
)
from OpenPinch.application._problem.accessors.design import DesignAccessor
from OpenPinch.application._problem.accessors.target import TargetAccessor
from OpenPinch.application.workflows import heat_pump_design
from OpenPinch.application.workflows.heat_pump_free import run_at_point
from OpenPinch.application.workflows.refrigerator_design import with_the_rest
from OpenPinch.contracts.synthesis.result import (
    HeatExchangerNetworkSynthesisResult,
)
from OpenPinch.contracts.synthesis.task import (
    HeatExchangerNetworkSynthesisTask,
    HeatExchangerNetworkSynthesisTaskOutcome,
)
from OpenPinch.domain.enums import HeatExchangerKind, StreamID
from OpenPinch.domain.heat_exchanger import HeatExchanger
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from OpenPinch.optimisation.models import OptimisationCandidate
from tests.support.search import give_heat_pump_design


def _stream(name, supply, target, duty):
    return {
        "zone": "P",
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": duty,
        "dt_cont": 2.0,
        "htc": 1.0,
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": supply,
        "t_target": target,
        "price": price,
        "dt_cont": 2.0,
        "htc": 1.0,
    }


def _dairy(monkeypatch):
    """Milk to cool to 4 degC and wash water to heat, with cooling water at 18
    degC, and one refrigerator whatever is searched: 729 kW evaporating at -4.4
    degC and 994 kW condensing at 44.5."""
    give_heat_pump_design(monkeypatch, (0.5, 0.1, 1.0))
    return PinchProblem(
        {
            "streams": [
                _stream("Milk", 30.0, 4.0, 900.0),
                _stream("Wash", 15.0, 60.0, 700.0),
            ],
            "utilities": [
                _utility("Steam", "Hot", 150.0, 149.0, 50.0),
                _utility("CW", "Cold", 18.0, 23.0, 5.0),
            ],
            "options": {
                "HPR_AMBIENT_AIR_ENABLED": False,
                "COSTING_HPR_ELE_PRICE": 50.0,
            },
        },
        project_name="Dairy",
    )


def _run(monkeypatch):
    return _designed_around(_dairy(monkeypatch))


def _designed_around(problem, **arguments):
    return heat_pump_design.heat_pump_design_case(
        problem,
        1.0,
        duty="refrigeration",
        levels={"condensers": 1, "evaporators": 1},
        cost_per_kw=200.0,
        **arguments,
    )


def _view(*networks):
    """A design's view of ``networks``."""
    task = HeatExchangerNetworkSynthesisTask(
        run_id="run", method="pinch_design_method", dt_cont_multiplier=1.0
    )
    outcomes = tuple(
        HeatExchangerNetworkSynthesisTaskOutcome(
            task=task.model_copy(update={"task_id": str(n)}),
            status="success",
            network=network,
            objective_value=network.total_annual_cost,
        )
        for n, network in enumerate(networks)
    )
    return SimpleNamespace(
        result=HeatExchangerNetworkSynthesisResult(
            network=networks[0], run_id="run", ranked_networks=outcomes
        )
    )


def _cooler(utility, temperature, duty, into, out):
    """A cooler of ``duty`` on the condenser at ``temperature``."""
    return HeatExchanger(
        exchanger_id=f"cold-utility:P.HP_H1->{utility}@{into}-{out}",
        kind=HeatExchangerKind.COLD_UTILITY,
        source_stream="P.HP_H1",
        sink_stream=f"Cold Utility.{utility}",
        source_stream_role=StreamID.Process,
        sink_stream_role=StreamID.Utility,
        period_states=(
            {
                "period_id": "0",
                "period_idx": 0,
                "duty": duty,
                "source_inlet_temperature": temperature,
                "source_outlet_temperature": temperature,
                "sink_inlet_temperature": into,
                "sink_outlet_temperature": out,
            },
        ),
        area=20.0,
    )


def _condenser_network(run, *water, total):
    """A network that gives the condenser's heat to cooling water, in a cooler
    for each range of ``water`` (degC), at the ``total`` annual cost."""
    duty = run.record.condenser_duty / len(water)
    return HeatExchangerNetwork(
        exchangers=tuple(_cooler("CW", 44.5, duty, *ends) for ends in water),
        total_annual_cost=total,
    )


def test_a_condensers_coolers_in_a_row_are_one_exchanger_at_one_units_cost(
    monkeypatch,
):
    # A network with one cooler, and one with a cooler on each of two slices of
    # the cooling water, the cheaper of the two once it buys one unit for them.
    run = _run(monkeypatch)
    water = run.record.condenser_duty * 5.0 * 8.0
    view = _view(
        _condenser_network(run, (18.0, 23.0), total=water + 5000.0),
        _condenser_network(run, (18.0, 20.0), (20.0, 23.0), total=water + 8000.0),
    )

    ((_, designed),) = heat_pump_design._designed(
        lambda case, multiplier: view,
        run,
        1.0,
        arguments={
            "options": {
                "HENS_HEAT_PUMP_FREE": False,
                "COSTING_ANNUAL_OP_TIME": 8000.0,
                "COSTING_HX_UNIT_COST": 4000.0,
                "COSTING_HX_AREA_COEFF": 0.0,
                "COSTING_DISCOUNT_RATE": 0.0,
                "COSTING_SERVICE_LIFE": 1.0,
            }
        },
        refrigeration=True,
    )

    assert [
        (len(one.network.exchangers), one.network.total_annual_cost)
        for one in designed.result.ranked_networks
    ] == [(1, pytest.approx(water + 5000.0)), (1, pytest.approx(water + 4000.0))]
    assert designed.result.network.total_annual_cost == pytest.approx(water + 4000.0)


def test_a_level_of_no_size_has_no_stream_in_the_design_case(monkeypatch):
    # The search gave the machine a second evaporator, at 19 degC, of 0.08 W. No
    # network serves such a stream, and the design lost its machine.
    problem = _dairy(monkeypatch)
    give_heat_pump_design(monkeypatch, (0.5, 0.1, 0.758454, 1.0))

    run = heat_pump_design.heat_pump_design_case(
        problem,
        1.0,
        duty="refrigeration",
        levels={"condensers": 1, "evaporators": 2},
    )

    assert len(run.target.hpr_cold_streams) == 2
    assert [stream["name"] for stream in run.record.streams] == ["HP_H1", "HP_C2"]


def _duty(case, name):
    (stream,) = [s for s in case.to_problem_json()["streams"] if s["name"] == name]
    return stream["heat_flow"]["value"]


def test_a_machine_takes_exactly_the_cooling_that_its_load_stands_for(monkeypatch):
    """The cooling bends at 576.410 kW, where the milk and the warm water part,
    and a design tries that size to six digits of the load. The evaporator would
    take 0.18 W more than there is, and an evolution of the network, or its
    rating, then found no solution. The whole machine is made that much smaller,
    so it stays in balance."""
    run = _designed_around(_dairy(monkeypatch), load={"fraction": 0.790807})

    assert _duty(run.case, "HP_C1") == pytest.approx(576.4102564102564, rel=1e-12)
    assert run.record.evaporator_duty == pytest.approx(576.4102564102564, rel=1e-12)
    assert run.record.condenser_duty - run.record.work == pytest.approx(
        run.record.evaporator_duty, rel=1e-9
    )


@pytest.mark.parametrize("periods", [("summer", "winter"), ("winter", "summer")])
def test_a_machine_that_only_a_later_period_needs_is_designed(monkeypatch, periods):
    """The milk needs cooling in summer only. Listed first, the winter left the
    design without its refrigerator, said to have nothing to serve; listed last,
    the same dairy had it (recheck of S5, 2026-12-31)."""
    milk = {"summer": 900.0, "winter": 0.0}
    problem = _dairy(monkeypatch).to_problem_json()
    problem["streams"][0]["heat_flow"] = {
        "values": [milk[period] for period in periods],
        "unit": "kW",
    }
    problem["options"] |= {"PROBLEM_PERIOD_IDS": list(periods)}

    run = _designed_around(PinchProblem(problem, project_name="Dairy"))

    (evaporator,) = [s for s in run.record.streams if s["name"] == "HP_C1"]
    taken = dict(zip(periods, _period_duties(evaporator)))
    assert taken == {"summer": pytest.approx(728.889, abs=1e-3), "winter": 0.0}


def _period_duties(stream):
    flow = stream["heat_flow"]
    return flow.get("values") or [flow["value"]]


@pytest.mark.parametrize("periods", [("all",), ("day", "night")])
@pytest.mark.parametrize(
    ("short", "beyond"),
    [(2e-7, 0.0), (2e-7, 2e-5), (0.0, 2e-5), (0.0, -2e-5)],
)
def test_a_machine_gives_the_process_exactly_the_heat_it_takes(
    monkeypatch, periods, short, beyond
):
    """The condenser gives 528.889 kW to the wash water, all it takes above the
    pinch (226.667 at night), and the rest to outside air. With the evaporator,
    ``short`` of the milk's cooling, brought to exactly that the air takes what the
    condenser gives more: were its heat scaled with it, a trace too much would be
    left for the process, and no network was found over two periods. Two
    condensers came out of the search with such a trace ``beyond`` it, 191,480 $/y
    for 186,795, and rating refused the network (rechecks of S5, 2026-12-31)."""
    problem = _dairy(monkeypatch).to_problem_json()
    for stream, duties in zip(problem["streams"], ([900.0, 600.0], [700.0, 300.0])):
        stream["heat_flow"] = {"values": duties[: len(periods)], "unit": "kW"}
    problem["options"] |= {"PROBLEM_PERIOD_IDS": list(periods)}
    problem = PinchProblem(problem, project_name="Dairy")
    run = _designed_around(problem)
    source = run.case.to_problem_json()
    flows = {
        stream["name"]: _period_duties(stream)
        for stream in source["streams"]
        if stream.get("heat_pump")
    }
    for stream in source["streams"]:
        if stream.get("heat_pump"):
            left = [duty * (1.0 - short) for duty in flows[stream["name"]]]
            stream["heat_flow"] = {"values": left, "unit": "kW"}
    (condenser,) = [s for s in source["streams"] if s["name"] == "HP_H1"]
    needed = [4760.0 / 9.0, 680.0 / 3.0][: len(periods)]
    air = [
        duty - heat - beyond
        for duty, heat in zip(_period_duties(condenser), needed, strict=True)
    ]
    source["streams"].append(
        condenser
        | {
            "name": "AIR_C1",
            "t_supply": 14.99,
            "t_target": 15.0,
            "heat_flow": {"values": air, "unit": "kW"},
            "heat_pump": condenser["heat_pump"] | {"role": "ambient_sink"},
        }
    )
    run = replace(
        run,
        case=PinchProblem(source, project_name="Dairy"),
        record=run.record.model_copy(update={"rejected_by_period": tuple(air)}),
    )

    exact = heat_pump_design._at_the_cooling_served(run, problem)

    now = {stream["name"]: _period_duties(stream) for stream in exact.record.streams}
    assert now["HP_C1"] == pytest.approx(flows["HP_C1"], rel=1e-12)
    assert [
        heat - rejected for heat, rejected in zip(now["HP_H1"], now["AIR_C1"])
    ] == pytest.approx(needed, abs=1e-9)
    assert list(exact.record.rejected_by_period) == pytest.approx(
        now["AIR_C1"], rel=1e-12
    )


def test_each_level_takes_exactly_the_cooling_it_serves(monkeypatch):
    """Of two evaporators the colder takes the milk's cooling up to where the
    warm water parts from it, 576.410 kW, and the warmer the 152.479 kW left of
    728.889. Their sum was exact, but 0.06 W of the one was the other's, and the
    network was not evolved (recheck of S5, 2026-12-31)."""
    problem = _dairy(monkeypatch)
    run = _designed_around(problem)
    source = run.case.to_problem_json()
    (cold,) = [stream for stream in source["streams"] if stream["name"] == "HP_C1"]
    warm = cold | {"name": "HP_C2", "t_supply": 12.0, "t_target": 12.01}
    whole = cold["heat_flow"]["value"]
    source["streams"].insert(0, warm)
    cold["heat_flow"] = {"value": 576.4102564102564 + 6e-5, "unit": "kW"}
    warm["heat_flow"] = {"value": whole - 576.4102564102564 - 6e-5, "unit": "kW"}
    run = replace(run, case=PinchProblem(source, project_name="Dairy"))

    exact = heat_pump_design._at_the_cooling_served(run, problem)

    assert _duty(exact.case, "HP_C1") == pytest.approx(576.4102564102564, rel=1e-12)
    assert _duty(exact.case, "HP_C2") == pytest.approx(
        whole - 576.4102564102564, rel=1e-12
    )


def test_the_air_a_machine_draws_on_is_no_cooling_it_serves(monkeypatch):
    """The evaporator takes 576.410 kW of the milk and 200 kW of air. The milk's
    part is brought to exactly what there is and the air stays what it is."""
    problem = _dairy(monkeypatch)
    run = _designed_around(problem)
    source = run.case.to_problem_json()
    (evaporator,) = [s for s in source["streams"] if s["name"] == "HP_C1"]
    evaporator["heat_flow"] = {"value": 776.4102564102564 + 1e-4, "unit": "kW"}
    source["streams"].append(
        evaporator
        | {
            "name": "AIR_H1",
            "t_supply": 15.0,
            "t_target": 14.99,
            "heat_flow": {"value": 200.0, "unit": "kW"},
            "heat_pump": evaporator["heat_pump"] | {"role": "ambient_source"},
        }
    )
    run = replace(run, case=PinchProblem(source, project_name="Dairy"))

    exact = heat_pump_design._at_the_cooling_served(run, problem)

    assert _duty(exact.case, "HP_C1") == pytest.approx(776.4102564102564, rel=1e-12)
    assert _duty(exact.case, "AIR_H1") == 200.0


def test_a_machine_moved_with_its_network_takes_exactly_its_cooling(monkeypatch):
    """A freed machine is moved to the duties a solver found, or stays at the
    ones of its target. Two evaporators so moved took 0.06 W of each other's
    cooling and rating refused their network (recheck of S5, 2026-12-31)."""
    run = _designed_around(_dairy(monkeypatch), load={"fraction": 0.790807})
    start = design_point(run.target)

    moved = run_at_point(run, start, start, evaluate_design_point(start))

    assert _duty(moved.case, "HP_C1") == pytest.approx(576.4102564102564, rel=1e-12)
    assert moved.record.evaporator_duty == pytest.approx(576.4102564102564, rel=1e-12)


def test_a_machine_can_be_a_smaller_try_at_the_load_of_another(monkeypatch):
    """A machine asked for 0.79 of the cooling is over the budget and is tried
    once more at a smaller load. Its record names the load that was asked for,
    not that of the second try."""
    problem = _dairy(monkeypatch)
    first = _designed_around(problem, load={"fraction": 0.79}).record

    second = _designed_around(problem, load={"fraction": 0.5}, asked=first).record

    assert second.evaporator_duty < 0.7 * first.evaporator_duty
    assert (second.asked_load, second.asked_load_fraction) == (first.asked_load, 0.79)


def test_a_few_watts_left_of_the_cooling_are_the_machines(monkeypatch):
    """The evaporator takes the milk's cooling but for 7 W, as a search left it
    57 mW short of 600 kW. No cooler can take that and no network was found.
    The whole machine is made larger by what it left, no more: its condenser's
    heat and its power are then those of the cooling it takes."""
    run = heat_pump_design._trimmed(_run(monkeypatch), 1.0 - 1e-5)
    evaporated = []

    def design(case, multiplier):
        evaporated.append(_duty(case, "HP_C1"))
        if len(evaporated) == 1:
            raise WorkflowContractError("No cold utility given can cool Milk.")
        return "view"

    whole, view = heat_pump_design._design_or_trimmed(design, run, 1.0)

    assert view == "view"
    assert evaporated == pytest.approx([728.8816, 728.888889], abs=1e-6)
    scale = evaporated[1] / evaporated[0]
    assert _duty(whole.case, "HP_H1") == pytest.approx(
        _duty(run.case, "HP_H1") * scale, rel=1e-12
    )
    assert whole.record.evaporator_duty == pytest.approx(evaporated[1], rel=1e-12)
    assert whole.record.work == pytest.approx(run.record.work * scale, rel=1e-12)


def test_a_machine_grows_enough_for_a_network_to_show_it(monkeypatch):
    # It left 0.15 W of the milk's cooling. One larger by that alone, which is tried
    # first, had no network either, and one larger by a millionth had.
    run = heat_pump_design._trimmed(_run(monkeypatch), 1.0 - 2e-7)
    growths = []

    def design(case, multiplier):
        growths.append(_duty(case, "HP_C1") / run.record.evaporator_duty - 1.0)
        if len(growths) < 3:
            raise WorkflowContractError("No cold utility given can cool Milk.")
        return "view"

    grown, _view = heat_pump_design._design_or_trimmed(design, run, 1.0)

    assert growths == pytest.approx([0.0, 2e-7, 1e-6], abs=1e-9)
    assert grown.record.evaporator_duty == pytest.approx(
        run.record.evaporator_duty * (1.0 + 1e-6), rel=1e-9
    )


def test_what_a_machine_leaves_is_targeted_at_the_options_of_the_call(monkeypatch):
    """So its targets warn of the prices of the call, not the case's."""
    run = _designed_around(_dairy(monkeypatch))
    target = TargetAccessor.direct_heat_integration
    asked = []

    def targeted(self, **arguments):
        asked.append(arguments.get("options"))
        return target(self, **arguments)

    def design(_case, _multiplier):
        raise WorkflowContractError("No cold utility given can cool Milk.")

    monkeypatch.setattr(TargetAccessor, "direct_heat_integration", targeted)
    call = {"COSTING_UTILITY_PRICE": 90.0}

    with pytest.raises(WorkflowContractError, match="can cool Milk"):
        heat_pump_design._designed(design, run, 1.0, arguments={"options": call})

    assert asked and all(options == call for options in asked)


def test_each_period_gives_the_machine_what_it_left_there(monkeypatch):
    # 900 kW of milk by day and 600 by night, of which the evaporator leaves
    # 7 W and 26 W.
    problem = _dairy(monkeypatch).to_problem_json()
    for stream, duties in zip(problem["streams"], ([900.0, 600.0], [700.0, 300.0])):
        stream["heat_flow"] = {"values": duties, "unit": "kW"}
    problem["options"] |= {"PROBLEM_PERIOD_IDS": ["day", "night"]}
    run = _designed_around(PinchProblem(problem, project_name="Dairy"))
    source = run.case.to_problem_json()
    whole = {}
    for stream in source["streams"]:
        if stream.get("heat_pump"):
            duties = whole[stream["name"]] = stream["heat_flow"]["values"]
            left = [duties[0] * (1.0 - 1e-5), duties[1] * (1.0 - 5e-5)]
            stream["heat_flow"] = {"values": left, "unit": "kW"}
    run = replace(run, case=PinchProblem(source, project_name="Dairy"))

    grown = with_the_rest(run, 1.0)

    assert {
        stream["name"]: stream["heat_flow"]["values"] for stream in grown.record.streams
    } == {name: pytest.approx(duties, rel=1e-9) for name, duties in whole.items()}


@pytest.mark.parametrize("larger", ["over the cap", "no network"])
def test_a_machine_with_no_network_kept_gives_way_to_one_off_the_water(
    monkeypatch, larger
):
    """The search that may use the cooling water finds a machine of 994 kW, and
    the one that may not a machine half its size. Every network of the larger
    has two coolers on its condenser, one more than the cap, or it has none."""
    problem = _dairy(monkeypatch)

    def search(*, args, **_kwargs):
        size = 1.0 if args.bill.water else 0.5
        return (OptimisationCandidate(0.0, (0.5, 0.1, size)),)

    monkeypatch.setattr(optimisation_adapter, "run_hpr_candidate_search", search)

    def design(accessor, **_arguments):
        case = accessor._problem
        streams = case.to_problem_json()["streams"]
        if not any(stream["name"] == "HP_H1" for stream in streams):
            return _view(HeatExchangerNetwork(total_annual_cost=1e6))
        coolers = ["CW"]
        if _duty(case, "HP_H1") > 900.0:
            if larger == "no network":
                raise WorkflowContractError("No network.")
            coolers = ["CW", "CU"]
        return _view(
            HeatExchangerNetwork(
                exchangers=tuple(
                    _cooler(name, 44.5, _duty(case, "HP_H1") / len(coolers), 18.0, 23.0)
                    for name in coolers
                ),
                total_annual_cost=1e5,
            )
        )

    monkeypatch.setattr(DesignAccessor, "heat_exchanger_network", design)
    settings = {"HENS_HEAT_PUMP_FREE": False, "HENS_HEAT_PUMP_STREAM_EXCHANGERS": 1}

    with pytest.warns(UserWarning, match="gives no heat to cooling water"):
        view = heat_pump_design.design_with_heat_pump(
            problem,
            {
                "duty": "refrigeration",
                "load": {"fraction": 1.0},
                "levels": {"condensers": 1, "evaporators": 1},
            },
            cost_per_kw=200.0,
            multipliers=[1.0],
            arguments={"options": settings},
            max_exchangers=1,
        )

    (machine,) = view.result.network.heat_pumps
    assert machine.condenser_duty < 900.0


def test_a_machine_of_several_periods_is_searched_off_the_water_in_each(monkeypatch):
    problem = _dairy(monkeypatch).to_problem_json()
    problem["options"] |= {"PROBLEM_PERIOD_IDS": ["day", "night"]}
    problem = PinchProblem(problem, project_name="Dairy")
    offered = []

    def search(*, args, **_kwargs):
        offered.append(args.bill.water)
        return (OptimisationCandidate(0.0, (0.5, 0.1, 1.0)),)

    monkeypatch.setattr(carnot, "run_hpr_candidate_search", search)

    _designed_around(problem)
    with_water = offered.copy()
    offered.clear()
    _designed_around(problem, options={"_without_cooling_water": True})

    assert with_water and all(with_water)
    assert offered == [None] * len(with_water)
