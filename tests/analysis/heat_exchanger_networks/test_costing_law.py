"""One costing law prices a network from its exchangers' areas and duties.

A standalone thermal derivative ranked its seeds at the cost they were
designed at: a four-stream pinch design priced at 1,000 h/y (157,595 $/y)
won a call at 4,000 h/y, where it costs 360,095 $/y and the derivative
networks 343,820 (review finding 41, row 10.2). Decided 2026-12-08: the
network costing lives in one place, which the models and the ranking share.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.context import prepare_service_context
from OpenPinch.analysis.heat_exchanger_networks.costing import (
    area_cost,
    network_costs,
    priced_network,
)
from OpenPinch.analysis.heat_exchanger_networks.heat_pump_cost import (
    network_with_component_electricity,
)
from OpenPinch.analysis.heat_exchanger_networks.reporting.verification import (
    _check_cost_consistency,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting import (
    thermal_derivative_method as tdm,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting.thermal_derivative_method import (
    _seed_outcomes,
    build_seeded_thermal_derivative_method_tasks,
)
from OpenPinch.domain.enums import HeatExchangerKind, StreamID
from OpenPinch.domain.heat_exchanger import HeatExchanger
from OpenPinch.domain.heat_exchanger_network import (
    HeatExchangerNetwork,
    NetworkHeatPump,
)
from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState
from tests.analysis.heat_exchanger_networks.test_full_sequence import (
    _small_problem,
    _small_problem_with_options,
    _use_fake_default_executor,
)
from tests.analysis.heat_exchanger_networks.test_segmented_streams import (
    _segmented_problem,
)

FOUR_STREAM = Path(
    "OpenPinch/tutorials/sample_cases/Four-stream-Yee-and-Grossmann-1990-1.json"
)


def test_a_fixed_price_is_paid_only_for_units_with_area() -> None:
    # An empty place of a model has area 0, and 0.0**0.0 is 1: with an area
    # exponent of 0 every empty place paid the whole coefficient.
    cost = area_cost(50_000.0, 0.0, [0.0, 12.0])

    assert cost == pytest.approx(50_000.0, rel=1e-12)


def _fake_seeds_are_of_the_case(monkeypatch) -> None:
    """The fake executor's duties do not bring the streams to their targets,
    and a seed of another case is not ranked; these tests are on its price."""
    monkeypatch.setattr(tdm, "_of_another_case", lambda *_: None)


def _four_stream_at(hours: float) -> PinchProblem:
    payload = json.loads(FOUR_STREAM.read_text())
    payload["options"] = {**payload["options"], "COSTING_ANNUAL_OP_TIME": hours}
    return PinchProblem(source=payload)


def _exchanger(kind, source, sink, *, duty, area):
    return HeatExchanger(
        exchanger_id=f"{source}->{sink}",
        kind=kind,
        source_stream=source,
        sink_stream=sink,
        source_stream_role=(
            StreamID.Utility
            if kind == HeatExchangerKind.HOT_UTILITY
            else StreamID.Process
        ),
        sink_stream_role=(
            StreamID.Utility
            if kind == HeatExchangerKind.COLD_UTILITY
            else StreamID.Process
        ),
        stage=1 if kind == HeatExchangerKind.RECOVERY else None,
        period_states=(
            HeatExchangerPeriodState(period_id="0", period_idx=0, duty=duty),
        ),
        area=area,
    )


# Priced at the case's 1,000 h/y: 450 kW of HPS at 80 $/MWh and 2,100 kW of
# cooling water at 15 $/MWh.
_NETWORK = HeatExchangerNetwork(
    exchangers=(
        _exchanger(
            HeatExchangerKind.RECOVERY,
            "Process A.Raw Milk",
            "Process A.Milk Concentrate",
            duty=600.0,
            area=100.0,
        ),
        _exchanger(
            HeatExchangerKind.HOT_UTILITY,
            "Hot Utility.HPS",
            "Process A.Milk Concentrate",
            duty=450.0,
            area=10.0,
        ),
        _exchanger(
            HeatExchangerKind.COLD_UTILITY,
            "Process A.HT Flash",
            "Cold Utility.CW",
            duty=2100.0,
            area=40.0,
        ),
    ),
    utility_cost=67_500.0,
    capital_cost=39_000.0,
    total_annual_cost=106_500.0,
)


def test_a_network_is_priced_at_the_costing_it_is_asked_for():
    problem = _four_stream_at(4000.0)
    arrays = problem_to_solver_arrays(problem, 10.0)

    costs = network_costs(_NETWORK, arrays, problem.master_zone.config.costing)

    # 450 kW x 80 $/MWh x 4 + 2,100 kW x 15 $/MWh x 4; three units at
    # 5,500 $ and 150 m^2 at 150 $/m^2, annualised at a factor of 1.
    assert costs.utility_cost == pytest.approx(270_000.0, rel=1e-12)
    assert costs.capital_cost == pytest.approx(39_000.0, rel=1e-12)
    assert costs.total_annual_cost == pytest.approx(309_000.0, rel=1e-12)


def test_a_heat_pump_on_the_network_is_priced_at_the_calls_costing():
    problem = _four_stream_at(4000.0)
    machine = NetworkHeatPump(
        machine="HP1",
        cycle="carnot",
        condenser_duty=100.0,
        evaporator_duty=75.0,
        work=25.0,
        cop=4.0,
        electricity_cost=2_500.0,
        capital_cost=50_000.0,
        annual_capital_cost=50_000.0,
    )
    network = _NETWORK.model_copy(update={"heat_pumps": (machine,)})

    costs = network_costs(
        network,
        problem_to_solver_arrays(problem, 10.0),
        problem.master_zone.config.costing,
    )

    # 25 kW of work at 100 $/MWh over 4,000 h/y joins the utilities; its
    # 50,000 $ capital at a recovery factor of 1 joins the total only.
    assert costs.utility_cost == pytest.approx(280_000.0, rel=1e-12)
    assert costs.capital_cost == pytest.approx(39_000.0, rel=1e-12)
    assert costs.total_annual_cost == pytest.approx(369_000.0, rel=1e-12)


def test_a_repriced_heat_pump_records_its_new_costs():
    # A network's total is its utilities, exchangers and each machine's
    # recorded annual capital; a machine left at its old records fails that
    # check (Codex review of #707).
    problem = _four_stream_at(4000.0)
    machine = NetworkHeatPump(
        machine="HP1",
        cycle="carnot",
        condenser_duty=100.0,
        evaporator_duty=75.0,
        work=25.0,
        cop=4.0,
        electricity_cost=2_500.0,
        capital_cost=50_000.0,
        annual_capital_cost=4_719.65,
    )
    network = _NETWORK.model_copy(update={"heat_pumps": (machine,)})

    priced = priced_network(
        network,
        problem_to_solver_arrays(problem, 10.0),
        problem.master_zone.config.costing,
    )

    (repriced,) = priced.heat_pumps
    assert repriced.electricity_cost == pytest.approx(10_000.0, rel=1e-12)
    assert repriced.annual_capital_cost == pytest.approx(50_000.0, rel=1e-12)
    assert _check_cost_consistency(priced) == []


def test_a_repriced_heat_pump_records_what_the_exchangers_on_its_streams_cost():
    # At the call's prices, whatever it recorded before: 5,500 $ and 100 m^2 at
    # 150 $/m^2, at a recovery factor of 1.
    problem = _four_stream_at(4000.0)
    machine = NetworkHeatPump(
        machine="HP1",
        cycle="carnot",
        condenser_duty=600.0,
        evaporator_duty=450.0,
        work=150.0,
        cop=4.0,
        electricity_cost=15_000.0,
        capital_cost=50_000.0,
        annual_capital_cost=50_000.0,
        exchanger_capital_cost=1.0,
        streams=({"zone": "Site/Process A", "name": "Raw Milk"},),
    )
    recovery, *others = _NETWORK.exchangers
    network = _NETWORK.model_copy(
        update={
            "heat_pumps": (machine,),
            "exchangers": (
                recovery.model_copy(update={"capital_cost": 1.0}),
                *others,
            ),
        }
    )

    priced = priced_network(
        network,
        problem_to_solver_arrays(problem, 10.0),
        problem.master_zone.config.costing,
    )

    (repriced,) = priced.heat_pumps
    assert repriced.exchanger_capital_cost == pytest.approx(20_500.0, rel=1e-12)


def test_a_repriced_network_keeps_its_process_components_electricity():
    # The network records 25 kW of a process component's compressor; priced
    # again it kept the record and lost the cost (review of 0.13.0, V-18).
    problem = _four_stream_at(4000.0)
    network = _NETWORK.model_copy(
        update={
            "process_component_work": 25.0,
            "process_component_electricity_cost": 2_500.0,
        }
    )

    priced = priced_network(
        network,
        problem_to_solver_arrays(problem, 10.0),
        problem.master_zone.config.costing,
    )

    # 25 kW at 100 $/MWh over 4,000 h/y, beside 270,000 $/y of utilities.
    assert priced.process_component_electricity_cost == pytest.approx(10_000.0)
    assert priced.utility_cost == pytest.approx(280_000.0, rel=1e-12)
    assert priced.total_annual_cost == pytest.approx(319_000.0, rel=1e-12)


def test_a_utility_the_problem_does_not_have_cannot_be_priced():
    problem = _four_stream_at(4000.0)
    heater = _NETWORK.exchangers[1].model_copy(
        update={"source_stream": "Hot Utility.LPS"}
    )
    network = _NETWORK.model_copy(
        update={"exchangers": (_NETWORK.exchangers[0], heater, _NETWORK.exchangers[2])}
    )

    with pytest.raises(ValueError, match="'Hot Utility.LPS' is not a hot utility"):
        network_costs(
            network,
            problem_to_solver_arrays(problem, 10.0),
            problem.master_zone.config.costing,
        )


def test_a_segmented_utility_pays_its_duty_at_its_mean_price():
    # It always leaves at the end of its range, so each kW is a third at 20
    # and two thirds at 80: 75 kW cost 75 x 60.
    problem = _segmented_problem(segmented_utility=True)
    heater = _exchanger(
        HeatExchangerKind.HOT_UTILITY,
        "Hot Utility.HU",
        "Site.Cold parent",
        duty=75.0,
        area=1.0,
    )

    costs = network_costs(
        HeatExchangerNetwork(exchangers=(heater,)),
        problem_to_solver_arrays(problem, 10.0),
        problem.master_zone.config.costing,
    )

    assert costs.utility_cost == pytest.approx(4_500.0, rel=1e-12)


def test_a_segmented_utility_may_give_more_than_its_targeted_duty():
    # Its flow is free, as a one-line utility's is: 300 kW, twice the duty of
    # its profile, cost 300 x 60.
    problem = _segmented_problem(segmented_utility=True)
    heater = _exchanger(
        HeatExchangerKind.HOT_UTILITY,
        "Hot Utility.HU",
        "Site.Cold parent",
        duty=300.0,
        area=1.0,
    )

    costs = network_costs(
        HeatExchangerNetwork(exchangers=(heater,)),
        problem_to_solver_arrays(problem, 10.0),
        problem.master_zone.config.costing,
    )

    assert costs.utility_cost == pytest.approx(18_000.0, rel=1e-9)


def test_a_fixed_structure_heater_pays_for_the_utility_range_it_traverses():
    # The fixed-structure model gives each heater a share of a segmented
    # utility's flow across the profile from its supply to the heater's
    # outlet: half the flow across the whole profile (50 kW at 20 and
    # 100 kW at 80) is 75 kW at 4,500, where the first 75 kW cost 3,000
    # (Codex review of #707).
    problem = _segmented_problem(segmented_utility=True)
    heater = _exchanger(
        HeatExchangerKind.HOT_UTILITY,
        "Hot Utility.HU",
        "Site.Cold parent",
        duty=75.0,
        area=1.0,
    )
    state = heater.period_states[0].model_copy(
        update={
            "source_inlet_temperature": 523.15,
            "source_outlet_temperature": 473.15,
        }
    )
    heater = heater.model_copy(update={"period_states": (state,)})
    network = HeatExchangerNetwork(
        exchangers=(heater,), summary_metrics={"fixed_structure": True}
    )

    costs = network_costs(
        network,
        problem_to_solver_arrays(problem, 10.0),
        problem.master_zone.config.costing,
    )

    assert costs.utility_cost == pytest.approx(4_500.0, rel=1e-12)


def test_a_thermal_derivative_ranks_its_seed_at_the_calls_costing(monkeypatch):
    _fake_seeds_are_of_the_case(monkeypatch)
    _use_fake_default_executor(monkeypatch)
    seed = _small_problem().design.pinch_design().selected_network
    at_call = _small_problem_with_options({"COSTING_ANNUAL_OP_TIME": 4000.0})
    _, settings = prepare_service_context(at_call, options=None, workspace_variant=None)
    tasks = build_seeded_thermal_derivative_method_tasks(settings, (seed,))
    expected = network_costs(
        seed,
        problem_to_solver_arrays(at_call, 10.0),
        at_call.master_zone.config.costing,
    )

    (outcome,) = _seed_outcomes(tasks, (seed,), at_call)

    # The fake executor recorded 1,530 $/y; at 4,000 h/y the law gives
    # 72,090 (utility 37,536 and capital 34,554).
    assert outcome.objective_value == pytest.approx(
        expected.total_annual_cost, rel=1e-12
    )
    assert outcome.network.total_annual_cost == pytest.approx(
        expected.total_annual_cost, rel=1e-12
    )
    assert outcome.network.utility_cost == pytest.approx(
        expected.utility_cost, rel=1e-12
    )


@pytest.mark.parametrize("site_cost", [None, 1_200.0])
def test_a_seed_is_ranked_without_its_process_components_electricity(
    monkeypatch, site_cost
):
    # The networks a synthesis makes get the electricity when it is done, so
    # a seed that brings its own would lose to a dearer rival (V-18).
    _fake_seeds_are_of_the_case(monkeypatch)
    _use_fake_default_executor(monkeypatch)
    problem = _small_problem()
    seed = problem.design.pinch_design().selected_network
    if site_cost is not None:
        metrics = {**seed.summary_metrics, "site_total_annual_cost": site_cost}
        seed = seed.model_copy(update={"summary_metrics": metrics})
    charged = network_with_component_electricity(
        seed, work=25.0, electricity_cost=2_500.0
    )
    _, settings = prepare_service_context(problem, options=None, workspace_variant=None)
    tasks = build_seeded_thermal_derivative_method_tasks(settings, (seed,))

    with warnings.catch_warnings():
        # A site seed says that it is not priced again.
        warnings.simplefilter("ignore", UserWarning)
        (plain,) = _seed_outcomes(tasks, (seed,), problem)
        (outcome,) = _seed_outcomes(tasks, (charged,), problem)

    assert outcome.network.process_component_work == 0.0
    assert outcome.objective_value == pytest.approx(plain.objective_value)
    assert outcome.network.summary_metrics == plain.network.summary_metrics


def test_a_site_seed_keeps_its_site_cost_and_says_so(monkeypatch):
    # A site network ranks by its site utility accounting, which the law
    # does not hold; it is not priced again, and the call says so.
    _fake_seeds_are_of_the_case(monkeypatch)
    _use_fake_default_executor(monkeypatch)
    seed = _small_problem().design.pinch_design().selected_network
    site_seed = seed.model_copy(
        update={
            "summary_metrics": {
                **seed.summary_metrics,
                "site_total_annual_cost": 1_200.0,
            }
        }
    )
    at_call = _small_problem_with_options({"COSTING_ANNUAL_OP_TIME": 4000.0})
    _, settings = prepare_service_context(at_call, options=None, workspace_variant=None)
    tasks = build_seeded_thermal_derivative_method_tasks(settings, (site_seed,))

    with pytest.warns(UserWarning, match="site utility accounting"):
        (outcome,) = _seed_outcomes(tasks, (site_seed,), at_call)

    assert outcome.network.total_annual_cost == seed.total_annual_cost
    assert outcome.network.summary_metrics["site_total_annual_cost"] == 1_200.0


def test_a_machines_capital_is_annualised_over_its_life():
    """50,000 $ at 7 % over 20 years: the recovery factor is
    0.07 x 1.07^20 / (1.07^20 - 1) = 0.094393, so 4,719.65 $/y. The case's
    own rate gives a factor of 1, at which a machine charged its whole
    capital every year looks right."""
    payload = json.loads(FOUR_STREAM.read_text())
    payload["options"].update(
        {"COSTING_DISCOUNT_RATE": 0.07, "COSTING_SERVICE_LIFE": 20.0}
    )
    problem = PinchProblem(source=payload)
    machine = NetworkHeatPump(
        machine="HP1",
        cycle="carnot",
        condenser_duty=100.0,
        evaporator_duty=75.0,
        work=25.0,
        cop=4.0,
        electricity_cost=2_500.0,
        capital_cost=50_000.0,
        annual_capital_cost=0.0,
    )
    network = _NETWORK.model_copy(update={"heat_pumps": (machine,)})

    priced = priced_network(
        network,
        problem_to_solver_arrays(problem, 10.0),
        problem.master_zone.config.costing,
    )

    (repriced,) = priced.heat_pumps
    assert repriced.annual_capital_cost == pytest.approx(4_719.65, abs=0.01)
    assert _check_cost_consistency(priced) == []


def _steam_heater(duties: tuple[float, ...]) -> HeatExchangerNetwork:
    periods = ("turndown", "base", "peak")
    return HeatExchangerNetwork(
        exchangers=(
            HeatExchanger(
                exchanger_id="steam->crude",
                kind=HeatExchangerKind.HOT_UTILITY,
                source_stream="Hot Utility.MP Steam",
                sink_stream="Crude Unit.Desalted crude to preheat train",
                source_stream_role=StreamID.Utility,
                sink_stream_role=StreamID.Process,
                period_states=tuple(
                    HeatExchangerPeriodState(period_id=p, period_idx=n, duty=d)
                    for n, (p, d) in enumerate(zip(periods, duties))
                ),
                area=10.0,
            ),
        ),
        utility_cost=0.0,
        capital_cost=0.0,
        total_annual_cost=0.0,
    )


def test_a_multiperiod_networks_utility_cost_is_weighted_by_period():
    """Review G-CI-4: an unweighted mean of the periods' utility costs moved
    the crude case's annual cost 2.1 % and no test saw it. Weights 0.2, 0.6
    and 0.2: 100, 200 and 600 kW of steam cost what a steady 260 kW costs
    (an unweighted mean would make it 300 kW)."""
    problem = PinchProblem(
        source="OpenPinch/tutorials/sample_cases/crude_preheat_train_multiperiod.json"
    )
    arrays = problem_to_solver_arrays(problem, 1.0)
    costing = problem.master_zone.config.costing

    varying = network_costs(_steam_heater((100.0, 200.0, 600.0)), arrays, costing)
    steady = network_costs(_steam_heater((260.0, 260.0, 260.0)), arrays, costing)

    assert steady.utility_cost > 0.0
    assert varying.utility_cost == pytest.approx(steady.utility_cost, rel=1e-12)


def test_a_networks_machine_is_priced_at_the_weights_of_the_case():
    """A machine that draws 100, 200 and 600 kW costs what a steady 260 kW
    does at the crude case's weights of 0.2, 0.6 and 0.2, whatever mean its
    record holds (review 2026-12-25, D-02)."""
    problem = PinchProblem(
        source="OpenPinch/tutorials/sample_cases/crude_preheat_train_multiperiod.json"
    )
    arrays = problem_to_solver_arrays(problem, 1.0)
    machine = NetworkHeatPump(
        machine="HP1",
        cycle="carnot",
        condenser_duty=2_400.0,
        evaporator_duty=1_800.0,
        work=300.0,
        cop=4.0,
        electricity_cost=1.0,
        capital_cost=0.0,
        annual_capital_cost=0.0,
        period_ids=("turndown", "base", "peak"),
        work_by_period=(100.0, 200.0, 600.0),
        duty_by_period=(400.0, 800.0, 2_400.0),
    )
    network = _steam_heater((0.0, 0.0, 0.0)).model_copy(
        update={"heat_pumps": (machine,)}
    )

    priced = priced_network(network, arrays, problem.master_zone.config.costing)

    (repriced,) = priced.heat_pumps
    assert repriced.work == pytest.approx(260.0, rel=1e-12)
    assert priced.utility_cost == pytest.approx(repriced.electricity_cost, rel=1e-12)


def test_a_networks_rejected_heat_is_priced_at_the_cases_ambient_rejector():
    """130 kW to air over the year at the crude case's cooling water of 10
    $/MWh over 8,300 h, in the utility cost beside the electricity (V-04)."""
    problem = PinchProblem(
        source="OpenPinch/tutorials/sample_cases/crude_preheat_train_multiperiod.json"
    )
    arrays = problem_to_solver_arrays(problem, 1.0)
    machine = NetworkHeatPump(
        machine="R1",
        cycle="carnot",
        condenser_duty=300.0,
        evaporator_duty=200.0,
        work=65.0,
        cop=2.0,
        electricity_cost=1.0,
        capital_cost=0.0,
        annual_capital_cost=0.0,
        period_ids=("turndown", "base", "peak"),
        work_by_period=(25.0, 50.0, 150.0),
        duty_by_period=(25.0, 50.0, 150.0),
        rejected_heat=1.0,
        rejected_by_period=(50.0, 100.0, 300.0),
        rejected_heat_price=99.0,
    )
    network = _steam_heater((0.0, 0.0, 0.0)).model_copy(
        update={"heat_pumps": (machine,)}
    )

    priced = priced_network(network, arrays, problem.master_zone.config.costing)

    (repriced,) = priced.heat_pumps
    assert repriced.rejected_heat_cost == pytest.approx(130.0 * 10.0 * 8.3)
    assert priced.utility_cost == pytest.approx(
        repriced.electricity_cost + repriced.rejected_heat_cost, rel=1e-12
    )


def _heated_in_two_periods(weights: list[float]) -> PinchProblem:
    """One stream that takes 1,000 kW and then 3,000 kW of 40 $/MWh heat."""
    return PinchProblem(
        source={
            "streams": [
                {
                    "zone": "Site",
                    "name": "Cold",
                    "t_supply": 20.0,
                    "t_target": 120.0,
                    "heat_flow": {"values": [1000.0, 3000.0], "unit": "kW"},
                },
                # The solver arrays need a hot stream; no exchanger is on it.
                {
                    "zone": "Site",
                    "name": "Hot",
                    "t_supply": 90.0,
                    "t_target": 40.0,
                    "heat_flow": 500.0,
                },
            ],
            "utilities": [
                {
                    "name": "HU",
                    "type": "Hot",
                    "t_supply": 200.0,
                    "t_target": 199.0,
                    "price": {"value": 40.0, "unit": "$/MWh"},
                }
            ],
            "options": {
                "PROBLEM_PERIOD_IDS": ["low", "high"],
                "PROBLEM_PERIOD_WEIGHTS": weights,
                "COSTING_ANNUAL_OP_TIME": 8300.0,
            },
        },
        project_name="Site",
    )


@pytest.mark.parametrize(
    ("weights", "expected"), [([0.25, 0.75], 830_000.0), ([1.0, 1.0], 664_000.0)]
)
def test_a_years_utility_cost_is_the_weighted_mean_of_its_periods(weights, expected):
    """1,000 kW x 40 $/MWh x 8,300 h is 332,000 $/y and 3,000 kW is 996,000.
    A mean over the number of periods instead of the sum of the weights scales
    every network alike, so only a cost worked out by hand shows it."""
    problem = _heated_in_two_periods(weights)
    heater = HeatExchanger(
        exchanger_id="HU->Cold",
        kind=HeatExchangerKind.HOT_UTILITY,
        source_stream="Hot Utility.HU",
        sink_stream="Site.Cold",
        source_stream_role=StreamID.Utility,
        sink_stream_role=StreamID.Process,
        period_states=(
            HeatExchangerPeriodState(period_id="low", period_idx=0, duty=1000.0),
            HeatExchangerPeriodState(period_id="high", period_idx=1, duty=3000.0),
        ),
        area=10.0,
    )

    costs = network_costs(
        HeatExchangerNetwork(exchangers=(heater,)),
        problem_to_solver_arrays(problem, 10.0),
        problem.master_zone.config.costing,
    )

    assert costs.utility_cost == pytest.approx(expected, rel=1e-12)
