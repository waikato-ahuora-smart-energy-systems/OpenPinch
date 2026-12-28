"""Work on a given network knows the default utility the network runs on.

Steam at 366.85 degC cannot take Mi to 376.85, so input preparation adds a
default hot utility. The target needs none of it: K1 (440 degC) can heat Mi's
end. An existing network that heats Mi with the default all the same was
refused by the retrofit and the duty optimisation, which offered a default
only where the target puts duty on it.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.context import ensure_target_results
from OpenPinch.analysis.heat_exchanger_networks.duty_optimisation import (
    FixedStructureDutyExecutor,
    build_duty_optimisation_request,
)
from OpenPinch.analysis.heat_exchanger_networks.execution.settings import (
    workflow_settings_from_problem,
)
from OpenPinch.analysis.heat_exchanger_networks.period_fit import (
    with_stream_end_utilities,
)
from OpenPinch.analysis.heat_exchanger_networks.retrofit.heat_pump_targets import (
    _network_prices,
    _relieved_price,
)
from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
    RetrofitSettings,
    _Evaluator,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting import (
    thermal_derivative_method,
)
from OpenPinch.analysis.heat_exchanger_networks.targeting._stage import (
    with_default_utilities,
)
from OpenPinch.contracts.synthesis.task import HeatExchangerNetworkSynthesisTask
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork


def _problem() -> PinchProblem:
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "P",
                    "name": name,
                    "t_supply": supply,
                    "t_target": target,
                    "heat_capacity_flowrate": cp,
                    "dt_cont": 5.0,
                    "htc": 1.0,
                }
                for name, supply, target, cp in (
                    ("K1", 440.0, 60.0, 12.0),
                    ("Mi", 136.85, 376.85, 15.0),
                )
            ],
            "utilities": [
                {
                    "name": name,
                    "type": kind,
                    "t_supply": supply,
                    "t_target": target,
                    "dt_cont": 5.0,
                    "price": price,
                    "htc": 1.0,
                }
                for name, kind, supply, target, price in (
                    ("HPS", "Hot", 366.85, 365.85, 80.0),
                    ("CW", "Cold", 26.85, 46.85, 15.0),
                )
            ],
        },
        project_name="P",
    )
    ensure_target_results(problem, {}, None)
    return problem


def _network_on_the_default(zoned=False) -> HeatExchangerNetwork:
    # The names as a user writes them, without their zone, or as a design does.
    zone, hot, cold = ("P.", "Hot Utility.", "Cold Utility.") if zoned else [""] * 3
    network = HeatExchangerNetwork.from_structure(
        recovery=[(f"{zone}K1", f"{zone}Mi", 1)],
        heaters=[f"{zone}Mi"],
        coolers=[f"{zone}K1"],
        hot_utility=f"{hot}HU",
        cold_utility=f"{cold}CW",
        stage_count=1,
    )
    [state] = network.exchangers[0].period_states
    duty = {
        "duty": 500.0,
        "active": True,
        # Mi's last 500 kW, K.
        "sink_inlet_temperature": 616.67,
        "sink_outlet_temperature": 650.0,
    }
    running = {
        "area": 100.0,
        "period_states": (state.model_copy(update=duty),),
    }
    return network.model_copy(
        update={
            "exchangers": tuple(
                e.model_copy(update=running) for e in network.exchangers
            )
        }
    )


def test_a_retrofit_offers_the_default_its_network_runs_on():
    evaluator = _Evaluator(
        _problem(), _network_on_the_default(), RetrofitSettings(approach=None)
    )

    assert "Hot Utility.HU" in evaluator.arrays.axis_maps["hot_utilities"]


def test_a_heat_pump_step_prices_the_default_its_network_runs_on():
    # COSTING_UTILITY_PRICE, not the 80 $/MWh of the steam it does not use.
    problem = _problem()

    prices = _network_prices(problem, _network_on_the_default())

    costing = problem.master_zone.config.costing
    assert prices["hot_utility_price"] == pytest.approx(
        costing.utility_price * costing.annual_op_time / 1000.0
    )


def test_what_a_heat_pump_relieves_is_the_default_its_network_runs_on():
    # A condenser at 400 degC reaches the whole heater on HU, which was not
    # found among the utilities, so the pump relieved nothing.
    problem = _problem()
    condenser = SimpleNamespace(Q_cond=np.array([100.0]), T_cond=np.array([400.0]))

    relieved = _relieved_price(problem, _network_on_the_default(), condenser, "hot")

    costing = problem.master_zone.config.costing
    assert relieved == pytest.approx(
        costing.utility_price * costing.annual_op_time / 1000.0
    )


def test_a_period_fit_keeps_the_default_its_network_runs_on():
    network = _network_on_the_default(zoned=True)

    fitted = with_stream_end_utilities(_problem(), network)

    assert "hot-utility:Hot Utility.HU->P.Mi" in {
        e.exchanger_id for e in fitted.exchangers
    }


def test_a_duty_optimisation_offers_the_default_its_network_runs_on():
    offered = []

    def model(*, solver_arrays, **_settings):
        offered.extend(solver_arrays.axis_maps["hot_utilities"])
        raise ValueError("the test needs no solve")

    problem = _problem()
    request = build_duty_optimisation_request(
        _network_on_the_default(), objective="utility"
    )
    task = HeatExchangerNetworkSynthesisTask(
        run_id="run", method="network_evolution_method", dt_cont_multiplier=1.0
    )

    FixedStructureDutyExecutor(request, model_factory=model).execute(
        (task,), problem=problem, parent_outcomes={}, max_parallel=1
    )

    assert "Hot Utility.HU" in offered


def test_a_duty_optimisation_may_keep_what_its_network_takes_from_the_default():
    # The target needs none of the default; the network gives Mi 500 kW.
    most = []

    def model(*, solver_arrays, **_settings):
        most.extend(solver_arrays.arrays["default_heater_period"].tolist())
        raise ValueError("the test needs no solve")

    request = build_duty_optimisation_request(
        _network_on_the_default(zoned=True), objective="utility"
    )
    task = HeatExchangerNetworkSynthesisTask(
        run_id="run", method="network_evolution_method", dt_cont_multiplier=1.0
    )

    FixedStructureDutyExecutor(request, model_factory=model).execute(
        (task,), problem=_problem(), parent_outcomes={}, max_parallel=1
    )

    assert most == [[pytest.approx(500.0)]]


def test_a_seeded_step_is_told_what_its_seed_takes_from_the_default():
    # Its duty per period on each stream: the step may keep it there.
    zone = _problem().master_zone
    task = HeatExchangerNetworkSynthesisTask(
        run_id="run",
        method="network_evolution_method",
        dt_cont_multiplier=1.0,
        seed_network_index=0,
    )

    [told] = with_default_utilities(
        [task], [_network_on_the_default(zoned=True)], SimpleNamespace(master_zone=zone)
    )

    assert told.settings.get("default_utilities") == {
        "Hot Utility.HU": {"P.Mi": (500.0,)}
    }


def test_a_step_on_a_default_has_room_for_a_given_utility_before_it():
    # A given utility stands between two stages, and the seed has one stage:
    # without an empty stage at each end the default gets all of Mi's heat.
    network = _network_on_the_default(zoned=True)
    task = HeatExchangerNetworkSynthesisTask(
        run_id="run",
        method="network_evolution_method",
        dt_cont_multiplier=1.0,
        stage_count=1,
        seed_network_index=0,
    )

    [told] = with_default_utilities([task], [network], _problem())

    assert told.stage_count == 3
    assert [r.stage for r in told.topology_restrictions] == [2]


@pytest.mark.parametrize(("steam", "room"), [([], 1), ([("P.Mi", "S", 2)], 0)])
def test_a_larger_derivative_step_has_room_only_beside_a_default_alone(steam, room):
    # Two more stages took such a step from under a second to its limit of
    # 300 s. Mi leaves its last match for the default, so a given utility
    # needs a stage after that match, unless Mi has one already. K1 is not on
    # a default, and gets no stage at its end.
    seed = _network_on_the_default(zoned=True)
    network = HeatExchangerNetwork.from_structure(
        recovery=[("P.K1", "P.Mi", stage) for stage in (1, 2, 3, 4)],
        heaters=[("P.Mi", "Hot Utility.HU"), *steam],
        stage_count=4,
    )
    states = {"period_states": seed.exchangers[0].period_states}
    network = network.model_copy(
        update={
            "exchangers": tuple(e.model_copy(update=states) for e in network.exchangers)
        }
    )
    task = HeatExchangerNetworkSynthesisTask(
        run_id="run",
        method="thermal_derivative_method",
        dt_cont_multiplier=1.0,
        stage_count=4,
        seed_network_index=0,
    )

    [told] = with_default_utilities([task], [network], _problem())

    stages = [r.stage for r in told.topology_restrictions]
    assert min(stages) == 1 + room
    assert told.stage_count == max(stages)


def test_a_seeded_derivative_step_is_told_the_default_its_seed_runs_on():
    asked = []

    class Executor:
        def execute(self, tasks, **_settings):
            asked.extend(tasks)
            return ()

    problem = _problem()
    thermal_derivative_method.execute_seeded_thermal_derivative_method_stage(
        problem,
        workflow_settings_from_problem(problem),
        [_network_on_the_default(zoned=True)],
        executor=Executor(),
    )

    assert [task.settings.get("default_utilities") for task in asked] == [
        {"Hot Utility.HU": {"P.Mi": (500.0,)}}
    ]
