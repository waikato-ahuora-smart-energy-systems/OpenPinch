"""The carbon price in network synthesis (decided 2026-12-14).

A utility's cost per kWh is its price plus the carbon price times its
emission factor; networks are ranked on that effective price.
"""

from __future__ import annotations

import json

import numpy as np

from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.application.problem import PinchProblem
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from tests.support.paths import FIXTURES_ROOT

_YEE = FIXTURES_ROOT / "openhens" / "Four-stream-Yee-and-Grossmann-1990-1.json"


def _yee(**options):
    source = json.loads(_YEE.read_text())
    for utility in source["utilities"]:
        if utility["name"] == "HPS":
            utility["emission_factor"] = 0.2
    source["options"].update(options)
    return PinchProblem(source=source)


def test_a_networks_utility_cost_prices_its_carbon():
    # HPS at 80 $/MWh and 0.2 kg/kWh costs 100 at 100 $/t; CW emits nothing.
    arrays = problem_to_solver_arrays(_yee(COSTING_CARBON_PRICE=100.0), 14.0).arrays

    np.testing.assert_allclose(arrays["hu_cost_period"], [[100.0]])
    np.testing.assert_allclose(arrays["cu_cost_period"], [[15.0]])


def test_a_segmented_utilitys_segment_prices_carry_its_carbon():
    # Each HPS segment at 80 $/MWh and 0.2 kg/kWh costs 100 at 100 $/t.
    source = json.loads(_YEE.read_text())
    (steam,) = [u for u in source["utilities"] if u["name"] == "HPS"]
    for key in ("t_supply", "t_target", "heat_flow"):
        steam.pop(key, None)

    def kelvin(value):
        return {"value": value, "unit": "K"}

    steam["segments"] = [
        {"t_supply": kelvin(680.0), "t_target": kelvin(679.9), "heat_flow": 1.0},
        {"t_supply": kelvin(679.9), "t_target": kelvin(679.8), "heat_flow": 1.0},
    ]
    steam["emission_factor"] = 0.2
    source["options"]["COSTING_CARBON_PRICE"] = 100.0

    arrays = problem_to_solver_arrays(PinchProblem(source=source), 14.0).arrays

    prices = np.asarray(arrays["hot_utility_segment_price_period"])
    assert prices[prices > 0.0].tolist() == [100.0, 100.0]


def test_a_heaters_only_networks_utility_cost_prices_its_carbon():
    # 230 kW of heating at 0.1 kg/kWh: 10 $/MWh more at 100 $/t, over 8300 h.
    import pytest

    from tests.analysis.heat_exchanger_networks.test_utility_only_design import (
        _cold_only,
    )

    def cost(**options):
        problem = _cold_only(
            options={"COSTING_UTILITY_EMISSION_FACTOR": 0.1, **options}
        )
        network = problem.design.heat_exchanger_network().selected_network
        return float(network.utility_cost)

    assert cost(COSTING_CARBON_PRICE=100.0) - cost() == pytest.approx(
        10.0 * 230.0 / 1000.0 * 8300.0
    )


def test_a_network_heat_pumps_electricity_prices_its_carbon():
    # 10 kW of work at 100 $/MWh and 0.4 kg/kWh costs 140 $/MWh at 100 $/t,
    # over 8300 h.
    from types import SimpleNamespace

    import pytest

    from OpenPinch.analysis.heat_exchanger_networks.costing import _machine_costs
    from OpenPinch.domain.configuration import Configuration

    costing = Configuration(
        options={"COSTING_CARBON_PRICE": 100.0, "COSTING_ELE_EMISSION_FACTOR": 0.4}
    ).costing

    electricity, _ = _machine_costs(
        SimpleNamespace(work=10.0, capital_cost=0.0), costing
    )

    assert electricity == pytest.approx(10.0 * 140.0 / 1000.0 * 8300.0)


def test_a_heat_pump_records_electricity_prices_its_carbon():
    import pytest

    from OpenPinch.analysis.heat_exchanger_networks.heat_pump_cost import (
        heat_pump_record,
    )
    from OpenPinch.domain.configuration import Configuration
    from tests.analysis.heat_exchanger_networks.test_heat_pump_record_load import (
        _target,
    )

    costing = Configuration(
        options={"COSTING_CARBON_PRICE": 100.0, "COSTING_ELE_EMISSION_FACTOR": 0.4}
    ).costing

    record = heat_pump_record(_target(), machine="HP", costing=costing, cost_per_kw=0.0)

    # 176.9 kW of work at 140 $/MWh over 8300 h.
    assert record.electricity_cost == pytest.approx(176.9 * 140.0 * 8.3)


def test_a_retrofits_electricity_price_carries_its_carbon(monkeypatch):
    # The utility prices are read from the network arrays, carbon in, so
    # electricity must be too: 100 $/MWh and 0.4 kg/kWh at 100 $/t, 1000 h.
    import pytest

    from OpenPinch.analysis.heat_exchanger_networks.retrofit import (
        heat_pump_targets,
    )

    monkeypatch.setattr(heat_pump_targets, "_utility_price", lambda *_a: 0.0)
    monkeypatch.setattr(heat_pump_targets, "_utility_factor", lambda *_a: 0.0)
    problem = _yee(COSTING_CARBON_PRICE=100.0, COSTING_ELE_EMISSION_FACTOR=0.4)

    prices = heat_pump_targets._network_prices(
        problem, HeatExchangerNetwork(exchangers=())
    )

    assert prices["electricity_price"] == pytest.approx(140.0)


def test_a_retrofits_cooling_carries_its_carbon_once():
    # CW at 15 $/MWh and 0.1 kg/kWh costs 25 at 100 $/t, electricity at 100
    # $/MWh and 0.4 kg/kWh costs 140: the target prices cooling, and the
    # refrigeration it stands in for, at 25 / 140.
    from types import SimpleNamespace

    import pytest

    from OpenPinch.analysis.heat_exchanger_networks.retrofit import (
        heat_pump_targets,
    )
    from OpenPinch.analysis.heat_pumps.common.preprocessing import (
        _configured_fields,
    )

    source = json.loads(_YEE.read_text())
    for utility in source["utilities"]:
        if utility["name"] == "CW":
            utility["emission_factor"] = 0.1
    source["options"].update(
        COSTING_CARBON_PRICE=100.0, COSTING_ELE_EMISSION_FACTOR=0.4
    )
    problem = PinchProblem(source=source)
    prices = heat_pump_targets._network_prices(problem, SimpleNamespace(exchangers=[]))

    fields = _configured_fields(
        heat_pump_targets._target_config(problem, prices), T_min=0.0
    )

    assert fields["cooling_water_to_power_ratio"] == pytest.approx(25.0 / 140.0)
    assert fields["refrigeration_to_power_ratio"] == pytest.approx(25.0 / 140.0)


def test_a_retrofit_on_free_electricity_with_carbon_keeps_its_heat_ratio():
    # Electricity at 0 $/MWh and 0.4 kg/kWh costs 40 at 100 $/t, HPS 100:
    # heat goes in at 100/40, carbon in. The cooling ratio, one of prices
    # before carbon, has nothing to be a ratio of and is left as it is.
    from types import SimpleNamespace

    import pytest

    from OpenPinch.analysis.heat_exchanger_networks.retrofit import (
        heat_pump_targets,
    )

    problem = _yee(
        COSTING_CARBON_PRICE=100.0,
        COSTING_ELE_EMISSION_FACTOR=0.4,
        COSTING_HPR_ELE_PRICE=0.0,
    )
    prices = heat_pump_targets._network_prices(problem, SimpleNamespace(exchangers=[]))

    config = heat_pump_targets._target_config(problem, prices)

    assert config.costing.hpr_price_ratio_heat_to_ele == pytest.approx(100.0 / 40.0)


def test_a_retrofit_machines_electricity_prices_its_carbon():
    # 30 kW of work at 100 $/MWh and 0.4 kg/kWh: 140 $/MWh at 100 $/t.
    from types import SimpleNamespace

    import pytest

    from OpenPinch.application.workflows.heat_pump_retrofit import heat_pump_machine
    from OpenPinch.domain.configuration import Configuration
    from OpenPinch.domain.stream import Stream

    costing = Configuration(
        options={"COSTING_CARBON_PRICE": 100.0, "COSTING_ELE_EMISSION_FACTOR": 0.4}
    ).costing
    solved = SimpleNamespace(
        hpr_hot_streams={
            "a": Stream(
                name="HP_H1",
                supply_temperature=100.0,
                target_temperature=99.99,
                heat_flow=100.0,
            )
        },
        hpr_cold_streams={},
        w_net=30.0,
        cop_h=100.0 / 30.0,
    )

    machine = heat_pump_machine(
        solved, name="HP", cycle="carnot", cost_per_kw=0.0, costing=costing
    )

    assert machine.electricity_cost == pytest.approx(
        30.0 * 140.0 * float(costing.annual_op_time) / 1e3
    )


def test_a_network_reports_its_utilities_emissions():
    # 230 kW of heating at 0.1 kg/kWh over 8300 h: 190.9 t/y.
    import pytest

    from tests.analysis.heat_exchanger_networks.test_utility_only_design import (
        _cold_only,
    )

    view = _cold_only(
        options={"COSTING_UTILITY_EMISSION_FACTOR": 0.1}
    ).design.heat_exchanger_network()

    assert view.utility_emissions().to("t/y").value == pytest.approx(190.9)


def test_a_networks_emissions_use_the_calls_operating_hours():
    # Raised by the Codex review of #772: 230 kW at 0.1 kg/kWh over the
    # call's 1000 h is 23 t/y, not 190.9 over the stored 8300 h.
    import pytest

    from tests.analysis.heat_exchanger_networks.test_utility_only_design import (
        _cold_only,
    )

    view = _cold_only(
        options={"COSTING_UTILITY_EMISSION_FACTOR": 0.1}
    ).design.heat_exchanger_network(options={"COSTING_ANNUAL_OP_TIME": 1000.0})

    assert view.utility_emissions().to("t/y").value == pytest.approx(23.0)


def test_a_networks_emissions_count_its_heat_pumps_electricity(monkeypatch):
    # 10 kW of work at 0.4 kg/kWh over 8300 h, with two equal periods.
    from types import SimpleNamespace

    import pytest

    from OpenPinch.application._problem.output.design_view import (
        HeatExchangerNetworkDesignView,
    )

    view = HeatExchangerNetworkDesignView(
        None,
        period_weights={"a": 1.0, "b": 1.0},
        electricity_emission_factor=0.4,
        annual_op_time=8300.0,
    )
    machine = SimpleNamespace(
        work=10.0, rejected_heat=0.0, rejected_heat_emission_factor=0.0
    )
    network = SimpleNamespace(exchangers=(), heat_pumps=(machine,))
    monkeypatch.setattr(view, "network", lambda *, rank=1: network)

    assert view.utility_emissions().to("t/y").value == pytest.approx(33.2)


def test_a_networks_emissions_weight_each_periods_duty(monkeypatch):
    # A heater on HPS draws 100 kW in period a and none in b, weighted 3 to
    # 1, with HPS at 0.2 kg/kWh in a: 0.75 x 100 x 0.2 x 8300 / 1000.
    from types import SimpleNamespace

    import pytest

    from OpenPinch.application._problem.output.design_view import (
        HeatExchangerNetworkDesignView,
    )
    from OpenPinch.domain.enums import HeatExchangerKind

    view = HeatExchangerNetworkDesignView(
        None,
        period_weights={"a": 3.0, "b": 1.0},
        emission_factors={"Hot Utility.HPS": (0.2, 0.5)},
        annual_op_time=8300.0,
    )
    heater = SimpleNamespace(
        kind=HeatExchangerKind.HOT_UTILITY,
        source_stream="Hot Utility.HPS",
        period_states=(
            SimpleNamespace(period_id="a", duty=100.0),
            SimpleNamespace(period_id="b", duty=0.0),
        ),
    )
    network = SimpleNamespace(exchangers=(heater,), heat_pumps=())
    monkeypatch.setattr(view, "network", lambda *, rank=1: network)

    assert view.utility_emissions().to("t/y").value == pytest.approx(124.5)


def test_a_designs_ranking_reports_each_networks_emissions():
    import pytest

    from tests.analysis.heat_exchanger_networks.test_utility_only_design import (
        _cold_only,
    )

    view = _cold_only(
        options={"COSTING_UTILITY_EMISSION_FACTOR": 0.1}
    ).design.heat_exchanger_network()

    frame = view.ranking()

    assert "utility_emissions" in frame.columns
    assert frame["utility_emissions"].tolist() == [pytest.approx(190.9)]
