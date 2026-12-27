"""The carbon price in ORC targeting (decided 2026-12-14).

Electricity an ORC generates displaces grid electricity, so it is credited
at its effective price: COSTING_ORC_ELE_PRICE plus the carbon price times
COSTING_ELE_EMISSION_FACTOR. Its cooling costs COSTING_ORC_COOLING_PRICE
plus the carbon price times COSTING_ORC_COOLING_EMISSION_FACTOR.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.orc.service import orc_target_inputs
from OpenPinch.domain.configuration import Configuration


def test_an_orcs_power_is_worth_more_with_the_carbon_price():
    # 100 $/MWh and 0.4 kg/kWh at 100 $/t: 140 $/MWh.
    config = Configuration(
        options={
            "COSTING_ORC_ELE_PRICE": 100.0,
            "COSTING_CARBON_PRICE": 100.0,
            "COSTING_ELE_EMISSION_FACTOR": 0.4,
        }
    )

    assert orc_target_inputs(config).ele_price == pytest.approx(140.0)


def test_an_orcs_cooling_costs_its_carbon():
    # 2.5 $/MWh and 0.01 kg/kWh at 100 $/t: 3.5 $/MWh.
    config = Configuration(
        options={
            "COSTING_ORC_COOLING_PRICE": 2.5,
            "COSTING_CARBON_PRICE": 100.0,
            "COSTING_ORC_COOLING_EMISSION_FACTOR": 0.01,
        }
    )

    assert orc_target_inputs(config).cooling_price == pytest.approx(3.5)


@pytest.mark.process_pools
def test_an_orc_target_reports_its_emissions_change():
    # Its condenser's cooling less the process cooling it relieves, at the
    # ORC cooling factor, less the grid CO2 its power displaces, for 8300 h.
    from OpenPinch import PinchProblem
    from tests.application.test_carnot_orc_target import _problem

    source = _problem().to_problem_json()
    source["options"] = {
        "COSTING_ELE_EMISSION_FACTOR": 0.4,
        "COSTING_ORC_COOLING_EMISSION_FACTOR": 0.01,
    }
    target = PinchProblem(source, project_name="Site").target.carnot_orc(
        stages=2, maximum_iterations=50
    )

    change = getattr(target, "orc_emissions_change", None)
    expected = (
        (
            (target.orc_condenser_duty - target.orc_heat_in) * 0.01
            - target.orc_net_power * 0.4
        )
        * 8300.0
        / 1000.0
    )
    assert expected < 0.0
    assert (None if change is None else change.to("t/y").value) == pytest.approx(
        expected
    )


@pytest.mark.process_pools
def test_an_orcs_emissions_change_counts_the_default_coolers_co2():
    # J4 (review of the joined 0.13.1): the case has only a main, with no
    # emissions, so the ORC's heat goes to the default CU at 0.05 kg/kWh.
    from OpenPinch import PinchProblem

    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "P",
                    "name": "H",
                    "t_supply": 200.0,
                    "t_target": 160.0,
                    "heat_flow": 1000.0,
                }
            ],
            "utilities": [
                {
                    "name": "LPS",
                    "type": "Cold",
                    "t_supply": 139.0,
                    "t_target": 140.0,
                    "price": 10.0,
                    "emission_factor": 0.0,
                }
            ],
            "options": {
                "COSTING_UTILITY_PRICE": 12.0,
                "COSTING_UTILITY_EMISSION_FACTOR": 0.05,
                "COSTING_ELE_EMISSION_FACTOR": 0.0,
            },
        },
        project_name="P",
    )
    target = problem.target.carnot_orc()

    assert float(target.orc_emissions_change.value) == pytest.approx(
        float(target.utility_emissions.value), rel=1e-6
    )


def test_an_orc_targets_utility_cost_prices_its_residual_utilities_carbon():
    # Every utility at 0.1 kg/kWh: at 100 $/t each MWh of residual utility
    # costs 10 $ more, as a direct integration target's does.
    from OpenPinch import PinchProblem
    from OpenPinch.analysis.targeting.utilities import compute_utility_cost
    from tests.application.test_carnot_orc_target import _problem

    source = _problem().to_problem_json()
    source["options"] = {
        "COSTING_UTILITY_EMISSION_FACTOR": 0.1,
        "COSTING_CARBON_PRICE": 100.0,
    }
    target = PinchProblem(source, project_name="Site").target.carnot_orc(
        stages=2, maximum_iterations=50
    )

    expected = compute_utility_cost(
        target.hot_utilities, target.cold_utilities, period_idx=0, carbon_price=100.0
    )
    assert expected > compute_utility_cost(
        target.hot_utilities, target.cold_utilities, period_idx=0
    )
    assert float(target.utility_cost) == pytest.approx(expected)


@pytest.mark.process_pools
def test_an_orc_target_reports_its_residual_utilities_emissions():
    # Every utility at 0.1 kg/kWh: the residual utilities' duties over
    # 8300 h, as a direct integration target reports them.
    from OpenPinch import PinchProblem
    from OpenPinch.analysis.targeting.utilities import compute_utility_emissions
    from tests.application.test_carnot_orc_target import _problem

    source = _problem().to_problem_json()
    source["options"] = {"COSTING_UTILITY_EMISSION_FACTOR": 0.1}
    target = PinchProblem(source, project_name="Site").target.carnot_orc(
        stages=2, maximum_iterations=50
    )

    expected = compute_utility_emissions(
        target.hot_utilities,
        target.cold_utilities,
        period_idx=0,
        annual_op_time=8300.0,
    ).to("t/y")
    emissions = getattr(target, "utility_emissions", None)
    assert expected.value > 0.0
    assert (None if emissions is None else emissions.to("t/y").value) == (
        pytest.approx(expected.value)
    )


@pytest.mark.process_pools
def test_an_orc_targets_results_row_reports_its_emissions_change():
    from OpenPinch import PinchProblem
    from tests.application.test_carnot_orc_target import _problem

    source = _problem().to_problem_json()
    source["options"] = {"COSTING_ELE_EMISSION_FACTOR": 0.4}
    problem = PinchProblem(source, project_name="Site")
    target = problem.target.carnot_orc(stages=2, maximum_iterations=50)

    rows = [
        getattr(row, "orc_emissions_change", None)
        for row in problem.results.targets
        if getattr(row, "orc_model", None)
    ]
    assert [None if r is None else r.to("t/y").value for r in rows] == [
        pytest.approx(target.orc_emissions_change.to("t/y").value)
    ]
