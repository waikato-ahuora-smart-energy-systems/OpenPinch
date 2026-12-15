"""A retrofit's designs carry their utility emissions beside their costs
(adoption plan row 14, gap 18)."""

from __future__ import annotations

import pytest

from tests.analysis.heat_exchanger_networks.test_utility_only_design import (
    _cold_only,
)


def test_a_frontier_design_carries_its_networks_emissions_at_the_calls_hours():
    # 230 kW of heating at 0.1 kg/kWh over the call's 1000 h is 23 t/y. A
    # heaters-only network is its own retrofit base, with no solve.
    problem = _cold_only(options={"COSTING_UTILITY_EMISSION_FACTOR": 0.1})
    network = problem.design.heat_exchanger_network().selected_network

    (base,) = problem.design.retrofit(
        network, options={"COSTING_ANNUAL_OP_TIME": 1000.0}
    ).frontier

    assert base.utility_emissions == pytest.approx(23.0)


def test_the_frontier_table_lists_each_designs_emissions():
    problem = _cold_only(options={"COSTING_UTILITY_EMISSION_FACTOR": 0.1})
    network = problem.design.heat_exchanger_network().selected_network

    result = problem.design.retrofit(
        network, options={"COSTING_ANNUAL_OP_TIME": 1000.0}
    )

    frame = result.frame()
    assert "utility_emissions" in frame.columns
    assert list(frame["utility_emissions"]) == [result.frontier[0].utility_emissions]
