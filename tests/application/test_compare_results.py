"""PinchProblem.compare: labelled results as one table, one row per label."""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem

# A one-evaluation Carnot search that lifts beyond the 140 K default limit.
pytestmark = pytest.mark.carnot_lift_unlimited


def test_heat_integration_targets_compare_by_utility_and_recovery():
    basic = PinchProblem("basic_pinch.json").target.direct_heat_integration()
    four = PinchProblem(
        "Four-stream-Yee-and-Grossmann-1990-1.json"
    ).target.direct_heat_integration()

    table = PinchProblem.compare({"Basic": basic, "Four stream": four})

    assert list(table.index) == ["Basic", "Four stream"]
    for label, target in (("Basic", basic), ("Four stream", four)):
        row = table.loc[label]
        assert row["hot_utility"] == target.hot_utility_target
        assert row["cold_utility"] == target.cold_utility_target
        assert row["heat_recovery"] == target.heat_recovery_target
        # In $/y, a design's unit, where it was the target's $/h (review
        # 2026-12-16 finding 25).
        assert row["utility_cost"] == (
            target.utility_cost * target.config.costing.annual_op_time
        )


def test_an_area_target_fills_the_columns_a_design_fills():
    # The target's units, area, capital and total were left out beside a
    # design's. Its ``capital_cost`` is installed $ (1,066,247), the
    # design's is $/y, so the annualised figure goes into the column.
    from OpenPinch.domain.value import Value

    target = PinchProblem("basic_pinch.json").target.heat_exchanger_area_and_cost()

    row = PinchProblem.compare({"Target": target}).loc["Target"]

    assert row.get("units") == 9
    assert row.get("area") == Value(target.area, "m^2")
    assert row.get("capital_cost") == Value(target.annualized_capital_cost, "$/y")
    assert row["capital_cost"].to("$/y").value == pytest.approx(100_646, abs=1)
    assert row.get("total_annual_cost") == Value(target.total_cost, "$/y")
    assert row["total_annual_cost"].to("$/y").value == pytest.approx(370_396, abs=1)


def test_a_targets_utility_cost_compares_in_a_designs_unit():
    # Review 2026-12-16 finding 25: a target's $/h sat in the column a
    # design fills in $/y (67.5 beside 458,788 on the Four-stream case).
    from OpenPinch.domain.value import Value

    target = PinchProblem(
        "Four-stream-Yee-and-Grossmann-1990-1.json"
    ).target.direct_heat_integration()
    hours = target.config.costing.annual_op_time

    row = PinchProblem.compare({"Target": target}).loc["Target"]

    assert row["utility_cost"] == Value(target.utility_cost * hours, "$/y")
    assert row["utility_cost"].unit == "$/y"


def test_a_target_compares_by_its_emissions_beside_its_cost():
    # Emissions sit beside cost in a comparison (adoption plan row 14).
    target = PinchProblem("basic_pinch.json").target.direct_heat_integration()

    row = PinchProblem.compare({"Basic": target}).loc["Basic"]

    assert target.utility_emissions is not None
    assert row.get("utility_emissions") == target.utility_emissions


def test_a_cogeneration_target_compares_by_its_turbines_value_and_co2():
    from OpenPinch.domain.configuration import Configuration
    from OpenPinch.domain.enums import ProblemTableLabel, TargetType
    from OpenPinch.domain.problem_table import ProblemTable
    from OpenPinch.domain.stream_collection import StreamCollection
    from OpenPinch.domain.targets import IndirectIntegrationTarget
    from OpenPinch.domain.value import Value

    target = IndirectIntegrationTarget(
        zone_name="Site",
        type=TargetType.II.value,
        parent_zone=None,
        config=Configuration(),
        pt=ProblemTable({ProblemTableLabel.T: [180.0, 140.0]}),
        hot_utilities=StreamCollection(),
        cold_utilities=StreamCollection(),
        hot_utility_target=0.0,
        cold_utility_target=0.0,
        heat_recovery_target=0.0,
        work_target=100.0,
        power_value_change=Value(500.0, "$/y"),
        power_emissions_change=Value(-3.0, "t/y"),
    )

    row = PinchProblem.compare({"Turbine": target}).loc["Turbine"]

    assert (row.get("power_value_change"), row.get("power_emissions_change")) == (
        Value(500.0, "$/y"),
        Value(-3.0, "t/y"),
    )


def test_a_heat_pump_target_adds_its_summary_values():
    target = PinchProblem("basic_pinch.json").target.carnot_heat_pump(
        condensers=1, evaporators=1, maximum_restarts=0, maximum_evaluations=1
    )

    row = PinchProblem.compare({"Carnot": target}).loc["Carnot"]

    summary = target.summary("Carnot")
    for key in ("status", "cycle", "achieved_load", "objective"):
        assert row[key] == summary[key], key
    assert row["hot_utility"] == target.hot_utility_target
    assert "design_vector" not in row.index


def test_a_heat_pump_target_compares_by_its_emissions():
    target = PinchProblem("basic_pinch.json").target.carnot_heat_pump(
        condensers=1, evaporators=1, maximum_restarts=0, maximum_evaluations=1
    )

    row = PinchProblem.compare({"Carnot": target}).loc["Carnot"]

    assert target.hpr_emissions is not None
    assert row.get("hpr_emissions") == target.hpr_emissions


def test_an_orc_target_compares_by_its_emissions_change():
    from OpenPinch.domain.targets import DirectOrcTarget
    from OpenPinch.domain.value import Value

    target = DirectOrcTarget.model_construct(
        hot_utility_target=0.0,
        cold_utility_target=50.0,
        heat_recovery_target=0.0,
        orc_emissions_change=Value(-4.0, "t/y"),
    )

    row = PinchProblem.compare({"ORC": target}).loc["ORC"]

    assert row.get("orc_emissions_change") == Value(-4.0, "t/y")


def test_a_design_compares_by_its_emissions():
    # A 150 kW heater on LPS at 0.2 kg/kWh over 1000 h emits 30 t/y.
    from types import SimpleNamespace

    from OpenPinch.application._problem.output.design_view import (
        HeatExchangerNetworkDesignView,
    )
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork

    structure = HeatExchangerNetwork.from_structure(
        recovery=[], heaters=[("C1", "Hot Utility.LPS")], coolers=[]
    )
    (heater,) = structure.exchangers
    state = heater.period_states[0].model_copy(update={"duty": 150.0, "active": True})
    network = structure.model_copy(
        update={"exchangers": (heater.model_copy(update={"period_states": (state,)}),)}
    )
    design = HeatExchangerNetworkDesignView(
        SimpleNamespace(network=network, ranked_networks=()),
        emission_factors={"Hot Utility.LPS": (0.2,)},
        annual_op_time=1000.0,
    )

    row = PinchProblem.compare({"Design": design}).loc["Design"]

    assert row.get("utility_emissions") == design.utility_emissions()


def test_a_designs_emissions_are_its_selected_networks(monkeypatch):
    # With another ranked network selected (``select_network(..., 2)``), the
    # row's emissions are the selected network's, as its costs are, not the
    # first-ranked one's (Codex review of #795).
    from types import SimpleNamespace

    from OpenPinch.application._problem.output.design_view import (
        HeatExchangerNetworkDesignView,
    )
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
    from OpenPinch.domain.value import Value

    structure = HeatExchangerNetwork.from_structure(
        recovery=[], heaters=[("C1", "Hot Utility.LPS")], coolers=[]
    )
    (heater,) = structure.exchangers
    state = heater.period_states[0].model_copy(update={"duty": 150.0, "active": True})
    selected = structure.model_copy(
        update={"exchangers": (heater.model_copy(update={"period_states": (state,)}),)}
    )
    design = HeatExchangerNetworkDesignView(
        SimpleNamespace(network=selected, ranked_networks=()),
        emission_factors={"Hot Utility.LPS": (0.2,)},
        annual_op_time=1000.0,
    )
    # The first-ranked network has no utility at all.
    monkeypatch.setattr(design, "network", lambda rank=1: structure)

    row = PinchProblem.compare({"Design": design}).loc["Design"]

    assert row.get("utility_emissions") == Value(30.0, "t/y")


def test_a_design_compares_by_its_costs_units_and_utility():
    from types import SimpleNamespace

    from OpenPinch.application._problem.output.design_view import (
        HeatExchangerNetworkDesignView,
    )
    from OpenPinch.domain.enums import HeatExchangerKind
    from OpenPinch.domain.value import Value

    def exchanger(kind, duty):
        return SimpleNamespace(
            kind=kind,
            source_stream="Hot Utility.HU",
            sink_stream="Cold Utility.CW",
            period_states=[SimpleNamespace(duty=duty, active=True, period_id="0")],
        )

    network = SimpleNamespace(
        total_annual_cost=300.0,
        capital_cost=120.0,
        utility_cost=180.0,
        period_ids=("0",),
        source_metadata={},
        heat_pumps=(),
        exchangers=[
            exchanger(HeatExchangerKind.RECOVERY, 50.0),
            exchanger(HeatExchangerKind.HOT_UTILITY, 20.0),
            exchanger(HeatExchangerKind.COLD_UTILITY, 0.0),
        ],
        total_duty=lambda kind, period_id=None: {
            HeatExchangerKind.RECOVERY: 50.0,
            HeatExchangerKind.HOT_UTILITY: 20.0,
            HeatExchangerKind.COLD_UTILITY: 0.0,
        }[kind],
        total_area=lambda: 7.5,
    )
    design = HeatExchangerNetworkDesignView(
        SimpleNamespace(network=network, ranked_networks=())
    )

    row = PinchProblem.compare({"Design": design}).loc["Design"]

    assert row.to_dict() == {
        "total_annual_cost": 300.0,
        "capital_cost": 120.0,
        "utility_cost": 180.0,
        "utility_emissions": design.utility_emissions(),
        "units": 2,
        "area": Value(7.5, "m^2"),
        "hot_utility": 20.0,
        "cold_utility": 0.0,
        # Beside a target's recovery.
        "heat_recovery": Value(50.0, "kW"),
    }
