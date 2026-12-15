"""Results as tables: one row per item, in fixed units.

Wave 11 (user, 2026-12-10): tables are methods on the results. The
tutorials flattened these results into lists of dicts by hand.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem

BASIC_PINCH = "OpenPinch/tutorials/sample_cases/basic_pinch.json"


def test_load_kinks_as_a_table():
    kinks = PinchProblem(BASIC_PINCH, project_name="kinks").target.hpr_load_kinks()

    frame = kinks.frame()

    assert list(frame.columns) == [
        "load_fraction",
        "duty_kW",
        "temperature_degC",
        "slope_before_K",
        "slope_after_K",
        "kind",
        "logical",
    ]
    assert len(frame) == len(kinks.vertices)
    first = kinks.vertices[0]
    assert frame.loc[0, "load_fraction"] == pytest.approx(first.load_fraction)
    assert frame.loc[0, "kind"] == first.kind.value
    logical = frame.loc[frame["logical"], "load_fraction"].tolist()
    assert logical == list(kinks.logical_load_fractions[:-1])


def test_a_refrigerant_screen_as_a_table():
    # One row per fluid screened on each stage of each layout.
    screen = PinchProblem(
        BASIC_PINCH, project_name="screen"
    ).target.hpr_refrigerant_screen(
        T_evap=[60.0], T_cond=[110.0], topology="parallel", refrigerants="natural"
    )

    frame = screen.frame()

    assert list(frame.columns) == [
        "method",
        "stage",
        "kind",
        "fluid",
        "T_evap_degC",
        "T_cond_degC",
        "pressure_ratio",
        "suction_vhc_kJ_per_m3",
        "verdict",
        "rank",
    ]
    rows = [
        (layout, stage, row)
        for layout in screen.layouts
        for stage in layout.stages
        for row in stage.rows
    ]
    assert len(frame) == len(rows)
    layout, stage, row = rows[0]
    assert frame.loc[0, "method"] == layout.method.value
    assert frame.loc[0, "fluid"] == row.fluid
    assert frame.loc[0, "verdict"] == row.verdict.value


def test_a_retrofit_frontier_as_a_table():
    # One row per step of the frontier. Notebook 16 built this twice; the
    # designs here are built without a solve.
    from OpenPinch.contracts.synthesis.retrofit import (
        HeatExchangerNetworkRetrofitDesign,
        HeatExchangerNetworkRetrofitModification,
        HeatExchangerNetworkRetrofitResult,
    )

    def design(steps, hot, benefit, capital):
        return HeatExchangerNetworkRetrofitDesign.model_construct(
            modifications=tuple(
                HeatExchangerNetworkRetrofitModification.model_construct(
                    kind=kind, exchanger_id=exchanger
                )
                for kind, exchanger in steps
            ),
            network=None,
            hot_utility=hot,
            cold_utility=hot - 100.0,
            utility_cost=10.0 * hot,
            annual_savings=benefit + capital / 5.0,
            capital_cost=capital,
            annualised_capital_cost=capital / 5.0,
            net_annual_benefit=benefit,
            payback_years=None if capital == 0.0 else 2.0,
            dominated=False,
        )

    result = HeatExchangerNetworkRetrofitResult.model_construct(
        frontier=(
            design((), 1000.0, 0.0, 0.0),
            design((("new_match", "E8"), ("area_addition", "E1")), 800.0, 5e4, 1e5),
        ),
        evaluated_designs=2,
        failed_solves=(0,),
    )

    frame = result.frame()

    assert list(frame.columns) == [
        "steps",
        "structural_changes",
        "modifications",
        "hot_utility_kW",
        "cold_utility_kW",
        "utility_cost",
        "utility_emissions",
        "annual_savings",
        "capital_cost",
        "annualised_capital_cost",
        "net_annual_benefit",
        "payback_years",
        "dominated",
    ]
    assert frame["steps"].tolist() == [0, 1]
    assert frame["structural_changes"].tolist() == [0, 1]
    assert frame.loc[1, "modifications"] == "new_match E8; area_addition E1"
    assert frame.loc[1, "net_annual_benefit"] == 5e4


def test_retrofit_heat_pump_targets_as_a_table():
    # The ideal and the as-piped heat pump of an existing network, a row
    # each, with their utilities and operating costs before and after.
    from OpenPinch.contracts.synthesis.retrofit import (
        RetrofitHeatPumpTarget,
        RetrofitHeatPumpTargets,
    )

    def target(hot, delivered):
        return RetrofitHeatPumpTarget.model_construct(
            hot_utility_before=hot,
            cold_utility_before=500.0,
            heat_delivered=delivered,
            process_heat_absorbed=0.6 * delivered,
            ambient_heat=0.0,
            work=0.4 * delivered,
            cop=2.5,
            hot_utility_price=50.0,
            cold_utility_price=5.0,
            electricity_price=100.0,
            relieved_heat_price=None,
            relieved_cooling_price=None,
        )

    targets = RetrofitHeatPumpTargets.model_construct(
        ideal=target(800.0, 300.0), as_piped=target(1000.0, 200.0)
    )

    frame = targets.frame()

    assert frame["target"].tolist() == ["ideal", "as_piped"]
    assert list(frame.columns) == [
        "period",
        "target",
        "hot_utility_before_kW",
        "hot_utility_after_kW",
        "cold_utility_before_kW",
        "cold_utility_after_kW",
        "heat_delivered_kW",
        "process_heat_absorbed_kW",
        "ambient_heat_kW",
        "work_kW",
        "cop",
        "operating_cost_before",
        "operating_cost_after",
        "emissions_before",
        "emissions_after",
        "objective",
        "objective_name",
        "objective_unit",
    ]
    assert frame.loc[1, "hot_utility_after_kW"] == 800.0
    assert frame.loc[0, "operating_cost_after"] == pytest.approx(
        targets.ideal.operating_cost_after
    )


def test_a_placements_retarget_comparison_as_a_table():
    # Each placed level's duty from the optimiser beside its duty when the
    # placed case is targeted again; notebook 19 rebuilt this by hand.
    from OpenPinch.contracts.utility_placement import (
        QuantityValue,
        UtilityPlacementResult,
        UtilityPlacementRetargetRow,
    )

    def quantity(value, unit):
        return QuantityValue(value=value, unit=unit)

    row = UtilityPlacementRetargetRow.model_construct(
        period_id="0",
        side="hot",
        utility="HU1",
        kind="isothermal",
        placement_rank=1,
        supply_temperature=quantity(150.0, "degC"),
        target_temperature=quantity(149.0, "degC"),
        optimizer_duty=quantity(400.0, "kW"),
        retargeted_duty=quantity(410.0, "kW"),
        is_fallback=False,
    )
    result = UtilityPlacementResult.model_construct(retarget_comparison=(row,))

    frame = result.retarget_frame()

    assert list(frame.columns) == [
        "period_id",
        "side",
        "utility",
        "kind",
        "placement_rank",
        "supply_degC",
        "target_degC",
        "optimizer_duty_kW",
        "retargeted_duty_kW",
        "difference_kW",
        "fallback",
    ]
    assert frame.loc[0, "difference_kW"] == pytest.approx(10.0)
    assert frame.loc[0, "kind"] == "isothermal"


def test_a_design_record_as_a_table():
    # The networks a synthesis run verified, cheapest first, with the order
    # they arrived in (``version``); notebook 16 tabulated its snapshot.
    from OpenPinch.analysis.heat_exchanger_networks.results.record import (
        HeatExchangerNetworkRecord,
        _Entry,
    )

    def entry(key, cost, version):
        data = {
            "key": key,
            "method": "network_evolution_method",
            "task_id": f"task-{key}",
            "dt_cont_multiplier": 1.0,
            "total_annual_cost": cost,
            "holds_utility_levels": False,
            "unit_count": 4,
            "network": {},
            "version": version,
        }
        return _Entry(key, (cost, f"task-{key}", key), None, version, data)

    record = HeatExchangerNetworkRecord()
    record._entries = {"b": entry("b", 200.0, 1), "a": entry("a", 150.0, 2)}

    frame = record.frame()

    assert list(frame.columns) == [
        "rank",
        "key",
        "method",
        "task_id",
        "dt_cont_multiplier",
        "unit_count",
        "total_annual_cost",
        "holds_utility_levels",
        "version",
    ]
    assert frame["key"].tolist() == ["a", "b"]
    assert frame["rank"].tolist() == [1, 2]
    assert frame["version"].tolist() == [2, 1]
