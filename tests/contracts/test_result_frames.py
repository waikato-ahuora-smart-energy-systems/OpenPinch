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
