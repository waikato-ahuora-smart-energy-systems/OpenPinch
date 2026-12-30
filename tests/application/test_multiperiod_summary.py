"""Regression tests for multi-period weighted summary outputs."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import openpyxl
import pytest

import OpenPinch.application._problem.periods.aggregation as aggregation
from OpenPinch.application._problem.output.reporting import (
    _build_numeric_summary_frame,
)
from OpenPinch.application._problem.periods.aggregation import (
    WEIGHTED_AVERAGE_PERIOD_ID,
    weighted_average_output,
)
from OpenPinch.application.problem import PinchProblem
from OpenPinch.contracts.output import TargetOutput
from OpenPinch.contracts.reporting import HeatUtility, PinchTemp, TargetResults
from OpenPinch.domain.enums import TargetType
from OpenPinch.domain.value import Value
from OpenPinch.domain.zone import Zone


def _target(
    *,
    scope: str = "Site",
    period_id: str = "base",
    qh: float = 10.0,
    qc: float = 5.0,
    qr: float = 20.0,
    area: float | None = 100.0,
    hpr_success: bool | None = True,
    hot_utilities: list[HeatUtility] | None = None,
) -> TargetResults:
    return TargetResults(
        scope=scope,
        zone_type="Site",
        integration_type="Process",
        target_method="Heat Exchange",
        period_id=period_id,
        Qh=Value(qh, "kW"),
        Qc=Value(qc, "kW"),
        Qr=Value(qr, "kW"),
        utility_cost=Value(qh * 2.0, "$/h"),
        pinch_temp=PinchTemp(
            hot_temp=Value(120.0 + qh, "degC"),
            cold_temp=Value(90.0 + qh, "degC"),
        ),
        hot_utilities=(
            hot_utilities
            if hot_utilities is not None
            else [HeatUtility(name="Steam", heat_flow=Value(qh, "kW"))]
        ),
        cold_utilities=[HeatUtility(name="Cooling Water", heat_flow=Value(qc, "kW"))],
        work_target=Value(qh / 10.0, "kW"),
        process_component_work_target=Value(qh / 20.0, "kW"),
        turbine_efficiency_target=Value(40.0 + qh / 10.0, "%"),
        area=Value(area, "m^2") if area is not None else None,
        num_units=qh / 10.0,
        capital_cost=Value(qh * 100.0, "$"),
        # An area target's total is its annualised capital plus utility cost.
        annualized_capital_cost=Value(qh * 4.0, "$/y"),
        total_cost=Value(qh * 10.0, "$/y"),
        exergy_sources=Value(qh * 0.8, "kW"),
        exergy_sinks=Value(qh * 0.6, "kW"),
        ETE=Value(50.0 + qh / 10.0, "%"),
        exergy_req_min=Value(qh * 0.2, "kW"),
        exergy_des_min=Value(qh * 0.1, "kW"),
        hpr_cycle="Carnot",
        hpr_utility_total=Value(qh * 1.1, "kW"),
        hpr_work=Value(qh * 0.1, "kW"),
        hpr_external_utility=Value(qh * 0.2, "kW"),
        hpr_ambient_hot=Value(qh * 0.3, "kW"),
        hpr_ambient_cold=Value(qh * 0.4, "kW"),
        hpr_cop=Value(3.0 + qh / 100.0, "-"),
        hpr_eta_he=Value(20.0 + qh / 10.0, "%"),
        hpr_operating_cost=Value(qh * 20.0, "$/y"),
        hpr_capital_cost=Value(qh * 30.0, "$"),
        hpr_annualized_capital_cost=Value(qh * 4.0, "$/y"),
        hpr_utility_annualized_capital_cost=Value(qh * 1.0, "$/y"),
        hpr_total_annualized_cost=Value(qh * 25.0, "$/y"),
        hpr_success=hpr_success,
    )


def test_weighted_average_output_aggregates_values_utilities_and_metadata():
    base = TargetOutput(
        name="Site",
        period_id="base",
        targets=[_target(period_id="base", qh=10.0, hpr_success=True)],
    )
    peak = TargetOutput(
        name="Site",
        period_id="peak",
        targets=[
            _target(
                period_id="peak",
                qh=30.0,
                hpr_success=False,
                hot_utilities=[
                    HeatUtility(name="Steam", heat_flow=Value(30.0, "kW")),
                    HeatUtility(name="Fuel", heat_flow=Value(8.0, "kW")),
                ],
            )
        ],
    )

    output = weighted_average_output([base, peak], [1.0, 3.0])
    target = output.targets[0]

    assert output.period_id == WEIGHTED_AVERAGE_PERIOD_ID
    assert target.period_id == WEIGHTED_AVERAGE_PERIOD_ID
    assert target.Qh.value == pytest.approx(25.0)
    assert target.Qc.value == pytest.approx(5.0)
    assert target.work_target.value == pytest.approx(2.5)
    assert target.process_component_work_target.value == pytest.approx(1.25)
    assert target.area.value == pytest.approx(100.0)
    # Equipment is sized for the peak period, not the average.
    assert target.capital_cost.value == pytest.approx(3000.0)
    assert target.exergy_sources.value == pytest.approx(20.0)
    assert target.hpr_work.value == pytest.approx(2.5)
    assert target.hpr_operating_cost.value == pytest.approx(500.0)
    assert target.hpr_capital_cost.value == pytest.approx(900.0)
    assert target.hpr_annualized_capital_cost.value == pytest.approx(120.0)
    assert target.hpr_utility_annualized_capital_cost.value == pytest.approx(30.0)
    assert target.hpr_total_annualized_cost.value == pytest.approx(650.0)
    assert target.hpr_cycle == "Carnot"
    # Heat-engine efficiency has no basis on the rows: weighted mean of 21 and 23.
    assert target.hpr_eta_he.value == pytest.approx((21.0 + 3.0 * 23.0) / 4.0)
    # One failed period means the multi-period design did not succeed.
    assert target.hpr_success is False
    assert {
        utility.name: utility.heat_flow.value for utility in target.hot_utilities
    } == {
        "Steam": pytest.approx(25.0),
        "Fuel": pytest.approx(6.0),
    }


def test_weighted_total_cost_is_peak_capital_plus_weighted_utility_cost():
    """The year's total cost is the installed (peak) annualised capital plus
    the period-weighted annual utility cost, not the dearest period's total
    (review 2026-12-16 finding 2)."""
    base = _target(period_id="base", qh=10.0).model_copy(
        update={"annualized_capital_cost": Value(40.0, "$/y")}
    )
    peak = _target(period_id="peak", qh=30.0).model_copy(
        update={"annualized_capital_cost": Value(60.0, "$/y")}
    )

    output = weighted_average_output(
        [
            TargetOutput(name="Site", period_id="base", targets=[base]),
            TargetOutput(name="Site", period_id="peak", targets=[peak]),
        ],
        [1.0, 3.0],
    )
    target = output.targets[0]

    # Totals 100 and 300 $/y, so utility 60 and 240 $/y: 60 + (15 + 180).
    assert target.total_cost.value == pytest.approx(255.0, rel=1e-12)
    assert target.annualized_capital_cost.value == pytest.approx(60.0, rel=1e-12)


def test_weighted_total_cost_refuses_a_period_without_its_annualised_capital():
    base = _target(period_id="base", qh=10.0)
    peak = _target(period_id="peak", qh=30.0).model_copy(
        update={"annualized_capital_cost": None}
    )

    with pytest.raises(ValueError, match="annualized_capital_cost"):
        weighted_average_output(
            [
                TargetOutput(name="Site", period_id="base", targets=[base]),
                TargetOutput(name="Site", period_id="peak", targets=[peak]),
            ],
            [1.0, 3.0],
        )


def test_a_zone_shut_down_in_a_period_counts_as_a_zero_row():
    """A zone with no heat in one period has no row that period; the year
    counts it as zero there (review 2026-12-16 finding 8)."""
    running = TargetOutput(
        name="Site",
        period_id="run",
        targets=[
            _target(scope="Site", period_id="run", qh=20.0),
            _target(scope="Site/B", period_id="run", qh=10.0),
        ],
    )
    shut = TargetOutput(
        name="Site",
        period_id="shut",
        targets=[_target(scope="Site", period_id="shut", qh=20.0)],
    )

    output = weighted_average_output([running, shut], [1.0, 3.0])
    zone_b = next(target for target in output.targets if target.scope == "Site/B")

    assert zone_b.Qh.value == pytest.approx(2.5, rel=1e-12)
    assert zone_b.utility_cost.value == pytest.approx(5.0, rel=1e-12)
    # The equipment is still installed: 40 $/y capital plus 0.25 x 60 $/y.
    assert zone_b.total_cost.value == pytest.approx(55.0, rel=1e-12)
    assert {u.name: u.heat_flow.value for u in zone_b.hot_utilities} == {
        "Steam": pytest.approx(2.5, rel=1e-12)
    }


def test_a_site_needing_no_utility_in_a_period_keeps_its_recovery_that_period():
    """No zone needs utility in one period, so there is no Total Site row,
    but the site still recovers heat: its row is the site's aggregate of
    its zones (Codex review of #814)."""

    def utility_row(target: TargetResults) -> TargetResults:
        return target.model_copy(update={"integration_type": "Utility"})

    running = TargetOutput(
        name="Site",
        period_id="run",
        targets=[
            _target(period_id="run", qh=20.0, qr=10.0),
            utility_row(_target(period_id="run", qh=20.0, qr=10.0)),
        ],
    )
    balanced = TargetOutput(
        name="Site",
        period_id="balanced",
        targets=[_target(period_id="balanced", qh=0.0, qc=0.0, qr=30.0)],
    )

    output = weighted_average_output([running, balanced], [1.0, 1.0])
    total_site = next(t for t in output.targets if t.integration_type == "Utility")

    assert total_site.Qr.value == pytest.approx(20.0, rel=1e-12)
    assert total_site.Qh.value == pytest.approx(10.0, rel=1e-12)


def test_a_period_without_an_orc_row_keeps_its_process_duties():
    """A period with no surplus for an ORC has no ORC row; it still heats and
    recovers, so its row is its own base row with no ORC (Codex review of
    #814)."""
    base = _target(period_id="run", qh=20.0, qr=10.0)
    orc = base.model_copy(
        update={
            "target_method": "Organic Rankine Cycle",
            "orc_fluid": "Pentane",
            "orc_net_power": Value(8.0, "kW"),
        }
    )
    idle_base = _target(period_id="idle", qh=40.0, qr=30.0)

    output = weighted_average_output(
        [
            TargetOutput(name="Site", period_id="run", targets=[base, orc]),
            TargetOutput(name="Site", period_id="idle", targets=[idle_base]),
        ],
        [1.0, 1.0],
    )
    weighted_orc = next(
        t for t in output.targets if t.target_method == "Organic Rankine Cycle"
    )

    assert weighted_orc.Qh.value == pytest.approx(30.0, rel=1e-12)
    assert weighted_orc.Qr.value == pytest.approx(20.0, rel=1e-12)
    assert weighted_orc.orc_net_power.value == pytest.approx(4.0, rel=1e-12)
    assert weighted_orc.orc_fluid == "Pentane"


def test_a_period_without_an_orc_or_turbine_row_adds_no_cost_to_the_year():
    """An ORC's and a turbine's yearly money is a change against running
    none, not a bill, so an idle period adds nothing to it, whatever its
    utilities cost (V-16 changed heat pump rows alone)."""
    base = _target(period_id="run")
    orc = base.model_copy(
        update={
            "target_method": "Organic Rankine Cycle",
            "orc_annualized_capital_cost": Value(300.0, "$/y"),
            "orc_power_value": Value(1000.0, "$/y"),
            "orc_cooling_cost_change": Value(200.0, "$/y"),
        }
    )
    turbine = base.model_copy(
        update={
            "target_method": "Cogeneration",
            "power_value_change": Value(1000.0, "$/y"),
        }
    )
    idle = _target(period_id="idle", qh=40.0)

    output = weighted_average_output(
        [
            TargetOutput(name="Site", period_id="run", targets=[base, orc, turbine]),
            TargetOutput(name="Site", period_id="idle", targets=[idle]),
        ],
        [1.0, 1.0],
        annual_op_time=8300.0,
    )
    rows = {target.target_method: target for target in output.targets}

    # Half of 1000 $/y of power, half of 200 of cooling, all of the capital.
    change = rows["Organic Rankine Cycle"].orc_total_annualized_cost_change
    assert change.value == pytest.approx(300.0 - 500.0 + 100.0)
    assert rows["Cogeneration"].power_value_change.value == pytest.approx(500.0)


def test_total_site_targets_a_period_in_which_the_whole_site_is_shut_down():
    """Every stream at 0 kW in one period: that period has no Total Site row,
    and the year weights the running period alone (review finding 8)."""
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": zone,
                    "name": name,
                    "t_supply": supply,
                    "t_target": target,
                    "heat_flow": {"values": [flow, 0.0], "unit": "kW"},
                }
                for zone, name, supply, target, flow in (
                    ("A", "H1", 150.0, 50.0, 1000.0),
                    ("A", "C1", 40.0, 140.0, 800.0),
                    ("B", "H2", 200.0, 100.0, 500.0),
                    ("B", "C2", 60.0, 180.0, 900.0),
                )
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 250.0, "t_target": 249.0},
                {"name": "CU", "type": "Cold", "t_supply": 10.0, "t_target": 20.0},
            ],
            "options": {
                "PROBLEM_PERIOD_IDS": ["on", "off"],
                "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
            },
        },
        project_name="Site",
    )

    outputs = problem.target.all_periods.total_site_heat_integration()
    weighted = aggregation.summary_results(problem, periods="weighted_average")

    def site_utility(output):
        return next(
            target
            for target in output.targets
            if target.scope == "Site" and target.integration_type == "Utility"
        )

    assert site_utility(weighted).Qh.value == pytest.approx(
        0.5 * site_utility(outputs["on"]).Qh.value, rel=1e-12
    )


def test_weighted_degree_of_integration_counts_a_period_with_no_recovery():
    """Year DOI is the weighted recovery over the weighted limit: a period that
    recovers nothing against an 80 kW limit still counts (review finding 9)."""
    recovering = _target(period_id="A", qr=1000.0).model_copy(
        update={
            "degree_of_integration": Value(100.0, "%"),
            "heat_recovery_limit": Value(1000.0, "kW"),
        }
    )
    idle = _target(period_id="B", qr=0.0).model_copy(
        update={
            "degree_of_integration": Value(0.0, "%"),
            "heat_recovery_limit": Value(80.0, "kW"),
        }
    )

    output = weighted_average_output(
        [
            TargetOutput(name="Site", period_id="A", targets=[recovering]),
            TargetOutput(name="Site", period_id="B", targets=[idle]),
        ],
        [1.0, 1.0],
    )

    assert output.targets[0].degree_of_integration.value == pytest.approx(
        100.0 * 500.0 / 540.0, rel=1e-12
    )


def test_weighted_average_ete_is_weighted_by_the_exergy_released():
    # ETE is exergy gained over exergy released by the balanced composites,
    # so the seasonal value is sum(w ETE X_released) / sum(w X_released).
    # Weighting by exergy_sources (the old basis) would give 0.5 here.
    def period(period_id, ete, released, sources):
        return TargetOutput(
            name="Site",
            period_id=period_id,
            targets=[
                _target(period_id=period_id).model_copy(
                    update={
                        "ETE": Value(ete, "%"),
                        "exergy_released": Value(released, "kW"),
                        "exergy_sources": Value(sources, "kW"),
                    }
                )
            ],
        )

    output = weighted_average_output(
        [period("base", 40.0, 30.0, 10.0), period("peak", 60.0, 10.0, 10.0)],
        [1.0, 1.0],
    )

    assert output.targets[0].ETE.value == pytest.approx(45.0)
    assert output.targets[0].exergy_released.value == pytest.approx(20.0)


def test_weighted_average_output_uses_peak_hpr_capital_and_weighted_operation():
    base_target = _target(period_id="base", qh=10.0).model_copy(
        update={
            "hpr_operating_cost": Value(800.0, "$/y"),
            "hpr_capital_cost": Value(1000.0, "$"),
            "hpr_annualized_capital_cost": Value(100.0, "$/y"),
            "hpr_total_annualized_cost": Value(900.0, "$/y"),
        }
    )
    peak_target = _target(period_id="peak", qh=30.0).model_copy(
        update={
            "hpr_operating_cost": Value(200.0, "$/y"),
            "hpr_capital_cost": Value(3000.0, "$"),
            "hpr_annualized_capital_cost": Value(300.0, "$/y"),
            "hpr_total_annualized_cost": Value(500.0, "$/y"),
        }
    )

    output = weighted_average_output(
        [
            TargetOutput(name="Site", period_id="base", targets=[base_target]),
            TargetOutput(name="Site", period_id="peak", targets=[peak_target]),
        ],
        [3.0, 1.0],
    )
    target = output.targets[0]

    assert target.hpr_operating_cost.value == pytest.approx(650.0)
    assert target.hpr_capital_cost.value == pytest.approx(3000.0)
    assert target.hpr_annualized_capital_cost.value == pytest.approx(300.0)
    assert target.hpr_utility_annualized_capital_cost.value == pytest.approx(30.0)
    assert target.hpr_total_annualized_cost.value == pytest.approx(980.0)
    assert target.Qh.value == pytest.approx(15.0)


def _year_with_a_period_without_load(on_updates, off_updates):
    """The year row of a heat pump that has no load, and so no row, in "off":
    two periods of equal weight, 8,300 operating hours."""
    base = _target(period_id="on").model_copy(
        update={"utility_emissions": Value(0.0, "t/y")}
    )
    heat_pump = base.model_copy(
        update={
            "target_method": "Heat Pump",
            "hpr_shared_design": False,
            "hpr_objective_name": "total_annualised_cost",
            "hpr_utility_annualized_capital_cost": Value(0.0, "$/y"),
            **on_updates,
        }
    )
    off = _target(period_id="off").model_copy(
        update={"utility_emissions": Value(0.0, "t/y"), **off_updates}
    )
    zone = SimpleNamespace(
        period_ids={"on": 0, "off": 1},
        weights=[0.5, 0.5],
        config=SimpleNamespace(costing=SimpleNamespace(annual_op_time=8300.0)),
    )
    problem = SimpleNamespace(
        _period_results={
            "on": TargetOutput(name="Site", period_id="on", targets=[base, heat_pump]),
            "off": TargetOutput(name="Site", period_id="off", targets=[off]),
        },
        _require_prepared_root_zone=lambda: zone,
    )
    year = aggregation.summary_results(problem, periods="weighted_average")
    return next(t for t in year.targets if t.target_method == "Heat Pump")


def test_a_period_without_a_heat_pump_load_still_pays_for_its_utilities():
    # Review finding V-16: "on" costs 191,989 $/y with the heat pump; "off"
    # buys steam and cooling water at 70 $/h, 581,000 $/y. Half of each is
    # 386,495 $/y; the year counted half of "on" alone (95,995).
    row = _year_with_a_period_without_load(
        {"hpr_operating_cost": Value(191_989.0, "$/y")},
        {"utility_cost": Value(70.0, "$/h")},
    )

    assert row.hpr_operating_cost.value == pytest.approx(386_494.5)


def test_a_period_without_a_heat_pump_load_still_emits_its_utilities_co2():
    # Review finding V-16: 175.4 t/y with the heat pump in "on" and the
    # steam's 1,660 t/y in "off", half the year each, is 917.7 t/y; the year
    # read 87.7.
    row = _year_with_a_period_without_load(
        {"hpr_emissions": Value(175.4, "t/y")},
        {"utility_emissions": Value(1660.0, "t/y")},
    )

    assert row.hpr_emissions.value == pytest.approx(917.7)


def test_weighted_average_output_weights_heat_pump_emissions_over_the_year():
    # 100 and 300 t/y at weights 3 and 1: 150 t/y over the year.
    def period(period_id, emissions):
        target = _target(period_id=period_id).model_copy(
            update={"hpr_emissions": Value(emissions, "t/y")}
        )
        return TargetOutput(name="Site", period_id=period_id, targets=[target])

    output = weighted_average_output(
        [period("base", 100.0), period("peak", 300.0)], [3.0, 1.0]
    )

    assert getattr(output.targets[0], "hpr_emissions", None) == Value(150.0, "t/y")


def test_weighted_average_output_sums_a_turbines_value_over_the_year():
    # A turbine worth 1000 and 5000 $/y in periods weighted 3 and 1 is
    # worth 2000 $/y over the year (adoption plan row 13).
    def period(period_id, value):
        target = _target(period_id=period_id).model_copy(
            update={"power_value_change": Value(value, "$/y")}
        )
        return TargetOutput(name="Site", period_id=period_id, targets=[target])

    output = weighted_average_output(
        [period("base", 1000.0), period("peak", 5000.0)], [3.0, 1.0]
    )

    assert getattr(output.targets[0], "power_value_change", None) == Value(
        2000.0, "$/y"
    )


def test_weighted_average_output_sizes_each_utility_for_its_own_peak():
    def costed(period_id, hot_capital, refrigeration_capital):
        return _target(period_id=period_id, qh=10.0).model_copy(
            update={
                "hpr_operating_cost": Value(100.0, "$/y"),
                "hpr_annualized_capital_cost": Value(50.0, "$/y"),
                "hpr_hot_utility_annualized_capital_cost": Value(hot_capital, "$/y"),
                "hpr_refrigeration_annualized_capital_cost": Value(
                    refrigeration_capital, "$/y"
                ),
                "hpr_utility_annualized_capital_cost": Value(
                    hot_capital + refrigeration_capital, "$/y"
                ),
            }
        )

    output = weighted_average_output(
        [
            TargetOutput(
                name="Site", period_id="winter", targets=[costed("winter", 70.0, 10.0)]
            ),
            TargetOutput(
                name="Site", period_id="summer", targets=[costed("summer", 20.0, 50.0)]
            ),
        ],
        [1.0, 1.0],
    )
    target = output.targets[0]

    assert target.hpr_hot_utility_annualized_capital_cost.value == pytest.approx(70.0)
    assert target.hpr_refrigeration_annualized_capital_cost.value == pytest.approx(50.0)
    assert target.hpr_utility_annualized_capital_cost.value == pytest.approx(120.0)
    assert target.hpr_total_annualized_cost.value == pytest.approx(270.0)


def test_weighted_average_output_sizes_each_machine_for_its_own_peak():
    def costed(period_id, machine_capital, machine_annualized):
        return _target(period_id=period_id, qh=10.0).model_copy(
            update={
                "hpr_operating_cost": Value(100.0, "$/y"),
                "hpr_capital_cost": Value(sum(machine_capital), "$"),
                "hpr_annualized_capital_cost": Value(sum(machine_annualized), "$/y"),
                "hpr_machine_capital_costs": machine_capital,
                "hpr_machine_annualized_capital_costs": machine_annualized,
                "hpr_shared_design": True,
            }
        )

    # Parallel machine A peaks in winter and machine B in summer.
    output = weighted_average_output(
        [
            TargetOutput(
                name="Site",
                period_id="winter",
                targets=[costed("winter", (100.0, 10.0), (10.0, 1.0))],
            ),
            TargetOutput(
                name="Site",
                period_id="summer",
                targets=[costed("summer", (10.0, 100.0), (1.0, 10.0))],
            ),
        ],
        [1.0, 1.0],
    )
    target = output.targets[0]

    assert target.hpr_machine_capital_costs == (100.0, 100.0)
    assert target.hpr_capital_cost.value == pytest.approx(200.0)
    assert target.hpr_annualized_capital_cost.value == pytest.approx(20.0)


def test_independent_period_designs_use_the_peak_of_totals():
    # Separately optimised periods may number their machines differently,
    # so machine i is not the same unit in every period.
    def costed(period_id, machine_capital, machine_annualized):
        return _target(period_id=period_id, qh=10.0).model_copy(
            update={
                "hpr_operating_cost": Value(100.0, "$/y"),
                "hpr_capital_cost": Value(sum(machine_capital), "$"),
                "hpr_annualized_capital_cost": Value(sum(machine_annualized), "$/y"),
                "hpr_machine_capital_costs": machine_capital,
                "hpr_machine_annualized_capital_costs": machine_annualized,
                "hpr_shared_design": False,
            }
        )

    output = weighted_average_output(
        [
            TargetOutput(
                name="Site",
                period_id="winter",
                targets=[costed("winter", (100.0, 10.0), (10.0, 1.0))],
            ),
            TargetOutput(
                name="Site",
                period_id="summer",
                targets=[costed("summer", (10.0, 100.0), (1.0, 10.0))],
            ),
        ],
        [1.0, 1.0],
    )
    target = output.targets[0]

    assert target.hpr_machine_capital_costs is None
    assert target.hpr_capital_cost.value == pytest.approx(110.0)


def _per_period_design(period_id, objective, **values):
    """One period's own heat pump design (not shared), ranked on
    ``objective`` (adoption plan row 16, gap 15)."""
    fields = {
        "hpr_shared_design": False,
        "hpr_objective_name": objective,
        "hpr_utility_annualized_capital_cost": Value(0.0, "$/y"),
    }
    for field, value in values.items():
        unit = {"op": "$/y", "capital": "$", "annualized": "$/y", "load": "kW"}
        name = {
            "op": "hpr_operating_cost",
            "capital": "hpr_capital_cost",
            "annualized": "hpr_annualized_capital_cost",
            "load": "hpr_selected_load",
            "obj": "hpr_objective",
        }[field]
        fields[name] = value if field == "obj" else Value(value, unit[field])
    target = _target(period_id=period_id).model_copy(update=fields)
    return TargetOutput(name="Site", period_id=period_id, targets=[target])


def test_per_period_designs_report_a_year_total_annualised_cost():
    # Operation 1000 and 3000 $/y at weights 3 and 1 is 1500 $/y over the
    # year; the peak machine's 800 $/y capital is added, as the row's total
    # annualised cost adds it.
    output = weighted_average_output(
        [
            _per_period_design(
                "base", "total_annualised_cost", op=1000.0, annualized=500.0
            ),
            _per_period_design(
                "peak", "total_annualised_cost", op=3000.0, annualized=800.0
            ),
        ],
        [3.0, 1.0],
    )

    assert output.targets[0].hpr_weighted_objective == pytest.approx(2300.0)


def test_per_period_designs_report_a_year_payback():
    # Each period's saving is its capital over its payback: 6000 / 3 = 2000
    # and 8000 / 2 = 4000 $/y, 2500 over the year at weights 3 and 1. The
    # peak machine's 8000 $ over that saving pays back in 3.2 years.
    output = weighted_average_output(
        [
            _per_period_design("base", "payback", capital=6000.0, obj=3.0),
            _per_period_design("peak", "payback", capital=8000.0, obj=2.0),
        ],
        [3.0, 1.0],
    )

    assert output.targets[0].hpr_weighted_objective == pytest.approx(3.2)


@pytest.mark.parametrize("objective", ["least_work", "operating_cost"])
def test_per_period_designs_report_a_year_per_kw_objective(objective):
    # 0.3 kW/kW on 100 kW and 0.5 on 300 kW at weights 3 and 1: the year's
    # 90 + 150 kW over its 300 + 300 kW is 0.4, not the mean ratio's 0.35.
    output = weighted_average_output(
        [
            _per_period_design("base", objective, obj=0.3, load=100.0),
            _per_period_design("peak", objective, obj=0.5, load=300.0),
        ],
        [3.0, 1.0],
    )

    assert output.targets[0].hpr_weighted_objective == pytest.approx(0.4)


def test_machine_peaks_keep_the_configured_cost_units():
    # Report fields are in a display unit (k$), the per-machine tuples in $.
    def costed(period_id, machine_capital, machine_annualized):
        return _target(period_id=period_id, qh=10.0).model_copy(
            update={
                "hpr_operating_cost": Value(0.1, "k$/y"),
                "hpr_capital_cost": Value(sum(machine_capital) / 1000.0, "k$"),
                "hpr_annualized_capital_cost": Value(
                    sum(machine_annualized) / 1000.0, "k$/y"
                ),
                "hpr_machine_capital_costs": machine_capital,
                "hpr_machine_annualized_capital_costs": machine_annualized,
                "hpr_shared_design": True,
            }
        )

    output = weighted_average_output(
        [
            TargetOutput(
                name="Site",
                period_id="winter",
                targets=[costed("winter", (100.0, 10.0), (10.0, 1.0))],
            ),
            TargetOutput(
                name="Site",
                period_id="summer",
                targets=[costed("summer", (10.0, 100.0), (1.0, 10.0))],
            ),
        ],
        [1.0, 1.0],
    )
    target = output.targets[0]

    assert target.hpr_capital_cost.value == pytest.approx(0.2)
    assert target.hpr_capital_cost.to("$").value == pytest.approx(200.0)
    assert target.hpr_annualized_capital_cost.value == pytest.approx(0.02)
    assert target.hpr_annualized_capital_cost.to("$/y").value == pytest.approx(20.0)


def test_weighted_average_output_rejects_partially_missing_numeric_fields():
    base = TargetOutput(
        name="Site",
        period_id="base",
        targets=[_target(period_id="base", area=100.0)],
    )
    peak = TargetOutput(
        name="Site",
        period_id="peak",
        targets=[_target(period_id="peak", area=None)],
    )

    with pytest.raises(ValueError, match="partially missing field 'area'"):
        weighted_average_output([base, peak], [1.0, 1.0])


def test_the_year_leaves_out_an_exergy_that_only_one_period_has():
    # The year's summary and the export failed: "Cannot aggregate partially
    # missing field 'exergy_sources'" (review of #879).
    problem = PinchProblem("Four-stream-Yee-and-Grossmann-1990-1.json").with_periods(
        {"base": 1.0, "turndown": 0.8}, weights={"base": 0.7, "turndown": 0.3}
    )
    problem.target.exergy(period_id="base")
    problem.target.all_periods.indirect_heat_integration()

    year = problem.summary_frame(include_weighted_average=True)

    assert set(year["Period ID"]) == {WEIGHTED_AVERAGE_PERIOD_ID}
    assert set(year["Hot Utility Target"]) == {"423.00 kW"}
    assert "Exergy Sources" not in year and "ETE" not in year
    assert "147.34 kW" in set(problem.summary_frame()["Exergy Sources"])


def test_weighted_average_output_leaves_pinch_empty():
    base_target = _target(period_id="base", qh=10.0)
    peak_target = _target(period_id="peak", qh=30.0).model_copy(
        update={
            "pinch_temp": PinchTemp(
                cold_temp=None,
                hot_temp=Value(150.0, "degC"),
            )
        }
    )

    output = weighted_average_output(
        [
            TargetOutput(name="Site", period_id="base", targets=[base_target]),
            TargetOutput(name="Site", period_id="peak", targets=[peak_target]),
        ],
        [1.0, 3.0],
    )
    target = output.targets[0]

    # A weighted mean pinch is not a temperature any period pinches at.
    assert target.pinch_temp.cold_temp is None
    assert target.pinch_temp.hot_temp is None
    assert target.Qh.value == pytest.approx(25.0)


def test_weighted_summary_uses_explicit_cached_all_period_results(monkeypatch):
    root = Zone("Site")
    root.set_period_context({"base": 0, "peak": 1}, [1.0, 3.0], 2)
    child = Zone("AreaA", parent_zone=root)
    child.set_period_context(root.period_ids, [1.0, 3.0], 2)
    root.subzones["AreaA"] = child
    problem = PinchProblem()
    problem._master_zone = root
    calls = []

    def fake_execute_targeting(
        self,
        *,
        target_id,
        application_zone,
        options,
        include_subzones,
        **_kwargs,
    ):
        period_id = options["period_id"]
        calls.append((target_id, application_zone, include_subzones, period_id))
        qh = {"base": 10.0, "peak": 30.0}[period_id]
        self._results = TargetOutput(
            name="Site",
            period_id=period_id,
            targets=[_target(period_id=period_id, qh=qh)],
        )
        return SimpleNamespace(name="Site/Direct Integration")

    def fail_default_targeting(*_args, **_kwargs):
        raise AssertionError("default targeting should not run")

    monkeypatch.setattr(PinchProblem, "_execute_targeting", fake_execute_targeting)
    monkeypatch.setattr(
        PinchProblem,
        "_run_targeting_for_zone_and_subzones",
        fail_default_targeting,
    )

    problem.target.direct_heat_integration(
        zone="AreaA",
        include_subzones=True,
        period_id="peak",
    )
    problem._period_results = {
        "base": TargetOutput(
            name="Site",
            period_id="base",
            targets=[_target(period_id="base", qh=10.0)],
        ),
        "peak": TargetOutput(
            name="Site",
            period_id="peak",
            targets=[_target(period_id="peak", qh=30.0)],
        ),
    }
    frame = _build_numeric_summary_frame(
        problem._summary_results(periods="weighted_average")
    )

    assert calls == [
        (TargetType.DI.value, "AreaA", True, "peak"),
    ]
    assert frame.iloc[0]["Period ID"] == WEIGHTED_AVERAGE_PERIOD_ID
    assert frame.iloc[0]["Hot Utility Target"] == pytest.approx(25.0)
    assert problem.results.period_id == "peak"


def test_weighted_summary_replay_uses_fresh_zone_copies_and_restores_state(
    monkeypatch,
):
    root = Zone("Site")
    root.set_period_context({"base": 0, "peak": 1}, [1.0, 3.0], 2)
    root.targets["sentinel"] = object()
    problem = PinchProblem()
    problem._master_zone = root
    cached_results = TargetOutput(
        name="Site",
        period_id="peak",
        targets=[_target(period_id="peak", qh=30.0)],
    )
    recorded_spec = SimpleNamespace(surface="sentinel", options={})
    problem._results = cached_results
    problem._last_target_run_spec = recorded_spec
    seen = []

    def fake_period_output(self, spec, period_id):
        seen.append(
            (
                self._master_zone,
                self._master_zone.name,
                tuple(self._master_zone.targets),
            )
        )
        self._master_zone.name = f"mutated-{period_id}"
        self._master_zone.targets[period_id] = object()
        self._results = TargetOutput(
            name="Site",
            period_id=period_id,
            targets=[_target(period_id=period_id)],
        )
        self._last_target_run_spec = SimpleNamespace(surface=period_id, options={})
        return self._results

    monkeypatch.setattr(
        PinchProblem,
        "_target_output_for_recorded_period",
        fake_period_output,
    )

    outputs = problem._target_outputs_for_recorded_periods()

    assert [output.period_id for output in outputs] == ["base", "peak"]
    assert seen[0][0] is not seen[1][0]
    assert all(zone is not root for zone, _name, _targets in seen)
    assert [name for _zone, name, _targets in seen] == ["Site", "Site"]
    assert [targets for _zone, _name, targets in seen] == [
        ("sentinel",),
        ("sentinel",),
    ]
    assert problem._master_zone is root
    assert problem.master_zone.name == "Site"
    assert tuple(problem.master_zone.targets) == ("sentinel",)
    assert problem._results is cached_results
    assert problem._last_target_run_spec is recorded_spec


def test_weighted_summary_replay_restores_state_when_a_period_fails(monkeypatch):
    root = Zone("Site")
    root.set_period_context({"base": 0, "peak": 1}, [1.0, 3.0], 2)
    root.targets["sentinel"] = object()
    problem = PinchProblem()
    problem._master_zone = root
    cached_results = TargetOutput(
        name="Site",
        period_id="peak",
        targets=[_target(period_id="peak", qh=30.0)],
    )
    recorded_spec = SimpleNamespace(surface="sentinel", options={})
    problem._results = cached_results
    problem._last_target_run_spec = recorded_spec
    seen = []

    def fake_period_output(self, spec, period_id):
        seen.append((self._master_zone, self._master_zone.name))
        self._master_zone.name = f"mutated-{period_id}"
        self._master_zone.targets[period_id] = object()
        self._results = None
        self._last_target_run_spec = None
        if period_id == "peak":
            raise RuntimeError("period replay failed")
        return TargetOutput(
            name="Site",
            period_id=period_id,
            targets=[_target(period_id=period_id)],
        )

    monkeypatch.setattr(
        PinchProblem,
        "_target_output_for_recorded_period",
        fake_period_output,
    )

    with pytest.raises(RuntimeError, match="period replay failed"):
        problem._target_outputs_for_recorded_periods()

    assert seen[0][0] is not seen[1][0]
    assert [name for _zone, name in seen] == ["Site", "Site"]
    assert problem._master_zone is root
    assert problem.master_zone.name == "Site"
    assert tuple(problem.master_zone.targets) == ("sentinel",)
    assert problem._results is cached_results
    assert problem._last_target_run_spec is recorded_spec


@pytest.mark.parametrize(
    "source",
    [
        "crude_preheat_train_multiperiod.json",
        "zonal_site_multiperiod.json",
    ],
)
def test_weighted_summary_matches_sample_period_weights(source):
    problem = PinchProblem(source=source, project_name=source)

    period_results = problem.target.all_periods.direct_heat_integration()
    frame = _build_numeric_summary_frame(
        problem._summary_results(periods="weighted_average")
    )
    period_outputs = list(period_results.values())
    weights = list(problem.master_zone.weights)
    scope = period_outputs[0].targets[0].scope
    row = frame.loc[frame["Scope"] == scope].iloc[0]

    for column, attr_name in [
        ("Hot Utility Target", "Qh"),
        ("Cold Utility Target", "Qc"),
        ("Heat Recovery", "Qr"),
    ]:
        values = [
            float(getattr(output.targets[0], attr_name).value)
            for output in period_outputs
        ]
        expected = sum(weight * value for weight, value in zip(weights, values)) / sum(
            weights
        )
        assert row[column] == pytest.approx(expected)
    assert row["Period ID"] == WEIGHTED_AVERAGE_PERIOD_ID


def test_an_all_periods_plot_is_selected_by_zone_name_and_period():
    """Review G-PRES-2: after an all-periods run, ``zone_name="Site [peak]"``
    raised KeyError; only the full key with the target type worked."""
    problem = PinchProblem(source="crude_preheat_train_multiperiod.json")
    problem.target.all_periods.direct_heat_integration()
    peak = problem.plot.data()["Site/Direct Integration [peak]"]["graphs"]
    peak_gcc = next(g for g in peak if g["type"] == "Grand Composite Curve")

    selected = problem.plot.grand_composite_curve(
        zone_name="Site [peak]", return_graph_data=True
    )

    assert selected == peak_gcc


def test_an_all_periods_gallery_names_each_period(tmp_path):
    """Review G-PRES-2: the gallery listed three Grand Composite Curves with
    the same label, ``..._1.html`` to ``..._3.html``, and no period."""
    problem = PinchProblem(source="crude_preheat_train_multiperiod.json")
    problem.target.all_periods.direct_heat_integration()

    index = problem.plot.export_gallery(
        tmp_path,
        plot=problem.plot.grand_composite_curve,
        include_plotlyjs="cdn",
    )

    stems = sorted(path.stem for path in tmp_path.glob("*.html") if path != index)
    assert [any(period in stem for stem in stems) for period in PERIODS] == [
        True
    ] * len(PERIODS)
    assert all(f"[{period}]" in index.read_text() for period in PERIODS)


PERIODS = ("turndown", "base", "peak")


def test_weighted_summary_surfaces_metrics_report_and_export(tmp_path):
    problem = PinchProblem(
        source="crude_preheat_train_multiperiod.json",
        project_name="weighted_summary_export",
    )

    problem.target.all_periods.direct_heat_integration()
    metrics = problem.metrics(include_weighted_average=True)
    report = problem.report(include_weighted_average=True)
    export_path = problem.export_excel(tmp_path, include_weighted_average=True)

    assert metrics
    assert {metric.period_id for metric in metrics} == {WEIGHTED_AVERAGE_PERIOD_ID}
    assert report.targets[0].period_id == WEIGHTED_AVERAGE_PERIOD_ID
    workbook = openpyxl.load_workbook(export_path, read_only=True)
    try:
        summary = workbook["Summary"]
        headers = [cell.value for cell in next(summary.iter_rows(max_row=1))]
        period_id_col = headers.index("Period ID") + 1
        assert summary.cell(row=2, column=period_id_col).value == (
            WEIGHTED_AVERAGE_PERIOD_ID
        )
    finally:
        workbook.close()


def test_ratio_of_totals_converts_basis_units_between_periods():
    # 1000 kW and 1 MW are the same exergy, so the periods weigh equally.
    targets = [
        SimpleNamespace(
            period_id="base",
            period_idx=None,
            ETE=0.4,
            exergy_sources=Value(1000.0, "kW"),
        ),
        SimpleNamespace(
            period_id="peak", period_idx=None, ETE=0.8, exergy_sources=Value(1.0, "MW")
        ),
    ]

    value = aggregation._ratio_of_totals(
        targets, "ETE", "exergy_sources", np.array([1.0, 1.0]), basis_is_numerator=False
    )

    assert value == pytest.approx(0.6)


def test_ratio_of_totals_warns_about_periods_without_a_basis():
    targets = [
        SimpleNamespace(
            period_id="base", period_idx=None, ETE=0.4, exergy_sources=Value(10.0, "kW")
        ),
        SimpleNamespace(
            period_id="peak", period_idx=None, ETE=0.8, exergy_sources=None
        ),
    ]

    with pytest.warns(UserWarning, match="period\\(s\\) peak has no exergy_sources"):
        value = aggregation._ratio_of_totals(
            targets,
            "ETE",
            "exergy_sources",
            np.array([1.0, 1.0]),
            basis_is_numerator=False,
        )

    assert value == pytest.approx(0.4)


def test_all_period_targets_report_each_utility_duty_for_their_own_period():
    base = PinchProblem("Four-stream-Yee-and-Grossmann-1990-1.json")
    source = base.to_problem_json()
    source["options"]["PROBLEM_PERIOD_IDS"] = ["base", "turndown"]
    source["options"]["PROBLEM_PERIOD_WEIGHTS"] = [0.7, 0.3]
    for stream in source["streams"]:
        duty = stream["heat_flow"]
        stream["heat_flow"] = {
            "values": [duty["value"], 0.8 * duty["value"]],
            "unit": duty["unit"],
        }
        stream["heat_capacity_flowrate"] = None
    problem = PinchProblem(source)

    period_outputs = problem.target.all_periods.all_heat_integration()

    for output in period_outputs.values():
        for target in output.targets:
            hot_duty = sum(u.heat_flow.value for u in target.hot_utilities)
            cold_duty = sum(u.heat_flow.value for u in target.cold_utilities)
            assert hot_duty == pytest.approx(target.Qh.value, abs=1e-6)
            assert cold_duty == pytest.approx(target.Qc.value, abs=1e-6)


def test_plots_read_each_period_graphs_after_an_all_period_run():
    problem = PinchProblem(source="crude_preheat_train_multiperiod.json")

    problem.target.all_periods.direct_heat_integration()
    catalog = problem.plot.catalog()

    assert set(catalog["Period ID"]) == set(problem.period_ids)
    assert len(catalog) == len(problem.period_ids) * len(
        catalog.loc[catalog["Period ID"] == "base"]
    )


def test_a_single_period_run_keeps_the_all_period_analysis_for_reports():
    problem = PinchProblem(source="crude_preheat_train_multiperiod.json")
    problem.target.all_periods.direct_heat_integration()

    problem.target.direct_heat_integration(period_id="turndown")
    report = problem.report(include_periods=True)

    assert {row.period_id for row in report.targets} == set(problem.period_ids)


def test_period_export_keeps_the_all_period_tables_after_a_single_period_run(
    tmp_path,
):
    problem = PinchProblem(source="crude_preheat_train_multiperiod.json")
    problem.target.all_periods.direct_heat_integration()
    batch_path = problem.export_excel(tmp_path / "batch", include_periods=True)

    problem.target.all_heat_integration(period_id="base")
    later_path = problem.export_excel(tmp_path / "later", include_periods=True)

    def sheet_names(path):
        workbook = openpyxl.load_workbook(path, read_only=True)
        try:
            return workbook.sheetnames
        finally:
            workbook.close()

    assert sheet_names(later_path) == sheet_names(batch_path)


def _workbook(path):
    workbook = openpyxl.load_workbook(path, read_only=True)
    try:
        summary = workbook["Summary"]
        header = next(summary.iter_rows(max_row=1, values_only=True))
        period_column = header.index("Period ID")
        periods = [
            row[period_column]
            for row in summary.iter_rows(min_row=2, values_only=True)
            if row[period_column] is not None
        ]
        return workbook.sheetnames, periods
    finally:
        workbook.close()


def test_export_after_only_an_all_period_run_writes_every_period(tmp_path):
    problem = PinchProblem(source="crude_preheat_train_multiperiod.json")
    problem.target.all_periods.direct_heat_integration()

    path = problem.export_excel(tmp_path / "default")

    expected = problem.export_excel(
        tmp_path / "periods", include_periods=True, include_weighted_average=True
    )
    sheets, periods = _workbook(path)
    assert (sheets, periods) == _workbook(expected)
    assert periods == [*problem.period_results, "weighted_average"]


def test_export_after_a_single_period_run_writes_that_run_only(tmp_path):
    problem = PinchProblem(source="crude_preheat_train_multiperiod.json")
    problem.target.all_periods.direct_heat_integration()
    problem.target.direct_heat_integration(period_id="base")

    sheets, periods = _workbook(problem.export_excel(tmp_path))

    assert periods == ["base"]
    assert len(sheets) == 3


def _publish_periods_like_a_placement_case(problem, period_ids):
    """Keep only ``period_ids``, in that order, as a placement case does."""
    outputs = dict(problem._period_results)
    states = dict(problem._period_result_states)
    problem._period_results = {pid: outputs[pid] for pid in period_ids}
    problem._period_result_states = {pid: states[pid] for pid in period_ids}


def _weighted_qh_by_period_id(problem, period_ids):
    weights = dict(zip(problem.period_ids, problem.master_zone.weights, strict=True))
    qh = {
        pid: float(problem._period_results[pid].targets[0].Qh.value)
        for pid in period_ids
    }
    return sum(weights[pid] * qh[pid] for pid in period_ids) / sum(
        weights[pid] for pid in period_ids
    )


def test_weighted_summary_pairs_weights_with_periods_by_id():
    problem = PinchProblem(source="crude_preheat_train_multiperiod.json")
    problem.target.all_periods.direct_heat_integration()
    _publish_periods_like_a_placement_case(problem, ("peak", "turndown", "base"))
    expected = _weighted_qh_by_period_id(problem, ("peak", "turndown", "base"))

    summary = problem._summary_results(periods="weighted_average")

    assert float(summary.targets[0].Qh.value) == pytest.approx(expected, rel=1e-9)
    combined = problem._summary_results(periods="all")
    assert list(dict.fromkeys(t.period_id for t in combined.targets)) == [
        "turndown",
        "base",
        "peak",
    ]


def test_a_period_subset_summarises_reports_and_exports(tmp_path):
    problem = PinchProblem(source="crude_preheat_train_multiperiod.json")
    problem.target.all_periods.direct_heat_integration()
    _publish_periods_like_a_placement_case(problem, ("peak", "base"))
    expected = _weighted_qh_by_period_id(problem, ("base", "peak"))

    summary = problem._summary_results(periods="weighted_average")
    report = problem.report(include_weighted_average=True)
    export_path = problem.export_excel(tmp_path, include_weighted_average=True)

    assert float(summary.targets[0].Qh.value) == pytest.approx(expected, rel=1e-9)
    assert report.targets[0].period_id == WEIGHTED_AVERAGE_PERIOD_ID
    assert export_path.exists()


def test_a_single_period_call_finds_that_periods_retained_state():
    problem = PinchProblem(source="crude_preheat_train_multiperiod.json")
    for period_id in ("turndown", "base", "peak"):
        problem.target.direct_heat_integration(period_id=period_id)

    problem.target.exergy(period_id="turndown")

    assert problem.results.period_id == "turndown"
    expected = PinchProblem(source="crude_preheat_train_multiperiod.json")
    expected.target.direct_heat_integration(period_id="turndown")
    expected.target.exergy(period_id="turndown")
    assert [t.model_dump(exclude={"provenance"}) for t in problem.results.targets] == [
        t.model_dump(exclude={"provenance"}) for t in expected.results.targets
    ]


def test_weighted_turbine_efficiency_is_total_work_over_isentropic_work():
    # Period a runs the turbine at 80 %; in period b it is idle (no work, and
    # the turbine reports 0 % efficiency), which must not halve the summary.
    working = _target(period_id="a", qh=10.0).model_copy(
        update={
            "work_target": Value(100.0, "kW"),
            "turbine_efficiency_target": Value(80.0, "%"),
        }
    )
    idle = _target(period_id="b", qh=10.0).model_copy(
        update={
            "work_target": Value(0.0, "kW"),
            "turbine_efficiency_target": Value(0.0, "%"),
        }
    )

    summary = weighted_average_output(
        [
            TargetOutput(name="Site", period_id="a", targets=[working]),
            TargetOutput(name="Site", period_id="b", targets=[idle]),
        ],
        [0.5, 0.5],
    )

    assert summary.targets[0].turbine_efficiency_target.value == pytest.approx(80.0)
