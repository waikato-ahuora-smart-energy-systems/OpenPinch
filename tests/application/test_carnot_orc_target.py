"""Public ORC targeting through ``problem.target.carnot_orc``."""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.domain.enums import TargetType
from OpenPinch.domain.targets import DirectOrcTarget


def _problem(*, hot_duty: float = 20000.0) -> PinchProblem:
    # A hot stream with far more heat than the cold stream needs, so most of
    # it is surplus below the pinch.
    return PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Hot",
                    "t_supply": 250.0,
                    "t_target": 40.0,
                    "heat_flow": hot_duty,
                },
                {
                    "zone": "Site",
                    "name": "Cold",
                    "t_supply": 20.0,
                    "t_target": 200.0,
                    "heat_flow": 5000.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 270.0, "t_target": 269.9},
                {"name": "CU", "type": "Cold", "t_supply": 15.0, "t_target": 15.1},
            ],
        },
        project_name="Site",
    )


@pytest.mark.process_pools
def test_carnot_orc_turns_surplus_into_power_without_extra_hot_utility():
    problem = _problem()
    base = problem.target.direct_heat_integration()

    target = problem.target.carnot_orc(stages=2, maximum_iterations=50)

    assert isinstance(target, DirectOrcTarget)
    assert target.type == TargetType.DORC.value
    assert target.orc_n_stages == 2
    assert target.orc_net_power > 0.0
    assert target.orc_total_annualized_cost_change < 0.0
    assert target.orc_heat_in == pytest.approx(
        target.orc_net_power + target.orc_condenser_duty
    )
    assert target.hot_utility_target == pytest.approx(base.hot_utility_target)
    assert target.cold_utility_target == pytest.approx(
        base.cold_utility_target - target.orc_net_power, rel=1e-8
    )
    assert all(t > 30.0 for t in target.orc_evaporating_temperatures)


def test_an_orc_target_carries_the_streams_of_its_machine():
    target = _problem().target.carnot_orc(stages=2, maximum_iterations=20)

    heat_in, supplies = [], []
    for stream in target.orc_cold_streams:
        heat_in.append(float(stream.heat_flow[0]))
        supplies.append(float(stream.supply_temperature[0]))
        assert stream.target_temperature[0] > stream.supply_temperature[0]
    (condenser,) = target.orc_hot_streams

    assert sum(heat_in) == pytest.approx(target.orc_heat_in)
    assert sorted(supplies) == pytest.approx(
        sorted(target.orc_evaporating_temperatures)
    )
    assert float(condenser.heat_flow[0]) == pytest.approx(target.orc_condenser_duty)
    assert float(condenser.supply_temperature[0]) == 30.0


def test_exergy_stands_on_the_target_of_an_orc():
    # It was refused: "Unsupported exergy base_target_type 'Direct ORC'".
    problem = _problem()
    base = problem.target.exergy(base_target=problem.target.direct_heat_integration())
    orc = problem.target.carnot_orc(stages=2, maximum_iterations=20)

    target = problem.target.exergy(base_target=orc)

    assert target.type == TargetType.DORC.value
    assert 0.0 < target.ETE < 1.0
    # The ORC takes most of the surplus's exergy, and adds no heating.
    assert target.exergy_sources < 0.5 * base.exergy_sources
    assert target.exergy_sinks == pytest.approx(base.exergy_sinks, abs=1e-6)
    destroyed = target.exergy_released * (1.0 - target.ETE)
    assert destroyed < base.exergy_released * (1.0 - base.ETE)


def test_carnot_orc_settings_reach_the_design():
    problem = _problem()

    target = problem.target.carnot_orc(
        condensing_temperature=40.0,
        minimum_lift=20.0,
        load_fraction=0.5,
        maximum_iterations=50,
    )

    base = problem.target.direct_heat_integration()
    assert target.orc_condensing_temperature == 40.0
    assert min(target.orc_evaporating_temperatures) >= 60.0 - 1e-9
    assert target.orc_heat_in <= 0.5 * base.cold_utility_target + 1e-6


def test_no_surplus_below_the_pinch_gives_the_case_with_the_reason():
    # It gave None.
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Cold",
                    "t_supply": 20.0,
                    "t_target": 200.0,
                    "heat_flow": 5000.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 270.0, "t_target": 269.9},
                {"name": "CU", "type": "Cold", "t_supply": 15.0, "t_target": 15.1},
            ],
        },
        project_name="Site",
    )

    with pytest.warns(UserWarning, match="1 of 1 targets have no machine"):
        target = problem.target.carnot_orc()

    assert target.no_machine_reason == (
        "Site has no surplus heat below its pinch (0 kW)."
    )
    assert target.orc_net_power == 0.0
    assert target.hot_utility_target == pytest.approx(5000.0)


@pytest.mark.parametrize("method", ["carnot_orc", "organic_rankine_cycle"])
def test_a_surplus_too_cold_for_an_orc_gives_the_case_with_the_reason(method):
    # It raised an error.
    problem = _problem()

    with pytest.warns(UserWarning, match="1 of 1 targets have no machine"):
        target = getattr(problem.target, method)(condensing_temperature=245.0)

    assert target.no_machine_reason.startswith("Site, with 15000 kW of surplus heat")
    assert "the 245 degC condensing temperature" in target.no_machine_reason
    assert target.orc_net_power == 0.0


def test_where_no_orc_pays_the_target_is_the_case_with_the_reason():
    # It raised an error, which ended a call for many zones or periods.
    problem = _problem()
    base = problem.target.direct_heat_integration()

    with pytest.warns(UserWarning, match="1 of 1 targets have no machine"):
        target = problem.target.carnot_orc(
            options={"COSTING_ORC_EQUIPMENT_COST": 1e12},
            maximum_iterations=20,
        )

    assert target.no_machine_reason.startswith("Site, with ")
    assert "of surplus heat: No beneficial ORC" in target.no_machine_reason
    assert target.orc_n_stages == 0
    assert target.orc_net_power == target.orc_total_annualized_cost_change == 0.0
    assert float(target.utility_cost) == pytest.approx(float(base.utility_cost))
    assert target.cold_utility_target == pytest.approx(base.cold_utility_target)


def test_orc_results_are_reported_with_units():
    problem = _problem()
    target = problem.target.carnot_orc(maximum_iterations=50)

    rows = [
        row
        for row in problem.results.targets
        if row.target_method == "Organic Rankine Cycle"
    ]

    assert len(rows) == 1
    row = rows[0]
    assert row.orc_model == "carnot"
    assert row.orc_net_power.unit == "kW"
    assert row.orc_net_power.value == pytest.approx(target.orc_net_power)
    assert row.orc_thermal_efficiency.unit == "%"
    assert row.orc_thermal_efficiency.value == pytest.approx(
        100.0 * target.orc_thermal_efficiency
    )
    assert row.orc_total_annualized_cost_change.unit == "$/y"
    assert row.orc_evaporating_temperatures == target.orc_evaporating_temperatures
    assert row.Qc.value == pytest.approx(target.cold_utility_target)


def test_simulated_orc_reports_its_fluid_and_beats_no_orc():
    pytest.importorskip("CoolProp")
    problem = _problem()
    base = problem.target.direct_heat_integration()

    target = problem.target.organic_rankine_cycle(
        fluids=["Isopentane"],
        stages=1,
        maximum_restarts=2,
        maximum_iterations=40,
    )

    assert target.orc_model == "simulated"
    assert target.orc_fluid == "Isopentane"
    assert target.orc_net_power > 0.0
    assert target.orc_total_annualized_cost_change < 0.0
    assert target.hot_utility_target == pytest.approx(base.hot_utility_target)
    assert target.cold_utility_target == pytest.approx(
        base.cold_utility_target - target.orc_net_power, rel=1e-8, abs=1e-6
    )
    row = next(
        row
        for row in problem.results.targets
        if row.target_method == "Organic Rankine Cycle"
    )
    assert row.orc_fluid == "Isopentane"


def test_orc_graphs_show_the_gcc_and_net_loads_with_the_orc():
    from OpenPinch.domain.enums import GraphType, ProblemTableLabel

    problem = _problem()
    target = problem.target.carnot_orc(stages=2, maximum_iterations=50)

    gcc = target.graphs[GraphType.GCC_ORC.value]
    nlp = target.graphs[GraphType.NLP_ORC.value]
    # The ORC lowers the cascade by exactly the heat it takes, all of it below
    # its hottest evaporator, and none of it above the pinch.
    drop = gcc[ProblemTableLabel.H_NET_A] - gcc[ProblemTableLabel.H_NET_ORC]
    assert drop.max() == pytest.approx(target.orc_heat_in)
    assert drop.min() == pytest.approx(0.0, abs=1e-9)
    assert gcc[ProblemTableLabel.H_NET_ORC].min() >= -1e-6
    evaporators = nlp[ProblemTableLabel.H_COLD_ORC]
    assert evaporators.max() == pytest.approx(0.0, abs=1e-9)
    assert evaporators.min() == pytest.approx(-target.orc_heat_in)

    for plot, kind in (
        (problem.plot.grand_composite_curve_with_orc, GraphType.GCC_ORC),
        (problem.plot.net_load_profiles_with_orc, GraphType.NLP_ORC),
    ):
        graph = plot(return_graph_data=True)
        assert graph["type"] == kind.value
        assert graph["segments"]


@pytest.mark.process_pools
def test_a_condenser_colder_than_every_cold_utility_is_warned():
    # Review finding 74 (G-UTIL-14): with the only cold utility at 40 to
    # 50 C, condensing at 30 C was accepted silently and gave the same result
    # as cooling water at 15 C; nothing on the site can take that heat.
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Hot",
                    "t_supply": 250.0,
                    "t_target": 60.0,
                    "heat_flow": 20000.0,
                },
                {
                    "zone": "Site",
                    "name": "Cold",
                    "t_supply": 20.0,
                    "t_target": 200.0,
                    "heat_flow": 5000.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 270.0, "t_target": 269.9},
                {"name": "Tower", "type": "Cold", "t_supply": 40.0, "t_target": 50.0},
            ],
        },
        project_name="Site",
    )

    with pytest.warns(UserWarning, match="ORC_T_COND"):
        problem.target.carnot_orc(stages=1, maximum_iterations=20)


@pytest.mark.process_pools
def test_the_condenser_check_reads_a_multiperiod_cold_utility_for_its_period():
    # Codex review of #688: a cold utility with per-period temperatures made
    # the condenser check convert a multiperiod Value to one float and fail.
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Hot",
                    "t_supply": 250.0,
                    "t_target": 60.0,
                    "heat_flow": 20000.0,
                },
                {
                    "zone": "Site",
                    "name": "Cold",
                    "t_supply": 20.0,
                    "t_target": 200.0,
                    "heat_flow": 5000.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 270.0, "t_target": 269.9},
                {
                    "name": "Tower",
                    "type": "Cold",
                    "t_supply": {"values": [40.0, 15.0], "unit": "degC"},
                    "t_target": {"values": [50.0, 25.0], "unit": "degC"},
                },
            ],
            "options": {"PROBLEM_PERIOD_IDS": ["summer", "winter"]},
        },
        project_name="Site",
    )

    with pytest.warns(UserWarning, match="ORC_T_COND"):
        problem.target.carnot_orc(stages=1, maximum_iterations=20, period_id="summer")


@pytest.mark.process_pools
def test_a_shared_multiperiod_orc_is_one_machine_in_every_period():
    # Review finding 74 (G-UTIL-16): on the multiperiod crude preheat train
    # each period was a machine of its own (evaporating at 102.27, 90.0 and
    # 82.64 C, each with its own capital and a full year's cost). With
    # ORC_MULTIPERIOD_OPTIMIZATION_ENABLED every period reports one machine,
    # its capital and the year's cost, and its own operation of it.
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    problem.update_options({"ORC_MULTIPERIOD_OPTIMIZATION_ENABLED": True})

    targets = {
        period: problem.target.carnot_orc(maximum_iterations=40, period_id=period)
        for period in ("turndown", "base", "peak")
    }

    first = targets["turndown"]
    for target in targets.values():
        assert target.orc_evaporating_temperatures == pytest.approx(
            first.orc_evaporating_temperatures
        )
        assert target.orc_capital_cost == pytest.approx(first.orc_capital_cost)
        assert target.orc_total_annualized_cost_change == pytest.approx(
            first.orc_total_annualized_cost_change
        )
    assert first.orc_total_annualized_cost_change < 0.0


@pytest.mark.process_pools
def test_a_shared_orc_idles_in_a_period_with_no_surplus():
    # Codex review of #689: with a shared machine installed, a period with no
    # surplus below its pinch returned None, so its row was dropped from the
    # weighted summaries. It reports the machine idle: no heat, no power, and
    # the installed capital and the year's cost.
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Hot",
                    "t_supply": 250.0,
                    "t_target": 60.0,
                    "heat_flow": {"values": [20000.0, 1000.0], "unit": "kW"},
                },
                {
                    "zone": "Site",
                    "name": "Cold",
                    "t_supply": 20.0,
                    "t_target": 200.0,
                    "heat_flow": 5000.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 270.0, "t_target": 269.9},
                {"name": "CU", "type": "Cold", "t_supply": 15.0, "t_target": 15.1},
            ],
            "options": {
                "PROBLEM_PERIOD_IDS": ["busy", "idle"],
                "ORC_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
            },
        },
        project_name="Site",
    )

    busy = problem.target.carnot_orc(maximum_iterations=40, period_id="busy")
    idle = problem.target.carnot_orc(maximum_iterations=40, period_id="idle")

    assert idle is not None
    assert idle.orc_heat_in == 0.0
    assert idle.orc_net_power == 0.0
    assert idle.orc_capital_cost == pytest.approx(busy.orc_capital_cost)
    assert idle.orc_total_annualized_cost_change == pytest.approx(
        busy.orc_total_annualized_cost_change
    )


@pytest.mark.process_pools
def test_a_shared_multiperiod_simulated_orc_is_one_machine_in_every_period():
    pytest.importorskip("CoolProp")
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    problem.update_options({"ORC_MULTIPERIOD_OPTIMIZATION_ENABLED": True})

    targets = {
        period: problem.target.organic_rankine_cycle(
            fluids=["Isopentane"], maximum_iterations=30, period_id=period
        )
        for period in ("turndown", "peak")
    }

    turndown, peak = targets["turndown"], targets["peak"]
    assert turndown.orc_fluid == peak.orc_fluid == "Isopentane"
    assert turndown.orc_evaporating_temperatures == pytest.approx(
        peak.orc_evaporating_temperatures
    )
    assert turndown.orc_superheat == pytest.approx(peak.orc_superheat)
    assert turndown.orc_capital_cost == pytest.approx(peak.orc_capital_cost)
    assert turndown.orc_total_annualized_cost_change == pytest.approx(
        peak.orc_total_annualized_cost_change
    )
