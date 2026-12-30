"""A refrigeration target's streams join a design case.

with_heat_pump_streams took heat pump targets only (review finding 38, row
10.9). A refrigerator's condenser and evaporator streams are marked with
the machine's refrigeration duty, so a condenser may reject to cold
utility (row 10.8), and the heat its condensers reject to air is the
machine's ambient sink (row 10.7).
"""

from __future__ import annotations

import warnings

import pytest

from OpenPinch import PinchProblem
from tests.support.sample_cases import without_cooling_water

pytestmark = [
    pytest.mark.heat_at_electricity_price,
    pytest.mark.carnot_lift_unlimited,
]


def test_a_refrigerators_streams_and_the_air_it_rejects_to_join_the_case():
    # With ambient at 60 C, air is a sink for heat the refrigerator rejects.
    problem = PinchProblem(without_cooling_water(), project_name="Air")
    problem.update_options({"HPR_AMBIENT_AIR_ENABLED": True, "ENV_TEMPERATURE": 60.0})
    target = problem.target.carnot_refrigeration(
        condensers=1,
        evaporators=1,
        maximum_restarts=1,
        maximum_iterations=20,
        maximum_evaluations=50,
    )

    case = problem.with_heat_pump_streams(target, machine="R1")

    marks = {
        record["name"]: record
        for record in case.to_problem_json()["streams"]
        if record.get("heat_pump")
    }
    roles = sorted(record["heat_pump"]["role"] for record in marks.values())
    assert roles == ["ambient_sink", "condenser", "evaporator"]
    assert {record["heat_pump"]["duty"] for record in marks.values()} == {
        "refrigeration"
    }
    (sink,) = [r for r in marks.values() if r["heat_pump"]["role"] == "ambient_sink"]
    assert sink["heat_flow"]["value"] == pytest.approx(
        target.hpr_details.Q_amb_cold_condenser
    )


def test_a_shared_machines_condenser_air_carries_each_periods_duty():
    # A shared design's period outputs hold the condensers' air duty alone
    # (Q_amb_cold_condenser); the air is the target's own cold air stream at
    # each period's duty. A solved case is not used: on basic_pinch the
    # shared refrigerator condenses into the process, rejecting none to air.
    from types import SimpleNamespace

    from OpenPinch.application.workflows.case_derivation import (
        _period_heat_pump_streams,
    )
    from OpenPinch.domain.stream import Stream

    air = Stream(
        name="AIR_C1",
        supply_temperature=59.99,
        target_temperature=60.0,
        heat_flow=500.0,
        delta_t_contribution=10.0,
    )
    outputs = {
        period: {
            "hpr_hot_streams": {},
            "hpr_cold_streams": {},
            "Q_amb_hot": 0.0,
            "Q_amb_cold": 500.0,
            "Q_amb_cold_condenser": rejected,
        }
        for period, rejected in (("low", 120.0), ("high", 300.0))
    }
    target = SimpleNamespace(
        hpr_details=SimpleNamespace(period_outputs=outputs, amb_streams={"AIR_C1": air})
    )

    found = _period_heat_pump_streams(target, ["low", "high"])

    (each,) = found["ambient_sink"].values()
    assert [float(s.heat_flow.value) for s in each] == [120.0, 300.0]
    assert [float(s.supply_temperature.value) for s in each] == [59.99, 59.99]


def _refrigerator_design_case():
    from OpenPinch.application.workflows.heat_pump_design import (
        heat_pump_design_case,
    )

    problem = PinchProblem(without_cooling_water(), project_name="Air")
    problem.update_options({"HPR_AMBIENT_AIR_ENABLED": True, "ENV_TEMPERATURE": 60.0})

    run = heat_pump_design_case(
        problem,
        1.0,
        duty="refrigeration",
        levels={"condensers": 1, "evaporators": 1},
        search={"restarts": 1, "iterations": 20, "evaluations": 50},
        # The case's own prices, which a design otherwise draws the ratios
        # from, make no refrigerator worth its work on basic_pinch.
        options={
            "COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE": 1.0,
            "COSTING_HPR_PRICE_RATIO_COOLING_WATER_TO_ELE": 1.0,
        },
        machine="R1",
    )
    return run


def test_a_design_case_can_hold_a_refrigerator():
    run = _refrigerator_design_case()

    assert run.target.type == "Direct Refrigeration"
    marks = [
        record["heat_pump"]
        for record in run.case.to_problem_json()["streams"]
        if record.get("heat_pump")
    ]
    assert {mark["duty"] for mark in marks} == {"refrigeration"}


def test_a_design_case_raises_no_warning_about_the_targets_it_reads():
    # The cooling its evaporator serves is read at the copy's own settings, not
    # the heat pump call's, which must not unsettle the machine's target there.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _refrigerator_design_case()

    assert not [w for w in caught if "changed the target" in str(w.message)]


def test_a_refrigerator_is_recorded_at_the_utility_bill_of_its_target():
    # The target's bill is the machine's electricity, the heat it rejects to
    # air and what the process still buys, 30 $/MWh of steam and 100 of
    # cooling: the network's machine leaves no part of it out (V-04).
    run = _refrigerator_design_case()
    target, record = run.target, run.record
    hours = target.config.costing.annual_op_time
    process = (
        30.0 * target.hot_utility_target
        + 100.0 * (target.cold_utility_target - record.rejected_heat)
    ) / 1000.0

    assert record.rejected_heat == pytest.approx(
        target.hpr_details.Q_amb_cold_condenser
    )
    assert record.operating_cost + process * hours == pytest.approx(
        target.utility_cost * hours, rel=1e-6
    )


def test_a_direct_target_of_a_refrigerators_case_pays_for_its_heat_to_air():
    # The case holds the air the machine rejects to as a cold stream, which
    # took that heat for nothing: it costs the case's 100 $/MWh, in the
    # site's targets too, beside 30 of steam and 100 of cooling.
    run = _refrigerator_design_case()

    for target in (
        run.case.target.direct_heat_integration(),
        run.case.target.total_site_heat_integration(),
    ):
        bill = (
            30.0 * target.hot_utility_target
            + 100.0 * (target.cold_utility_target + run.record.rejected_heat)
        ) / 1000.0
        assert target.utility_cost == pytest.approx(bill, rel=1e-6), target.type
        assert target.calc_utility_cost() == pytest.approx(bill, rel=1e-6)


def test_a_refrigerators_case_at_a_moved_point_records_its_cooling_cop():
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )
    from OpenPinch.application.workflows.heat_pump_free import run_at_point

    run = _refrigerator_design_case()
    start = design_point(run.target)
    point = start.model_copy(
        update={
            "evaporators": tuple(
                level.model_copy(update={"duty": 0.8 * level.duty})
                for level in start.evaporators
            ),
            "air_duty": 0.8 * start.air_duty,
        }
    )
    performance = evaluate_design_point(point)

    moved = run_at_point(run, start, point, performance)

    cooling = sum(level.duty for level in performance.evaporators)
    assert moved.record.cop == pytest.approx(cooling / performance.work, rel=1e-9)
    assert moved.record.load_fraction == pytest.approx(
        0.8 * run.record.load_fraction, rel=1e-6
    )


def test_a_refrigerator_over_two_periods_is_recorded_on_its_cooling():
    # 1,000 and 600 kW of cooling: 800 kW over the year's mean work.
    from OpenPinch.application.workflows.heat_pump_design import (
        heat_pump_design_case,
    )
    from tests.application.test_refrigerator_at_its_bill import _chilled_load

    run = heat_pump_design_case(
        _chilled_load(200.0, several=True),
        1.0,
        duty="refrigeration",
        levels={"condensers": 1, "evaporators": 1},
        search={"restarts": 0, "evaluations": 1},
        machine="R1",
    )

    assert run.record.duty_by_period == pytest.approx((1000.0, 600.0))
    assert run.record.cop == pytest.approx(800.0 / run.record.work)


def test_a_design_case_refuses_a_refrigerator_on_the_utility_system():
    from OpenPinch.application.workflows.heat_pump_design import (
        heat_pump_design_case,
    )

    problem = PinchProblem(
        "OpenPinch/tutorials/sample_cases/basic_pinch.json", project_name="Air"
    )

    with pytest.raises(ValueError, match="refrigerator.*on the process"):
        heat_pump_design_case(problem, 1.0, duty="refrigeration", placement="utility")


def test_a_designs_heat_pump_argument_takes_a_duty():
    from OpenPinch.application.workflows.heat_pump_design import heat_pump_request

    request = heat_pump_request({"cycle": "carnot", "duty": "refrigeration"})

    assert request == {"cycle": "carnot", "duty": "refrigeration"}


def test_a_refrigerator_is_tried_at_the_kinks_of_the_cooling_profile():
    # Without a load a design tries each logical load fraction; a
    # refrigerator's are the refrigeration source profile's, not the heat
    # pump sink profile's.
    from OpenPinch.application.workflows.heat_pump_design import _load_fractions

    problem = PinchProblem(
        "OpenPinch/tutorials/sample_cases/basic_pinch.json", project_name="Air"
    )
    cooling = sorted(
        {
            round(float(fraction), 6)
            for result in problem.target.all_periods.hpr_load_kinks(
                is_refrigeration=True
            ).values()
            for fraction in result.logical_load_fractions
        }
    )

    assert _load_fractions(problem, refrigeration=True) == cooling
    assert _load_fractions(problem) != cooling


def test_a_trimmed_refrigerator_trims_the_air_it_rejects_to():
    # A case with no network is designed again with the machine trimmed
    # (HEAT_PUMP_TRIM); the air sink meets the condensers alone, so it is
    # trimmed with them or the retry cannot balance.
    from OpenPinch.application.workflows import heat_pump_design

    run = _refrigerator_design_case()

    def flows(case):
        return {
            record["heat_pump"]["role"]: record["heat_flow"]["value"]
            for record in case.to_problem_json()["streams"]
            if record.get("heat_pump")
        }

    scale = 1.0 - heat_pump_design.HEAT_PUMP_TRIM
    trimmed = heat_pump_design._trimmed(run, scale)

    full = flows(run.case)
    assert "ambient_sink" in full
    assert flows(trimmed.case) == pytest.approx(
        {role: flow * scale for role, flow in full.items()}
    )
