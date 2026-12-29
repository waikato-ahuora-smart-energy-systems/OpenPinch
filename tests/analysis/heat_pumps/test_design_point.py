"""A heat pump's design point, evaluated on its own.

The free heat pump in evolution (row 10.10, the 2026-11-25 plan's row 6.1)
moves a machine's temperatures and size and checks each point it reaches on
the actual cycle. The check is an interface: a design point in (the cycle,
each level's temperature and duty, the cycle's own design variables and its
settings), the work, each level's duty, the condenser and evaporator streams
and the air duty out, all plain values, so a remote model can stand behind
it. The default evaluator solves the machine with the cycle the target used.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch import PinchProblem
from tests.support.sample_cases import without_cooling_water

pytestmark = [
    pytest.mark.heat_at_electricity_price,
    pytest.mark.carnot_lift_unlimited,
]

BASIC_PINCH = "OpenPinch/tutorials/sample_cases/basic_pinch.json"


def _streams(collection) -> list[float]:
    def values(part) -> list[float]:
        return [
            float(part.supply_temperature.value),
            float(part.target_temperature.value),
            float(part.heat_flow.value),
            float(part.heat_transfer_coefficient.value),
        ]

    return [
        value
        for _key, stream in collection.items()
        for part in (stream, *(stream.segments if stream.has_segments else ()))
        for value in values(part)
    ]


def _profiles(profiles) -> list[float]:
    return [
        value
        for profile in profiles
        for part in (profile, *profile.segments)
        for value in (
            part.supply_temperature,
            part.target_temperature,
            part.heat_flow,
            part.heat_transfer_coefficient,
        )
    ]


def _assert_reproduces(target, performance) -> None:
    details = target.hpr_details
    assert performance.work == pytest.approx(float(details.w_net))
    assert sum(level.duty for level in performance.condensers) == pytest.approx(
        sum(float(s.heat_flow.value) for _k, s in target.hpr_hot_streams.items())
    )
    assert _profiles(performance.condenser_streams) == pytest.approx(
        _streams(target.hpr_hot_streams)
    )
    assert _profiles(performance.evaporator_streams) == pytest.approx(
        _streams(target.hpr_cold_streams)
    )
    assert performance.air_duty == pytest.approx(float(details.Q_amb_hot))


def test_a_carnot_target_evaluated_at_its_own_point_reproduces_it():
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignPoint

    problem = PinchProblem(BASIC_PINCH, project_name="Point")
    target = problem.target.carnot_heat_pump(
        condensers=1, evaporators=1, maximum_restarts=0, maximum_evaluations=50
    )

    point = design_point(target)
    # Values only: the point goes to a remote model and back as JSON.
    assert HeatPumpDesignPoint.model_validate_json(point.model_dump_json()) == point
    performance = evaluate_design_point(point)

    details = target.hpr_details
    assert performance.work == pytest.approx(float(details.w_net))
    assert [level.duty for level in performance.condensers] == pytest.approx(
        list(details.Q_cond)
    )
    assert [level.duty for level in performance.evaporators] == pytest.approx(
        list(details.Q_evap)
    )
    assert _profiles(performance.condenser_streams) == pytest.approx(
        _streams(target.hpr_hot_streams)
    )
    assert _profiles(performance.evaporator_streams) == pytest.approx(
        _streams(target.hpr_cold_streams)
    )
    assert performance.air_duty == pytest.approx(float(details.Q_amb_hot))


def test_a_vapour_compression_target_evaluated_at_its_own_point_reproduces_it():
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )

    problem = PinchProblem(BASIC_PINCH, project_name="Point")
    target = problem.target.vapour_compression_heat_pump(
        refrigerants=["water"],
        condensers=1,
        evaporators=1,
        maximum_evaluations=40,
    )

    performance = evaluate_design_point(design_point(target))

    _assert_reproduces(target, performance)


def test_a_vapour_compression_mvr_target_evaluated_at_its_own_point_reproduces_it():
    # The vapour compression stage's condenser feeds the MVR stage (the source
    # split) and the process; the MVR stage delivers to the process.
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )

    problem = PinchProblem(BASIC_PINCH, project_name="Point")
    target = problem.target.heat_pump_and_refrigeration(
        "mvr",
        levels={"condensers": 1, "evaporators": 1},
        search={"evaluations": 40},
        cycle_options={"refrigerants": ["water"]},
    )

    performance = evaluate_design_point(design_point(target))

    _assert_reproduces(target, performance)


@pytest.mark.parametrize(
    ("cycle", "cycle_options"),
    [
        ("carnot", {}),
        ("vapour_compression", {"refrigerants": ["water"]}),
        ("mvr", {"refrigerants": ["water"]}),
    ],
)
def test_a_machine_at_its_targets_point_costs_what_the_target_prices(
    cycle, cycle_options
):
    # Its compressors, motors and internal exchangers: what a network records
    # as the machine's own capital.
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
        machine_capital,
    )

    target = PinchProblem(
        BASIC_PINCH, project_name="Point"
    ).target.heat_pump_and_refrigeration(
        cycle,
        levels={"condensers": 1, "evaporators": 1},
        search={"evaluations": 40},
        cycle_options=cycle_options,
        options={"HPR_OBJECTIVE": "total_annualised_cost"},
    )

    performance = evaluate_design_point(design_point(target))

    assert machine_capital([performance]) == pytest.approx(
        sum(target.hpr_details.hpr_machine_internal_capital_costs), rel=1e-9
    )


def test_the_air_an_evaporator_draws_on_comes_out_at_its_duty():
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )
    from tests.application.heat_pump_stream_cases import full_load_target
    from tests.application.test_heat_pump_stream_case_air_source import (
        _short_of_heat,
    )

    target = full_load_target(_short_of_heat())
    assert float(target.hpr_details.Q_amb_hot) > 0.0

    performance = evaluate_design_point(design_point(target))

    assert performance.air_duty == pytest.approx(float(target.hpr_details.Q_amb_hot))
    air = [s for _k, s in target.hpr_details.amb_streams.items()]
    assert _profiles(performance.air_streams) == pytest.approx(
        _streams(target.hpr_details.amb_streams)
    )
    assert [p.contribution for p in performance.air_streams] == pytest.approx(
        [float(s.delta_t_contribution.value) for s in air]
    )


def test_a_point_keeps_its_cycles_compressor_model():
    # The cycle is a method selector, not a user option: the point names it
    # and the evaluator restores it, or a vapour compression machine's
    # compressor model falls back to the constant efficiency of Carnot.
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )

    problem = PinchProblem(BASIC_PINCH, project_name="Point")
    target = problem.target.vapour_compression_heat_pump(
        refrigerants=["water"],
        condensers=1,
        evaporators=1,
        maximum_evaluations=40,
        options={"HPR_COMPRESSOR_MODEL": "brendel"},
    )

    performance = evaluate_design_point(design_point(target))

    _assert_reproduces(target, performance)


def test_a_carnot_refrigerator_evaluated_at_its_own_point_reproduces_it():
    # Its evaporators give the cooling, its condensers reject that and the
    # work, part of it to air.
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )

    target = _refrigerator_rejecting_to_air()

    point = design_point(target)
    performance = evaluate_design_point(point)

    details = target.hpr_details
    assert point.duty == "refrigeration"
    assert performance.work == pytest.approx(float(details.w_net))
    assert [level.duty for level in performance.condensers] == pytest.approx(
        list(details.Q_cond)
    )
    assert [level.duty for level in performance.evaporators] == pytest.approx(
        list(details.Q_evap)
    )
    assert _profiles(performance.condenser_streams) == pytest.approx(
        _streams(target.hpr_hot_streams)
    )
    assert _profiles(performance.evaporator_streams) == pytest.approx(
        _streams(target.hpr_cold_streams)
    )
    assert performance.air_duty == pytest.approx(float(details.Q_amb_cold_condenser))


def test_the_air_a_refrigerators_condensers_reject_to_is_a_heat_sink():
    # Air is the sink of a refrigerator's condensers, never the source of
    # its evaporators: it comes out as a cold air stream at ambient.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    point = HeatPumpDesignPoint(
        cycle="Cascade Carnot cycles",
        duty="refrigeration",
        condensers=(HeatPumpDesignLevel(temperature=40.0, duty=150.0),),
        evaporators=(HeatPumpDesignLevel(temperature=-10.0, duty=100.0),),
        air_duty=80.0,
        options={"ENV_TEMPERATURE": 25.0},
    )

    (air,) = evaluate_design_point(point).air_streams

    assert air.supply_temperature < air.target_temperature
    assert (air.target_temperature, air.heat_flow) == pytest.approx((25.0, 80.0))


def test_a_refrigerators_evaporators_give_their_cooling_whatever_its_condensers():
    # A refrigerator's cooling is its product, as a heat pump's heating is:
    # its evaporators are held at their duties and its condensers reject the
    # cooling and the work, here more than the point gave them.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    point = HeatPumpDesignPoint(
        cycle="Cascade Carnot cycles",
        duty="refrigeration",
        condensers=(HeatPumpDesignLevel(temperature=40.0, duty=100.0),),
        evaporators=(HeatPumpDesignLevel(temperature=-10.0, duty=100.0),),
        options={"HPR_ETA_II_CARNOT": 0.5},
    )

    performance = evaluate_design_point(point)

    cop_c = 0.5 * (273.15 - 10.0) / 50.0
    assert [level.duty for level in performance.evaporators] == pytest.approx([100.0])
    assert performance.work == pytest.approx(100.0 / cop_c)
    assert [level.duty for level in performance.condensers] == pytest.approx(
        [100.0 + 100.0 / cop_c]
    )


def test_each_evaporator_of_a_parallel_refrigerator_gives_its_own_cooling():
    # Each machine of a parallel refrigerator lifts from its own evaporator
    # to its own condenser; the cold one falls short of its cooling where
    # the warm one is capped at its own, and each is held.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    point = HeatPumpDesignPoint(
        cycle="Parallel Carnot cycles",
        duty="refrigeration",
        condensers=(
            HeatPumpDesignLevel(temperature=40.0, duty=100.0),
            HeatPumpDesignLevel(temperature=30.0, duty=100.0),
        ),
        evaporators=(
            HeatPumpDesignLevel(temperature=-10.0, duty=100.0),
            HeatPumpDesignLevel(temperature=0.0, duty=50.0),
        ),
        options={"HPR_ETA_II_CARNOT": 0.5},
    )

    performance = evaluate_design_point(point)

    cop_c = [0.5 * (273.15 - 10.0) / 50.0, 0.5 * 273.15 / 30.0]
    work = [100.0 / cop_c[0], 50.0 / cop_c[1]]
    assert [level.duty for level in performance.evaporators] == pytest.approx(
        [100.0, 50.0]
    )
    assert performance.work == pytest.approx(sum(work))
    assert [level.duty for level in performance.condensers] == pytest.approx(
        [100.0 + work[0], 50.0 + work[1]]
    )


def test_a_vapour_compression_refrigerator_evaluated_at_its_point_reproduces_it():
    # The point basic_pinch's ammonia refrigeration target reached (load
    # fraction 0.25, Brendel compressor), all its condenser's heat to air:
    # the target's work was 50.92541830867824 kW and its condenser took
    # 288.8919232090956 kW. Its evaporator gives the cooling, held at its
    # duty, and its condenser rejects that and the work, here less than the
    # point gave it.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    point = HeatPumpDesignPoint(
        cycle="Cascade vapour compression cycles",
        duty="refrigeration",
        condensers=(HeatPumpDesignLevel(temperature=55.388101467890266, duty=400.0),),
        evaporators=(
            HeatPumpDesignLevel(
                temperature=19.554663164574222, duty=240.51277581585126
            ),
        ),
        air_duty=288.8919232090956,
        state={
            "refrigerants": ["AMMONIA"],
            "subcooling": [15.336985142416609],
            "ihx_gas_rise": [0.38428894489864324],
            "superheat": [0.0],
        },
        options={"HPR_COMPRESSOR_MODEL": "brendel", "HPR_REFRIGERANTS": ["Ammonia"]},
    )

    performance = evaluate_design_point(point)

    assert performance.work == pytest.approx(50.92541830867824, rel=1e-9)
    assert [level.duty for level in performance.evaporators] == pytest.approx(
        [240.51277581585126]
    )
    assert [level.duty for level in performance.condensers] == pytest.approx(
        [288.8919232090956]
    )


def test_a_vapour_compression_refrigerators_air_is_a_heat_sink():
    # As a Carnot refrigerator's: the air its condenser rejects to comes
    # out as a cold air stream at ambient.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    point = HeatPumpDesignPoint(
        cycle="Cascade vapour compression cycles",
        duty="refrigeration",
        condensers=(HeatPumpDesignLevel(temperature=55.4, duty=288.9),),
        evaporators=(HeatPumpDesignLevel(temperature=19.6, duty=240.5),),
        air_duty=80.0,
        state={
            "refrigerants": ["AMMONIA"],
            "subcooling": [15.3],
            "ihx_gas_rise": [0.4],
            "superheat": [0.0],
        },
        options={"ENV_TEMPERATURE": 25.0, "HPR_REFRIGERANTS": ["Ammonia"]},
    )

    (air,) = evaluate_design_point(point).air_streams

    assert air.supply_temperature < air.target_temperature
    assert (air.target_temperature, air.heat_flow) == pytest.approx((25.0, 80.0))


def _refrigerator_rejecting_to_air():
    # basic_pinch with ambient air at 60 C and no cooling water: the
    # refrigerator's condenser rejects part of its heat to air.
    problem = PinchProblem(without_cooling_water(), project_name="Point")
    problem.update_options({"HPR_AMBIENT_AIR_ENABLED": True, "ENV_TEMPERATURE": 60.0})
    return problem.target.carnot_refrigeration(
        condensers=1,
        evaporators=1,
        maximum_restarts=1,
        maximum_iterations=20,
        maximum_evaluations=50,
    )


def test_a_refrigerators_point_records_the_air_its_condensers_reject_to():
    # Air is one side of a machine only: a refrigerator's condensers may
    # reject to it, its evaporators never draw on it.
    from OpenPinch.analysis.heat_pumps.design_point import design_point

    target = _refrigerator_rejecting_to_air()
    rejected = float(target.hpr_details.Q_amb_cold_condenser)
    assert rejected > 0.0

    point = design_point(target)

    assert point.air_duty == pytest.approx(rejected)


def _two_condenser_vapour_compression():
    problem = PinchProblem(BASIC_PINCH, project_name="Point")
    return problem.target.vapour_compression_heat_pump(
        refrigerants=["water"],
        condensers=2,
        evaporators=1,
        maximum_evaluations=40,
    )


def test_a_cascades_point_gives_each_process_level_its_own_duty():
    # A cascade reports one duty per stage; a stage between two condensers
    # cools nothing, so the evaporator's duty is the coldest stage's.
    from OpenPinch.analysis.heat_pumps.design_point import design_point

    target = _two_condenser_vapour_compression()

    point = design_point(target)

    assert [level.duty for level in point.evaporators] == pytest.approx(
        [float(s.heat_flow.value) for _k, s in target.hpr_cold_streams.items()]
    )
    assert sum(level.duty for level in point.condensers) == pytest.approx(
        sum(float(s.heat_flow.value) for _k, s in target.hpr_hot_streams.items())
    )


def test_a_carnot_point_past_the_lift_limit_is_not_evaluated():
    # Targeting refuses a Carnot design lifting past HPR_MAX_CARNOT_LIFT;
    # the evaluator refuses such a point too, so the free heat pump's loop
    # cannot keep one (Codex review of #720).
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    point = HeatPumpDesignPoint(
        cycle="Cascade Carnot cycles",
        condensers=(HeatPumpDesignLevel(temperature=150.0, duty=100.0),),
        evaporators=(HeatPumpDesignLevel(temperature=50.0, duty=100.0),),
        options={"HPR_MAX_CARNOT_LIFT": 50.0},
    )

    with pytest.raises(ValueError, match="HPR_MAX_CARNOT_LIFT"):
        evaluate_design_point(point)


def test_a_carnot_point_past_the_lift_limit_is_solved_without_the_limits():
    # A target sits at the limit as often as not, and the loop's local model
    # takes its differences across it, as a vapour compression machine's.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    point = HeatPumpDesignPoint(
        cycle="Cascade Carnot cycles",
        condensers=(HeatPumpDesignLevel(temperature=150.0, duty=100.0),),
        evaporators=(HeatPumpDesignLevel(temperature=50.0, duty=100.0),),
        options={"HPR_MAX_CARNOT_LIFT": 50.0},
    )
    unlimited = point.model_copy(update={"options": {"HPR_MAX_CARNOT_LIFT": 150.0}})

    performance = evaluate_design_point(point, within_limits=False)

    assert performance.condensers[0].duty == pytest.approx(100.0)
    assert performance.work == pytest.approx(evaluate_design_point(unlimited).work)


@pytest.mark.parametrize(("past", "refused"), [(1e-7, False), (1e-4, True)])
def test_a_carnot_point_a_hair_past_the_lift_limit_is_at_it(past, refused):
    # A search leaves its machine at the limit to rounding, not to the bit.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    point = HeatPumpDesignPoint(
        cycle="Cascade Carnot cycles",
        condensers=(HeatPumpDesignLevel(temperature=190.0 + past, duty=100.0),),
        evaporators=(HeatPumpDesignLevel(temperature=50.0, duty=100.0),),
        options={"HPR_MAX_CARNOT_LIFT": 140.0},
    )

    try:
        evaluate_design_point(point)
        raised = False
    except ValueError:
        raised = True

    assert raised is refused


def test_a_shared_design_has_a_point_in_each_period():
    # Plan row 6.8, per-period temperatures (user, 2026-12-10): a machine
    # shared over periods runs at its own temperatures and duties in each,
    # as its target solved them.
    import json
    from pathlib import Path

    import OpenPinch
    from OpenPinch.analysis.heat_pumps.design_point import period_points

    source = (
        Path(OpenPinch.__file__).parent
        / "tutorials/sample_cases/crude_preheat_train_multiperiod.json"
    )
    problem = PinchProblem(
        source=json.loads(source.read_text(encoding="utf-8")), project_name="periods"
    )
    target = problem.target.heat_pump_and_refrigeration(
        "carnot",
        load={"fraction": 1.0},
        levels={"condensers": 1, "evaporators": 1},
        search={"restarts": 0, "evaluations": 1},
        options={
            "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
            "HPR_TURNDOWN_DUTY": 0.0,
        },
    )
    outputs = target.hpr_details.period_outputs

    points = period_points(target)

    assert len(points) == 3
    for point, period in zip(points, ("turndown", "base", "peak"), strict=True):
        output = outputs[period]
        (condenser,), (evaporator,) = point.condensers, point.evaporators
        assert condenser.temperature == pytest.approx(float(output["T_cond"][0]))
        assert condenser.duty == pytest.approx(float(output["Q_cond"][0]))
        assert evaporator.temperature == pytest.approx(float(output["T_evap"][0]))
        assert evaporator.duty == pytest.approx(float(output["Q_evap"][0]))
        assert point.air_duty == pytest.approx(float(output["Q_amb_hot"] or 0.0))


def test_each_period_of_a_vapour_compression_design_keeps_its_own_state(monkeypatch):
    # A shared vapour compression design operates each period on its own,
    # subcooling and internal exchanger included: each period's point takes
    # its period's state, not the reporting period's (Codex review of #723).
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps import design_point as module
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    base = HeatPumpDesignPoint(
        cycle="Cascade vapour compression cycles",
        condensers=(HeatPumpDesignLevel(temperature=120.0, duty=100.0),),
        evaporators=(HeatPumpDesignLevel(temperature=60.0, duty=80.0),),
        state={
            "refrigerants": ["water"],
            "subcooling": [1.0],
            "ihx_gas_rise": [0.0],
            "superheat": [0.0],
        },
    )
    monkeypatch.setattr(module, "design_point", lambda target: base)

    def output(subcooling, rise):
        return {
            "T_cond": [120.0],
            "T_evap": [60.0],
            "Q_heat": [100.0],
            "Q_cool": [80.0],
            "Q_amb_hot": 0.0,
            "dT_subcool": [subcooling],
            "dT_ihx_gas_side": [rise],
        }

    target = SimpleNamespace(
        hpr_cycle="Cascade vapour compression cycles",
        hpr_details=SimpleNamespace(
            period_outputs={"a": output(2.0, 3.0), "b": output(5.0, 0.5)}
        ),
    )

    points = module.period_points(target)

    assert [(p.state["subcooling"], p.state["ihx_gas_rise"]) for p in points] == [
        ([2.0], [3.0]),
        ([5.0], [0.5]),
    ]


def test_each_period_of_a_shared_refrigerator_records_its_condensers_air(
    monkeypatch,
):
    # A shared refrigerator's condensers reject to air in each period at
    # that period's duty, as its period outputs record it.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps import design_point as module
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    base = HeatPumpDesignPoint(
        cycle="Cascade Carnot cycles",
        duty="refrigeration",
        condensers=(HeatPumpDesignLevel(temperature=40.0, duty=120.0),),
        evaporators=(HeatPumpDesignLevel(temperature=-10.0, duty=100.0),),
    )
    monkeypatch.setattr(module, "design_point", lambda target: base)

    def output(rejected):
        return {
            "T_cond": [40.0],
            "T_evap": [-10.0],
            "Q_cond": [120.0],
            "Q_evap": [100.0],
            "Q_amb_hot": 0.0,
            "Q_amb_cold_condenser": rejected,
        }

    target = SimpleNamespace(
        hpr_cycle="Cascade Carnot cycles",
        hpr_details=SimpleNamespace(
            period_outputs={"a": output(30.0), "b": output(55.0)}
        ),
    )

    points = module.period_points(target)

    assert [p.air_duty for p in points] == pytest.approx([30.0, 55.0])


def test_a_carnot_machine_of_several_levels_is_evaluated_at_its_levels():
    # W12 row 12.4: a Carnot cascade with two condensers and two
    # evaporators delivers each condenser's duty, and its evaporators draw
    # the rest of the heat less the work in the split their caps give.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    point = HeatPumpDesignPoint(
        cycle=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        condensers=(
            HeatPumpDesignLevel(temperature=160.0, duty=100.0),
            HeatPumpDesignLevel(temperature=130.0, duty=60.0),
        ),
        evaporators=(
            HeatPumpDesignLevel(temperature=95.0, duty=120.0),
            HeatPumpDesignLevel(temperature=60.0, duty=40.0),
        ),
    )

    performance = evaluate_design_point(point)

    assert [level.duty for level in performance.condensers] == pytest.approx(
        [100.0, 60.0]
    )
    drawn = [level.duty for level in performance.evaporators]
    assert sum(drawn) + performance.work == pytest.approx(160.0)
    assert drawn[0] / sum(drawn) == pytest.approx(0.75)


def test_a_points_superheat_is_carried_and_applied():
    # A TESPy-backed target records the superheat it ran with (5 K); its
    # point carries it, and the evaluator's cycle applies it.
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )

    problem = PinchProblem(BASIC_PINCH, project_name="Point")
    target = problem.target.vapour_compression_heat_pump(
        refrigerants=["water"],
        condensers=1,
        evaporators=1,
        maximum_evaluations=40,
    )
    superheated = target.model_copy(
        update={
            "hpr_details": target.hpr_details.model_copy(
                update={"dT_superheat": np.array([5.0])}
            )
        }
    )

    point = design_point(superheated)

    assert point.state["superheat"] == [5.0]
    assert evaluate_design_point(point).work != pytest.approx(
        evaluate_design_point(design_point(target)).work
    )


_CASCADE = "Cascade vapour compression cycles"


def _cascade_target(T_cond, T_evap, Q_heat, Q_cool_warm, refrigerants, ihx):
    """A stub of a vapour compression cascade's target: the cycle solved at
    process levels ``T_cond`` over ``T_evap`` (hottest first), its
    condensers at ``Q_heat`` and its warmer evaporators at ``Q_cool_warm``,
    each stage on its fluid of ``refrigerants``, recorded as targeting
    records one (one duty per stage), at the default options."""
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.common.encoding import (
        DutyAllocationRequest,
        StageDutyRequest,
    )
    from OpenPinch.analysis.heat_pumps.common.preprocessing import machine_inputs
    from OpenPinch.analysis.heat_pumps.common.shared import cycle_limits
    from OpenPinch.analysis.heat_pumps.cycles.cascade_vapour_compression_cycle import (
        CascadeVapourCompressionCycle,
    )
    from OpenPinch.domain.configuration import Configuration
    from OpenPinch.domain.configuration_fields import (
        validate_internal_configuration_options,
    )

    config = Configuration.from_options({})
    config.update_values(
        **validate_internal_configuration_options({"HPR_TYPE": _CASCADE})
    )
    args = machine_inputs(config)

    def request(duties) -> StageDutyRequest:
        if not duties:
            return StageDutyRequest()
        duties = np.array(duties, float)
        return StageDutyRequest(
            Q_base=float(duties.sum()),
            x_split=np.ones_like(duties),
            Q_available=duties,
        )

    subcooling = np.linspace(3.0, 1.0, len(T_cond))
    cycle = CascadeVapourCompressionCycle()
    cycle.solve(
        T_evap=np.array(T_evap, float),
        T_cond=np.array(T_cond, float),
        dtcont=args.dtcont_hp,
        duty_allocation=DutyAllocationRequest(
            heat=request(Q_heat), cool=request(Q_cool_warm)
        ),
        dT_subcool=subcooling,
        dT_ihx_gas_side=np.array(ihx, float),
        dt_ihx=args.dt_hp_ihx,
        limits=cycle_limits(args),
        eta_comp=args.eta_comp,
        eta_motor=args.eta_motor,
        refrigerant=list(refrigerants),
        dt_cascade_hx=args.dt_cascade_hx,
        is_heat_pump=True,
    )
    assert cycle.solved and cycle.penalty == pytest.approx(0.0)
    return SimpleNamespace(
        hpr_cycle=_CASCADE,
        hpr_details=SimpleNamespace(
            T_cond=np.array(T_cond, float),
            T_evap=np.array(T_evap, float),
            Q_cond=None,
            Q_evap=None,
            Q_heat=cycle.Q_heat_arr,
            Q_cool=cycle.Q_cool_arr,
            w_net=float(cycle.work),
            refrigerants=tuple(refrigerants),
            dT_subcool=subcooling,
            dT_ihx_gas_side=np.array(ihx, float),
            dT_superheat=None,
            mvr_source_split=None,
            Q_amb_hot=0.0,
        ),
        provenance=SimpleNamespace(effective_settings={}),
    )


def test_a_two_condenser_cascade_evaluated_at_its_own_point_reproduces_it():
    # R11: a vapour compression cascade of several levels is evaluated at
    # its process levels, its stages and links following, each stage on
    # its own fluid (here water over butane, linked at HPR_DT_CASCADE_HX).
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )

    target = _cascade_target(
        [150.0, 110.0], [60.0], [100.0, 60.0], [], ["water", "n-Butane"], [0.0, 15.0]
    )

    performance = evaluate_design_point(design_point(target))

    details = target.hpr_details
    assert performance.work == pytest.approx(details.w_net, rel=1e-6)
    assert [level.duty for level in performance.condensers] == pytest.approx(
        [100.0, 60.0], rel=1e-6
    )
    assert [level.duty for level in performance.evaporators] == pytest.approx(
        [float(details.Q_cool[-1])], rel=1e-6
    )


def test_a_cascades_warmer_evaporator_draws_its_own_duty_at_its_own_point():
    # R11: an intermediate level has an internal duty, passed up the
    # cascade, and an external one, to the process; a 3x2 cascade's warmer
    # evaporator draws its process duty, the coldest the rest.
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )

    target = _cascade_target(
        [190.0, 165.0, 140.0],
        [115.0, 90.0],
        [100.0, 60.0, 40.0],
        [50.0],
        ["water"] * 4,
        [0.0] * 4,
    )

    performance = evaluate_design_point(design_point(target))

    details = target.hpr_details
    assert performance.work == pytest.approx(details.w_net, rel=1e-6)
    assert [level.duty for level in performance.condensers] == pytest.approx(
        [100.0, 60.0, 40.0], rel=1e-6
    )
    assert [level.duty for level in performance.evaporators] == pytest.approx(
        [50.0, float(details.Q_cool[-1])], rel=1e-6
    )


def test_a_cascade_moved_one_level_is_the_cycle_solved_at_its_new_levels():
    # R11 step 2: the process levels given, the links following, each stage
    # on its fluid. The loop's points cap the evaporators in their share of
    # the condensers' heat, as a Carnot machine's (W12 row 12.4): the
    # warmer evaporator draws its share of what the machine draws.
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignLevel

    levels = dict(
        T_cond=[190.0, 165.0, 140.0],
        T_evap=[115.0, 90.0],
        Q_heat=[100.0, 60.0, 40.0],
        refrigerants=["water"] * 4,
        ihx=[0.0] * 4,
    )
    point = design_point(_cascade_target(Q_cool_warm=[50.0], **levels))
    drawn = [level.duty for level in point.evaporators]
    share = drawn[0] / sum(drawn)
    moved = point.model_copy(
        update={
            "condensers": (
                point.condensers[0],
                HeatPumpDesignLevel(temperature=170.0, duty=60.0),
                point.condensers[2],
            ),
            "evaporators": tuple(
                level.model_copy(update={"duty": level.duty * 200.0 / sum(drawn)})
                for level in point.evaporators
            ),
        }
    )

    performance = evaluate_design_point(moved)

    draws = [level.duty for level in performance.evaporators]
    assert draws[0] / sum(draws) == pytest.approx(share, rel=1e-6)
    fresh = _cascade_target(
        Q_cool_warm=[draws[0]], **(levels | {"T_cond": [190.0, 170.0, 140.0]})
    )
    assert performance.work == pytest.approx(fresh.hpr_details.w_net, rel=1e-6)
    assert draws[1] == pytest.approx(float(fresh.hpr_details.Q_cool[-1]), rel=1e-6)


def test_a_refrigerator_cascades_lower_condenser_rejects_its_share():
    # R11: a refrigerator holds its evaporators at their duties; a
    # cascade's lower condensers reject their share of what the machine
    # rejects, the share of the point's condenser duties, the top one the
    # rest: the refrigerator's side of a heat pump's warmer evaporators.
    from OpenPinch.analysis.heat_pumps.common.encoding import (
        DutyAllocationRequest,
        StageDutyRequest,
    )
    from OpenPinch.analysis.heat_pumps.common.preprocessing import machine_inputs
    from OpenPinch.analysis.heat_pumps.common.shared import cycle_limits
    from OpenPinch.analysis.heat_pumps.cycles.cascade_vapour_compression_cycle import (
        CascadeVapourCompressionCycle,
    )
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )
    from OpenPinch.domain.configuration import Configuration
    from OpenPinch.domain.configuration_fields import (
        validate_internal_configuration_options,
    )

    config = Configuration.from_options({})
    config.update_values(
        **validate_internal_configuration_options({"HPR_TYPE": _CASCADE})
    )
    args = machine_inputs(config)

    def request(duty: float) -> StageDutyRequest:
        return StageDutyRequest(
            Q_base=duty, x_split=np.ones(1), Q_available=np.array([duty])
        )

    fresh = CascadeVapourCompressionCycle()
    fresh.solve(
        T_evap=np.array([-10.0]),
        T_cond=np.array([60.0, 35.0]),
        dtcont=args.dtcont_hp,
        duty_allocation=DutyAllocationRequest(cool=request(100.0), heat=request(30.0)),
        dT_subcool=np.array([2.0, 1.0]),
        dT_ihx_gas_side=np.zeros(2),
        dt_ihx=args.dt_hp_ihx,
        limits=cycle_limits(args),
        eta_comp=args.eta_comp,
        eta_motor=args.eta_motor,
        refrigerant=["ammonia", "ammonia"],
        dt_cascade_hx=args.dt_cascade_hx,
        is_heat_pump=False,
    )
    rejected = [float(q) for q in fresh.Q_heat_arr]
    point = HeatPumpDesignPoint(
        cycle=_CASCADE,
        duty="refrigeration",
        # Twice what it rejects, in its split: the loop's caps.
        condensers=(
            HeatPumpDesignLevel(temperature=60.0, duty=2.0 * rejected[0]),
            HeatPumpDesignLevel(temperature=35.0, duty=2.0 * rejected[1]),
        ),
        evaporators=(HeatPumpDesignLevel(temperature=-10.0, duty=100.0),),
        state={
            "refrigerants": ["ammonia", "ammonia"],
            "subcooling": [2.0, 1.0],
            "ihx_gas_rise": [0.0, 0.0],
            "superheat": [0.0],
        },
    )

    performance = evaluate_design_point(point)

    assert [level.duty for level in performance.condensers] == pytest.approx(
        rejected, rel=1e-6
    )
    assert performance.work == pytest.approx(float(fresh.work), rel=1e-6)


def test_a_stage_idle_in_one_period_is_still_a_stage_of_the_machine():
    # A machine shared over periods whose top condenser gives heat in one of
    # them alone has the compressors of the period that runs them all.
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
        machine_capital,
    )

    def performance(top: float):
        return evaluate_design_point(
            design_point(
                _cascade_target(
                    [190.0, 165.0, 140.0],
                    [115.0, 90.0],
                    [top, 60.0, 40.0],
                    [50.0],
                    ["water"] * 4,
                    [0.0] * 4,
                )
            )
        )

    idle, running = performance(0.0), performance(30.0)

    assert machine_capital([idle, running]) == pytest.approx(
        machine_capital([running]), rel=1e-9
    )


def test_a_compressor_under_its_turndown_leaves_a_gap():
    # One machine over two periods: at half its flow in the second it is
    # over the quarter HPR_TURNDOWN_DUTY lets it down to, at a fifth it is
    # 0.05 of its flow under; off, it holds.
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
        turndown_gap,
    )

    full = design_point(_cascade_target([140.0], [90.0], [100.0], [], ["water"], [0.0]))

    def at(share: float):
        (level,) = full.condensers
        return evaluate_design_point(
            full.model_copy(
                update={
                    "condensers": (
                        level.model_copy(update={"duty": share * level.duty}),
                    )
                }
            )
        )

    def gap(share: float) -> float:
        return turndown_gap([full, full], [at(1.0), at(share)])

    assert gap(0.5) == 0.0
    assert gap(0.2) == pytest.approx(0.05, rel=1e-6)


def test_a_cascades_idle_top_condenser_is_a_dead_stage_wherever_it_sits():
    # A target often leaves its top condensers without duty, at about the
    # temperature of the next (two water condensers at 105.9 degC on the
    # air-source case): the stages above the hottest condenser with duty
    # carry nothing, so the machine is the cascade below them, wherever an
    # idle level sits, even past the next one, as a pass's differences
    # move it.
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignLevel

    point = design_point(
        _cascade_target(
            [190.0, 165.0, 140.0],
            [115.0, 90.0],
            [0.0, 60.0, 40.0],
            [50.0],
            ["water"] * 4,
            [0.0] * 4,
        )
    )
    crossed = point.model_copy(
        update={
            "condensers": (
                HeatPumpDesignLevel(temperature=160.0, duty=0.0),
                *point.condensers[1:],
            )
        }
    )
    below = point.model_copy(
        update={
            "condensers": point.condensers[1:],
            "state": {
                "refrigerants": ["water"] * 3,
                "subcooling": point.state["subcooling"][1:],
                "ihx_gas_rise": [0.0] * 3,
                "superheat": [0.0],
            },
        }
    )

    performance = evaluate_design_point(crossed)

    expected = evaluate_design_point(below)
    assert performance.work == pytest.approx(expected.work, rel=1e-9)
    assert [level.duty for level in performance.condensers] == pytest.approx(
        [0.0, *(level.duty for level in expected.condensers)], rel=1e-9
    )


def test_a_dead_stage_leaves_the_live_stages_subcooling_as_it_was():
    # Subcooling given per condenser is the cycle's per stage with none on
    # the stages below the coldest condenser, and superheat per evaporator
    # none on the stages above the warmest: [3, 1] over two evaporators is
    # [3, 1, 0]. Without its idle top condenser the cascade runs [1, 0], not
    # the single 1 the cycle would give every stage (Codex, PR #825).
    from OpenPinch.analysis.heat_pumps.design_point import _live, design_point

    point = design_point(
        _cascade_target(
            [190.0, 165.0],
            [115.0, 90.0],
            [0.0, 60.0],
            [30.0],
            ["water"] * 3,
            [0.0] * 3,
        )
    )
    idle = point.model_copy(
        update={
            "state": point.state | {"subcooling": [3.0, 1.0], "superheat": [4.0, 2.0]}
        }
    )

    live = _live(idle, 1, 0)

    assert live.state["subcooling"] == [1.0, 0.0]
    assert live.state["superheat"] == [4.0, 2.0]


def test_a_level_moved_past_its_fluids_limits_is_not_evaluated():
    # R11, user 2026-12-18 "Hold the fluid": each stage keeps its fluid, so
    # a level moved past what it can run (here water discharging over
    # HPR_MAX_DISCHARGE_PRESSURE and HPR_MAX_PRESSURE_RATIO) is refused, as
    # targeting refuses such a design; the loop counts the pass as dearer.
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignLevel

    point = design_point(
        _cascade_target(
            [150.0, 110.0],
            [60.0],
            [100.0, 60.0],
            [],
            ["water", "n-Butane"],
            [0.0, 15.0],
        )
    )
    moved = point.model_copy(
        update={
            "condensers": (
                HeatPumpDesignLevel(temperature=280.0, duty=100.0),
                point.condensers[1],
            )
        }
    )

    with pytest.raises(ValueError, match="pressure"):
        evaluate_design_point(moved)


def test_a_point_past_its_limits_is_solved_when_limits_are_not_asked():
    # Unit lane on #825: a target sits on a limit as often as not (the
    # search presses against HPR_MAX_PRESSURE_RATIO), so the levels model's
    # differences 0.5 K about it may cross one. They are solved as the
    # cycle runs there; only a point the network moves to is refused.
    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignLevel

    point = design_point(
        _cascade_target(
            [150.0, 110.0],
            [60.0],
            [100.0, 60.0],
            [],
            ["water", "n-Butane"],
            [0.0, 15.0],
        )
    )
    moved = point.model_copy(
        update={
            "condensers": (
                HeatPumpDesignLevel(temperature=280.0, duty=100.0),
                point.condensers[1],
            )
        }
    )

    performance = evaluate_design_point(moved, within_limits=False)

    assert performance.condensers[0].temperature == 280.0
    assert performance.condensers[0].duty == pytest.approx(100.0)


def test_each_condenser_levels_circuit_evaporates_below_it():
    # R12: a condenser level's subcooled liquid flashes in its own circuit,
    # which evaporates at the next condenser level less its link's approach
    # (0 K between stages of one fluid), the lowest at the warmest
    # evaporator: its subcooling's floor.
    from OpenPinch.analysis.heat_pumps.design_point import (
        circuit_evaporating_temperatures,
    )
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    point = HeatPumpDesignPoint(
        cycle="Cascade vapour compression cycles",
        condensers=(
            HeatPumpDesignLevel(temperature=160.0, duty=100.0),
            HeatPumpDesignLevel(temperature=150.0, duty=200.0),
        ),
        evaporators=(HeatPumpDesignLevel(temperature=80.0, duty=240.0),),
        state={
            "refrigerants": ["water", "water"],
            "subcooling": [0.0, 0.0],
            "ihx_gas_rise": [0.0, 0.0],
            "superheat": [0.0],
        },
    )

    assert circuit_evaporating_temperatures(point) == pytest.approx((150.0, 80.0))


def test_each_evaporator_levels_circuit_condenses_above_it():
    # R12 step 4: an evaporator level's superheated vapour is compressed in
    # its own circuit, which condenses at the evaporator level above plus
    # its link's approach (0 K between stages of one fluid), the warmest at
    # the coldest condenser: its superheat's ceiling.
    from OpenPinch.analysis.heat_pumps.design_point import (
        circuit_condensing_temperatures,
    )
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    point = HeatPumpDesignPoint(
        cycle="Cascade vapour compression cycles",
        condensers=(HeatPumpDesignLevel(temperature=150.0, duty=300.0),),
        evaporators=(
            HeatPumpDesignLevel(temperature=90.0, duty=100.0),
            HeatPumpDesignLevel(temperature=60.0, duty=140.0),
        ),
        state={
            "refrigerants": ["water", "water"],
            "subcooling": [0.0],
            "ihx_gas_rise": [0.0, 0.0],
            "superheat": [0.0, 0.0],
        },
    )

    assert circuit_condensing_temperatures(point) == pytest.approx((150.0, 90.0))


def test_each_levels_offset_reads_however_the_state_holds_it():
    # R12: a target records one superheat for every stage, or one per
    # stage, or one per level, as the cascade reads it; each process level
    # has its own: a 3x2 cascade's four stages, the evaporators the last two.
    from OpenPinch.analysis.heat_pumps.design_point import level_offsets
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    def point(superheat):
        return HeatPumpDesignPoint(
            cycle="Cascade vapour compression cycles",
            condensers=tuple(
                HeatPumpDesignLevel(temperature=t, duty=100.0)
                for t in (170.0, 160.0, 150.0)
            ),
            evaporators=tuple(
                HeatPumpDesignLevel(temperature=t, duty=100.0) for t in (90.0, 60.0)
            ),
            state={
                "refrigerants": ["water"] * 4,
                "subcooling": [1.0, 2.0, 3.0],
                "superheat": superheat,
            },
        )

    assert level_offsets(point([4.0]), "superheat") == (4.0, 4.0)
    assert level_offsets(point([1.0, 2.0, 3.0, 4.0]), "superheat") == (3.0, 4.0)
    assert level_offsets(point([3.0, 4.0]), "superheat") == (3.0, 4.0)
    assert level_offsets(point([4.0]), "subcooling") == (1.0, 2.0, 3.0)


def test_each_levels_offset_is_written_back_per_stage():
    # R12: levels' new superheat goes into the state per stage, the stages
    # above the evaporators keeping theirs, as the cascade reads it.
    from OpenPinch.analysis.heat_pumps.design_point import (
        level_offsets,
        with_level_offsets,
    )
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    point = HeatPumpDesignPoint(
        cycle="Cascade vapour compression cycles",
        condensers=tuple(
            HeatPumpDesignLevel(temperature=t, duty=100.0)
            for t in (170.0, 160.0, 150.0)
        ),
        evaporators=tuple(
            HeatPumpDesignLevel(temperature=t, duty=100.0) for t in (90.0, 60.0)
        ),
        state={"refrigerants": ["water"] * 4, "superheat": [4.0]},
    )

    moved = with_level_offsets(point, "superheat", (6.0, 9.0))

    assert moved.state["superheat"] == [4.0, 4.0, 6.0, 9.0]
    assert level_offsets(moved, "superheat") == (6.0, 9.0)
    assert moved.state["refrigerants"] == ["water"] * 4
