"""A heat pump's local model: work per unit of condenser heat, first order in
its two temperatures.

The free heat pump in evolution (row 10.10, the 2026-11-25 plan's row 6.2)
lets a network move a machine's condensing and evaporating temperatures
within a range; inside the network model the work is the condenser duty
times a work per unit heat that is linear in the two temperatures. Its
slopes come from finite differences of the design point evaluator, so any
evaluator behind the interface gives its own local model.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem

pytestmark = [
    pytest.mark.heat_at_electricity_price,
    pytest.mark.carnot_lift_unlimited,
]

BASIC_PINCH = "OpenPinch/tutorials/sample_cases/basic_pinch.json"


def test_a_water_machines_model_holds_over_the_default_range():
    # Measured 2026-12-09 on basic_pinch, water 1x1 at 227 C condensing and
    # 116 C evaporating: the model is off the cycle's work per unit heat by
    # at most 0.27 % over +-10 K (0.06 % over +-5 K), so the default range
    # is 10 K, as the plan proposed. Measured on the levels model since the
    # tied model went (W12b): of one level each, the same model.
    import itertools

    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )
    from OpenPinch.analysis.heat_pumps.local_model import (
        DEFAULT_TEMPERATURE_RANGE,
        local_levels_model,
    )

    problem = PinchProblem(BASIC_PINCH, project_name="Local")
    point = design_point(
        problem.target.vapour_compression_heat_pump(
            refrigerants=["water"],
            condensers=1,
            evaporators=1,
            maximum_evaluations=40,
        )
    )

    def past_limits(point):
        # The search places the machine at its pressure ratio limit, so its
        # slopes are taken across it, as the loop's are.
        return evaluate_design_point(point, within_limits=False)

    model = local_levels_model(point, past_limits)
    span = DEFAULT_TEMPERATURE_RANGE

    errors = []
    for dT_cond, dT_evap in itertools.product((-span, 0.0, span), repeat=2):
        moved = point.model_copy(
            update={
                "condensers": (
                    point.condensers[0].model_copy(
                        update={
                            "temperature": point.condensers[0].temperature + dT_cond
                        }
                    ),
                ),
                "evaporators": (
                    point.evaporators[0].model_copy(
                        update={
                            "temperature": point.evaporators[0].temperature + dT_evap,
                            "duty": point.condensers[0].duty,
                        }
                    ),
                ),
            }
        )
        # The model's accuracy, not the point's limits: 227 over 116 degC
        # is a pressure ratio of 14.8, so a corner 10 K further apart is
        # past HPR_MAX_PRESSURE_RATIO, solved as the loop's model is (#825).
        performance = evaluate_design_point(moved, within_limits=False)
        actual = performance.work / performance.condensers[0].duty
        predicted = model.work(
            (moved.condensers[0].temperature,),
            (moved.evaporators[0].temperature,),
            (1.0,),
        )
        errors.append(abs(predicted - actual) / actual)

    assert max(errors) < 0.005


def test_a_machine_at_the_lift_limit_has_a_local_model():
    # Half a kelvin further apart is past HPR_MAX_CARNOT_LIFT, where the
    # model's differences reach: solved without the limit, as the loop's are.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    point = HeatPumpDesignPoint(
        cycle="Cascade Carnot cycles",
        condensers=(HeatPumpDesignLevel(temperature=190.0, duty=100.0),),
        evaporators=(HeatPumpDesignLevel(temperature=50.0, duty=100.0),),
        options={"HPR_MAX_CARNOT_LIFT": 140.0},
    )

    model = local_levels_model(
        point, lambda one: evaluate_design_point(one, within_limits=False)
    )

    assert model.work((190.0,), (50.0,), (100.0,)) == pytest.approx(
        evaluate_design_point(point).work
    )


def _cascade_three_by_two():
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    return HeatPumpDesignPoint(
        cycle="Cascade Carnot cycles",
        condensers=(
            HeatPumpDesignLevel(temperature=160.0, duty=100.0),
            HeatPumpDesignLevel(temperature=140.0, duty=60.0),
            HeatPumpDesignLevel(temperature=120.0, duty=40.0),
        ),
        evaporators=(
            HeatPumpDesignLevel(temperature=90.0, duty=90.0),
            HeatPumpDesignLevel(temperature=70.0, duty=60.0),
        ),
    )


def _subcooled_one_by_one(subcooling: float = 10.0):
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    return HeatPumpDesignPoint(
        cycle="Vapour compression cycle",
        condensers=(HeatPumpDesignLevel(temperature=150.0, duty=100.0),),
        evaporators=(HeatPumpDesignLevel(temperature=90.0, duty=100.0),),
        state={
            "refrigerants": ["WATER"],
            "subcooling": [subcooling],
            "ihx_gas_rise": [0.0],
            "superheat": [0.0],
        },
    )


def _linear_in_subcooling(point):
    # More subcooling at the same condenser heat: less mass flow, less
    # work, and the evaporator draws the difference.
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpPerformance,
    )

    heat = sum(level.duty for level in point.condensers)
    work = heat * (0.25 - 0.002 * float(point.state["subcooling"][0]))
    return HeatPumpPerformance(
        work=work,
        condensers=point.condensers,
        evaporators=(
            HeatPumpDesignLevel(
                temperature=point.evaporators[0].temperature, duty=heat - work
            ),
        ),
        condenser_streams=(),
        evaporator_streams=(),
    )


def _with_a_subcooled_tail(evaluate, capacity):
    # The condenser stream as a cycle reports it: a condensing segment of
    # 0.01 K at the level, then the subcooled liquid, ``capacity`` kW/K per
    # kW of the level's heat.
    from OpenPinch.contracts.hpr_design_point import HeatPumpStreamProfile

    def evaluator(point):
        performance = evaluate(point)
        level = performance.condensers[0]
        subcooling = float(point.state["subcooling"][0])
        tail = capacity * level.duty * subcooling

        def segment(name, supply, target, heat):
            return HeatPumpStreamProfile(
                name=name,
                supply_temperature=supply,
                target_temperature=target,
                heat_flow=heat,
                heat_transfer_coefficient=1.0,
                contribution=1.0,
            )

        condensing = segment(
            "Condenser.S1",
            level.temperature,
            level.temperature - 0.01,
            level.duty - tail,
        )
        subcooled = segment(
            "Condenser.S2",
            level.temperature - 0.01,
            level.temperature - 0.01 - subcooling,
            tail,
        )
        stream = segment(
            "Condenser",
            level.temperature,
            subcooled.target_temperature,
            level.duty,
        ).model_copy(update={"segments": (condensing, subcooled)})
        return performance.model_copy(update={"condenser_streams": (stream,)})

    return evaluator


def test_the_levels_model_gives_each_condenser_levels_subcooled_capacity():
    # The network's subcooled tail is a stream of its own (R12 step 2):
    # its heat capacity flowrate per unit of the level's heat comes from
    # the cycle's own subcooled liquid.
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    point = _subcooled_one_by_one()

    model = local_levels_model(
        point, _with_a_subcooled_tail(_linear_in_subcooling, 0.004)
    )

    assert model.subcooled_capacity == pytest.approx((0.004,), rel=1e-9)


def test_the_levels_model_follows_a_condenser_levels_subcooling():
    # R12 step 1: subcooling is free in the network, so the model gains the
    # work's slope in each condenser level's subcooling at its heat.
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    point = _subcooled_one_by_one()

    model = local_levels_model(point, _linear_in_subcooling)

    assert model.work((150.0,), (90.0,), (100.0,), subcooling=(16.0,)) == pytest.approx(
        _linear_in_subcooling(_subcooled_one_by_one(16.0)).work, rel=1e-9
    )


def test_the_levels_models_draws_follow_a_condenser_levels_subcooling():
    # The evaporators draw what the work no longer takes: the network's
    # evaporator streams follow the subcooling too.
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    point = _subcooled_one_by_one()

    model = local_levels_model(point, _linear_in_subcooling)

    assert model.draws(
        (150.0,), (90.0,), (100.0,), subcooling=(16.0,)
    ) == pytest.approx(
        tuple(
            level.duty
            for level in _linear_in_subcooling(_subcooled_one_by_one(16.0)).evaporators
        ),
        rel=1e-9,
    )


def _linear_in_superheat(point):
    # Superheated suction at the same condenser heat: more work, the
    # evaporator drawing the rest.
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpPerformance,
    )

    heat = sum(level.duty for level in point.condensers)
    work = heat * (0.25 + 0.001 * float(point.state["superheat"][0]))
    return HeatPumpPerformance(
        work=work,
        condensers=point.condensers,
        evaporators=(
            HeatPumpDesignLevel(
                temperature=point.evaporators[0].temperature, duty=heat - work
            ),
        ),
        condenser_streams=(),
        evaporator_streams=(),
    )


def _superheated_one_by_one(superheat: float):
    point = _subcooled_one_by_one()
    return point.model_copy(update={"state": {**point.state, "superheat": [superheat]}})


def test_the_levels_model_follows_an_evaporator_levels_superheat():
    # R12 step 4: superheat is free in the network as subcooling is.
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    model = local_levels_model(_superheated_one_by_one(3.0), _linear_in_superheat)

    assert model.work((150.0,), (90.0,), (100.0,), superheat=(8.0,)) == pytest.approx(
        _linear_in_superheat(_superheated_one_by_one(8.0)).work, rel=1e-9
    )


def test_the_levels_models_draws_follow_an_evaporator_levels_superheat():
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    model = local_levels_model(_superheated_one_by_one(3.0), _linear_in_superheat)

    assert model.draws((150.0,), (90.0,), (100.0,), superheat=(8.0,)) == pytest.approx(
        tuple(
            level.duty
            for level in _linear_in_superheat(_superheated_one_by_one(8.0)).evaporators
        ),
        rel=1e-9,
    )


def test_a_cascades_levels_model_gives_each_evaporator_level_its_superheat():
    # R12: a target records one superheat for every stage ([0.0] from
    # CoolProp); a 2x2 cascade's model holds one per evaporator level, each
    # level's work slope its own stage's.
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
        HeatPumpPerformance,
    )

    def evaluator(point):
        stages = [float(value) for value in point.state["superheat"]]
        stages = stages * 3 if len(stages) == 1 else stages
        heat = sum(level.duty for level in point.condensers)
        work = heat * (0.25 + 0.001 * stages[1] + 0.002 * stages[2])
        draw = heat - work
        return HeatPumpPerformance(
            work=work,
            condensers=point.condensers,
            evaporators=tuple(
                HeatPumpDesignLevel(temperature=level.temperature, duty=draw / 2.0)
                for level in point.evaporators
            ),
            condenser_streams=(),
            evaporator_streams=(),
        )

    point = HeatPumpDesignPoint(
        cycle="Cascade vapour compression cycles",
        condensers=(
            HeatPumpDesignLevel(temperature=160.0, duty=100.0),
            HeatPumpDesignLevel(temperature=140.0, duty=100.0),
        ),
        evaporators=(
            HeatPumpDesignLevel(temperature=90.0, duty=75.0),
            HeatPumpDesignLevel(temperature=70.0, duty=75.0),
        ),
        state={"refrigerants": ["WATER"] * 3, "superheat": [0.0]},
    )

    model = local_levels_model(point, evaluator)

    assert model.superheat == (0.0, 0.0)
    assert model.d_superheat == pytest.approx((0.001, 0.002), rel=1e-6)


def test_a_tails_capacity_is_taken_past_the_cycles_merging_of_segments():
    # The cycle builds its streams to 0.5 K (``dt_diff_max``): a superheat
    # under that merges into the evaporating segment, so the capacity is
    # taken at a step past it (air_pinch's 3x2 cascade read none,
    # 2026-12-23).
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.contracts.hpr_design_point import HeatPumpStreamProfile

    def segment(name, supply, target, heat):
        return HeatPumpStreamProfile(
            name=name,
            supply_temperature=supply,
            target_temperature=target,
            heat_flow=heat,
            heat_transfer_coefficient=1.0,
            contribution=1.0,
        )

    def evaluator(point):
        performance = _linear_in_superheat(point)
        level = performance.evaporators[0]
        superheat = float(point.state["superheat"][0])
        tail = 0.006 * level.duty * superheat
        if superheat <= 0.5:
            segments = (
                segment(
                    "Evaporator.S1",
                    level.temperature,
                    level.temperature + superheat,
                    level.duty,
                ),
            )
        else:
            segments = (
                segment(
                    "Evaporator.S1",
                    level.temperature,
                    level.temperature + 0.01,
                    level.duty - tail,
                ),
                segment(
                    "Evaporator.S2",
                    level.temperature + 0.01,
                    level.temperature + 0.01 + superheat,
                    tail,
                ),
            )
        stream = segment(
            "Evaporator",
            level.temperature,
            segments[-1].target_temperature,
            level.duty,
        ).model_copy(update={"segments": segments})
        return performance.model_copy(update={"evaporator_streams": (stream,)})

    model = local_levels_model(_superheated_one_by_one(0.0), evaluator)

    assert model.superheated_capacity == pytest.approx((0.006,), rel=1e-9)


def test_the_levels_model_gives_each_evaporator_levels_superheated_capacity():
    # CoolProp's cycles have no superheat, so the superheated vapour's heat
    # capacity flowrate, per unit of the level's draw, is taken a step in.
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.contracts.hpr_design_point import HeatPumpStreamProfile

    def segment(name, supply, target, heat):
        return HeatPumpStreamProfile(
            name=name,
            supply_temperature=supply,
            target_temperature=target,
            heat_flow=heat,
            heat_transfer_coefficient=1.0,
            contribution=1.0,
        )

    def evaluator(point):
        performance = _linear_in_superheat(point)
        level = performance.evaporators[0]
        superheat = float(point.state["superheat"][0])
        tail = 0.006 * level.duty * superheat
        evaporating = segment(
            "Evaporator.S1",
            level.temperature,
            level.temperature + 0.01,
            level.duty - tail,
        )
        segments = (evaporating,)
        if superheat > 0.0:
            segments += (
                segment(
                    "Evaporator.S2",
                    level.temperature + 0.01,
                    level.temperature + 0.01 + superheat,
                    tail,
                ),
            )
        stream = segment(
            "Evaporator",
            level.temperature,
            segments[-1].target_temperature,
            level.duty,
        ).model_copy(update={"segments": segments})
        return performance.model_copy(update={"evaporator_streams": (stream,)})

    model = local_levels_model(_superheated_one_by_one(0.0), evaluator)

    assert model.superheated_capacity == pytest.approx((0.006,), rel=1e-9)


def test_a_model_of_some_levels_keeps_their_superheat():
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpPerformance,
    )

    point = _subcooled_one_by_one().model_copy(
        update={
            "evaporators": (
                HeatPumpDesignLevel(temperature=100.0, duty=50.0),
                HeatPumpDesignLevel(temperature=80.0, duty=50.0),
            ),
            "state": {
                "refrigerants": ["WATER", "WATER"],
                "subcooling": [10.0],
                "ihx_gas_rise": [0.0, 0.0],
                "superheat": [2.0, 4.0],
            },
        }
    )

    def evaluator(one):
        # Each evaporator level's superheat costs work on its share.
        heat = sum(level.duty for level in one.condensers)
        work = heat * (
            0.25
            + 0.0005 * float(one.state["superheat"][0])
            + 0.0008 * float(one.state["superheat"][1])
        )
        return HeatPumpPerformance(
            work=work,
            condensers=one.condensers,
            evaporators=tuple(
                HeatPumpDesignLevel(
                    temperature=level.temperature, duty=0.5 * (heat - work)
                )
                for level in one.evaporators
            ),
            condenser_streams=(),
            evaporator_streams=(),
        )

    model = local_levels_model(point, evaluator)

    some = model.levels((0,), (1,))

    assert some.work((150.0,), (80.0,), (100.0,), superheat=(7.0,)) == pytest.approx(
        model.work((150.0,), (100.0, 80.0), (100.0,), superheat=(2.0, 7.0)),
        rel=1e-12,
    )


def test_a_model_of_some_levels_keeps_their_subcooling():
    # A level with no duty has no stream: the network's model of the levels
    # it has carries those levels' subcooling.
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpPerformance,
    )

    point = _subcooled_one_by_one().model_copy(
        update={
            "condensers": (
                HeatPumpDesignLevel(temperature=150.0, duty=60.0),
                HeatPumpDesignLevel(temperature=130.0, duty=40.0),
            ),
            "state": {
                "refrigerants": ["WATER", "WATER"],
                "subcooling": [10.0, 5.0],
                "ihx_gas_rise": [0.0, 0.0],
                "superheat": [0.0],
            },
        }
    )

    def evaluator(one):
        # Each level's subcooling saves work on its own heat.
        work = sum(
            level.duty * (0.25 - (0.002, 0.003)[k] * float(one.state["subcooling"][k]))
            for k, level in enumerate(one.condensers)
        )
        heat = sum(level.duty for level in one.condensers)
        return HeatPumpPerformance(
            work=work,
            condensers=one.condensers,
            evaporators=(
                HeatPumpDesignLevel(
                    temperature=one.evaporators[0].temperature, duty=heat - work
                ),
            ),
            condenser_streams=(),
            evaporator_streams=(),
        )

    model = local_levels_model(point, evaluator)

    some = model.levels((1,), (0,))

    assert some.work((130.0,), (90.0,), (40.0,), subcooling=(9.0,)) == pytest.approx(
        model.work((150.0, 130.0), (90.0,), (0.0, 40.0), subcooling=(10.0, 9.0)),
        rel=1e-12,
    )


def test_a_model_of_some_levels_is_the_machines_with_the_others_idle():
    # User 2026-12-18: one way to move, each level free. A level with no
    # duty has no stream, so the network gets the model of the levels it
    # has: the machine's, those others unmoved and carrying no heat.
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    three = _cascade_three_by_two()
    point = three.model_copy(
        update={
            "condensers": (
                three.condensers[0],
                three.condensers[1].model_copy(update={"duty": 0.0}),
                three.condensers[2],
            )
        }
    )
    model = local_levels_model(point)

    some = model.levels((0, 2), (0, 1))

    assert some.work((163.0, 118.0), (88.0, 72.0), (105.0, 45.0)) == pytest.approx(
        model.work((163.0, 140.0, 118.0), (88.0, 72.0), (105.0, 0.0, 45.0)),
        rel=1e-12,
    )
    assert some.draws((163.0, 118.0), (88.0, 72.0), (105.0, 45.0)) == pytest.approx(
        model.draws((163.0, 140.0, 118.0), (88.0, 72.0), (105.0, 0.0, 45.0)),
        rel=1e-12,
    )


def test_each_condenser_levels_marginal_work_is_the_analytic_one():
    # W12 row 12.6. A cascade Carnot machine runs between the entropic means
    # of its condensers' duties and its evaporators' caps, so its work is
    # Q f(T_h), f(T) = (T - T_l) / (T - (1 - eta) T_l), and a condenser
    # level's marginal work per unit heat is f + f'(T_h) T_h (1 - T_h / T_i),
    # in kelvin.
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    point = _cascade_three_by_two()
    eta = 0.5
    T = [level.temperature + 273.15 for level in point.condensers]
    Q = [level.duty for level in point.condensers]
    T_h = sum(Q) / sum(q / t for q, t in zip(Q, T, strict=True))
    caps = [level.duty for level in point.evaporators]
    T_l = sum(caps) / sum(
        q / (level.temperature + 273.15)
        for q, level in zip(caps, point.evaporators, strict=True)
    )
    D = T_h - (1.0 - eta) * T_l
    f = (T_h - T_l) / D
    slope = eta * T_l / D**2

    model = local_levels_model(point)

    assert model.work_per_heat == pytest.approx(
        tuple(f + slope * T_h * (1.0 - T_h / t) for t in T), rel=1e-4
    )


def test_a_level_with_no_duty_has_its_analytic_marginal_work():
    # A machine shared over periods can run a level in one period and not
    # another (the crude preheat train): the level's marginal work at no
    # duty is still f + f'(T_h) T_h (1 - T_h / T_i).
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    point = _cascade_three_by_two()
    upper, middle, lower = point.condensers
    point = point.model_copy(
        update={"condensers": (upper, middle, lower.model_copy(update={"duty": 0.0}))}
    )
    eta = 0.5
    T = [level.temperature + 273.15 for level in point.condensers]
    Q = [level.duty for level in point.condensers]
    T_h = sum(Q) / sum(q / t for q, t in zip(Q, T, strict=True))
    caps = [level.duty for level in point.evaporators]
    T_l = sum(caps) / sum(
        q / (level.temperature + 273.15)
        for q, level in zip(caps, point.evaporators, strict=True)
    )
    D = T_h - (1.0 - eta) * T_l
    f = (T_h - T_l) / D
    slope = eta * T_l / D**2

    model = local_levels_model(point)

    assert model.work_per_heat == pytest.approx(
        tuple(f + slope * T_h * (1.0 - T_h / t) for t in T), rel=1e-3
    )


def test_each_levels_temperature_slope_is_the_analytic_one():
    # A level moves its side's entropic mean by T_m^2 (Q_i / Q) / T_i^2, and
    # the work per unit of condenser heat f(T_h, T_l) moves with T_h by
    # eta T_l / D^2 and with T_l by -eta T_h / D^2.
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    point = _cascade_three_by_two()
    eta = 0.5

    def mean(levels):
        Q = sum(level.duty for level in levels)
        return Q / sum(level.duty / (level.temperature + 273.15) for level in levels)

    def moves(levels):
        Q = sum(level.duty for level in levels)
        T_m = mean(levels)
        return tuple(
            T_m**2 * (level.duty / Q) / (level.temperature + 273.15) ** 2
            for level in levels
        )

    T_h, T_l = mean(point.condensers), mean(point.evaporators)
    D = T_h - (1.0 - eta) * T_l

    model = local_levels_model(point)

    assert model.d_condensing == pytest.approx(
        tuple(eta * T_l / D**2 * m for m in moves(point.condensers)), rel=1e-4
    )
    assert model.d_evaporating == pytest.approx(
        tuple(-eta * T_h / D**2 * m for m in moves(point.evaporators)), rel=1e-4
    )


def test_the_levels_model_gives_the_evaluators_work_at_its_point():
    # A network model starts at the point, so the machine's cost there must
    # be the evaluator's, not the forward differences' sum.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    point = _cascade_three_by_two()

    model = local_levels_model(point)

    assert model.work(
        tuple(level.temperature for level in point.condensers),
        tuple(level.temperature for level in point.evaporators),
        tuple(level.duty for level in point.condensers),
    ) == pytest.approx(evaluate_design_point(point).work, rel=1e-12)


def test_the_levels_model_gives_the_evaluators_draws_at_its_point():
    # Row 12.7 sets each evaporator stream's duty to its modelled draw, so
    # at the point the draws are the cycle's own.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    point = _cascade_three_by_two()

    model = local_levels_model(point)

    assert model.draws(
        tuple(level.temperature for level in point.condensers),
        tuple(level.temperature for level in point.evaporators),
        tuple(level.duty for level in point.condensers),
    ) == pytest.approx(
        tuple(level.duty for level in evaluate_design_point(point).evaporators),
        rel=1e-12,
    )


def test_a_refrigerators_levels_model_gives_its_cooling_and_work_at_its_point():
    # Codex on #813: a refrigerator's evaluator holds its evaporators and
    # its condensers follow. The model, in the condensers' heat, must give
    # the refrigerator's own cooling and work at its point, not a machine
    # whose evaporators draw the condensers' total.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    heat_pump = _cascade_three_by_two()
    performance = evaluate_design_point(heat_pump)
    point = heat_pump.model_copy(
        update={
            "duty": "refrigeration",
            "condensers": tuple(
                level.model_copy(update={"duty": done.duty})
                for level, done in zip(
                    heat_pump.condensers, performance.condensers, strict=True
                )
            ),
            "evaporators": tuple(
                level.model_copy(update={"duty": done.duty})
                for level, done in zip(
                    heat_pump.evaporators, performance.evaporators, strict=True
                )
            ),
        }
    )
    cooled = evaluate_design_point(point)

    model = local_levels_model(point)

    temperatures = (
        tuple(level.temperature for level in point.condensers),
        tuple(level.temperature for level in point.evaporators),
        tuple(level.duty for level in cooled.condensers),
    )
    assert model.work(*temperatures) == pytest.approx(cooled.work, rel=1e-9)
    assert model.draws(*temperatures) == pytest.approx(
        tuple(level.duty for level in cooled.evaporators), rel=1e-9
    )


def test_the_levels_model_closes_its_machines_balance_at_any_move():
    # Row 12.7 closes the balance per machine: the condensers' heat is the
    # work plus the draws, wherever the levels go.
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    point = _cascade_three_by_two()
    model = local_levels_model(point)
    # Every level moves off the point: the condensers by +8, -7 and +1 K,
    # the evaporators by -6 and +5 K, and each condenser duty changes.
    condensing = tuple(
        level.temperature + dT
        for level, dT in zip(point.condensers, (8.0, -7.0, 1.0), strict=True)
    )
    evaporating = tuple(
        level.temperature + dT
        for level, dT in zip(point.evaporators, (-6.0, 5.0), strict=True)
    )
    duties = (80.0, 70.0, 45.0)

    assert sum(duties) == pytest.approx(
        model.work(condensing, evaporating, duties)
        + sum(model.draws(condensing, evaporating, duties)),
        rel=1e-9,
    )


def _levels_model_error(point, model, dT, factors):
    """The levels model's signed relative error in the work against the
    evaluator, with each level moved by ``dT`` (condensers, then
    evaporators, K) and each condenser level's duty times ``factors``."""
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point

    nc = len(point.condensers)
    condensers = tuple(
        level.model_copy(
            update={"temperature": level.temperature + dT[k], "duty": level.duty * f}
        )
        for k, (level, f) in enumerate(zip(point.condensers, factors, strict=True))
    )
    # Caps ten times the duties keep the evaporators' split and never bind.
    evaporators = tuple(
        level.model_copy(
            update={
                "temperature": level.temperature + dT[nc + k],
                "duty": level.duty * 10.0,
            }
        )
        for k, level in enumerate(point.evaporators)
    )
    actual = evaluate_design_point(
        point.model_copy(update={"condensers": condensers, "evaporators": evaporators})
    ).work
    predicted = model.work(
        tuple(level.temperature for level in condensers),
        tuple(level.temperature for level in evaporators),
        tuple(level.duty for level in condensers),
    )
    return (predicted - actual) / actual


def test_shared_slopes_hold_a_cascade_carnot_machine_of_several_levels():
    # Row 12.6's measure, +-10 K on each level and +-25 % on each condenser
    # level's duty, on the 3x2 machine (measured 2026-12-17):
    # - one level moved alone: at most 0.19 %;
    # - one condenser level's duty alone: at most 0.008 %;
    # - each side moved together, a lift 20 K up or down: 1.2 % and 2.3 %,
    #   exactly the tied model's error (row 12.4), so first order in the
    #   temperatures, not the shared slopes, sets it (0.34 % at +-5 K);
    # - a condenser level's duty moved as well adds at most 0.24 % to the
    #   lift-up move's error and 0.67 % to the lift-down one's: what shared
    #   slopes cost, under the row's 1 %, so they stay shared.
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

    point = _cascade_three_by_two()
    model = local_levels_model(point)
    nc, ne = len(point.condensers), len(point.evaporators)
    span, share = 10.0, 0.25
    ones = [1.0] * nc
    lifts = ([span] * nc + [-span] * ne, [-span] * nc + [span] * ne)

    def error(dT, factors=ones):
        return _levels_model_error(point, model, dT, factors)

    alone = [
        error([sign * span * (k == m) for k in range(nc + ne)])
        for m in range(nc + ne)
        for sign in (-1.0, 1.0)
    ]
    duties = [
        [1.0 + sign * share * (k == i) for k in range(nc)]
        for i in range(nc)
        for sign in (-1.0, 1.0)
    ]

    assert max(map(abs, alone)) < 0.002
    assert max(abs(error([0.0] * (nc + ne), f)) for f in duties) < 1e-4
    assert max(abs(error(dT, f) - error(dT)) for dT in lifts for f in duties) < 0.01


def test_each_evaluation_caps_the_evaporators_in_their_share_of_the_heat():
    # Each evaporator's cap rises in its share of the condensers' 160 kW,
    # so the evaporators may draw what any lift leaves them without the
    # condensers' duties moving. (Was the tied model's check that each
    # difference moves a whole side; the levels model moves one level at a
    # time, W12b, and keeps the cap.)
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
        HeatPumpPerformance,
    )

    point = HeatPumpDesignPoint(
        cycle="Cascade Carnot",
        condensers=(
            HeatPumpDesignLevel(temperature=160.0, duty=100.0),
            HeatPumpDesignLevel(temperature=130.0, duty=60.0),
        ),
        evaporators=(
            HeatPumpDesignLevel(temperature=95.0, duty=90.0),
            HeatPumpDesignLevel(temperature=60.0, duty=30.0),
        ),
    )
    seen = []

    def evaluator(moved):
        seen.append(moved)
        return HeatPumpPerformance(
            work=40.0,
            condensers=moved.condensers,
            evaporators=moved.evaporators,
            condenser_streams=(),
            evaporator_streams=(),
        )

    local_levels_model(point, evaluator, step=0.5)

    assert {tuple(level.duty for level in one.evaporators) for one in seen} == {
        (120.0, 40.0)
    }
