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


def _carnot_point():
    from OpenPinch.analysis.heat_pumps.design_point import design_point

    problem = PinchProblem(BASIC_PINCH, project_name="Local")
    target = problem.target.carnot_heat_pump(
        condensers=1, evaporators=1, maximum_restarts=0, maximum_evaluations=50
    )
    return design_point(target), target


def test_a_carnot_machines_slopes_are_the_analytic_ones():
    # Heating COP 1 + eta Te / (Tc - Te), so the work per unit heat is
    # (Tc - Te) / (Tc - (1 - eta) Te), in kelvin.
    from OpenPinch.analysis.heat_pumps.local_model import local_model

    point, target = _carnot_point()
    eta = float(target.config.hpr.eta_ii_carnot)
    Tc = point.condensers[0].temperature + 273.15
    Te = point.evaporators[0].temperature + 273.15
    D = Tc - (1.0 - eta) * Te

    model = local_model(point)

    assert model.work_per_heat == pytest.approx((Tc - Te) / D)
    # A central difference at 0.5 K is off the slope by its truncation
    # error, about 2e-6 of it here.
    assert model.d_condensing == pytest.approx(eta * Te / D**2, rel=1e-5)
    assert model.d_evaporating == pytest.approx(-eta * Tc / D**2, rel=1e-5)


def test_a_water_machines_model_holds_over_the_default_range():
    # Measured 2026-12-09 on basic_pinch, water 1x1 at 227 C condensing and
    # 116 C evaporating: the model is off the cycle's work per unit heat by
    # at most 0.27 % over +-10 K (0.06 % over +-5 K), so the default range
    # is 10 K, as the plan proposed.
    import itertools

    from OpenPinch.analysis.heat_pumps.design_point import (
        design_point,
        evaluate_design_point,
    )
    from OpenPinch.analysis.heat_pumps.local_model import (
        DEFAULT_TEMPERATURE_RANGE,
        local_model,
    )

    problem = PinchProblem(BASIC_PINCH, project_name="Local")
    point = design_point(
        problem.target.vapour_compression_heat_pump(
            refrigerants=["water"],
            condensers=1,
            evaporators=1,
            maximum_restarts=0,
            maximum_evaluations=40,
        )
    )
    model = local_model(point)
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
        performance = evaluate_design_point(moved)
        actual = performance.work / performance.condensers[0].duty
        predicted = model.work(
            moved.condensers[0].temperature, moved.evaporators[0].temperature, 1.0
        )
        errors.append(abs(predicted - actual) / actual)

    assert max(errors) < 0.005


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


def test_each_difference_moves_every_level_of_its_side():
    # W12 row 12.4: a side of several levels moves as one, as its streams
    # do in the network model. Each evaporator's cap rises in its share of
    # the condensers' 160 kW, so the evaporators may draw what any lift
    # leaves them without the condensers' duties moving.
    from OpenPinch.analysis.heat_pumps.local_model import local_model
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

    local_model(point, evaluator, step=0.5)

    moves = {
        (
            tuple(
                round(new.temperature - old.temperature, 9)
                for new, old in zip(one.condensers, point.condensers, strict=True)
            ),
            tuple(
                round(new.temperature - old.temperature, 9)
                for new, old in zip(one.evaporators, point.evaporators, strict=True)
            ),
        )
        for one in seen
    }
    assert moves == {
        ((0.0, 0.0), (0.0, 0.0)),
        ((0.5, 0.5), (0.0, 0.0)),
        ((-0.5, -0.5), (0.0, 0.0)),
        ((0.0, 0.0), (0.5, 0.5)),
        ((0.0, 0.0), (-0.5, -0.5)),
    }
    assert {tuple(level.duty for level in one.evaporators) for one in seen} == {
        (120.0, 40.0)
    }
