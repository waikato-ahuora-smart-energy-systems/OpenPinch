"""The free heat pump's outer loop, with a stub evaluator and stubbed solves.

Review row 10.10, the 2026-11-25 plan's row 6.6: evaluate the machine,
rebuild its local model, solve the network with it free, check the solved
point on the actual cycle with a fixed-stream solve, and keep the step only
when that costs less.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_pumps.outer_loop import (
    FixedSolve,
    OuterLoopSettings,
    run_outer_loop,
)
from OpenPinch.contracts.hpr_design_point import (
    HeatPumpDesignLevel,
    HeatPumpDesignPoint,
    HeatPumpPerformance,
)


def _point(condensing: float, evaporating: float, duty: float) -> HeatPumpDesignPoint:
    return HeatPumpDesignPoint(
        cycle="carnot",
        condensers=(HeatPumpDesignLevel(temperature=condensing, duty=duty),),
        evaporators=(HeatPumpDesignLevel(temperature=evaporating, duty=duty),),
    )


def _evaluate(point: HeatPumpDesignPoint) -> HeatPumpPerformance:
    """An ideal machine: work per unit heat 1 - Te/Tc in kelvin."""
    (condenser,) = point.condensers
    (evaporator,) = point.evaporators
    work = condenser.duty * (
        1.0 - (evaporator.temperature + 273.15) / (condenser.temperature + 273.15)
    )
    return HeatPumpPerformance(
        work=work,
        condensers=(condenser,),
        evaporators=(
            HeatPumpDesignLevel(
                temperature=evaporator.temperature, duty=condenser.duty - work
            ),
        ),
        condenser_streams=(),
        evaporator_streams=(),
    )


def test_an_improving_step_is_kept():
    # The network moves the condenser 4 K down; the fixed-stream solve
    # there costs less than today's network, so that network is returned.
    start = _point(120.0, 60.0, 100.0)
    moved = _point(116.0, 60.0, 100.0)

    def solve_free(point, performance, model, temperature_range, size_range):
        return moved

    def solve_fixed(point, performance):
        return FixedSolve(network=("at", point.condensers[0].temperature), cost=90.0)

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=_evaluate,
        solve_free=solve_free,
        solve_fixed=solve_fixed,
        settings=OuterLoopSettings(passes=1),
    )

    assert outcome.point == moved
    assert outcome.network == ("at", 116.0)
    assert outcome.cost == 90.0


def test_a_worsening_step_halves_the_range_and_keeps_the_old_point():
    # Each step the network takes costs more on the actual cycle: the next
    # pass starts from the old point with half the range, and today's
    # network is returned.
    start = _point(120.0, 60.0, 100.0)
    asked = []

    def solve_free(point, performance, model, temperature_range, size_range):
        asked.append((point, temperature_range, size_range))
        return _point(point.condensers[0].temperature - temperature_range, 60.0, 100.0)

    def solve_fixed(point, performance):
        return FixedSolve(network="dearer", cost=110.0)

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=_evaluate,
        solve_free=solve_free,
        solve_fixed=solve_fixed,
        settings=OuterLoopSettings(passes=3),
    )

    assert asked == [(start, 10.0, 0.25), (start, 5.0, 0.125), (start, 2.5, 0.0625)]
    assert outcome.point == start
    assert outcome.network == "today"


@pytest.mark.parametrize(("best", "near"), [(100.0, 100.5), (-100.0, -99.5)])
def test_a_step_dearer_by_less_than_the_cost_tolerance_moves_the_point_on(best, near):
    # W12b, crude x1.5 (user 2026-12-21): the check of nearly the same point
    # varies by about 1 %, so a step dearer than the best by less than
    # cost_tolerance (1 % of the best) moves the point on at the same range;
    # the best network is still the one returned. Exported steam can make the
    # best cost negative, so the tolerance is a share of the cost's size.
    start = _point(120.0, 60.0, 100.0)
    asked = []

    def solve_free(point, performance, model, temperature_range, size_range):
        asked.append((point.condensers[0].temperature, temperature_range))
        return _point(point.condensers[0].temperature - 2.0, 60.0, 100.0)

    def solve_fixed(point, performance):
        return FixedSolve(network="near", cost=near)

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=best),
        evaluate=_evaluate,
        solve_free=solve_free,
        solve_fixed=solve_fixed,
        settings=OuterLoopSettings(passes=3),
    )

    assert asked == [(120.0, 10.0), (118.0, 10.0), (116.0, 10.0)]
    assert outcome.network == "today"
    assert outcome.cost == best


def test_the_point_returned_is_the_best_networks_not_one_moved_on_from():
    # Codex on #819: a pass within cost_tolerance moves the loop on, but
    # the outcome's point is the one its network was checked at, so the
    # machine's free record matches the network returned.
    start = _point(120.0, 60.0, 100.0)

    def solve_free(point, performance, model, temperature_range, size_range):
        return _point(point.condensers[0].temperature - 2.0, 60.0, 100.0)

    def solve_fixed(point, performance):
        return FixedSolve(network="near", cost=100.5)

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=_evaluate,
        solve_free=solve_free,
        solve_fixed=solve_fixed,
        settings=OuterLoopSettings(passes=3),
    )

    assert outcome.point == start


def test_a_kept_step_regrows_the_range_up_to_its_setting():
    # User 2026-12-18 (basic_pinch x1.5): one dearer step halved the range
    # for good, so the loop ran out of passes still shrinking the machine.
    # A kept step now doubles the range back, never past its setting.
    start = _point(120.0, 60.0, 100.0)
    asked = []
    costs = iter([110.0, 90.0, 80.0, 70.0])

    def solve_free(point, performance, model, temperature_range, size_range):
        asked.append((temperature_range, size_range))
        return _point(point.condensers[0].temperature - temperature_range, 60.0, 100.0)

    def solve_fixed(point, performance):
        return FixedSolve(network="moved", cost=next(costs))

    run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=_evaluate,
        solve_free=solve_free,
        solve_fixed=solve_fixed,
        settings=OuterLoopSettings(passes=4),
    )

    assert asked == [(10.0, 0.25), (5.0, 0.125), (10.0, 0.25), (10.0, 0.25)]


def test_the_loop_stops_when_the_network_agrees_with_the_point():
    # The first step moves 4 K and pays; from there the network moves the
    # machine less than the tolerance, so the point stands, after two
    # passes of eight, with no fixed-stream solve for the second.
    start = _point(120.0, 60.0, 100.0)
    moved = _point(116.0, 60.0, 100.0)
    steps = iter([moved, _point(116.05, 60.05, 100.05)])
    fixed = []

    def solve_free(point, performance, model, temperature_range, size_range):
        return next(steps)

    def solve_fixed(point, performance):
        fixed.append(point)
        return FixedSolve(network="moved", cost=90.0)

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=_evaluate,
        solve_free=solve_free,
        solve_fixed=solve_fixed,
        settings=OuterLoopSettings(),
    )

    assert fixed == [moved]
    assert outcome.point == moved
    assert outcome.converged
    assert outcome.passes == 2


def test_with_no_incumbent_a_move_within_the_tolerance_is_still_checked():
    # A rescue starts from no network (W12 row 12.0): a first move smaller
    # than the tolerance agrees with the point, but stopping there unchecked
    # would discard a network that fits at it (review of #808).
    import math

    start = _point(120.0, 60.0, 100.0)
    near = _point(120.05, 60.0, 100.0)
    fixed = []

    def solve_fixed(point, performance):
        fixed.append(point)
        return FixedSolve(network="fits", cost=90.0)

    outcome = run_outer_loop(
        start,
        FixedSolve(network=None, cost=math.inf),
        evaluate=_evaluate,
        solve_free=lambda point, performance, model, temperature, size: near,
        solve_fixed=solve_fixed,
        settings=OuterLoopSettings(),
    )

    assert fixed == [near]
    assert outcome.network == "fits"
    assert outcome.point == near
    assert outcome.converged


def test_a_step_that_moves_only_the_air_is_checked():
    # Plan row 6.8: the air an evaporator draws on is part of the point. A
    # step that moves it alone is a step, checked on the actual cycle, not
    # agreement (Codex review of #722).
    start = _point(120.0, 60.0, 100.0).model_copy(update={"air_duty": 20.0})
    more_air = start.model_copy(update={"air_duty": 30.0})
    fixed = []

    def solve_free(point, performance, model, temperature_range, size_range):
        return more_air

    def solve_fixed(point, performance):
        fixed.append(point)
        return FixedSolve(network="more air", cost=90.0)

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=_evaluate,
        solve_free=solve_free,
        solve_fixed=solve_fixed,
        settings=OuterLoopSettings(passes=2),
    )

    assert fixed == [more_air]
    assert outcome.network == "more air"


def test_a_machine_over_periods_moves_one_point_per_period():
    # Plan row 6.8, per-period temperatures: the point is one design point
    # per period, each evaluated and modelled on its own; the step is the
    # network's move of all of them, and agreement needs every period's.
    start = (_point(120.0, 60.0, 100.0), _point(125.0, 60.0, 150.0))
    moved = (_point(116.0, 60.0, 100.0), _point(125.0, 64.0, 150.0))
    seen = []

    def solve_free(point, performance, model, temperature_range, size_range):
        seen.append((point, len(performance), len(model)))
        return moved if point == start else point

    def solve_fixed(point, performance):
        assert len(performance) == 2
        return FixedSolve(network="moved", cost=90.0)

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=_evaluate,
        solve_free=solve_free,
        solve_fixed=solve_fixed,
        settings=OuterLoopSettings(),
    )

    assert seen == [(start, 2, 2), (moved, 2, 2)]
    assert outcome.point == moved
    assert outcome.converged


def test_a_machine_shrinking_away_is_dropped():
    # Plan row 6.9, user 2026-12-10: a machine the network keeps shrinking
    # does not pay. Once a kept step leaves its condenser under 5 % of
    # where it started, the loop stops: the design without it is ranked
    # anyway, and the passes left would only shrink it further.
    start = _point(120.0, 60.0, 100.0)
    sizes = iter([75.0, 56.0, 42.0, 31.0, 4.0, 3.0, 2.0])

    def solve_free(point, performance, model, temperature_range, size_range):
        return _point(120.0, 60.0, next(sizes))

    costs = iter(range(99, 0, -1))

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=_evaluate,
        solve_free=solve_free,
        solve_fixed=lambda point, performance: FixedSolve(
            network=point.condensers[0].duty, cost=next(costs)
        ),
        settings=OuterLoopSettings(passes=15),
    )

    assert outcome.dropped
    assert outcome.passes == 5
    assert outcome.network == 4.0
    assert not outcome.converged


def test_a_step_with_no_fixed_stream_network_is_a_worse_one():
    # No network around the streams at the moved point (``solve_fixed``
    # returns None): the step is refused and the range halved.
    start = _point(120.0, 60.0, 100.0)
    ranges = []

    def solve_free(point, performance, model, temperature_range, size_range):
        ranges.append(temperature_range)
        return _point(110.0, 60.0, 100.0)

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=_evaluate,
        solve_free=solve_free,
        solve_fixed=lambda point, performance: None,
        settings=OuterLoopSettings(passes=2),
    )

    assert ranges == [10.0, 5.0]
    assert outcome.network == "today"


def test_a_step_the_cycle_cannot_evaluate_is_a_worse_one():
    # A vapour compression cycle may not solve at the point the network
    # proposes (Codex review of #720): the step is refused and the range
    # halved, as for a dearer one, and the best so far stands.
    start = _point(120.0, 60.0, 100.0)
    ranges = []

    def evaluate(point):
        if point.condensers[0].temperature < 115.0:
            raise ValueError("The cycle did not solve at this design point.")
        return _evaluate(point)

    def solve_free(point, performance, model, temperature_range, size_range):
        ranges.append(temperature_range)
        return _point(110.0, 60.0, 100.0)

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=evaluate,
        solve_free=solve_free,
        solve_fixed=lambda point, performance: FixedSolve(network="moved", cost=1.0),
        settings=OuterLoopSettings(passes=2),
    )

    assert ranges == [10.0, 5.0]
    assert outcome.network == "today"


def test_a_point_whose_local_model_cannot_be_built_ends_the_loop():
    # The step to 110 degC pays, but the cycle does not solve half a kelvin
    # below it, where the local model's differences reach: no model can be
    # built there, so the loop stops with that step's network.
    start = _point(120.0, 60.0, 100.0)

    def evaluate(point):
        if point.condensers[0].temperature < 110.0:
            raise ValueError("The cycle did not solve at this design point.")
        return _evaluate(point)

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=evaluate,
        solve_free=lambda *args: _point(110.0, 60.0, 100.0),
        solve_fixed=lambda point, performance: FixedSolve(network="moved", cost=90.0),
        settings=OuterLoopSettings(),
    )

    assert outcome.network == "moved"
    assert outcome.passes == 2
    assert not outcome.converged


def test_a_loop_that_stops_early_says_why():
    # No model can be built at the start, so the machine never moves.
    def evaluate(point):
        raise ValueError("The cycle did not solve at this design point.")

    outcome = run_outer_loop(
        _point(120.0, 60.0, 100.0),
        FixedSolve(network="today", cost=100.0),
        evaluate=evaluate,
        solve_free=pytest.fail,
        solve_fixed=pytest.fail,
        settings=OuterLoopSettings(),
    )

    assert outcome.network == "today"
    assert not outcome.converged
    assert outcome.reason == "The cycle did not solve at this design point."


def test_a_start_on_a_limit_is_modelled_with_the_model_evaluator():
    # Unit lane on #825: a target sits on a limit as often as not, so its
    # model's differences cross it. The loop models the point it stands at
    # with ``model_evaluate``, which solves past the limits; only a point
    # the network moves the machine to is checked with ``evaluate``.
    start = _point(120.0, 60.0, 100.0)

    def evaluate(point):
        if point.condensers[0].temperature > 120.0:
            raise ValueError("The cycle breaks its pressure ratio limit.")
        return _evaluate(point)

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=evaluate,
        model_evaluate=_evaluate,
        solve_free=lambda *args: _point(116.0, 60.0, 100.0),
        solve_fixed=lambda point, performance: FixedSolve(network="moved", cost=90.0),
        settings=OuterLoopSettings(passes=1),
    )

    assert outcome.network == "moved"


def test_two_failed_free_solves_in_a_row_end_the_loop():
    # The network with the machine free did not solve (``solve_free``
    # returns None): it is tried once more at half the range (user
    # 2026-12-23: an Ipopt free solve fails where a smaller step solves;
    # was: one failure ended the loop), and a second failure in a row ends
    # it, the best so far standing.
    calls = []

    def solve_free(point, performance, model, temperature_range, size_range):
        calls.append((temperature_range, size_range))

    outcome = run_outer_loop(
        _point(120.0, 60.0, 100.0),
        FixedSolve(network="today", cost=100.0),
        evaluate=_evaluate,
        solve_free=solve_free,
        solve_fixed=lambda point, performance: None,
        settings=OuterLoopSettings(),
    )

    assert calls == [(10.0, 0.25), (5.0, 0.125)]
    assert outcome.network == "today"
    assert not outcome.converged


def test_failed_free_solves_over_the_budget_go_on_every_other_one_at_its_temperatures():
    # A machine over HPR_CAPITAL_BUDGET with its exchangers has to shrink, or
    # the design leaves it out: a free solve that fails is tried again with
    # the size alone free, then with the temperatures too, to the last pass.
    calls = []

    def solve_free(point, performance, model, temperature_range, size_range):
        calls.append((temperature_range, size_range))

    outcome = run_outer_loop(
        _point(120.0, 60.0, 100.0),
        FixedSolve(network="today", cost=100.0, over_budget=True),
        evaluate=_evaluate,
        solve_free=solve_free,
        solve_fixed=lambda point, performance: None,
        settings=OuterLoopSettings(passes=4),
    )

    assert calls == [(10.0, 0.25), (0.0, 0.125), (2.5, 0.0625), (0.0, 0.03125)]
    assert outcome.network == "today"


def test_a_worsening_step_over_the_budget_is_followed_by_one_at_its_temperatures():
    # The step with the temperatures free costs more; the size alone, tried
    # next, comes within the budget, and the temperatures are free again.
    start = _point(120.0, 60.0, 100.0)
    asked = []

    def solve_free(point, performance, model, temperature_range, size_range):
        asked.append(temperature_range)
        return _point(120.0 + temperature_range, 60.0, 100.0 * (1.0 - size_range))

    def solve_fixed(point, performance):
        at_start = point.condensers[0].temperature == 120.0
        return FixedSolve(network="smaller", cost=60.0 if at_start else 200.0)

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0, over_budget=True),
        evaluate=_evaluate,
        solve_free=solve_free,
        solve_fixed=solve_fixed,
        settings=OuterLoopSettings(passes=3),
    )

    assert asked == [10.0, 0.0, 10.0]
    assert outcome.network == "smaller"


def _two_by_one() -> HeatPumpDesignPoint:
    """A cascade Carnot machine of two condensers over one evaporator."""
    return HeatPumpDesignPoint(
        cycle="Cascade Carnot cycles",
        condensers=(
            HeatPumpDesignLevel(temperature=150.0, duty=60.0),
            HeatPumpDesignLevel(temperature=130.0, duty=40.0),
        ),
        evaporators=(HeatPumpDesignLevel(temperature=80.0, duty=100.0),),
    )


def test_every_pass_gives_the_network_the_levels_model():
    # User 2026-12-18: one way to move, each level free, so every pass
    # builds the model with each level free (row 12.6) by default.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point
    from OpenPinch.analysis.heat_pumps.local_model import LocalLevelsModel

    models = []

    def solve_free(point, performance, model, temperature_range, size_range):
        models.append(model)

    run_outer_loop(
        _two_by_one(),
        FixedSolve(network="today", cost=100.0),
        evaluate=evaluate_design_point,
        solve_free=solve_free,
        solve_fixed=lambda point, performance: None,
        settings=OuterLoopSettings(),
    )

    # Two passes: the stub's free solve fails, and is tried once more at
    # half the range (user 2026-12-23; was one pass).
    assert [type(model) for model in models] == [LocalLevelsModel] * 2


def test_a_pass_that_moves_duty_between_levels_is_a_move():
    # The network keeps the condensers' 100 kW but moves 5 kW from the
    # upper level to the lower: each level's duty is checked, so the pass
    # is a move, and cheaper, so it is kept.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point

    start = _two_by_one()
    moved = start.model_copy(
        update={
            "condensers": (
                HeatPumpDesignLevel(temperature=150.0, duty=55.0),
                HeatPumpDesignLevel(temperature=130.0, duty=45.0),
            )
        }
    )

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=evaluate_design_point,
        solve_free=lambda point, performance, model, t, s: moved,
        solve_fixed=lambda point, performance: FixedSolve(network="moved", cost=90.0),
        settings=OuterLoopSettings(passes=1),
    )

    assert outcome.point == moved
    assert outcome.network == "moved"


def test_a_pass_that_moves_duty_between_evaporators_is_a_move():
    # The network keeps the condenser and the evaporators' total but moves
    # 20 kW from the colder evaporator to the warmer: each evaporator's duty
    # is checked too, so the pass is a move (review of #853).
    levels = {
        "cycle": "Parallel Carnot cycles",
        "condensers": (HeatPumpDesignLevel(temperature=150.0, duty=100.0),),
    }
    start = HeatPumpDesignPoint(
        **levels,
        evaporators=(
            HeatPumpDesignLevel(temperature=80.0, duty=40.0),
            HeatPumpDesignLevel(temperature=60.0, duty=40.0),
        ),
    )
    moved = HeatPumpDesignPoint(
        **levels,
        evaporators=(
            HeatPumpDesignLevel(temperature=80.0, duty=60.0),
            HeatPumpDesignLevel(temperature=60.0, duty=20.0),
        ),
    )

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=lambda point: HeatPumpPerformance(
            work=20.0,
            condensers=point.condensers,
            evaporators=point.evaporators,
            condenser_streams=(),
            evaporator_streams=(),
        ),
        solve_free=lambda point, performance, model, t, s: moved,
        solve_fixed=lambda point, performance: FixedSolve(network="moved", cost=90.0),
        settings=OuterLoopSettings(passes=1),
    )

    assert outcome.point == moved
    assert outcome.network == "moved"


def test_a_pass_that_moves_nothing_agrees_with_a_targets_point():
    # The network's answer gives its evaporators what they may draw, up to
    # the condenser's 100 kW in all; a target's point gives what they draw,
    # 80 kW. In the same split that is the same machine, so the loop stops
    # there. It ran all its passes and reported no agreement (package review
    # of 0.13.0, V-68).
    levels = {
        "cycle": "Parallel Carnot cycles",
        "condensers": (HeatPumpDesignLevel(temperature=150.0, duty=100.0),),
    }
    start = HeatPumpDesignPoint(
        **levels,
        evaporators=(
            HeatPumpDesignLevel(temperature=80.0, duty=60.0),
            HeatPumpDesignLevel(temperature=60.0, duty=20.0),
        ),
    )
    answer = HeatPumpDesignPoint(
        **levels,
        evaporators=(
            HeatPumpDesignLevel(temperature=80.0, duty=75.0),
            HeatPumpDesignLevel(temperature=60.0, duty=25.0),
        ),
    )

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=lambda point: HeatPumpPerformance(
            work=20.0,
            condensers=point.condensers,
            evaporators=point.evaporators,
            condenser_streams=(),
            evaporator_streams=(),
        ),
        solve_free=lambda point, performance, model, t, s: answer,
        solve_fixed=lambda point, performance: None,
        settings=OuterLoopSettings(),
    )

    assert outcome.converged
    assert outcome.passes == 1


def test_a_dearer_pass_that_moves_one_level_halves_the_range():
    # W12 row 12.8: with each level free the network moves the lower
    # condenser 3 K and nothing else; that costs more on the actual cycle,
    # so the next pass starts from the old point with half the range.
    from OpenPinch.analysis.heat_pumps.design_point import evaluate_design_point

    start = _two_by_one()
    upper, lower = start.condensers
    moved = start.model_copy(
        update={
            "condensers": (
                upper,
                HeatPumpDesignLevel(
                    temperature=lower.temperature - 3.0, duty=lower.duty
                ),
            )
        }
    )
    asked = []

    def solve_free(point, performance, model, temperature_range, size_range):
        asked.append((point, temperature_range))
        return moved

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=evaluate_design_point,
        solve_free=solve_free,
        solve_fixed=lambda point, performance: FixedSolve(network="dearer", cost=110.0),
        settings=OuterLoopSettings(passes=2),
    )

    assert asked == [(start, 10.0), (start, 5.0)]
    assert outcome.point == start
    assert outcome.network == "today"


def test_a_pass_that_moves_a_cascades_superheat_held_for_every_stage_is_a_move():
    # A CoolProp target holds one superheat for every stage ([0.0]); a
    # moved point holds it per stage (Codex review of #827): a 2x1 machine
    # whose evaporator is superheated 5 K more is a move, checked and kept.
    def evaluate(point):
        heat = sum(level.duty for level in point.condensers)
        return HeatPumpPerformance(
            work=0.2 * heat,
            condensers=point.condensers,
            evaporators=(
                HeatPumpDesignLevel(
                    temperature=point.evaporators[0].temperature, duty=0.8 * heat
                ),
            ),
            condenser_streams=(),
            evaporator_streams=(),
        )

    start = HeatPumpDesignPoint(
        cycle="Cascade vapour compression cycles",
        condensers=(
            HeatPumpDesignLevel(temperature=140.0, duty=50.0),
            HeatPumpDesignLevel(temperature=120.0, duty=50.0),
        ),
        evaporators=(HeatPumpDesignLevel(temperature=60.0, duty=80.0),),
        state={"refrigerants": ["WATER"] * 2, "superheat": [0.0]},
    )
    moved = start.model_copy(update={"state": {**start.state, "superheat": [0.0, 5.0]}})

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=evaluate,
        solve_free=lambda point, performance, model, t, s: moved,
        solve_fixed=lambda point, performance: FixedSolve(network="moved", cost=90.0),
        settings=OuterLoopSettings(passes=1),
    )

    assert outcome.point == moved


def test_a_pass_that_moves_only_the_subcooling_is_a_move():
    # R12: the network frees each condenser level's subcooling. A pass that
    # subcools the level 5 K more, all else as it was, is a move: checked,
    # and kept as it is cheaper.
    start = _point(120.0, 60.0, 100.0).model_copy(
        update={"state": {"subcooling": [10.0]}}
    )
    moved = start.model_copy(update={"state": {"subcooling": [15.0]}})

    outcome = run_outer_loop(
        start,
        FixedSolve(network="today", cost=100.0),
        evaluate=_evaluate,
        solve_free=lambda point, performance, model, t, s: moved,
        solve_fixed=lambda point, performance: FixedSolve(network="moved", cost=90.0),
        settings=OuterLoopSettings(passes=1),
    )

    assert outcome.point == moved
