"""The free heat pump on a heat pump design case.

Review row 10.10, the 2026-11-25 plan's row 6.6: the outer loop checks each
point the network moves a machine to with a fixed-stream solve on a case
whose streams sit at that point on the actual cycle.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps.design_point import (
    design_point,
    evaluate_design_point,
)
from OpenPinch.application.workflows.heat_pump_design import heat_pump_design_case
from OpenPinch.application.workflows.heat_pump_free import run_at_point
from OpenPinch.contracts.hpr_design_point import HeatPumpDesignLevel
from tests.application.heat_pump_stream_cases import basic_source

# The target's first start alone: see ``full_load_target``.
SMALL_SEARCH = {"restarts": 0, "evaluations": 1}
ONE_LEVEL = {"condensers": 1, "evaporators": 1}

pytestmark = pytest.mark.carnot_lift_unlimited


def _marked(case) -> dict:
    return {
        record["heat_pump"]["role"]: record
        for record in case.to_problem_json()["streams"]
        if record["heat_pump"] is not None
    }


def test_a_case_at_a_moved_point_holds_the_machine_there():
    # The condenser 3 K cooler and a tenth smaller, the evaporator 2 K
    # warmer: the case's streams shift with their temperatures and carry
    # the cycle's duties there, and the record prices the cycle's work.
    problem = PinchProblem(source=basic_source(), project_name="basic")
    run = heat_pump_design_case(
        problem,
        1.0,
        cycle="carnot",
        load={"fraction": 0.5},
        levels=ONE_LEVEL,
        search=SMALL_SEARCH,
        cost_per_kw=200.0,
    )
    start = design_point(run.target)
    (condenser,), (evaporator,) = start.condensers, start.evaporators
    duty = 0.9 * condenser.duty
    point = start.model_copy(
        update={
            "condensers": (
                HeatPumpDesignLevel(temperature=condenser.temperature - 3.0, duty=duty),
            ),
            "evaporators": (
                HeatPumpDesignLevel(
                    temperature=evaporator.temperature + 2.0, duty=duty
                ),
            ),
        }
    )
    performance = evaluate_design_point(point)

    moved = run_at_point(run, start, point, performance)

    before, after = _marked(run.case), _marked(moved.case)
    for role, shift in (("condenser", -3.0), ("evaporator", 2.0)):
        for end in ("t_supply", "t_target"):
            assert after[role][end]["value"] == pytest.approx(
                before[role][end]["value"] + shift, abs=1e-9
            )
    assert after["condenser"]["heat_flow"]["value"] == pytest.approx(
        performance.condensers[0].duty, rel=1e-9
    )
    assert after["evaporator"]["heat_flow"]["value"] == pytest.approx(
        performance.evaporators[0].duty, rel=1e-9
    )
    assert moved.record.work == pytest.approx(performance.work, rel=1e-9)
    assert moved.record.condenser_duty == pytest.approx(duty, rel=1e-9)
    assert moved.record.electricity_cost == pytest.approx(
        run.record.electricity_cost * performance.work / run.record.work, rel=1e-9
    )
    assert moved.record.capital_cost == pytest.approx(200.0 * duty, rel=1e-9)


def test_a_case_at_a_moved_point_costs_its_machine_as_its_target_would():
    # A target that prices its machine gives the record its cost law, not a
    # price per kW of condenser: 3 K cooler and 2 K warmer the motor draws
    # less, and costs less, for the same heat.
    from OpenPinch.analysis.heat_pumps.design_point import machine_capital

    run = heat_pump_design_case(
        PinchProblem(source=basic_source(), project_name="basic"),
        1.0,
        cycle="carnot",
        load={"fraction": 0.5},
        levels=ONE_LEVEL,
        search=SMALL_SEARCH,
        options={"HPR_OBJECTIVE": "total_annualised_cost"},
    )
    start = design_point(run.target)
    (condenser,), (evaporator,) = start.condensers, start.evaporators
    point = start.model_copy(
        update={
            "condensers": (
                HeatPumpDesignLevel(
                    temperature=condenser.temperature - 3.0, duty=condenser.duty
                ),
            ),
            "evaporators": (
                HeatPumpDesignLevel(
                    temperature=evaporator.temperature + 2.0, duty=condenser.duty
                ),
            ),
        }
    )
    performance = evaluate_design_point(point)

    moved = run_at_point(run, start, point, performance)

    assert machine_capital([performance]) < run.record.capital_cost
    assert moved.record.capital_cost == pytest.approx(
        machine_capital([performance]), rel=1e-9
    )


def _half_load_run():
    return heat_pump_design_case(
        PinchProblem(source=basic_source(), project_name="basic"),
        1.0,
        cycle="carnot",
        load={"fraction": 0.5},
        levels=ONE_LEVEL,
        search=SMALL_SEARCH,
        cost_per_kw=200.0,
    )


def test_a_design_frees_its_machine_unless_told_not_to(monkeypatch):
    # HENS_HEAT_PUMP_FREE off leaves the run and its view alone; on (the
    # default since plan row 6.9), the loop's run and view replace them.
    from OpenPinch.application.workflows import heat_pump_design

    run, view = _half_load_run(), object()
    freed = (object(), object())
    monkeypatch.setattr(
        "OpenPinch.application.workflows.heat_pump_free.free_heat_pump",
        lambda run, view, *, arguments, capital_budget=None: (*freed, None),
    )

    off = {"depth": 1, "options": {"HENS_HEAT_PUMP_FREE": False}}
    assert heat_pump_design._freed(run, view, arguments=off) == (run, view)
    assert heat_pump_design._freed(run, view, arguments={"depth": 1}) == freed
    assert (
        heat_pump_design._freed(
            run, view, arguments={"depth": 1, "options": {"HENS_HEAT_PUMP_FREE": True}}
        )
        == freed
    )


def test_a_design_frees_its_machine_within_its_capital_budget(monkeypatch):
    from OpenPinch.application.workflows import heat_pump_design

    run, view = _half_load_run(), object()
    budgets = []

    def free(run, view, *, arguments, capital_budget=None):
        budgets.append(capital_budget)
        return run, view, None

    monkeypatch.setattr(
        "OpenPinch.application.workflows.heat_pump_free.free_heat_pump", free
    )

    heat_pump_design._freed(run, view, arguments={"depth": 1}, capital_budget=5e4)

    assert budgets == [5e4]


def test_a_design_without_evolution_keeps_its_machines_streams_fixed():
    # The machine is freed in network evolution only: depth 0 runs the
    # heuristic pinch design method alone, whose networks keep the
    # target's point, and the design says so.
    from OpenPinch.application.workflows import heat_pump_design

    run, view = _half_load_run(), object()
    with pytest.warns(UserWarning, match="network evolution"):
        kept = heat_pump_design._freed(
            run, view, arguments={"depth": 0, "options": {"HENS_HEAT_PUMP_FREE": True}}
        )

    assert kept == (run, view)


def test_a_machine_that_may_not_move_stays_where_it_is(monkeypatch):
    # Both ranges at 0 (allowed: a range of zero is today's model) give
    # boxes of zero width, which the model leaves out: the solve reports
    # no free stream, and each stream stands unshifted at its own scale
    # (Codex review of #720).
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.models.free_heat_pump import (
        free_heat_pump_point,
    )
    from OpenPinch.analysis.heat_exchanger_networks.models.stagewise import (
        StageWiseModel,
    )
    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.domain.enums import HeatExchangerKind

    run = _half_load_run()
    network = SimpleNamespace(
        stage_count=1,
        exchangers=[
            SimpleNamespace(
                kind=HeatExchangerKind.RECOVERY,
                source_stream="Plant.HP_H1",
                sink_stream="Plant.F3",
                stage=1,
                match_allowed=True,
                period_states=[SimpleNamespace(duty=375.0, active=True)],
            )
        ],
    )

    def optimise(self, print_output):
        self.mSuccess = 1

    monkeypatch.setattr(StageWiseModel, "optimise", optimise)

    point = free_heat_pump_point(
        run.case,
        network,
        dt_cont_multiplier=1.0,
        condenser=("Plant.HP_H1", 0.0, (1.0, 1.0)),
        evaporator=("Plant.HP_C1", 0.0, (1.0, 1.0)),
        model=local_levels_model(design_point(run.target)),
        electricity_price=1.0,
        capital_price=1.0,
    )

    # One (shift, scale) per period (plan row 6.8), here the one period.
    assert point == {"Plant.HP_H1": ((0.0, 1.0),), "Plant.HP_C1": ((0.0, 1.0),)}


def test_a_freed_machine_records_where_the_loop_started_and_ended(monkeypatch):
    # Plan row 6.7: the record says where the machine started (the
    # target's point), where it ended and the passes taken. Here the free
    # solve does not solve, so the loop ends on its first pass where it
    # started, unsettled.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    monkeypatch.setattr(
        heat_pump_free, "free_heat_pump_point", lambda *args, **kwargs: None
    )
    run = _half_load_run()

    kept_run, _view, _outcome = heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    start = design_point(run.target).model_dump(mode="json")
    free = kept_run.record.free
    # Two passes: the stub's free solve fails, and is tried once more at
    # half the range (user 2026-12-23; was one pass).
    assert (free.start, free.point, free.passes, free.converged) == (
        start,
        start,
        2,
        False,
    )


def test_the_loop_moves_on_within_the_cost_tolerance_the_case_sets(monkeypatch):
    # User 2026-12-21: the loop's cost tolerance is a key, so a case
    # whose check scatters more or less than crude's can set its own.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    seen = []

    def loop(*args, settings, **kwargs):
        seen.append(settings.cost_tolerance)
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", loop)

    heat_pump_free.free_heat_pump(
        _half_load_run(),
        SimpleNamespace(result=None),
        arguments={
            "options": {
                "HENS_HEAT_PUMP_FREE": True,
                "HENS_HEAT_PUMP_COST_TOLERANCE": 0.03,
            }
        },
    )

    assert seen == [0.03]


def test_the_loop_models_its_point_past_the_limits_and_checks_within(monkeypatch):
    # Unit lane on #825: a target sits on a limit as often as not, so the
    # loop models the point it stands at with the cycle solved past its
    # limits; a point the network moves the machine to is checked within.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free
    from OpenPinch.contracts.hpr_design_point import HeatPumpPerformance

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    asked = []

    def evaluate(point, *, within_limits=True):
        asked.append(within_limits)
        return HeatPumpPerformance(
            work=1.0,
            condensers=point.condensers,
            evaporators=point.evaporators,
            condenser_streams=(),
            evaporator_streams=(),
        )

    monkeypatch.setattr(heat_pump_free, "evaluate_design_point", evaluate)

    def loop(start, today, *, evaluate, model_evaluate, **kwargs):
        model_evaluate(_vc_point(200.0, 120.0))
        evaluate(_vc_point(200.0, 120.0))
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", loop)

    heat_pump_free.free_heat_pump(
        _half_load_run(),
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    assert asked == [False, True]


def test_a_moved_point_past_the_machines_limits_is_not_solved_on_the_network(
    monkeypatch,
):
    # A tenth larger, the machine is over a budget 5 % above its capital;
    # under its turndown in a period, it is no machine its target would run.
    # Either is refused before a network is solved there: the loop steps back.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    class NetworkSolved(Exception):
        pass

    def optimise(*args, **kwargs):
        raise NetworkSolved

    run = _half_load_run()
    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    design = type(run.case.design)
    monkeypatch.setattr(design, "_optimise_duties", optimise)
    monkeypatch.setattr(design, "_design_approach", lambda *args: {})
    checks = []

    def loop(point, today, *, solve_fixed, **kwargs):
        checks.append(solve_fixed)
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", loop)
    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={},
        capital_budget=1.05 * run.record.capital_cost,
    )
    (solve_fixed,) = checks
    start = design_point(run.target)
    # Each side, the evaporator's duty being the most it may draw.
    larger = start.model_copy(
        update={
            side: tuple(
                level.model_copy(update={"duty": 1.1 * level.duty})
                for level in getattr(start, side)
            )
            for side in ("condensers", "evaporators")
        }
    )

    assert solve_fixed(larger, evaluate_design_point(larger)) is None
    with pytest.raises(NetworkSolved):
        solve_fixed(start, evaluate_design_point(start))
    monkeypatch.setattr(heat_pump_free, "turndown_gap", lambda *args: 0.01)
    assert solve_fixed(start, evaluate_design_point(start)) is None


def _checks_within(monkeypatch, run, first, solved, *, capital_budget):
    """What the loop is given for ``run`` freed on ``first`` within
    ``capital_budget``, each check of it solving to ``solved``: the start it
    has to beat and the check."""
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=result)],
    )
    design = type(run.case.design)
    monkeypatch.setattr(
        design,
        "_optimise_duties",
        lambda *args, **kwargs: SimpleNamespace(result=solved),
    )
    monkeypatch.setattr(design, "_design_approach", lambda *args: {})
    given = []

    def loop(point, today, *, solve_fixed, **kwargs):
        given.append((today, solve_fixed))
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", loop)
    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=first),
        arguments={},
        capital_budget=capital_budget,
    )
    return given[0]


@pytest.mark.parametrize(("share", "kept"), [(0.5, True), (1.5, False)])
def test_a_solved_check_whose_machine_is_over_its_budget_with_its_exchangers_is_refused(
    monkeypatch, share, kept
):
    # The machine alone is within twice its capital: the exchangers the solved
    # network puts on its streams are what take it past.
    from types import SimpleNamespace

    run = _half_load_run()
    capital = run.record.capital_cost
    _today, solve_fixed = _checks_within(
        monkeypatch,
        run,
        SimpleNamespace(total_annual_cost=1000.0, exchangers=[]),
        SimpleNamespace(
            total_annual_cost=900.0,
            exchangers=_exchangers_worth(run, share * capital),
            source_metadata={},
        ),
        capital_budget=2.0 * capital,
    )
    start = design_point(run.target)

    assert (solve_fixed(start, evaluate_design_point(start)) is not None) is kept


def test_a_dearer_network_within_the_budget_beats_a_start_over_it(monkeypatch):
    # The design leaves a machine over its budget out, so one that fits is
    # worth its higher yearly cost.
    from types import SimpleNamespace

    run = _half_load_run()
    capital = run.record.capital_cost
    today, solve_fixed = _checks_within(
        monkeypatch,
        run,
        SimpleNamespace(
            total_annual_cost=1000.0, exchangers=_exchangers_worth(run, 1.1 * capital)
        ),
        SimpleNamespace(
            total_annual_cost=5000.0,
            exchangers=_exchangers_worth(run, 0.9 * capital),
            source_metadata={},
        ),
        capital_budget=2.0 * capital,
    )
    start = design_point(run.target)
    fixed = solve_fixed(start, evaluate_design_point(start))

    assert fixed.cost < today.cost
    assert (today.over_budget, fixed.over_budget) == (True, False)


def test_a_kept_check_still_over_the_budget_says_so(monkeypatch):
    # Cheaper to install than the start, so the loop may go on from it, but the
    # design would still leave it out.
    from types import SimpleNamespace

    run = _half_load_run()
    capital = run.record.capital_cost
    _today, solve_fixed = _checks_within(
        monkeypatch,
        run,
        SimpleNamespace(
            total_annual_cost=1000.0, exchangers=_exchangers_worth(run, 1.5 * capital)
        ),
        SimpleNamespace(
            total_annual_cost=1000.0,
            exchangers=_exchangers_worth(run, 1.2 * capital),
            source_metadata={},
        ),
        capital_budget=2.0 * capital,
    )
    start = design_point(run.target)

    assert solve_fixed(start, evaluate_design_point(start)).over_budget


def test_a_tespy_machine_is_moved_on_coolprop_and_says_so(monkeypatch):
    # The loop has one evaluator, CoolProp's cycle: the record names it, and
    # a machine a TESPy target sized warns that it is moved on another model.
    from dataclasses import replace
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    run = _half_load_run()
    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", lambda *a, **k: None)
    tespy = replace(
        run, target=run.target.model_copy(update={"hpr_simulation_backend": "tespy"})
    )

    with pytest.warns(UserWarning, match="TESPy.*moved on CoolProp's cycle"):
        kept, _view, _outcome = heat_pump_free.free_heat_pump(
            tespy, SimpleNamespace(result=None), arguments={}
        )

    assert kept.record.free.backend == "coolprop"


def test_a_machine_that_cannot_be_freed_says_why(monkeypatch):
    # The loop ended without a word at a machine whose cycle solves nowhere
    # about its start: the record says so, and the design warns once.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )

    def evaluate(point, *, within_limits=True):
        raise ValueError("The cycle did not solve at this design point.")

    monkeypatch.setattr(heat_pump_free, "evaluate_design_point", evaluate)

    with pytest.warns(UserWarning, match="was not freed.*did not solve"):
        kept, _view, _outcome = heat_pump_free.free_heat_pump(
            _half_load_run(), SimpleNamespace(result=None), arguments={}
        )

    assert kept.record.free.point == kept.record.free.start
    assert kept.record.free.reason == "The cycle did not solve at this design point."


def test_a_vapour_compression_cascade_moves_half_the_temperature_range(monkeypatch):
    # R11 step 3: a cascade's levels model is off its cycle by up to 1.6 %
    # with one level moved 10 K (a link between two fluids, one near its
    # critical point), and by at most 0.6 % at 5 K: a vapour compression
    # cascade moves half HENS_HEAT_PUMP_TEMPERATURE_RANGE a pass.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    one = _vc_point(200.0, 120.0)
    monkeypatch.setattr(
        heat_pump_free,
        "design_point",
        lambda target: one.model_copy(
            update={
                "cycle": HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
                "condensers": one.condensers * 2,
            }
        ),
    )
    seen = []

    def loop(*args, settings, **kwargs):
        seen.append(settings.temperature_range)
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", loop)

    heat_pump_free.free_heat_pump(
        _half_load_run(),
        SimpleNamespace(result=None),
        arguments={
            "options": {
                "HENS_HEAT_PUMP_FREE": True,
                "HENS_HEAT_PUMP_TEMPERATURE_RANGE": 8.0,
            }
        },
    )

    assert seen == [4.0]


def test_a_dropped_machine_says_so_in_its_record(monkeypatch):
    # Plan row 6.9: a machine the loop drops (shrunk under 5 % of its
    # starting size) records that it was dropped.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.outer_loop import OuterLoopOutcome
    from OpenPinch.application.workflows import heat_pump_free

    run = _half_load_run()
    view = SimpleNamespace(result=None)
    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    start = design_point(run.target)
    monkeypatch.setattr(
        heat_pump_free,
        "run_outer_loop",
        lambda point, today, **kwargs: OuterLoopOutcome(
            point=start,
            network=(run, view),
            cost=900.0,
            converged=False,
            passes=5,
            dropped=True,
        ),
    )

    kept_run, _view, _outcome = heat_pump_free.free_heat_pump(
        run, view, arguments={"options": {"HENS_HEAT_PUMP_FREE": True}}
    )

    assert kept_run.record.free.dropped


def test_a_network_the_model_will_not_free_keeps_its_machine_fixed(monkeypatch):
    # The free-stream model refuses a machine it cannot move on a network
    # (a condenser that may meet a segmented stream, say): the design keeps
    # its fixed-stream network and says why (Codex review of #720).
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    run = _half_load_run()
    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    view = SimpleNamespace(result=None)
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )

    def refuse(*args, **kwargs):
        raise ValueError("Free stream Plant.HP_H1 may match segmented stream X.")

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", refuse)

    with pytest.warns(UserWarning, match="may match segmented stream"):
        kept_run, kept_view, outcome = heat_pump_free.free_heat_pump(
            run, view, arguments={"options": {"HENS_HEAT_PUMP_FREE": True}}
        )

    # The case and network stand; the record says the machine stayed put.
    assert (kept_run.case, kept_view) == (run.case, view)
    assert kept_run.record.free.point == kept_run.record.free.start
    assert outcome.cost == 1000.0 + run.record.annual_cost
    assert not outcome.converged


def test_a_design_holding_its_levels_in_evolution_keeps_its_machine_fixed():
    # HENS_EVOLUTION_LEVEL_HOLDS "fixed" holds each utility level at its
    # targeted duty in evolution; the loop's solves do not carry those
    # holds, so a step could pay by breaking them. The machine keeps its
    # streams fixed, and the design says so (Codex review of #720).
    from OpenPinch.application.workflows import heat_pump_design

    run, view = _half_load_run(), object()
    options = {"HENS_HEAT_PUMP_FREE": True, "HENS_EVOLUTION_LEVEL_HOLDS": "fixed"}
    with pytest.warns(UserWarning, match="HENS_EVOLUTION_LEVEL_HOLDS"):
        kept = heat_pump_design._freed(
            run, view, arguments={"depth": 1, "options": options}
        )

    assert kept == (run, view)


def test_a_design_with_an_overdesign_margin_keeps_its_machine_fixed():
    # A margin enlarges and rates every network after synthesis; the
    # loop's fixed-stream check sizes areas afresh, so a step would drop
    # the margin. The machine keeps its streams fixed, and the design says
    # so (Codex review of #720).
    from OpenPinch.application.workflows import heat_pump_design

    run, view = _half_load_run(), object()
    with pytest.warns(UserWarning, match="overdesign"):
        kept = heat_pump_design._freed(
            run,
            view,
            arguments={
                "depth": 1,
                "overdesign_percentage": 10.0,
                "options": {"HENS_HEAT_PUMP_FREE": True},
            },
        )

    assert kept == (run, view)


def test_the_loop_frees_the_cheapest_network_within_the_exchanger_cap(monkeypatch):
    # The cheapest network puts three exchangers on the condenser, over
    # HENS_HEAT_PUMP_STREAM_EXCHANGERS (2), and the ranking leaves it out:
    # the loop frees the cheapest network that keeps the cap (Codex review
    # of #720).
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free
    from OpenPinch.domain.enums import HeatExchangerKind

    def network(cost, sinks):
        return SimpleNamespace(
            total_annual_cost=cost,
            exchangers=[
                SimpleNamespace(
                    kind=HeatExchangerKind.RECOVERY,
                    source_stream="Plant.HP_H1",
                    sink_stream=sink,
                    stage=1,
                    period_states=[SimpleNamespace(duty=10.0)],
                )
                for sink in sinks
            ],
        )

    crowded = network(900.0, ["Plant.F1", "Plant.F3", "Plant.F1_1"])
    eligible = network(1000.0, ["Plant.F3"])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=n) for n in (crowded, eligible)],
    )
    freed = []

    def free_point(problem, topology, **kwargs):
        freed.append(topology)

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)
    run = _half_load_run()

    _run, _view, outcome = heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    # The stub's free solve fails, and is tried once more at half the range
    # (user 2026-12-23; was one call).
    assert freed == [eligible] * 2
    assert outcome.cost == 1000.0 + run.record.annual_cost


def test_a_network_that_did_not_fit_is_kept_where_the_moved_machine_lets_it(
    monkeypatch,
):
    # W12 row 12.0: a network whose fit to every period could not keep its
    # design approach has no incumbent. The loop moves the machine on that
    # network's topology and checks the network the fit started from at
    # its design approach: the first point where it fits is kept.
    from types import SimpleNamespace

    from OpenPinch.application._problem.accessors._design_duties import (
        UnfittedNetwork,
    )
    from OpenPinch.application._problem.accessors.design import DesignAccessor
    from OpenPinch.application.workflows import heat_pump_free

    run = _half_load_run()
    topology = SimpleNamespace(total_annual_cost=400.0, exchangers=[])
    start = SimpleNamespace(total_annual_cost=400.0, exchangers=[])
    approach = {"problem_approach": True, "dt_cont_multiplier": 1.0}
    unfitted = UnfittedNetwork(network=topology, start=start, approach=approach)
    freed = []

    def free_point(problem, network, **kwargs):
        freed.append(network)
        return {"Plant.HP_H1": ((2.0, 1.0),), "Plant.HP_C1": ((3.0, 1.0),)}

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)
    fitted = SimpleNamespace(total_annual_cost=500.0, source_metadata={})
    checked = []

    def check(self, network, **kwargs):
        checked.append((network, kwargs))
        if len(checked) == 1:
            raise ValueError("still infeasible at the first moved point")
        return SimpleNamespace(result=[fitted])

    monkeypatch.setattr(DesignAccessor, "_optimise_duties", check)
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=n) for n in result],
    )

    kept_run, kept_view, outcome = heat_pump_free.rescue_heat_pump(
        run, unfitted, arguments={"options": {"HENS_HEAT_PUMP_FREE": True}}
    )

    assert set(map(id, freed)) == {id(topology)}
    assert all(network is start for network, _kwargs in checked)
    assert all(
        kwargs["problem_approach"] and kwargs["dt_cont_multiplier"] == 1.0
        for _network, kwargs in checked
    )
    assert kept_view.result == [fitted]
    assert outcome.cost == 500.0 + kept_run.record.annual_cost
    assert kept_run.record.free.point != kept_run.record.free.start


def test_a_freed_network_records_the_multiplier_its_call_designed_at(monkeypatch):
    """Review G-HENS-4: the fixed solve of an evolution network runs at the
    call's multiplier times the approach share (1.0 x 0.25) and records
    that, so the ranking showed 0.25 for a call at 1.0."""
    from types import SimpleNamespace

    from OpenPinch.application._problem.accessors.design import DesignAccessor
    from OpenPinch.application.workflows import heat_pump_free

    run = _half_load_run()
    incumbent = SimpleNamespace(
        total_annual_cost=1000.0,
        exchangers=[],
        method="network_evolution_method",
        summary_metrics={"dt_cont_multiplier": 1.0},
        source_metadata={},
    )
    monkeypatch.setattr(
        heat_pump_free,
        "free_heat_pump_point",
        lambda *args, **kwargs: {
            "Plant.HP_H1": ((2.0, 1.0),),
            "Plant.HP_C1": ((3.0, 1.0),),
        },
    )
    fitted = SimpleNamespace(
        total_annual_cost=500.0,
        summary_metrics={"dt_cont_multiplier": 0.25},
        source_metadata={},
    )
    calls = []

    def check(self, network, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(result=[fitted])

    monkeypatch.setattr(DesignAccessor, "_optimise_duties", check)
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=n) for n in result],
    )

    _run, kept_view, _outcome = heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=[incumbent]),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    assert calls[0]["dt_cont_multiplier"] == pytest.approx(0.25)
    assert kept_view.result[0].source_metadata == {"design_dt_cont_multiplier": 1.0}


def test_a_failed_check_is_tried_once_more_from_the_last_checks_duties(monkeypatch):
    # User 2026-12-23: the check starts from the incumbent's duties, which
    # a moved machine's streams may not run at (Ipopt "Restoration Phase
    # Failed"); a failed check is tried once more from the duties of the
    # last check that solved, on the same topology.
    from types import SimpleNamespace

    from OpenPinch.application._problem.accessors.design import DesignAccessor
    from OpenPinch.application.workflows import heat_pump_free
    from OpenPinch.domain.enums import HeatExchangerKind, StreamID
    from OpenPinch.domain.heat_exchanger import HeatExchanger
    from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
    from OpenPinch.domain.heat_exchanger_period_state import (
        HeatExchangerPeriodState,
    )

    def network(duty, cost):
        return HeatExchangerNetwork(
            exchangers=(
                HeatExchanger(
                    kind=HeatExchangerKind.RECOVERY,
                    source_stream="Plant.HP_H1",
                    sink_stream="Plant.F3",
                    source_stream_role=StreamID.Process,
                    sink_stream_role=StreamID.Process,
                    stage=1,
                    period_states=(
                        HeatExchangerPeriodState(
                            period_id="base", period_idx=0, duty=duty
                        ),
                    ),
                ),
            ),
            total_annual_cost=cost,
            method="network_evolution_method",
            summary_metrics={"dt_cont_multiplier": 1.0},
        )

    run = _half_load_run()
    monkeypatch.setattr(
        heat_pump_free,
        "free_heat_pump_point",
        lambda *args, **kwargs: {
            "Plant.HP_H1": ((2.0, 1.0),),
            "Plant.HP_C1": ((3.0, 1.0),),
        },
    )
    started = []

    def check(self, network_, **kwargs):
        started.append(network_.exchangers[0].period_states[0].duty)
        if len(started) == 2:
            raise ValueError("Solver exited with status: error")
        return SimpleNamespace(result=[network(30.0, 500.0)])

    monkeypatch.setattr(DesignAccessor, "_optimise_duties", check)
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=n) for n in result],
    )

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=[network(10.0, 1000.0)]),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    assert started[:3] == [10.0, 10.0, 30.0]


def test_a_rescue_frees_the_machine_at_the_networks_design_approach(monkeypatch):
    # The free solve of a rescue holds the approach the fit failed to keep:
    # each pair's contributions at the design approach's multiplier. The
    # evolution task floors each pair at multiplier x share (the share must
    # stay below 1), so the free solve runs at the design multiplier over
    # the share, not at the evolution floor (prototype of 2026-12-17: at the
    # floor no check fitted).
    from types import SimpleNamespace

    from OpenPinch.application._problem.accessors._design_duties import (
        UnfittedNetwork,
    )
    from OpenPinch.application.workflows import heat_pump_free

    run = _half_load_run()
    network = SimpleNamespace(total_annual_cost=400.0, exchangers=[])
    unfitted = UnfittedNetwork(
        network=network,
        start=network,
        approach={"problem_approach": True, "dt_cont_multiplier": 1.5},
    )
    held = []

    def free_point(problem, topology, *, dt_cont_multiplier, **kwargs):
        share = problem._require_prepared_root_zone().config.hens
        held.append((dt_cont_multiplier, share.min_exchanger_approach_share))

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)

    rescued = heat_pump_free.rescue_heat_pump(
        run, unfitted, arguments={"options": {"HENS_HEAT_PUMP_FREE": True}}
    )

    assert rescued is None
    # The stub's free solve fails, and is tried once more at half the range
    # (user 2026-12-23; was one call): each holds the approach.
    (multiplier, share), _again = held
    assert multiplier * share == pytest.approx(1.5)


def test_a_design_ranks_the_networks_its_rescue_fits_beside_its_own(monkeypatch):
    # W12 row 12.0: a heat pump design case collects the networks whose fit
    # failed; each one the rescue fits joins the design's runs, after the
    # design's own (freed) run.
    from types import SimpleNamespace

    from OpenPinch.application._problem.accessors._design_duties import (
        UnfittedNetwork,
    )
    from OpenPinch.application.workflows import heat_pump_design, heat_pump_free

    run, view = _half_load_run(), object()
    unfitted = UnfittedNetwork(
        network=SimpleNamespace(total_annual_cost=400.0),
        start=SimpleNamespace(),
        approach={},
    )

    def design(case, multiplier):
        case._period_fit_failures.append(unfitted)
        return view

    rescued = (object(), object())
    asked = []

    def rescue(run, failure, *, arguments, capital_budget=None):
        asked.append(failure)
        return (*rescued, None)

    monkeypatch.setattr(heat_pump_free, "rescue_heat_pump", rescue)
    monkeypatch.setattr(heat_pump_free, "within_exchanger_cap", lambda *a: True)
    monkeypatch.setattr(
        heat_pump_free,
        "free_heat_pump",
        lambda run, view, *, arguments, capital_budget=None: (run, view, None),
    )

    designed = heat_pump_design._designed(
        design, run, 1.0, arguments={"depth": 1}, capital_budget=None
    )

    assert designed == [(run, view), rescued]
    assert asked == [unfitted]


def test_a_design_rescues_its_cheapest_network_that_fits_and_no_more(monkeypatch):
    # Like the free heat pump's loop, which frees the cheapest network, the
    # rescue tries the collected networks cheapest first and keeps the first
    # it fits: each rescue is a run of the outer loop (5-8 s on finding
    # 26's case), and rescuing all doubled the case's run time.
    from types import SimpleNamespace

    from OpenPinch.application._problem.accessors._design_duties import (
        UnfittedNetwork,
    )
    from OpenPinch.application.workflows import heat_pump_design, heat_pump_free

    run = _half_load_run()
    failures = [
        UnfittedNetwork(
            network=SimpleNamespace(total_annual_cost=cost, exchangers=[]),
            start=None,
            approach={},
        )
        for cost in (300.0, 100.0, 200.0)
    ]

    def design(case, multiplier):
        case._period_fit_failures.extend(failures)
        return object()

    asked = []

    def rescue(run, failure, *, arguments, capital_budget=None):
        asked.append(failure.network.total_annual_cost)
        if failure.network.total_annual_cost == 100.0:
            return None
        return object(), object(), None

    monkeypatch.setattr(heat_pump_free, "rescue_heat_pump", rescue)
    monkeypatch.setattr(heat_pump_free, "within_exchanger_cap", lambda *a: True)
    monkeypatch.setattr(
        heat_pump_free,
        "free_heat_pump",
        lambda run, view, *, arguments, capital_budget=None: (run, view, None),
    )

    designed = heat_pump_design._designed(
        design, run, 1.0, arguments={"depth": 1}, capital_budget=None
    )

    assert asked == [100.0, 200.0]
    assert len(designed) == 2


def test_a_rescue_over_the_exchanger_cap_does_not_end_the_search(monkeypatch):
    # The design's view leaves out a network with more exchangers on one
    # heat pump stream than HENS_HEAT_PUMP_STREAM_EXCHANGERS (2) allows, so
    # a rescue that fits only such a network is not kept and the next
    # network is tried (review of #808).
    from types import SimpleNamespace

    from OpenPinch.application._problem.accessors._design_duties import (
        UnfittedNetwork,
    )
    from OpenPinch.application.workflows import heat_pump_design, heat_pump_free

    run = _half_load_run()
    failures = [
        UnfittedNetwork(
            network=SimpleNamespace(total_annual_cost=cost), start=None, approach={}
        )
        for cost in (100.0, 200.0)
    ]

    def design(case, multiplier):
        case._period_fit_failures.extend(failures)
        return object()

    asked = []

    def rescue(run, failure, *, arguments, capital_budget=None):
        asked.append(failure.network.total_annual_cost)
        busy = failure.network.total_annual_cost == 100.0
        return run, SimpleNamespace(result=["busy" if busy else "within"]), None

    monkeypatch.setattr(heat_pump_free, "rescue_heat_pump", rescue)
    monkeypatch.setattr(
        heat_pump_free,
        "free_heat_pump",
        lambda run, view, *, arguments, capital_budget=None: (run, view, None),
    )
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network) for network in result],
    )
    monkeypatch.setattr(
        heat_pump_free,
        "_most_exchangers",
        lambda network, keys: 3 if network == "busy" else 1,
    )

    designed = heat_pump_design._designed(
        design, run, 1.0, arguments={"depth": 1}, capital_budget=None
    )

    assert asked == [100.0, 200.0]
    assert [view.result for _run, view in designed[1:]] == [["within"]]


def test_a_design_whose_every_fit_failed_ranks_what_its_rescue_fits(monkeypatch):
    # When no network fits every period at its design approach, the design
    # raises; the networks it collected are still rescued, and those the
    # rescue fits are the design's runs.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.errors import (
        WorkflowContractError,
    )
    from OpenPinch.application._problem.accessors._design_duties import (
        UnfittedNetwork,
    )
    from OpenPinch.application.workflows import heat_pump_design, heat_pump_free

    run = _half_load_run()
    unfitted = UnfittedNetwork(
        network=SimpleNamespace(total_annual_cost=400.0),
        start=SimpleNamespace(),
        approach={},
    )

    def design(case, multiplier):
        case._period_fit_failures.append(unfitted)
        raise WorkflowContractError("no network could be fitted to every period")

    rescued = (object(), object())
    monkeypatch.setattr(
        heat_pump_free,
        "rescue_heat_pump",
        lambda run, failure, *, arguments, capital_budget=None: (*rescued, None),
    )
    monkeypatch.setattr(heat_pump_free, "within_exchanger_cap", lambda *a: True)

    designed = heat_pump_design._designed(
        design, run, 1.0, arguments={"depth": 1}, capital_budget=None
    )

    assert designed == [rescued]


def test_the_loop_grows_the_machine_no_further_than_its_capital_budget(monkeypatch):
    # HENS_HEAT_PUMP_SIZE_RANGE (0.25) lets the condenser grow a quarter;
    # with HPR_CAPITAL_BUDGET at 1.1 times the machine's capital it grows a
    # tenth at most (decision 3 of 2026-12-15, adoption row 4).
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    boxes = []

    def free_point(problem, topology, **kwargs):
        boxes.append(kwargs["condenser"][2])

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)
    run = _half_load_run()

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
        capital_budget=1.1 * run.record.capital_cost,
    )

    assert boxes[0][1] == pytest.approx(1.1, rel=1e-3)


def _exchangers_worth(run, installed):
    """Two exchangers, one on a condenser and one on an evaporator of
    ``run``'s machine, of ``installed`` $ in all."""
    from types import SimpleNamespace

    from OpenPinch.domain.enums import HeatExchangerKind

    costing = run.case._require_prepared_root_zone().config.costing
    area = ((0.5 * installed - costing.hx_unit_cost) / costing.hx_area_coeff) ** (
        1.0 / costing.hx_area_exp
    )
    hot, cold = (
        f"{str(stream['zone']).split('/')[1]}.{stream['name']}"
        for role in ("_H", "_C")
        for stream in run.record.streams
        if role in stream["name"]
    )
    return [
        SimpleNamespace(
            kind=HeatExchangerKind.RECOVERY,
            source_stream=source,
            sink_stream=sink,
            stage=1,
            period_states=(SimpleNamespace(duty=10.0, active=True),),
            area=area,
        )
        for source, sink in ((hot, "Plant.C"), ("Plant.H", cold))
    ]


def test_the_loop_grows_the_machine_with_its_exchangers_within_the_budget(monkeypatch):
    # The exchangers on its streams cost as much as the machine: 2.2 times its
    # own capital leaves a tenth to grow by, as 1.1 times does without them.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    run = _half_load_run()
    network = SimpleNamespace(
        total_annual_cost=1000.0,
        exchangers=_exchangers_worth(run, run.record.capital_cost),
    )
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    boxes = []

    def free_point(problem, topology, **kwargs):
        boxes.append(kwargs["condenser"][2])

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
        capital_budget=2.2 * run.record.capital_cost,
    )

    assert boxes[0][1] == pytest.approx(1.1, rel=1e-3)


def test_a_machine_over_its_budget_is_brought_a_little_under_it(monkeypatch):
    # An exchanger costs less than in proportion to its size, so a machine 5 %
    # over that shrinks by 5 % is still over: the pass may keep no more than
    # 98 % of the budget's share.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    boxes = []
    monkeypatch.setattr(
        heat_pump_free,
        "free_heat_pump_point",
        lambda *args, **kwargs: boxes.append(kwargs["condenser"][2]),
    )
    run = _half_load_run()

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
        capital_budget=run.record.capital_cost / 1.05,
    )

    assert boxes[0][1] == pytest.approx(0.98 / 1.05)


def test_a_machine_over_its_budget_at_its_smallest_is_held_there(monkeypatch):
    # At half its capital the budget is below the smallest size the loop
    # may move to (three quarters): the box closes there rather than
    # inverting; the design then leaves the machine out if it is still over.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    boxes = []

    def free_point(problem, topology, **kwargs):
        boxes.append(kwargs["condenser"][2])

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)
    run = _half_load_run()

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
        capital_budget=0.5 * run.record.capital_cost,
    )

    assert boxes[0] == pytest.approx((0.75, 0.75))


def test_the_loop_frees_only_its_own_machines_streams(monkeypatch):
    # The case already holds another machine's condenser and evaporator:
    # the loop frees the streams of the machine it was asked about (Codex
    # review of #720).
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    monkeypatch.setattr(
        heat_pump_free,
        "heat_pump_stream_roles",
        lambda case, placements=("process",): {
            "Plant.OLD_H1": "condenser",
            "Plant.OLD_C1": "evaporator",
            "Plant.HP_H1": "condenser",
            "Plant.HP_C1": "evaporator",
        },
    )
    monkeypatch.setattr(
        heat_pump_free,
        "heat_pump_stream_machines",
        lambda case, placements=("process",): {
            "Plant.OLD_H1": "OLD",
            "Plant.OLD_C1": "OLD",
            "Plant.HP_H1": "HP",
            "Plant.HP_C1": "HP",
        },
    )
    freed = []

    def free_point(problem, topology, *, condenser, evaporator, **kwargs):
        freed.append((condenser[0], evaporator[0]))

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)

    heat_pump_free.free_heat_pump(
        _half_load_run(),
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    # The stub's free solve fails, and is tried once more at half the range
    # (user 2026-12-23; was one call).
    assert freed == [("Plant.HP_H1", "Plant.HP_C1")] * 2


def test_a_side_whose_stream_meets_a_utility_holds_its_temperatures(monkeypatch):
    # User 2026-12-17: a free stream that shifts may not meet a utility, so
    # the side whose stream the network cools or heats with a utility keeps
    # its temperatures and moves its duty alone; the other side moves as
    # before.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free
    from OpenPinch.domain.enums import HeatExchangerKind

    cooler = SimpleNamespace(
        kind=HeatExchangerKind.COLD_UTILITY,
        source_stream="Plant.HP_H1",
        sink_stream="CU",
        stage=None,
        period_states=[SimpleNamespace(active=True, duty=50.0)],
    )
    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[cooler])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    seen = []

    def free_point(problem, topology, *, condenser, evaporator, **kwargs):
        seen.append((condenser[1], evaporator[1]))

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)

    heat_pump_free.free_heat_pump(
        _half_load_run(),
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    # The stub's free solve fails, and is tried once more at half the range
    # (user 2026-12-23; was one call): the first holds the side's shift.
    (condensing, evaporating), _again = seen
    assert condensing == 0.0
    assert evaporating > 0.0


def test_a_network_with_a_staged_heater_keeps_its_machine_fixed(monkeypatch):
    # A heater between stages (utility levels placed by temperature) is not
    # carried into the free solve, which offers stream-end units alone: the
    # machine keeps its streams fixed, and the design says so (Codex review
    # of #720).
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free
    from OpenPinch.domain.enums import HeatExchangerKind

    network = SimpleNamespace(
        total_annual_cost=1000.0,
        exchangers=[
            SimpleNamespace(
                kind=HeatExchangerKind.HOT_UTILITY,
                source_stream="Hot Utility.LP",
                sink_stream="Plant.F3",
                stage=2,
                period_states=[SimpleNamespace(duty=10.0)],
            )
        ],
    )
    view = SimpleNamespace(result=None)
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    run = _half_load_run()

    with pytest.warns(UserWarning, match="between stages"):
        kept_run, kept_view, outcome = heat_pump_free.free_heat_pump(
            run, view, arguments={"options": {"HENS_HEAT_PUMP_FREE": True}}
        )

    assert (kept_run, kept_view, outcome) == (run, view, None)


def test_a_staged_heater_keeps_the_machine_fixed_quietly_by_default(monkeypatch):
    # Freeing is on by default: a network the loop cannot take keeps its
    # machine fixed and says nothing unless HENS_HEAT_PUMP_FREE was asked
    # for (plan row 6.9).
    import warnings
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free
    from OpenPinch.domain.enums import HeatExchangerKind

    network = SimpleNamespace(
        total_annual_cost=1000.0,
        exchangers=[
            SimpleNamespace(
                kind=HeatExchangerKind.HOT_UTILITY,
                source_stream="Hot Utility.LP",
                sink_stream="Plant.F3",
                stage=2,
                period_states=[SimpleNamespace(duty=10.0)],
            )
        ],
    )
    view = SimpleNamespace(result=None)
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    run = _half_load_run()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kept = heat_pump_free.free_heat_pump(run, view, arguments={})

    assert kept == (run, view, None)


def test_a_point_with_no_lift_is_not_a_heat_pump():
    # A Carnot machine condensing where it evaporates does no work: the
    # loop's evaluator refuses the point, as it does one the cycle cannot
    # solve, so the step is refused (Codex review of #720).
    from OpenPinch.application.workflows.heat_pump_free import evaluated

    level = HeatPumpDesignLevel(temperature=100.0, duty=100.0)
    point = design_point(_half_load_run().target).model_copy(
        update={"condensers": (level,), "evaporators": (level,)}
    )

    with pytest.raises(ValueError, match="no work"):
        evaluated(point)


def test_a_machine_kept_fixed_by_default_says_nothing():
    # Freeing is on by default (plan row 6.9): a design that cannot free
    # its machine (here one that runs no network evolution) keeps it fixed
    # quietly; it says why only when HENS_HEAT_PUMP_FREE was asked for.
    import warnings

    from OpenPinch.application.workflows import heat_pump_design

    run, view = _half_load_run(), object()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kept = heat_pump_design._freed(run, view, arguments={"depth": 0})

    assert kept == (run, view)


def test_a_vapour_compression_machine_with_two_condensers_keeps_its_streams_fixed(
    monkeypatch,
):
    # A Carnot machine of any levels is freed since W12 row 12.4, a vapour
    # compression cascade since R11; another machine with more levels than
    # one condenser and one evaporator is designed with fixed streams, and
    # the design says so.
    run = heat_pump_design_case(
        PinchProblem(source=basic_source(), project_name="basic"),
        1.0,
        cycle="carnot",
        load={"fraction": 0.5},
        levels={"condensers": 2, "evaporators": 1},
        search=SMALL_SEARCH,
        cost_per_kw=200.0,
    )
    from OpenPinch.application.workflows import heat_pump_design, heat_pump_free

    one = _vc_point(200.0, 120.0)
    monkeypatch.setattr(
        heat_pump_free,
        "design_point",
        lambda target: one.model_copy(update={"condensers": one.condensers * 2}),
    )
    view = object()
    with pytest.warns(
        UserWarning,
        match=(
            "a Carnot heat pump or a vapour compression cascade of any "
            "levels, or another with one condenser and one evaporator"
        ),
    ):
        kept = heat_pump_design._freed(
            run, view, arguments={"depth": 1, "options": {"HENS_HEAT_PUMP_FREE": True}}
        )

    assert kept == (run, view)


def test_a_vapour_compression_cascade_can_be_freed(monkeypatch):
    # R11: the evaluator takes a vapour compression cascade's levels, its
    # stages and links following, so the loop frees a 3x2 cascade as it
    # frees a Carnot machine of several levels.
    from OpenPinch.application.workflows import heat_pump_free
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    run = heat_pump_design_case(
        PinchProblem(source=basic_source(), project_name="basic"),
        1.0,
        cycle="carnot",
        load={"fraction": 0.5},
        levels={"condensers": 3, "evaporators": 2},
        search=SMALL_SEARCH,
        cost_per_kw=200.0,
    )
    one = _vc_point(200.0, 120.0)
    monkeypatch.setattr(
        heat_pump_free,
        "design_point",
        lambda target: one.model_copy(
            update={
                "cycle": HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
                "condensers": one.condensers * 3,
                "evaporators": one.evaporators * 2,
            }
        ),
    )

    assert heat_pump_free.freeable(run)


_VC_SEGMENTS = (
    {"t_supply": 224.75, "t_target": 196.3, "heat_flow": 5.7},
    {"t_supply": 196.3, "t_target": 174.76, "heat_flow": 4.67},
    {"t_supply": 174.76, "t_target": 174.75, "heat_flow": 177.1},
)
_VC_DUTY = 5.7 + 4.67 + 177.1


def _vc_point(condensing: float, evaporating: float):
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignPoint

    return HeatPumpDesignPoint(
        cycle="Cascade vapour compression",
        condensers=(HeatPumpDesignLevel(temperature=condensing, duty=_VC_DUTY),),
        evaporators=(HeatPumpDesignLevel(temperature=evaporating, duty=50.0),),
    )


def _quantity(quantity) -> float:
    # A segment's quantities may be bare numbers in the default units.
    return quantity["value"] if isinstance(quantity, dict) else quantity


def _segmented_run(heat_flow_unit: str = "kW"):
    """A vapour compression machine's case written by hand: its condenser
    V holds its temperatures and heat flow on its segments alone, its heat
    flows in ``heat_flow_unit`` (kW as bare numbers, MW as quantities)."""
    from OpenPinch.application.workflows.heat_pump_design import HeatPumpDesignCase
    from OpenPinch.domain.heat_exchanger_network import NetworkHeatPump

    def degc(value):
        return {"value": value, "unit": "degC"}

    mark = {"machine": "HP", "placement": "process"}
    segments = [dict(segment) for segment in _VC_SEGMENTS]
    if heat_flow_unit == "MW":
        for segment in segments:
            segment["heat_flow"] = {"value": segment["heat_flow"] / 1e3, "unit": "MW"}
    utility = {"heat_flow": None}
    case = PinchProblem(
        source={
            "streams": [
                {
                    "zone": "Plant",
                    "name": "V",
                    "segments": segments,
                    "heat_pump": mark | {"role": "condenser"},
                },
                {
                    "zone": "Plant",
                    "name": "E",
                    "t_supply": degc(40.0),
                    "t_target": degc(40.01),
                    "heat_flow": {"value": 50.0, "unit": "kW"},
                    "heat_pump": mark | {"role": "evaporator"},
                },
                {
                    "zone": "Plant",
                    "name": "C",
                    "t_supply": degc(160.0),
                    "t_target": degc(190.0),
                    "heat_flow": {"value": 150.0, "unit": "kW"},
                },
            ],
            "utilities": [
                utility
                | {"name": "HU", "type": "Hot", "t_supply": degc(260.0)}
                | {"t_target": degc(259.0)},
                utility
                | {"name": "CU", "type": "Cold", "t_supply": degc(20.0)}
                | {"t_target": degc(25.0)},
            ],
        },
        project_name="segmented",
    )
    record = NetworkHeatPump(
        machine="HP",
        cycle="Cascade vapour compression",
        condenser_duty=_VC_DUTY,
        evaporator_duty=50.0,
        work=_VC_DUTY - 50.0,
        cop=_VC_DUTY / (_VC_DUTY - 50.0),
        electricity_cost=1000.0,
        capital_cost=2000.0,
        annual_capital_cost=200.0,
    )
    return HeatPumpDesignCase(multiplier=1.0, target=None, case=case, record=record)


def _air_source_run():
    """A full-load Carnot machine whose evaporator draws 374 kW from air,
    on 1000 kW of heating against 200 kW of waste heat."""
    from tests.application.test_heat_pump_stream_case_air_source import (
        _short_of_heat,
    )

    return heat_pump_design_case(
        _short_of_heat(),
        1.0,
        cycle="carnot",
        load={"fraction": 1.0},
        levels=ONE_LEVEL,
        search=SMALL_SEARCH,
        cost_per_kw=200.0,
    )


def test_the_air_an_evaporator_draws_on_moves_to_the_cycles_air_duty():
    # Plan row 6.8: the air is on the evaporator's side alone, at ambient
    # temperature; at a new point it carries the air duty the cycle draws
    # there, its temperatures where they were.
    run = _air_source_run()
    start = design_point(run.target)
    assert start.air_duty > 300.0
    point = start.model_copy(update={"air_duty": 0.8 * start.air_duty})
    performance = evaluate_design_point(point)

    moved = run_at_point(run, start, point, performance)

    before, after = _marked(run.case), _marked(moved.case)
    assert after["ambient_source"]["heat_flow"]["value"] == pytest.approx(
        0.8 * start.air_duty, rel=1e-9
    )
    for end in ("t_supply", "t_target"):
        assert after["ambient_source"][end] == before["ambient_source"][end]


def test_an_air_source_machine_can_be_freed():
    # Plan row 6.8: the air duty is a variable of the free solve, so a
    # machine drawing on air is freed like any other.
    from OpenPinch.application.workflows.heat_pump_free import freeable

    assert freeable(_air_source_run())


def test_a_carnot_machine_of_several_levels_can_be_freed():
    # W12 row 12.4: each side moves as one, so a Carnot machine of any
    # levels is freed.
    from OpenPinch.application.workflows.heat_pump_free import freeable

    run = heat_pump_design_case(
        PinchProblem(source=basic_source(), project_name="basic"),
        1.0,
        cycle="carnot",
        load={"fraction": 0.5},
        levels={"condensers": 3, "evaporators": 2},
        search=SMALL_SEARCH,
        cost_per_kw=200.0,
    )

    assert freeable(run)


def _shared_run():
    """The crude preheat train's full-load Carnot machine shared over its
    turndown, base and peak periods, running in each."""
    import json
    from pathlib import Path

    import OpenPinch

    source = (
        Path(OpenPinch.__file__).parent
        / "tutorials/sample_cases/crude_preheat_train_multiperiod.json"
    )
    return heat_pump_design_case(
        PinchProblem(
            source=json.loads(source.read_text(encoding="utf-8")),
            project_name="periods",
        ),
        1.0,
        cycle="carnot",
        load={"fraction": 1.0},
        levels=ONE_LEVEL,
        search=SMALL_SEARCH,
        cost_per_kw=200.0,
        options={
            "COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE": 1.0,
            "HPR_TURNDOWN_DUTY": 0.0,
        },
    )


def test_a_shared_machine_running_in_every_period_can_be_freed():
    # Plan row 6.8: a machine shared over periods is freed at its own
    # point in each period it runs in.
    from OpenPinch.application.workflows.heat_pump_free import freeable

    assert freeable(_shared_run())


def test_a_moved_machine_leaves_a_stream_off_in_the_period_it_is_off_in():
    # A stream off in a period has no heat there, and none after a move to
    # half the size (S11.6: a segmented one held 0.1 kW, J6).
    from dataclasses import replace

    from OpenPinch.analysis.heat_pumps.design_point import period_points

    run = _shared_run()
    source = run.case.to_problem_json()
    (condenser,) = (
        record
        for record in source["streams"]
        if (record["heat_pump"] or {}).get("role") == "condenser"
    )
    turndown, _base, peak = condenser["heat_flow"]["values"]
    condenser["heat_flow"]["values"] = [turndown, 0.0, peak]
    run = replace(run, case=PinchProblem(source=source, project_name="periods"))
    start = period_points(run.target)
    point = tuple(
        one.model_copy(
            update={
                "condensers": tuple(
                    level.model_copy(update={"duty": 0.5 * level.duty})
                    for level in one.condensers
                )
            }
        )
        for one in start
    )

    moved = run_at_point(run, start, point, tuple(map(evaluate_design_point, point)))

    heat = _marked(moved.case)["condenser"]["heat_flow"]["values"]
    assert heat == pytest.approx([0.5 * turndown, 0.0, 0.5 * peak], rel=1e-6)


def test_a_refrigerator_can_be_freed():
    # W12's refrigerator rows: the evaluator holds a refrigerator's
    # evaporators at their duties, its condensers following, so the loop
    # frees one as it frees a heat pump.
    from OpenPinch.application.workflows.heat_pump_free import freeable
    from tests.application.test_refrigeration_stream_case import (
        _refrigerator_design_case,
    )

    assert freeable(_refrigerator_design_case())


def test_the_air_a_refrigerator_rejects_to_moves_to_the_cycles_air_duty():
    # The air is on the condensers' side of a refrigerator, a heat sink at
    # ambient: at a new point it carries the air duty the cycle rejects
    # there, its temperatures where they were.
    from tests.application.test_refrigeration_stream_case import (
        _refrigerator_design_case,
    )

    run = _refrigerator_design_case()
    start = design_point(run.target)
    assert start.air_duty > 0.0
    point = start.model_copy(update={"air_duty": 0.8 * start.air_duty})
    performance = evaluate_design_point(point)

    moved = run_at_point(run, start, point, performance)

    before, after = _marked(run.case), _marked(moved.case)
    assert after["ambient_sink"]["heat_flow"]["value"] == pytest.approx(
        0.8 * start.air_duty, rel=1e-9
    )
    for end in ("t_supply", "t_target"):
        assert after["ambient_sink"][end] == before["ambient_sink"][end]


def test_each_stream_moves_from_the_duty_it_has_in_the_case():
    # A machine brought to exactly the cooling it serves has 1e-6 more of its
    # evaporator and condenser than its target, and its air what makes up the
    # difference. Moved to its target's point by one ratio, the condenser's,
    # its air came out 1e-6 off, and with it the heat left for the process.
    from dataclasses import replace

    from OpenPinch.application.workflows.heat_pump_design import _trimmed
    from tests.application.test_refrigeration_stream_case import (
        _refrigerator_design_case,
    )

    run = _refrigerator_design_case()
    start = design_point(run.target)
    air = _marked(run.case)["ambient_sink"]["name"]
    run = replace(_trimmed(run, 1.0 + 1e-6, {air: 1.0}), cooling=())

    moved = _marked(run_at_point(run, start, start, evaluate_design_point(start)).case)

    assert {role: stream["heat_flow"]["value"] for role, stream in moved.items()} == {
        "condenser": pytest.approx(start.condensers[0].duty, rel=1e-9),
        "evaporator": pytest.approx(start.evaporators[0].duty, rel=1e-9),
        "ambient_sink": pytest.approx(start.air_duty, rel=1e-9),
    }


def test_a_refrigerators_moved_point_holds_its_evaporators_solved_duties():
    # A refrigerator's evaporators hold their duties, its condensers
    # following, so the point the network solved puts each evaporator at
    # its solved duty, not at the condensers' as a heat pump's cap is.
    from types import SimpleNamespace

    from OpenPinch.application.workflows.heat_pump_free import _solved_point
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignPoint

    point = HeatPumpDesignPoint(
        cycle="Cascade Carnot cycles",
        duty="refrigeration",
        condensers=(HeatPumpDesignLevel(temperature=222.0, duty=650.0),),
        evaporators=(HeatPumpDesignLevel(temperature=121.5, duty=430.6),),
    )
    performance = SimpleNamespace(
        condensers=point.condensers, evaporators=point.evaporators
    )

    moved = _solved_point(point, performance, [(-2.0, 0.75)], [(-2.4, 0.75)], None)

    assert moved.evaporators[0].duty == pytest.approx(430.6 * 0.75)
    assert moved.evaporators[0].temperature == pytest.approx(119.1)


def test_the_free_solve_frees_each_running_condensers_tail():
    # R12: each running condenser level's tail goes free, its flowrate per
    # unit of the level's duty the levels model's, its floor its circuit's
    # evaporating temperature: the upper level's 150 degC level below, the
    # lower level's the evaporator. A level whose stream meets a utility
    # keeps its target, so its tail stays as it is.
    from OpenPinch.analysis.heat_pumps.local_model import LocalLevelsModel
    from OpenPinch.application.workflows.heat_pump_free import _tails
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignPoint

    point = HeatPumpDesignPoint(
        cycle="Cascade vapour compression cycles",
        condensers=(
            HeatPumpDesignLevel(temperature=160.0, duty=100.0),
            HeatPumpDesignLevel(temperature=150.0, duty=200.0),
        ),
        evaporators=(HeatPumpDesignLevel(temperature=80.0, duty=240.0),),
        state={
            "refrigerants": ["water", "water"],
            "subcooling": [4.0, 12.0],
            "ihx_gas_rise": [0.0, 0.0],
            "superheat": [0.0],
        },
    )
    model = LocalLevelsModel(
        condensing_temperatures=(160.0, 150.0),
        evaporating_temperatures=(80.0,),
        work_per_heat=(0.2, 0.2),
        d_condensing=(0.0, 0.0),
        d_evaporating=(0.0,),
        draw_per_heat=((0.8, 0.8),),
        draw_d_condensing=((0.0, 0.0),),
        draw_d_evaporating=((0.0,),),
        subcooling=(4.0, 12.0),
        d_subcooling=(0.0, 0.0),
        subcooled_capacity=(0.01, 0.02),
        draw_d_subcooling=((0.0, 0.0),),
    )
    keys = ("Plant.HP_H1", "Plant.HP_H2")
    levels = ((0, True), (1, True))

    assert _tails(point, model, keys, levels, set()) == {
        "Plant.HP_H1": (0.01, (160.0 - 4.0) - 150.0),
        "Plant.HP_H2": (0.02, (150.0 - 12.0) - 80.0),
    }
    assert _tails(point, model, keys, levels, {"Plant.HP_H1"}) == {
        "Plant.HP_H2": (0.02, (150.0 - 12.0) - 80.0),
    }


def test_a_cascades_condenser_tails_read_its_subcooling_for_every_stage():
    # R12: a state may hold one subcooling for every stage; each condenser
    # level's tail starts from it.
    from OpenPinch.analysis.heat_pumps.local_model import LocalLevelsModel
    from OpenPinch.application.workflows.heat_pump_free import _tails
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignPoint

    point = HeatPumpDesignPoint(
        cycle="Cascade vapour compression cycles",
        condensers=(
            HeatPumpDesignLevel(temperature=160.0, duty=100.0),
            HeatPumpDesignLevel(temperature=150.0, duty=200.0),
        ),
        evaporators=(HeatPumpDesignLevel(temperature=80.0, duty=240.0),),
        state={
            "refrigerants": ["water", "water"],
            "subcooling": [4.0],
            "superheat": [0.0],
        },
    )
    model = LocalLevelsModel(
        condensing_temperatures=(160.0, 150.0),
        evaporating_temperatures=(80.0,),
        work_per_heat=(0.2, 0.2),
        d_condensing=(0.0, 0.0),
        d_evaporating=(0.0,),
        draw_per_heat=((0.8, 0.8),),
        draw_d_condensing=((0.0, 0.0),),
        draw_d_evaporating=((0.0,),),
        subcooling=(4.0, 4.0),
        d_subcooling=(0.0, 0.0),
        subcooled_capacity=(0.01, 0.02),
        draw_d_subcooling=((0.0, 0.0),),
    )

    tails = _tails(
        point, model, ("Plant.HP_H1", "Plant.HP_H2"), ((0, True), (1, True)), set()
    )

    assert tails["Plant.HP_H2"] == (0.02, (150.0 - 4.0) - 80.0)


def test_the_free_solve_frees_each_running_evaporators_tail():
    # R12 step 4: each running evaporator level's superheated tail goes
    # free, its flowrate per unit of the level's duty the levels model's,
    # its ceiling its circuit's condensing temperature: the upper level's
    # the condenser, the lower level's the 90 degC level above; its least
    # superheat the target's. A level whose stream meets a utility keeps
    # its target, so its tail stays as it is.
    from OpenPinch.analysis.heat_pumps.local_model import LocalLevelsModel
    from OpenPinch.application.workflows.heat_pump_free import _superheated_tails
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignPoint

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
            "superheat": [3.0, 7.0],
        },
    )
    model = LocalLevelsModel(
        condensing_temperatures=(150.0,),
        evaporating_temperatures=(90.0, 60.0),
        work_per_heat=(0.2,),
        d_condensing=(0.0,),
        d_evaporating=(0.0, 0.0),
        draw_per_heat=((0.4,), (0.4,)),
        draw_d_condensing=((0.0,), (0.0,)),
        draw_d_evaporating=((0.0, 0.0), (0.0, 0.0)),
        superheat=(3.0, 7.0),
        d_superheat=(0.0, 0.0),
        superheated_capacity=(0.01, 0.02),
        draw_d_superheat=((0.0, 0.0), (0.0, 0.0)),
    )
    keys = ("Plant.HP_C1", "Plant.HP_C2")
    levels = ((0, True), (1, True))
    # The least superheat now comes from the start point, read per level
    # as its state holds it (cascade targets hold one for every stage).
    start = point.model_copy(update={"state": {**point.state, "superheat": [0.0, 5.0]}})

    assert _superheated_tails(point, model, keys, levels, set(), start) == {
        "Plant.HP_C1": (0.01, 150.0 - (90.0 + 3.0), 0.0),
        "Plant.HP_C2": (0.02, 90.0 - (60.0 + 7.0), 5.0),
    }
    assert _superheated_tails(point, model, keys, levels, {"Plant.HP_C2"}, start) == {
        "Plant.HP_C1": (0.01, 150.0 - (90.0 + 3.0), 0.0)
    }


def test_a_vapour_compression_machines_free_solve_frees_its_tail(monkeypatch):
    # R12: the free solve of a water machine on basic_pinch frees its
    # condenser's tail, its flowrate the levels model's, its outlet over
    # its evaporator. The target's first start alone: only the box is read.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.application.workflows import heat_pump_free

    run = heat_pump_design_case(
        PinchProblem(source=basic_source(), project_name="basic"),
        1.0,
        cycle="vapour_compression",
        load={"fraction": 0.5},
        levels=ONE_LEVEL,
        search={"evaluations": 10},
        cost_per_kw=200.0,
        options={"HPR_REFRIGERANTS": ["water"]},
    )
    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    asked = {}

    def free_point(problem, topology, **kwargs):
        # The first solve's alone: the stub fails, and the free solve is
        # tried again without tails (user 2026-12-23; was every call's).
        if not asked:
            asked.update(kwargs)

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)
    start = design_point(run.target)

    # The first start's lift is past the cycle's pressure ratio limit.
    def evaluate(point):
        return evaluate_design_point(point, within_limits=False)

    model = local_levels_model(start, evaluate)

    def loop(point, today, *, solve_free, **kwargs):
        solve_free(point, evaluate(point), model, 5.0, 0.5)
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", loop)

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    # R12 step 4 frees the evaporator's superheated tail beside the
    # condenser's: its outlet under the condenser, its least superheat the
    # target's.
    assert set(asked["tails"]) == {asked["condenser"][0], asked["evaporator"][0]}
    share, gap = asked["tails"][asked["condenser"][0]]
    assert share == pytest.approx(model.subcooled_capacity[0], rel=1e-9)
    assert gap == pytest.approx(
        start.condensers[0].temperature
        - start.state["subcooling"][0]
        - start.evaporators[0].temperature,
        rel=1e-9,
    )
    share, gap, least = asked["tails"][asked["evaporator"][0]]
    assert share == pytest.approx(model.superheated_capacity[0], rel=1e-9)
    assert gap == pytest.approx(
        start.condensers[0].temperature
        - start.evaporators[0].temperature
        - start.state["superheat"][0],
        rel=1e-9,
    )
    assert least == start.state["superheat"][0]


def test_a_free_solves_tails_reach_as_far_as_the_pass_goes(monkeypatch):
    # The tails' reach is the pass's temperature range, given apart from
    # each side's shift, which a level meeting a utility holds at 0 (Codex
    # review of #827).
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.application.workflows import heat_pump_free

    run = heat_pump_design_case(
        PinchProblem(source=basic_source(), project_name="basic"),
        1.0,
        cycle="vapour_compression",
        load={"fraction": 0.5},
        levels=ONE_LEVEL,
        search={"evaluations": 10},
        cost_per_kw=200.0,
        options={"HPR_REFRIGERANTS": ["water"]},
    )
    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    asked = []

    def free_point(problem, topology, **kwargs):
        asked.append(kwargs.get("tail_reach"))

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)
    start = design_point(run.target)

    def evaluate(point):
        return evaluate_design_point(point, within_limits=False)

    model = local_levels_model(start, evaluate)

    def loop(point, today, *, solve_free, **kwargs):
        solve_free(point, evaluate(point), model, 5.0, 0.5)
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", loop)

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    assert asked[0] == 5.0


def test_a_free_solve_with_tails_that_fails_is_solved_again_without_them(
    monkeypatch,
):
    # User 2026-12-23: the tails' variables can leave Ipopt at a locally
    # infeasible point where the model without them solves (basic_pinch 3x2
    # seed 4, its tails never moving): a free solve with tails that fails
    # is solved again without them, develop's model, never worse.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.application.workflows import heat_pump_free

    run = heat_pump_design_case(
        PinchProblem(source=basic_source(), project_name="basic"),
        1.0,
        cycle="vapour_compression",
        load={"fraction": 0.5},
        levels=ONE_LEVEL,
        search={"evaluations": 10},
        cost_per_kw=200.0,
        options={"HPR_REFRIGERANTS": ["water"]},
    )
    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    asked = []

    def free_point(problem, topology, **kwargs):
        asked.append(kwargs["tails"])

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)
    start = design_point(run.target)

    def evaluate(point):
        return evaluate_design_point(point, within_limits=False)

    model = local_levels_model(start, evaluate)

    def loop(point, today, *, solve_free, **kwargs):
        solve_free(point, evaluate(point), model, 5.0, 0.5)
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", loop)

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    assert len(asked) == 2
    assert asked[0]
    assert asked[1] is None


def test_a_moved_point_holds_each_condensers_solved_subcooling():
    # R12: a condenser whose tail was free comes back (shift, scale,
    # subcooling): its level carries the scaled duty, tail and all, and is
    # subcooled that much more; a level without one keeps its subcooling.
    from types import SimpleNamespace

    from OpenPinch.application.workflows.heat_pump_free import _solved_point
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignPoint

    point = HeatPumpDesignPoint(
        cycle="Cascade vapour compression cycles",
        condensers=(
            HeatPumpDesignLevel(temperature=160.0, duty=100.0),
            HeatPumpDesignLevel(temperature=150.0, duty=200.0),
        ),
        evaporators=(HeatPumpDesignLevel(temperature=80.0, duty=240.0),),
        state={"subcooling": [0.0, 12.0], "superheat": [0.0]},
    )
    performance = SimpleNamespace(
        condensers=point.condensers, evaporators=point.evaporators
    )

    moved = _solved_point(
        point,
        performance,
        [(1.0, 1.0), (-2.0, 1.1, 6.5)],
        [(0.5, 1.0)],
        None,
    )

    assert moved.condensers[1].duty == pytest.approx(220.0)
    assert moved.state["subcooling"] == pytest.approx([0.0, 18.5])
    assert moved.state["superheat"] == [0.0]


def test_a_moved_point_holds_each_evaporators_solved_superheat():
    # R12 step 4: an evaporator whose tail was free comes back (shift,
    # scale, superheat more): its level is superheated that much more; a
    # level without one keeps its superheat.
    from types import SimpleNamespace

    from OpenPinch.application.workflows.heat_pump_free import _solved_point
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignPoint

    point = HeatPumpDesignPoint(
        cycle="Cascade vapour compression cycles",
        condensers=(HeatPumpDesignLevel(temperature=150.0, duty=300.0),),
        evaporators=(
            HeatPumpDesignLevel(temperature=90.0, duty=100.0),
            HeatPumpDesignLevel(temperature=60.0, duty=140.0),
        ),
        state={"subcooling": [0.0], "superheat": [2.0, 0.0]},
    )
    performance = SimpleNamespace(
        condensers=point.condensers, evaporators=point.evaporators
    )

    moved = _solved_point(
        point, performance, [(0.0, 1.0)], [(1.0, 1.0, 4.5), (0.0, 1.0)], None
    )

    assert moved.state["superheat"] == pytest.approx([6.5, 0.0])
    assert moved.state["subcooling"] == [0.0]


def test_a_cascades_evaporator_tails_read_its_superheat_for_every_stage():
    # R12: a cascade target records one superheat for every stage; each
    # evaporator level's tail starts from it.
    from OpenPinch.analysis.heat_pumps.design_point import (
        circuit_condensing_temperatures,
    )
    from OpenPinch.analysis.heat_pumps.local_model import LocalLevelsModel
    from OpenPinch.application.workflows.heat_pump_free import _superheated_tails
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignPoint

    point = HeatPumpDesignPoint(
        cycle="Cascade vapour compression cycles",
        condensers=(
            HeatPumpDesignLevel(temperature=170.0, duty=150.0),
            HeatPumpDesignLevel(temperature=150.0, duty=150.0),
        ),
        evaporators=(
            HeatPumpDesignLevel(temperature=90.0, duty=100.0),
            HeatPumpDesignLevel(temperature=60.0, duty=140.0),
        ),
        state={
            "refrigerants": ["water"] * 3,
            "subcooling": [0.0, 0.0],
            "ihx_gas_rise": [0.0] * 3,
            "superheat": [3.0],
        },
    )
    model = LocalLevelsModel(
        condensing_temperatures=(170.0, 150.0),
        evaporating_temperatures=(90.0, 60.0),
        work_per_heat=(0.2, 0.2),
        d_condensing=(0.0, 0.0),
        d_evaporating=(0.0, 0.0),
        draw_per_heat=((0.4, 0.4), (0.4, 0.4)),
        draw_d_condensing=((0.0, 0.0), (0.0, 0.0)),
        draw_d_evaporating=((0.0, 0.0), (0.0, 0.0)),
        superheat=(3.0, 3.0),
        d_superheat=(0.0, 0.0),
        superheated_capacity=(0.01, 0.02),
        draw_d_superheat=((0.0, 0.0), (0.0, 0.0)),
    )
    circuits = circuit_condensing_temperatures(point)

    assert _superheated_tails(
        point,
        model,
        ("Plant.HP_C1", "Plant.HP_C2"),
        ((0, True), (1, True)),
        set(),
        # The least superheat comes from the start point, here the point.
        point,
    ) == {
        "Plant.HP_C1": (0.01, circuits[0] - (90.0 + 3.0), 3.0),
        "Plant.HP_C2": (0.02, circuits[1] - (60.0 + 3.0), 3.0),
    }


def test_a_cascades_evaporator_tails_keep_their_starts_superheat_per_level():
    # R12: each evaporator level's least superheat is the start's at that
    # level, whichever way the start's state holds it (here one value for
    # every stage, as a CoolProp target records).
    from OpenPinch.analysis.heat_pumps.local_model import LocalLevelsModel
    from OpenPinch.application.workflows.heat_pump_free import _superheated_tails
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignPoint

    def cascade(superheat):
        return HeatPumpDesignPoint(
            cycle="Cascade vapour compression cycles",
            condensers=(
                HeatPumpDesignLevel(temperature=170.0, duty=150.0),
                HeatPumpDesignLevel(temperature=150.0, duty=150.0),
            ),
            evaporators=(
                HeatPumpDesignLevel(temperature=90.0, duty=100.0),
                HeatPumpDesignLevel(temperature=60.0, duty=140.0),
            ),
            state={"refrigerants": ["water"] * 3, "superheat": superheat},
        )

    model = LocalLevelsModel(
        condensing_temperatures=(170.0, 150.0),
        evaporating_temperatures=(90.0, 60.0),
        work_per_heat=(0.2, 0.2),
        d_condensing=(0.0, 0.0),
        d_evaporating=(0.0, 0.0),
        draw_per_heat=((0.4, 0.4), (0.4, 0.4)),
        draw_d_condensing=((0.0, 0.0), (0.0, 0.0)),
        draw_d_evaporating=((0.0, 0.0), (0.0, 0.0)),
        superheat=(6.0, 6.0),
        d_superheat=(0.0, 0.0),
        superheated_capacity=(0.01, 0.02),
        draw_d_superheat=((0.0, 0.0), (0.0, 0.0)),
    )

    tails = _superheated_tails(
        cascade([6.0]),
        model,
        ("Plant.HP_C1", "Plant.HP_C2"),
        ((0, True), (1, True)),
        set(),
        cascade([2.0]),
    )

    assert [tail[2] for tail in tails.values()] == [2.0, 2.0]


def test_an_idle_level_follows_its_running_neighbours_move_but_not_its_tail():
    # R12: a level no stream runs at follows its nearest running level's
    # shift and scale, but it has no tail, so it keeps its subcooling
    # (air_pinch's 3x2: two idle condenser levels took the running level's
    # +22.7 K, where the cycle does not solve, 2026-12-23).
    from OpenPinch.application.workflows.heat_pump_free import _level_moves

    moves = _level_moves(
        ("Plant.HP_H3",), ((2, True),), {"Plant.HP_H3": [(-1.0, 1.1, 22.7)]}, 0, 3
    )

    assert moves == [(-1.0, 1.1), (-1.0, 1.1), (-1.0, 1.1, 22.7)]


def test_a_moved_cascade_holds_its_superheat_per_stage():
    # R12: a cascade target records one superheat for every stage; the
    # moved point holds it per stage, each evaporator level's its own.
    from types import SimpleNamespace

    from OpenPinch.application.workflows.heat_pump_free import _solved_point
    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignPoint

    point = HeatPumpDesignPoint(
        cycle="Cascade vapour compression cycles",
        condensers=(
            HeatPumpDesignLevel(temperature=170.0, duty=150.0),
            HeatPumpDesignLevel(temperature=150.0, duty=150.0),
        ),
        evaporators=(
            HeatPumpDesignLevel(temperature=90.0, duty=100.0),
            HeatPumpDesignLevel(temperature=60.0, duty=140.0),
        ),
        state={"subcooling": [1.0, 2.0], "superheat": [0.0]},
    )
    performance = SimpleNamespace(
        condensers=point.condensers, evaporators=point.evaporators
    )

    moved = _solved_point(
        point,
        performance,
        [(0.0, 1.0), (0.0, 1.0)],
        [(1.0, 1.0, 4.5), (0.0, 1.0, 2.0)],
        None,
    )

    assert moved.state["superheat"] == pytest.approx([0.0, 4.5, 2.0])
    assert moved.state["subcooling"] == [1.0, 2.0]


def test_the_air_a_refrigerator_rejects_to_is_free_up_to_all_its_condensers_heat(
    monkeypatch,
):
    # The free solve may give the sink anything up to all the heat the
    # condensers may reject at the most they may: their box's top over the
    # air's share of their duty at the start.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
        heat_pump_stream_roles,
    )
    from OpenPinch.application.workflows import heat_pump_free
    from tests.application.test_refrigeration_stream_case import (
        _refrigerator_design_case,
    )

    run = _refrigerator_design_case()
    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    seen = {}

    def free_point(problem, topology, *, condenser, air, **kwargs):
        seen.update(condenser=condenser, air=air)

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    (sink,) = [
        key
        for key, role in heat_pump_stream_roles(run.case).items()
        if role == "ambient_sink"
    ]
    start = design_point(run.target)
    condensing = sum(level.duty for level in start.condensers)
    assert seen["air"] is not None
    key, (_least, most) = seen["air"]
    assert key == sink
    assert most == pytest.approx(seen["condenser"][2][1] * condensing / start.air_duty)


def test_the_free_solve_pays_for_the_heat_a_refrigerator_rejects(monkeypatch):
    # The heat to air at what the network's record pays per kW: a free solve
    # that rejected it for nothing moved the machine to throw heat away.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free
    from tests.application.test_refrigeration_stream_case import (
        _refrigerator_design_case,
    )

    run = _refrigerator_design_case()
    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    seen = {}
    monkeypatch.setattr(
        heat_pump_free, "free_heat_pump_point", lambda *_args, **kw: seen.update(kw)
    )

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    # 100 $/MWh over the operating hours, $/y per kW, in the one period.
    hours = run.target.config.costing.annual_op_time
    assert seen["rejection_prices"] == pytest.approx((0.1 * hours,))


def test_a_shared_machine_off_in_a_period_is_not_freed(monkeypatch):
    # A period with no heat pump load is left out of the shared solve, so
    # its target holds a point for fewer periods than the case has: that
    # machine is off there and keeps its streams fixed (Codex review of
    # #723).
    from OpenPinch.application.workflows import heat_pump_free

    run = _shared_run()
    two = heat_pump_free.period_points(run.target)[1:]
    monkeypatch.setattr(heat_pump_free, "period_points", lambda target: two)

    assert not heat_pump_free.freeable(run)


def test_a_shared_machine_moves_period_by_period():
    # Plan row 6.8, per-period temperatures: the condenser moves 2 K up in
    # the base period alone and every period runs at 0.9 of its duty. Each
    # period's stream values move by that period's step, and the record
    # keeps one size (the largest condenser duty) with its electricity on
    # the period-weighted work.
    from OpenPinch.analysis.heat_pumps.design_point import period_points

    run = _shared_run()
    start = period_points(run.target)
    point = tuple(
        one.model_copy(
            update={
                "condensers": (
                    HeatPumpDesignLevel(
                        temperature=one.condensers[0].temperature + shift,
                        duty=0.9 * one.condensers[0].duty,
                    ),
                ),
                "evaporators": (
                    one.evaporators[0].model_copy(
                        update={"duty": 0.9 * one.condensers[0].duty}
                    ),
                ),
            }
        )
        for one, shift in zip(start, (0.0, 2.0, 0.0), strict=True)
    )
    performance = tuple(evaluate_design_point(one) for one in point)

    moved = run_at_point(run, start, point, performance)

    before, after = _marked(run.case)["condenser"], _marked(moved.case)["condenser"]
    assert after["t_supply"]["values"] == pytest.approx(
        [
            value + shift
            for value, shift in zip(
                before["t_supply"]["values"], (0.0, 2.0, 0.0), strict=True
            )
        ]
    )
    duties = [one.condensers[0].duty for one in performance]
    assert after["heat_flow"]["values"] == pytest.approx(duties, rel=1e-9)
    assert moved.record.condenser_duty == pytest.approx(max(duties), rel=1e-9)
    weights = (0.2, 0.6, 0.2)
    assert moved.record.work == pytest.approx(
        sum(w * one.work for w, one in zip(weights, performance, strict=True)),
        rel=1e-9,
    )


def test_a_segmented_condenser_moves_segment_by_segment():
    # A vapour compression condenser holds its temperatures and heat flow
    # on its segments alone: with no profile from the cycle, each segment
    # shifts with the condensing temperature and the segments scale
    # together to the cycle's duty (Codex review of #720).
    from OpenPinch.contracts.hpr_design_point import HeatPumpPerformance

    performance = HeatPumpPerformance(
        work=120.0,
        condensers=(HeatPumpDesignLevel(temperature=177.75, duty=0.9 * _VC_DUTY),),
        evaporators=(
            HeatPumpDesignLevel(temperature=42.0, duty=0.9 * _VC_DUTY - 120.0),
        ),
        condenser_streams=(),
        evaporator_streams=(),
    )

    moved = run_at_point(
        _segmented_run(), _vc_point(174.75, 40.0), _vc_point(177.75, 42.0), performance
    )

    condenser = _marked(moved.case)["condenser"]
    assert condenser["heat_flow"] is None
    for given, part in zip(_VC_SEGMENTS, condenser["segments"], strict=True):
        assert _quantity(part["t_supply"]) == pytest.approx(given["t_supply"] + 3.0)
        assert _quantity(part["t_target"]) == pytest.approx(given["t_target"] + 3.0)
        assert _quantity(part["heat_flow"]) == pytest.approx(
            given["heat_flow"] * 0.9, rel=1e-9
        )


def test_a_condenser_given_in_megawatts_scales_to_the_cycles_duty():
    # The case's heat flows are in MW, the cycle's duties in kW: the
    # streams scale by the cycle's duty over the start point's, a ratio
    # free of the case's units.
    from OpenPinch.contracts.hpr_design_point import HeatPumpPerformance

    performance = HeatPumpPerformance(
        work=120.0,
        condensers=(HeatPumpDesignLevel(temperature=177.75, duty=0.9 * _VC_DUTY),),
        evaporators=(
            HeatPumpDesignLevel(temperature=42.0, duty=0.9 * _VC_DUTY - 120.0),
        ),
        condenser_streams=(),
        evaporator_streams=(),
    )

    moved = run_at_point(
        _segmented_run("MW"),
        _vc_point(174.75, 40.0),
        _vc_point(177.75, 42.0),
        performance,
    )

    segments = _marked(moved.case)["condenser"]["segments"]
    for given, part in zip(_VC_SEGMENTS, segments, strict=True):
        assert part["heat_flow"] == {
            "value": pytest.approx(given["heat_flow"] * 0.9 / 1e3, rel=1e-9),
            "unit": "MW",
        }


def test_streams_scale_from_the_machine_the_case_holds():
    # A trimmed run's case and record hold the machine at 0.9999 of the
    # target's duties, the target its own: the streams scale by the
    # cycle's duty over the record's, the duties the case holds, so they
    # carry the cycle's duty (Codex review of #720).
    from OpenPinch.contracts.hpr_design_point import HeatPumpPerformance

    performance = HeatPumpPerformance(
        work=120.0,
        condensers=(HeatPumpDesignLevel(temperature=177.75, duty=0.9 * _VC_DUTY),),
        evaporators=(HeatPumpDesignLevel(temperature=42.0, duty=40.0),),
        condenser_streams=(),
        evaporator_streams=(),
    )
    target_point = _vc_point(174.75, 40.0).model_copy(
        update={
            "condensers": (
                HeatPumpDesignLevel(temperature=174.75, duty=_VC_DUTY / 0.9999),
            ),
            "evaporators": (HeatPumpDesignLevel(temperature=40.0, duty=50.0 / 0.9999),),
        }
    )

    moved = run_at_point(
        _segmented_run(), target_point, _vc_point(177.75, 42.0), performance
    )

    marked = _marked(moved.case)
    assert sum(
        _quantity(segment["heat_flow"]) for segment in marked["condenser"]["segments"]
    ) == pytest.approx(0.9 * _VC_DUTY, rel=1e-12)
    assert _quantity(marked["evaporator"]["heat_flow"]) == pytest.approx(
        40.0, rel=1e-12
    )


def test_a_segmented_condenser_takes_the_cycles_profile_at_the_point():
    # At a new point a vapour compression condenser's desuperheat and
    # discharge temperature change, not only its offset and duty: the case
    # takes the profile the cycle reports there, segment by segment
    # (Codex review of #720).
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpPerformance,
        HeatPumpStreamProfile,
    )

    def part(supply, target, heat):
        return HeatPumpStreamProfile(
            name="V",
            supply_temperature=supply,
            target_temperature=target,
            heat_flow=heat,
            heat_transfer_coefficient=1.0,
            contribution=0.0,
        )

    profile = (part(240.0, 177.76, 12.0), part(177.76, 177.75, 150.0))
    performance = HeatPumpPerformance(
        work=120.0,
        condensers=(HeatPumpDesignLevel(temperature=177.75, duty=162.0),),
        evaporators=(HeatPumpDesignLevel(temperature=42.0, duty=42.0),),
        condenser_streams=(
            part(240.0, 177.75, 162.0).model_copy(update={"segments": profile}),
        ),
        evaporator_streams=(),
    )

    moved = run_at_point(
        _segmented_run(), _vc_point(174.75, 40.0), _vc_point(177.75, 42.0), performance
    )

    segments = _marked(moved.case)["condenser"]["segments"]
    # In the profile's own units: a case may read bare numbers in others
    # (INPUT_UNIT_TEMPERATURE, INPUT_UNIT_HEAT_FLOW).
    assert [
        (segment["t_supply"], segment["t_target"], segment["heat_flow"])
        for segment in segments
    ] == [
        (
            {"value": supply, "unit": "degC"},
            {"value": target, "unit": "degC"},
            {"value": heat, "unit": "kW"},
        )
        for supply, target, heat in [(240.0, 177.76, 12.0), (177.76, 177.75, 150.0)]
    ]


def test_each_segmented_condenser_of_a_cascade_takes_its_levels_profile():
    # Codex on #825: a cascade's condensers each change shape when a level
    # moves (its stage's lift sets its desuperheat), so each segmented
    # condenser takes the cycle's profile at its own level, not a shifted
    # and scaled copy of its old one.
    from OpenPinch.application.workflows.heat_pump_design import HeatPumpDesignCase
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignPoint,
        HeatPumpPerformance,
        HeatPumpStreamProfile,
    )
    from OpenPinch.domain.heat_exchanger_network import NetworkHeatPump

    def degc(value):
        return {"value": value, "unit": "degC"}

    def segment(supply, target, heat):
        return {"t_supply": supply, "t_target": target, "heat_flow": heat}

    def part(name, supply, target, heat):
        return HeatPumpStreamProfile(
            name=name,
            supply_temperature=supply,
            target_temperature=target,
            heat_flow=heat,
            heat_transfer_coefficient=1.0,
            contribution=0.0,
        )

    mark = {"machine": "HP", "placement": "process"}
    case = PinchProblem(
        source={
            "streams": [
                {
                    "zone": "Plant",
                    "name": name,
                    "segments": segments,
                    "heat_pump": mark | {"role": "condenser", "level": level},
                }
                for name, level, segments in (
                    (
                        "V1",
                        0,
                        [segment(230.0, 200.01, 10.0), segment(200.01, 200.0, 90.0)],
                    ),
                    (
                        "V2",
                        1,
                        [segment(200.0, 175.01, 8.0), segment(175.01, 175.0, 92.0)],
                    ),
                )
            ]
            + [
                {
                    "zone": "Plant",
                    "name": "E",
                    "t_supply": degc(120.0),
                    "t_target": degc(120.01),
                    "heat_flow": {"value": 160.0, "unit": "kW"},
                    "heat_pump": mark | {"role": "evaporator"},
                },
                {
                    "zone": "Plant",
                    "name": "C",
                    "t_supply": degc(160.0),
                    "t_target": degc(220.0),
                    "heat_flow": {"value": 150.0, "unit": "kW"},
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": degc(260.0)}
                | {"t_target": degc(259.0), "heat_flow": None},
                {"name": "CU", "type": "Cold", "t_supply": degc(20.0)}
                | {"t_target": degc(25.0), "heat_flow": None},
            ],
        },
        project_name="cascade",
    )
    run = HeatPumpDesignCase(
        multiplier=1.0,
        target=None,
        case=case,
        record=NetworkHeatPump(
            machine="HP",
            cycle="Cascade vapour compression cycles",
            condenser_duty=200.0,
            evaporator_duty=160.0,
            work=40.0,
            cop=5.0,
            electricity_cost=1000.0,
            capital_cost=2000.0,
            annual_capital_cost=200.0,
        ),
    )

    def point(upper, lower):
        return HeatPumpDesignPoint(
            cycle="Cascade vapour compression cycles",
            condensers=(
                HeatPumpDesignLevel(temperature=upper, duty=100.0),
                HeatPumpDesignLevel(temperature=lower, duty=100.0),
            ),
            evaporators=(HeatPumpDesignLevel(temperature=120.0, duty=160.0),),
        )

    upper = (part("V1", 245.0, 205.01, 14.0), part("V1", 205.01, 205.0, 86.0))
    lower = (part("V2", 199.0, 172.01, 6.0), part("V2", 172.01, 172.0, 94.0))
    performance = HeatPumpPerformance(
        work=40.0,
        condensers=point(205.0, 172.0).condensers,
        evaporators=(HeatPumpDesignLevel(temperature=120.0, duty=160.0),),
        condenser_streams=(
            part("V1", 245.0, 205.0, 100.0).model_copy(update={"segments": upper}),
            part("V2", 199.0, 172.0, 100.0).model_copy(update={"segments": lower}),
        ),
        evaporator_streams=(),
    )

    moved = run_at_point(run, point(200.0, 175.0), point(205.0, 172.0), performance)

    streams = {
        record["name"]: [
            tuple(
                pytest.approx(_quantity(s[key]))
                for key in ("t_supply", "t_target", "heat_flow")
            )
            for s in record["segments"]
        ]
        for record in moved.case.to_problem_json()["streams"]
        if record["name"] in ("V1", "V2")
    }
    assert streams == {
        "V1": [(245.0, 205.01, 14.0), (205.01, 205.0, 86.0)],
        "V2": [(199.0, 172.01, 6.0), (172.01, 172.0, 94.0)],
    }


def _solvers_available() -> bool:
    """HiGHS for the heuristic pinch design, Ipopt for evolution."""
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend
    from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
        MissingSynthesisDependencyError,
        MissingSynthesisSolverError,
    )

    try:
        for solver in ("highs", "ipopt-pyomo"):
            backend.require_solver_backend(solver)
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


@pytest.mark.solver
@pytest.mark.skipif("not _solvers_available()", reason="needs highs and ipopt")
def test_a_free_carnot_machine_converges_no_dearer_than_its_fixed_one():
    # The basic pinch case at half load, with the machine freed on the
    # topology evolution adopted there on 2026-12-09, given here and solved
    # for cost: a design's own search can adopt another topology on CI's
    # Linux, where the loop then did not settle in 20 passes. The point
    # settles, and the network kept costs no more than the one at the
    # target's point. The target's one evaluation evaporates at -6 degC;
    # the network takes the evaporator up 10 K a pass to about 98 degC, so
    # the default eight passes are not enough: 13 were on 2026-12-10
    # (425,140 to 322,668 $/y).
    from OpenPinch.analysis.heat_exchanger_networks.results.selection import (
        ranked_networks,
    )
    from OpenPinch.application.workflows.heat_pump_free import free_heat_pump

    run = _half_load_run()
    topology = {
        "recovery": [
            ("F2", "F3", 1),
            ("F2_1", "F1", 2),
            ("HP_H1", "F3", 3),
            ("F2", "F3", 4),
            ("F4", "F3", 4),
            ("F4", "F1_1", 6),
            ("F2_1", "F1_1", 6),
            ("F4", "HP_C1", 7),
        ],
        "heaters": ["F3"],
        "coolers": ["F4_1"],
    }
    view = run.case.design.optimise_duties(topology, objective="cost")
    arguments = {"options": {"HENS_HEAT_PUMP_FREE": True, "HENS_HEAT_PUMP_PASSES": 20}}
    today = min(
        outcome.network.total_annual_cost + run.record.annual_cost
        for outcome in ranked_networks(view.result)
    )

    freed, freed_view, outcome = free_heat_pump(run, view, arguments=arguments)

    assert outcome.converged
    best = ranked_networks(freed_view.result)[0].network
    assert best.total_annual_cost + freed.record.annual_cost == pytest.approx(
        outcome.cost, rel=1e-9
    )
    assert outcome.cost <= today * (1.0 + 1e-9)


@pytest.mark.solver
@pytest.mark.skipif("not _solvers_available()", reason="needs highs and ipopt")
def test_a_shared_machine_moves_at_its_own_point_in_each_period():
    # Plan row 6.8, per-period temperatures (user, 2026-12-10). The crude
    # preheat train's machine shared over turndown, base and peak, freed on
    # the topology evolution adopts here (given, with heaters on the
    # condenser's sinks and a cooler on the evaporator's source for room):
    # each period's point moves on its own, one size covers the largest
    # duty, and the network kept is no dearer than the target's.
    from OpenPinch.analysis.heat_exchanger_networks.results.selection import (
        ranked_networks,
    )
    from OpenPinch.analysis.heat_pumps.design_point import period_points
    from OpenPinch.application.workflows.heat_pump_free import free_heat_pump

    run = _shared_run()
    start = period_points(run.target)
    residue = "Atmospheric residue pumparound"
    desalted = "Desalted crude to preheat train"
    feed, kerosene = "Crude charge heater feed", "Kerosene side-draw preheat"
    diesel = "Diesel pumparound return"
    view = run.case.design.optimise_duties(
        {
            "recovery": [
                ("HP_H1", kerosene, 1),
                ("HP_H1", feed, 2),
                ("Atmospheric residue rundown", kerosene, 2),
                (residue, feed, 3),
                (diesel, kerosene, 3),
                (residue, desalted, 4),
                (diesel, desalted, 4),
                (residue, "HP_C1", 5),
            ],
            "heaters": [desalted, feed, kerosene],
            "coolers": ["Overhead reflux trim cooler", diesel, residue],
        },
        objective="cost",
    )
    today = ranked_networks(view.result)[0].network.total_annual_cost

    freed, _view, outcome = free_heat_pump(
        run,
        view,
        arguments={
            "options": {"HENS_HEAT_PUMP_FREE": True, "HENS_HEAT_PUMP_PASSES": 20}
        },
    )

    periods = freed.record.free.point["periods"]
    moves = [
        period["condensers"][0]["temperature"] - one.condensers[0].temperature
        for period, one in zip(periods, start, strict=True)
    ]
    assert max(moves) - min(moves) > 1.0
    assert outcome.cost <= (today + run.record.annual_cost) * (1.0 + 1e-9)
    assert freed.record.condenser_duty == pytest.approx(
        max(period["condensers"][0]["duty"] for period in periods), rel=1e-6
    )


@pytest.mark.solver
@pytest.mark.skipif("not _solvers_available()", reason="needs highs and ipopt")
def test_an_air_source_machines_air_duty_closes_its_balance_after_it_moves():
    # Plan row 6.8. The evaporator draws 374 kW from air at the target's
    # point; freed on the topology network evolution adopts here (given,
    # with a heater and a cooler to give the machine room), its air duty is
    # free too. Wherever the machine ends, the air it draws is what the
    # cycle draws there, its condenser heat is its evaporator heat plus its
    # work, and the air is part of the evaporator's heat. On 2026-12-10 it
    # settled in 17 passes at 92 degC condensing and 10 degC evaporating,
    # drawing 475 kW of air (395,951 to 335,567 $/y).
    from OpenPinch.analysis.heat_exchanger_networks.results.selection import (
        ranked_networks,
    )
    from OpenPinch.application.workflows.heat_pump_free import free_heat_pump

    run = _air_source_run()
    start = design_point(run.target)
    view = run.case.design.optimise_duties(
        {
            "recovery": [
                ("HP_H1", "C1", 1),
                ("H1", "C1", 2),
                ("H1", "HP_C1", 3),
                ("AIR_H1", "HP_C1", 4),
            ],
            "heaters": ["C1"],
            "coolers": ["H1"],
        },
        objective="cost",
    )
    today = ranked_networks(view.result)[0].network.total_annual_cost

    freed, _view, outcome = free_heat_pump(
        run,
        view,
        arguments={
            "options": {"HENS_HEAT_PUMP_FREE": True, "HENS_HEAT_PUMP_PASSES": 30}
        },
    )

    point = freed.record.free.point
    assert point["air_duty"] != pytest.approx(start.air_duty, rel=1e-3)
    assert outcome.cost <= (today + run.record.annual_cost) * (1.0 + 1e-9)
    air = _marked(freed.case)["ambient_source"]["heat_flow"]["value"]
    assert air == pytest.approx(point["air_duty"], rel=1e-6)
    machine = freed.record
    assert machine.condenser_duty == pytest.approx(
        machine.evaporator_duty + machine.work, rel=1e-6
    )
    assert air <= machine.evaporator_duty * (1.0 + 1e-9)


@pytest.mark.solver
@pytest.mark.skipif("not _solvers_available()", reason="needs highs and ipopt")
def test_two_freed_networks_hold_their_own_points_and_rate_from_json():
    # Plan row 6.7. The half-load machine freed on two topologies, given
    # here (a design's search adopts them on one platform and not another):
    # its evaporator fed by F4 settles at about 98 degC, by F2_1 at about
    # 37 degC (2026-12-10). Each network holds its own machine, streams and
    # record of the loop, and rates from its JSON alone at its own cost.
    from OpenPinch.analysis.heat_exchanger_networks.heat_pump_cost import (
        network_with_heat_pumps,
    )
    from OpenPinch.analysis.heat_exchanger_networks.results.selection import (
        ranked_networks,
    )
    from OpenPinch.application.workflows.heat_pump_free import free_heat_pump

    shared = [
        ("F2", "F3", 1),
        ("F2_1", "F1", 2),
        ("HP_H1", "F3", 3),
        ("F2", "F3", 4),
        ("F4", "F3", 4),
        ("F4", "F1_1", 6),
        ("F2_1", "F1_1", 6),
    ]
    topologies = {
        "F4": {
            "recovery": [*shared, ("F4", "HP_C1", 7)],
            "heaters": ["F3"],
            "coolers": ["F4_1"],
        },
        "F2_1": {
            "recovery": [*shared, ("F2_1", "HP_C1", 7)],
            "heaters": ["F3"],
            "coolers": ["F4_1", "F4", "F2", "F2_1"],
        },
    }
    problem = PinchProblem(source=basic_source(), project_name="basic")
    run = _half_load_run()
    networks = {}
    for source, topology in topologies.items():
        view = run.case.design.optimise_duties(topology, objective="cost")
        freed, freed_view, outcome = free_heat_pump(
            run,
            view,
            arguments={
                "options": {"HENS_HEAT_PUMP_FREE": True, "HENS_HEAT_PUMP_PASSES": 20}
            },
        )
        assert outcome.converged
        networks[source] = network_with_heat_pumps(
            ranked_networks(freed_view.result)[0].network, (freed.record,)
        )

    def evaporating(network) -> float:
        return network.heat_pumps[0].free.point["evaporators"][0]["temperature"]

    assert evaporating(networks["F4"]) - evaporating(networks["F2_1"]) > 30.0
    for network in networks.values():
        rated = problem.design.optimise_duties(
            network.model_dump(mode="json"), objective="rating"
        )
        rated_network = ranked_networks(rated.result)[0].network
        (machine,) = rated_network.heat_pumps
        assert machine.free == network.heat_pumps[0].free
        assert rated_network.total_annual_cost == pytest.approx(
            network.total_annual_cost, rel=1e-4
        )


@pytest.mark.solver
@pytest.mark.skipif("not _solvers_available()", reason="needs highs and ipopt")
def test_a_design_asked_to_free_its_heat_pump_ranks_the_moved_machine():
    # The same half-load machine through the design call: with
    # HENS_HEAT_PUMP_FREE on, the heat pump network ranked first holds the
    # machine the loop moved it to (176 kW of condenser on 2026-12-09,
    # from the target's 375 kW), at its own streams.
    fixed = _half_load_run().record
    design = PinchProblem(
        source=basic_source(), project_name="basic"
    ).design.heat_exchanger_network(
        heat_pump={
            "load": {"fraction": 0.5},
            "levels": ONE_LEVEL,
            "search": SMALL_SEARCH,
        },
        heat_pump_cost=200.0,
        width=0,
        depth=1,
        max_parallel=1,
        options={"HENS_HEAT_PUMP_FREE": True, "HENS_HEAT_PUMP_PASSES": 20},
    )

    (machine,) = next(
        outcome.network.heat_pumps
        for outcome in design.top(1000)
        if outcome.network.heat_pumps
    )
    assert machine.condenser_duty < fixed.condenser_duty * 0.99
    condenser = next(
        stream
        for stream in machine.streams
        if stream["heat_pump"]["role"] == "condenser"
    )
    assert condenser["heat_flow"]["value"] == pytest.approx(
        machine.condenser_duty, rel=1e-9
    )


# A 2x2 Carnot machine's levels on the basic pinch case, by hand (name,
# role, level, temperature in degC, duty in kW), so no search picks them.
TWO_BY_TWO = (
    ("HP_H1", "condenser", 0, 160.0, 100.0),
    ("HP_H2", "condenser", 1, 130.0, 60.0),
    ("HP_C1", "evaporator", 0, 95.0, 90.0),
    ("HP_C2", "evaporator", 1, 60.0, 30.0),
)


def _two_by_two_run():
    """A design case holding the 2x2 machine's streams at its point, which
    is returned with it: a first-start 1x1 run with its case and record
    swapped for the machine's."""
    from dataclasses import replace

    from OpenPinch.contracts.hpr_design_point import HeatPumpDesignPoint
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    run = heat_pump_design_case(
        PinchProblem(source=basic_source(), project_name="basic"),
        1.0,
        cycle="carnot",
        load={"fraction": 0.5},
        levels=ONE_LEVEL,
        search=SMALL_SEARCH,
        cost_per_kw=200.0,
    )
    levels = {"condenser": [], "evaporator": []}
    source = basic_source()
    for name, role, level, temperature, duty in TWO_BY_TWO:
        levels[role].append(HeatPumpDesignLevel(temperature=temperature, duty=duty))
        glide = 0.01 if role == "condenser" else -0.01
        source["streams"].append(
            {
                "zone": "Plant",
                "name": name,
                "t_supply": {"value": temperature + glide, "unit": "degC"},
                "t_target": {"value": temperature, "unit": "degC"},
                "heat_flow": {"value": duty, "unit": "kW"},
                "dt_cont": {"value": 1.0, "unit": "delta_degC"},
                "heat_pump": {
                    "machine": run.record.machine,
                    "role": role,
                    "level": level,
                },
            }
        )
    start = HeatPumpDesignPoint(
        cycle=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        condensers=tuple(levels["condenser"]),
        evaporators=tuple(levels["evaporator"]),
    )
    performance = evaluate_design_point(start)
    record = run.record.model_copy(
        update={
            "condenser_duty": 160.0,
            "evaporator_duty": sum(level.duty for level in performance.evaporators),
            "work": performance.work,
        }
    )
    case = PinchProblem(source=source, project_name="basic")
    return replace(run, case=case, record=record), start


def test_each_level_of_a_side_moves_with_it_and_takes_its_own_duty():
    # W12 row 12.4: the condensers 3 K cooler and the evaporators 2 K
    # warmer; each stream follows its side and carries the cycle's duty at
    # its own level.
    run, start = _two_by_two_run()
    point = start.model_copy(
        update={
            "condensers": tuple(
                level.model_copy(update={"temperature": level.temperature - 3.0})
                for level in start.condensers
            ),
            "evaporators": tuple(
                level.model_copy(update={"temperature": level.temperature + 2.0})
                for level in start.evaporators
            ),
        }
    )
    performance = evaluate_design_point(point)

    moved = run_at_point(run, start, point, performance)

    def streams(case) -> dict:
        return {
            record["name"]: record
            for record in case.to_problem_json()["streams"]
            if record["heat_pump"] is not None
        }

    before, after = streams(run.case), streams(moved.case)
    for name, role, level, _temperature, _duty in TWO_BY_TWO:
        shift = -3.0 if role == "condenser" else 2.0
        assert after[name]["t_target"]["value"] == pytest.approx(
            before[name]["t_target"]["value"] + shift, abs=1e-9
        )
        side = (
            performance.condensers if role == "condenser" else performance.evaporators
        )
        assert after[name]["heat_flow"]["value"] == pytest.approx(
            side[level].duty, rel=1e-9
        )


def test_the_loop_frees_each_side_of_a_machine_of_several_levels(monkeypatch):
    # W12 row 12.4: the free solve takes each side's streams, in the order
    # of their levels, to move as one.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    run, start = _two_by_two_run()
    monkeypatch.setattr(heat_pump_free, "design_point", lambda target: start)
    freed = []

    def free_point(problem, topology, *, condenser, evaporator, **kwargs):
        freed.append((condenser[0], evaporator[0]))

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    # The stub's free solve fails, and is tried once more at half the range
    # (user 2026-12-23; was one call).
    assert (
        freed == [(("Plant.HP_H1", "Plant.HP_H2"), ("Plant.HP_C1", "Plant.HP_C2"))] * 2
    )


def test_a_pass_moves_every_level_of_a_side_by_its_one_shift(monkeypatch):
    # W12 row 12.4: the solve moved the condensers 2 K up at 1.1 times
    # their duty and the evaporators 1 K down; the point it reaches has
    # every level of each side there, the evaporators free to draw up to
    # the condensers' 176 kW in the cycle's split.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    run, start = _two_by_two_run()
    monkeypatch.setattr(heat_pump_free, "design_point", lambda target: start)

    def free_point(problem, topology, *, condenser, evaporator, **kwargs):
        moves = {"condenser": (2.0, 1.1), "evaporator": (-1.0, 1.0)}
        return {
            key: (moves[role],)
            for role, keys in (
                ("condenser", condenser[0]),
                ("evaporator", evaporator[0]),
            )
            for key in keys
        }

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)
    reached = []

    def outer_loop(point, incumbent, *, evaluate, solve_free, **kwargs):
        # The loop's one model since the user's 2026-12-18 one way to move.
        from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

        reached.append(
            solve_free(point, evaluate(point), local_levels_model(point), 10.0, 0.5)
        )
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", outer_loop)

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    (point,) = reached
    assert [level.temperature for level in point.condensers] == pytest.approx(
        [162.0, 132.0]
    )
    assert [level.temperature for level in point.evaporators] == pytest.approx(
        [94.0, 59.0]
    )
    performance = evaluate_design_point(start)
    assert [level.duty for level in point.condensers] == pytest.approx(
        [level.duty * 1.1 for level in performance.condensers]
    )
    drawn = sum(level.duty for level in performance.evaporators)
    assert [level.duty for level in point.evaporators] == pytest.approx(
        [level.duty * 176.0 / drawn for level in performance.evaporators]
    )


def test_the_free_solve_holds_each_periods_stages_at_the_minimum_lift(monkeypatch):
    # W12b (Codex on #819): the solve gets each period's stages between the
    # levels running there, (upper, lower, slack) by place in the chain.
    # The 2x2 machine's one period lifts 30, 35 and 35 K: at the 20 K
    # default its stages may close by 10, 15 and 15 K.
    from types import SimpleNamespace

    from OpenPinch.application.workflows import heat_pump_free

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    run, start = _two_by_two_run()
    monkeypatch.setattr(heat_pump_free, "design_point", lambda target: start)
    given = []

    def free_point(problem, topology, *, period_stages=None, **kwargs):
        given.append(period_stages)
        return None

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)

    def outer_loop(point, incumbent, *, evaluate, solve_free, **kwargs):
        from OpenPinch.analysis.heat_pumps.local_model import local_levels_model

        solve_free(point, evaluate(point), local_levels_model(point), 10.0, 0.5)
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", outer_loop)

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    assert given == [(((0, 1, 10.0), (1, 2, 15.0), (2, 3, 15.0)),)]


def test_the_network_gets_the_model_and_lifts_of_the_levels_with_streams(
    monkeypatch,
):
    # User 2026-12-18, one way to move: the network frees each level by its
    # stream, so a level with no stream (110 degC, no duty) is left out of
    # the model it gets and of the chain whose stages lift 20 K or more.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.application.workflows import heat_pump_free

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    run, start = _two_by_two_run()
    start = start.model_copy(
        update={
            "condensers": (
                *start.condensers,
                HeatPumpDesignLevel(temperature=110.0, duty=0.0),
            )
        }
    )
    monkeypatch.setattr(heat_pump_free, "design_point", lambda target: start)
    given = []

    def free_point(problem, topology, *, model, period_stages, **kwargs):
        given.append((model, period_stages))
        return None

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)
    model = local_levels_model(start)

    def outer_loop(point, incumbent, *, evaluate, solve_free, **kwargs):
        solve_free(point, evaluate(point), model, 10.0, 0.5)
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", outer_loop)

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    ((network_model, stages),) = given
    assert network_model == model.levels((0, 1), (0, 1))
    # Since W12b (Codex on #819) the chain's stages come per period, as
    # (upper, lower, slack) by place: the 110 degC level, with no stream,
    # is still in none of them.
    assert stages == (((0, 1, 10.0), (1, 2, 15.0), (2, 3, 15.0)),)


def test_a_level_with_no_stream_follows_its_nearest_level_on_its_side(monkeypatch):
    # A level with no duty has no stream (``_stream_level``), so a machine
    # can have more levels than streams, as on the crude preheat train.
    # User 2026-12-18, one way to move: each level with a stream moves on
    # its own, and a level without one follows its nearest on its side
    # (it carries no heat), so the levels keep their order.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.application.workflows import heat_pump_free

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    run, start = _two_by_two_run()
    start = start.model_copy(
        update={
            "condensers": (
                *start.condensers,
                HeatPumpDesignLevel(temperature=110.0, duty=0.0),
            )
        }
    )
    monkeypatch.setattr(heat_pump_free, "design_point", lambda target: start)

    moves = {
        "Plant.HP_H1": (2.0, 1.1),
        "Plant.HP_H2": (-1.0, 1.0),
        "Plant.HP_C1": (-1.0, 1.0),
        "Plant.HP_C2": (-1.0, 1.0),
    }

    def free_point(problem, topology, *, condenser, evaporator, **kwargs):
        return {key: (moves[key],) for key in (*condenser[0], *evaporator[0])}

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)
    reached = []

    def outer_loop(point, incumbent, *, evaluate, solve_free, **kwargs):
        reached.append(
            solve_free(point, evaluate(point), local_levels_model(point), 10.0, 0.5)
        )
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", outer_loop)

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    (point,) = reached
    assert point is not None
    # The 110 degC level follows the 130 degC one down 1 K.
    assert [level.temperature for level in point.condensers] == pytest.approx(
        [162.0, 129.0, 109.0]
    )


def test_with_each_level_free_the_evaporators_box_covers_every_levels_slope(
    monkeypatch,
):
    # W12 row 12.8: the evaporators follow the condensers less the work,
    # whose share of the heat may move by every level's slope over the
    # range, at most the largest work per unit heat of any level.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.application.workflows import heat_pump_free

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    run, start = _two_by_two_run()
    monkeypatch.setattr(heat_pump_free, "design_point", lambda target: start)
    boxes = []

    def free_point(problem, topology, *, condenser, evaporator, **kwargs):
        boxes.append(evaporator[2])

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)
    model = local_levels_model(start)

    def outer_loop(point, incumbent, *, evaluate, solve_free, **kwargs):
        solve_free(point, evaluate(point), model, 10.0, 0.5)
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", outer_loop)

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    slopes = sum(map(abs, (*model.d_condensing, *model.d_evaporating)))
    spread = slopes * 10.0 / (1.0 - max(model.work_per_heat))
    # The run's machine is at half load, so its size may grow 50 %.
    assert boxes == [pytest.approx((0.5 * (1.0 - spread), 1.5 * (1.0 + spread)))]


def test_with_each_level_free_a_pass_moves_each_level_by_its_own(monkeypatch):
    # W12 row 12.8: the solve moved each level on its own; the point it
    # reaches has each level at its own shift, each condenser at its own
    # scale, and the evaporators free to draw up to the condensers' heat in
    # the split the network solved them to.
    from types import SimpleNamespace

    from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
    from OpenPinch.application.workflows import heat_pump_free

    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    run, start = _two_by_two_run()
    monkeypatch.setattr(heat_pump_free, "design_point", lambda target: start)
    moves = {
        "Plant.HP_H1": (2.0, 1.1),
        "Plant.HP_H2": (-1.0, 0.9),
        "Plant.HP_C1": (1.0, 1.2),
        "Plant.HP_C2": (-2.0, 0.8),
    }

    def free_point(problem, topology, *, condenser, evaporator, **kwargs):
        return {key: (moves[key],) for key in (*condenser[0], *evaporator[0])}

    monkeypatch.setattr(heat_pump_free, "free_heat_pump_point", free_point)
    model = local_levels_model(start)
    reached = []

    def outer_loop(point, incumbent, *, evaluate, solve_free, **kwargs):
        reached.append(solve_free(point, evaluate(point), model, 10.0, 0.5))
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", outer_loop)

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    (point,) = reached
    performance = evaluate_design_point(start)
    assert [level.temperature for level in point.condensers] == pytest.approx(
        [162.0, 129.0]
    )
    assert [level.temperature for level in point.evaporators] == pytest.approx(
        [96.0, 58.0]
    )
    assert [level.duty for level in point.condensers] == pytest.approx(
        [
            level.duty * scale
            for level, scale in zip(performance.condensers, (1.1, 0.9), strict=True)
        ]
    )
    solved = [
        level.duty * scale
        for level, scale in zip(performance.evaporators, (1.2, 0.8), strict=True)
    ]
    heat = sum(level.duty for level in point.condensers)
    assert [level.duty for level in point.evaporators] == pytest.approx(
        [duty * heat / sum(solved) for duty in solved]
    )
