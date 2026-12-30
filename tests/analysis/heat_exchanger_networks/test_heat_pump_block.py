"""A heat pump block in the stage-wise model.

The free heat pump in evolution (row 10.10, the 2026-11-25 plan's row 6.4)
links one machine's condenser and evaporator streams in the network model:
the condenser's heat is the evaporator's plus the work, the work comes from
the machine's local model, and its electricity and compressor capital are
in the total-cost goals, as a design records them after the fact today.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.economics import compute_capital_recovery_factor
from OpenPinch.analysis.heat_exchanger_networks.heat_pump_cost import (
    heat_pump_record,
)
from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.heat_pump_block import (
    HeatPumpBlock,
)
from OpenPinch.analysis.heat_exchanger_networks.models.stagewise import (
    StageWiseModel,
)
from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.analysis.heat_pumps.design_point import design_point
from OpenPinch.analysis.heat_pumps.local_model import local_levels_model
from tests.application.heat_pump_stream_cases import basic_source, full_load_target

pytestmark = [
    pytest.mark.heat_at_electricity_price,
    pytest.mark.carnot_lift_unlimited,
]

APPROACH = 10.0
COST_PER_KW = 500.0


def _ipopt_available() -> bool:
    try:
        backend.require_solver_backend("ipopt-pyomo")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _machine():
    """A full-load Carnot machine on the basic pinch case, its design case
    and the block that stands for it."""
    problem = PinchProblem(source=basic_source(), project_name="block")
    target = full_load_target(problem, options={"HPR_DT_CONT": 1.0})
    case = problem.with_heat_pump_streams(target)
    costing = case.master_zone.config.costing
    block = HeatPumpBlock(
        condenser="Plant.HP_H1",
        evaporator="Plant.HP_C1",
        model=local_levels_model(design_point(target)),
        electricity_price=float(costing.hpr_ele_price)
        * float(costing.annual_op_time)
        / 1e3,
        capital_price=COST_PER_KW
        * compute_capital_recovery_factor(costing.discount_rate, costing.service_life),
    )
    return target, case, block


def _model(case, goal="total cost", **kwargs) -> StageWiseModel:
    return StageWiseModel(
        name="block",
        framework="ESM",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(case, APPROACH),
        stages=2,
        dTmin=APPROACH,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal=goal,
        non_isothermal_model=True,
        integers=False,
        tol=1e-6,
        **kwargs,
    )


def test_the_work_follows_the_local_model_as_the_streams_shift():
    # Moving the condenser 5 K up its box raises the lift; the block's work
    # is the condenser duty times the local model there.
    import pyomo.environ as pyo

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        heat_pump_block,
    )
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        FreeStream,
    )

    _target, case, block = _machine()
    model = _model(
        case,
        free_streams={block.condenser: FreeStream(shift=10.0)},
        heat_pumps=[block],
    )
    condenser = model.solver_arrays.axis_maps["hot_process_streams"][block.condenser]
    model.T_h_by_period[0][condenser][0].value = model.T_h_in_period[0][condenser] + 5.0

    work = pyo.value(heat_pump_block.work(model, block, 0))

    assert work == pytest.approx(
        block.model.work(
            (block.model.condensing_temperatures[0] + 5.0,),
            block.model.evaporating_temperatures,
            (model.Qtot_sh_period[0][condenser],),
        )
    )


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_the_condensers_heat_is_the_evaporators_plus_the_work():
    # Both duties are free to scale; the block ties them, as the machine's
    # energy balance does.
    import pyomo.environ as pyo

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        free_streams,
        heat_pump_block,
    )
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        FreeStream,
    )

    _target, case, block = _machine()
    model = _model(
        case,
        free_streams={
            block.condenser: FreeStream(scale=(0.5, 1.0)),
            block.evaporator: FreeStream(scale=(0.2, 1.5)),
        },
        heat_pumps=[block],
    )

    model.optimise(False)

    assert model.mSuccess == 1
    maps = model.solver_arrays.axis_maps
    condenser = pyo.value(
        free_streams.duty(model, "hot", 0, maps["hot_process_streams"][block.condenser])
    )
    evaporator = pyo.value(
        free_streams.duty(
            model, "cold", 0, maps["cold_process_streams"][block.evaporator]
        )
    )
    work = pyo.value(heat_pump_block.work(model, block, 0))
    assert condenser == pytest.approx(evaporator + work, rel=1e-6)


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_the_objective_adds_the_machines_recorded_annual_cost():
    # With its streams fixed, the block adds a constant: the electricity
    # and annualised compressor capital a design records for the machine.
    target, case, block = _machine()
    record = heat_pump_record(
        target,
        machine="HP",
        costing=case.master_zone.config.costing,
        cost_per_kw=COST_PER_KW,
    )
    today = _model(case)
    with_block = _model(case, heat_pumps=[block])

    today.optimise(False)
    with_block.optimise(False)

    assert today.mSuccess == with_block.mSuccess == 1
    added = with_block.solver_run.objective_value - today.solver_run.objective_value
    assert added == pytest.approx(record.annual_cost, rel=1e-6)


def test_a_block_must_name_a_hot_condenser_and_a_cold_evaporator():
    import dataclasses

    _target, case, block = _machine()
    swapped = dataclasses.replace(
        block, condenser=block.evaporator, evaporator=block.condenser
    )

    with pytest.raises(ValueError, match="Plant.HP_C1 is not a hot process stream"):
        _model(case, heat_pumps=[swapped])


def _two_period_case() -> PinchProblem:
    """A machine at 300 kW of condenser in period a and 200 kW in b, equal
    weights, with a work per unit heat of 0.2 in both."""

    def stream(name, supply, target, duties, role=None):
        record = {
            "zone": "Plant",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": {"values": duties, "unit": "kW"},
        }
        if role is not None:
            record["heat_pump"] = {"machine": "HP", "role": role}
        return record

    return PinchProblem(
        {
            "streams": [
                stream("H1", 200.0, 40.0, [800.0, 800.0]),
                stream("C1", 100.0, 180.0, [800.0, 600.0]),
                stream("HP_H1", 150.01, 150.0, [300.0, 200.0], "condenser"),
                stream("HP_C1", 90.0, 90.01, [240.0, 160.0], "evaporator"),
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 250.0, "t_target": 249.0},
                {"name": "CU", "type": "Cold", "t_supply": 20.0, "t_target": 25.0},
            ],
            "options": {
                "PROBLEM_PERIOD_IDS": ["a", "b"],
                "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
            },
        },
        project_name="periods",
    )


def test_a_block_pays_for_the_heat_it_rejects_to_its_air_stream():
    # A cold stream stands for the air here: 800 kW in a at 166 $/y per kW
    # (20 $/MWh over 8,300 h) and 600 in b at 83, half a year each, are
    # 91,300 $/y more in the machine's annual cost.
    from pyomo.environ import value

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        heat_pump_block,
    )

    block = _two_period_block()
    rejecting = replace(block, rejected="Plant.C1", rejection_prices=(166.0, 83.0))
    model = _model(_two_period_case(), heat_pumps=[rejecting])

    paid = value(heat_pump_block.annual_cost(model))
    model.heat_pumps = (block,)

    assert paid - value(heat_pump_block.annual_cost(model)) == pytest.approx(
        0.5 * 800.0 * 166.0 + 0.5 * 600.0 * 83.0
    )


def _two_period_block() -> HeatPumpBlock:
    from OpenPinch.analysis.heat_pumps.local_model import LocalLevelsModel

    # A 1x1 levels model whose draw closes the balance at any move.
    return HeatPumpBlock(
        condenser="Plant.HP_H1",
        evaporator="Plant.HP_C1",
        model=LocalLevelsModel(
            condensing_temperatures=(150.0,),
            evaporating_temperatures=(90.0,),
            work_per_heat=(0.2,),
            d_condensing=(0.004,),
            d_evaporating=(-0.004,),
            draw_per_heat=((0.8,),),
            draw_d_condensing=((-0.004,),),
            draw_d_evaporating=((0.004,),),
        ),
        electricity_price=800.0,
        capital_price=60.0,
    )


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_over_two_periods_the_machine_is_sized_on_its_larger_duty():
    # Electricity on the period-weighted work, 0.2 x (300 + 200) / 2 kW, and
    # one compressor sized for the larger period's 300 kW.
    case = _two_period_case()
    today = _model(case)
    with_block = _model(case, heat_pumps=[_two_period_block()])

    today.optimise(False)
    with_block.optimise(False)

    assert today.mSuccess == with_block.mSuccess == 1
    added = with_block.solver_run.objective_value - today.solver_run.objective_value
    assert added == pytest.approx(800.0 * 50.0 + 60.0 * 300.0, rel=1e-6)


def test_a_machine_free_to_scale_has_one_capacity_over_its_periods():
    # Its duty is a variable in each period; one compressor covers the
    # largest. No solve: Ipopt did not converge on this case on CI's Linux
    # runner (it did on macOS), so the capacity's constraints are checked at
    # set duties, 270 kW in period a and 180 kW in b.
    from pyomo.core.expr.visitor import identify_variables

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        heat_pump_block,
    )
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        FreeStream,
    )

    block = _two_period_block()
    model = _model(
        _two_period_case(),
        free_streams={
            block.condenser: FreeStream(scale=(0.5, 1.0)),
            block.evaporator: FreeStream(scale=(0.2, 1.5)),
        },
        heat_pumps=[block],
    )
    condenser = model.solver_arrays.axis_maps["hot_process_streams"][block.condenser]
    model.free_scale_h[0][condenser].value = 0.9
    model.free_scale_h[1][condenser].value = 0.9
    capacity = heat_pump_block.capacity(model, block)

    def broken() -> int:
        return sum(
            1
            for constraint in model.m.model.constraints.values()
            if any(v is capacity for v in identify_variables(constraint.body))
            and (constraint.lslack() < -1e-9 or constraint.uslack() < -1e-9)
        )

    capacity.value = 270.0
    assert broken() == 0
    capacity.value = 269.0
    assert broken() == 1


def test_each_period_takes_its_own_local_model():
    # Plan row 6.8, per-period temperatures: a machine over periods runs at
    # its own point in each, so its work there follows that period's model.
    import pyomo.environ as pyo

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        heat_pump_block,
    )

    first = _two_period_block().model
    second = first.model_copy(update={"work_per_heat": (0.3,)})
    block = HeatPumpBlock(
        condenser="Plant.HP_H1",
        evaporator="Plant.HP_C1",
        model=(first, second),
        electricity_price=800.0,
        capital_price=60.0,
    )
    model = _model(_two_period_case(), heat_pumps=[block])

    works = [pyo.value(heat_pump_block.work(model, block, n)) for n in (0, 1)]

    assert works == pytest.approx([0.2 * 300.0, 0.3 * 200.0])


def test_a_running_period_keeps_the_turndown_share_of_the_capacity():
    # HPR_TURNDOWN_DUTY applies in each period (user, 2026-12-10): a period
    # the machine runs in draws at least that share of its one capacity.
    # At 0.25, a 300 kW machine runs at no less than 75 kW: period b at
    # 0.36 of its 200 kW (72 kW) breaks it, at 0.4 (80 kW) it holds.
    from pyomo.core.expr.visitor import identify_variables

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        heat_pump_block,
    )
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        FreeStream,
    )

    block = HeatPumpBlock(
        condenser="Plant.HP_H1",
        evaporator="Plant.HP_C1",
        model=_two_period_block().model,
        electricity_price=800.0,
        capital_price=60.0,
        turndown=0.25,
    )
    model = _model(
        _two_period_case(),
        free_streams={
            block.condenser: FreeStream(scale=(0.1, 1.0)),
            block.evaporator: FreeStream(scale=(0.05, 1.5)),
        },
        heat_pumps=[block],
    )
    condenser = model.solver_arrays.axis_maps["hot_process_streams"][block.condenser]
    capacity = heat_pump_block.capacity(model, block)
    capacity.value = 300.0
    model.free_scale_h[0][condenser].value = 1.0
    scale_b = model.free_scale_h[1][condenser]

    def broken() -> int:
        return sum(
            1
            for constraint in model.m.model.constraints.values()
            if any(v is scale_b for v in identify_variables(constraint.body))
            and any(v is capacity for v in identify_variables(constraint.body))
            and (constraint.lslack() < -1e-9 or constraint.uslack() < -1e-9)
        )

    scale_b.value = 0.4
    assert broken() == 0
    scale_b.value = 0.36
    assert broken() == 1


def test_a_stage_closes_no_further_than_its_slack_to_the_minimum_lift():
    # HPR_MIN_STAGE_LIFT in the free heat pump (user, 2026-12-18): a stage
    # 4 K above the minimum lift may close by 4 K. The condenser 2 K down
    # and the evaporator 1 K up close it by 3 K; 3 K down and 2 K up by 5.
    from pyomo.core.expr.visitor import identify_variables

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        FreeStream,
    )

    _target, case, block = _machine()
    block = HeatPumpBlock(
        condenser=block.condenser,
        evaporator=block.evaporator,
        model=block.model,
        electricity_price=block.electricity_price,
        capital_price=block.capital_price,
        stage_slack=(4.0,),
    )
    model = _model(
        case,
        free_streams={
            block.condenser: FreeStream(shift=10.0),
            block.evaporator: FreeStream(shift=10.0),
        },
        heat_pumps=[block],
    )
    maps = model.solver_arrays.axis_maps
    i = maps["hot_process_streams"][block.condenser]
    j = maps["cold_process_streams"][block.evaporator]
    hot = model.T_h_by_period[0][i][0]
    cold = model.T_c_by_period[0][j][model.S]

    def broken() -> int:
        return sum(
            1
            for constraint in model.m.model.constraints.values()
            # The lift alone: the balance, an equality, holds both too.
            if not constraint.equality
            and {id(v) for v in identify_variables(constraint.body)}
            == {id(hot), id(cold)}
            and (constraint.lslack() < -1e-9 or constraint.uslack() < -1e-9)
        )

    hot.value = model.T_h_in_period[0][i] - 2.0
    cold.value = model.T_c_in_period[0][j] + 1.0
    assert broken() == 0
    hot.value = model.T_h_in_period[0][i] - 3.0
    cold.value = model.T_c_in_period[0][j] + 2.0
    assert broken() == 1


def test_a_periods_stage_closes_no_further_than_its_own_slack():
    # W12b (Codex on #819): over periods a stream may run in one and not
    # the next, so each period names its stages between the levels running
    # there, as (upper, lower, slack) by place in the chain (the condensers,
    # then the evaporators). Here the one period's one stage has 4 K: the
    # condenser 3 K down and the evaporator 2 K up close it by 5.
    from pyomo.core.expr.visitor import identify_variables

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        FreeStream,
    )

    _target, case, block = _machine()
    block = HeatPumpBlock(
        condenser=block.condenser,
        evaporator=block.evaporator,
        model=block.model,
        electricity_price=block.electricity_price,
        capital_price=block.capital_price,
        period_stages=(((0, 1, 4.0),),),
    )
    model = _model(
        case,
        free_streams={
            block.condenser: FreeStream(shift=10.0),
            block.evaporator: FreeStream(shift=10.0),
        },
        heat_pumps=[block],
    )
    maps = model.solver_arrays.axis_maps
    i = maps["hot_process_streams"][block.condenser]
    j = maps["cold_process_streams"][block.evaporator]
    hot = model.T_h_by_period[0][i][0]
    cold = model.T_c_by_period[0][j][model.S]

    def broken() -> int:
        return sum(
            1
            for constraint in model.m.model.constraints.values()
            if not constraint.equality
            and {id(v) for v in identify_variables(constraint.body)}
            == {id(hot), id(cold)}
            and (constraint.lslack() < -1e-9 or constraint.uslack() < -1e-9)
        )

    hot.value = model.T_h_in_period[0][i] - 2.0
    cold.value = model.T_c_in_period[0][j] + 1.0
    assert broken() == 0
    hot.value = model.T_h_in_period[0][i] - 3.0
    cold.value = model.T_c_in_period[0][j] + 2.0
    assert broken() == 1


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_the_variable_total_cost_adds_the_machine_too():
    # The variable total cost leaves out units, not operating cost or
    # capital that grows with size: the machine's whole annual cost is in.
    target, case, block = _machine()
    record = heat_pump_record(
        target,
        machine="HP",
        costing=case.master_zone.config.costing,
        cost_per_kw=COST_PER_KW,
    )
    today = _model(case, goal="variable total cost")
    with_block = _model(case, goal="variable total cost", heat_pumps=[block])

    today.optimise(False)
    with_block.optimise(False)

    assert today.mSuccess == with_block.mSuccess == 1
    added = with_block.solver_run.objective_value - today.solver_run.objective_value
    assert added == pytest.approx(record.annual_cost, rel=1e-6)


# A 2x2 machine's levels on the basic pinch case, by hand: condensers at
# 160 and 130 degC (100 and 60 kW), evaporators at 95 and 60 degC (70 and
# 40 kW). Written out so no search picks them.
TWO_BY_TWO = [
    ("HP_H1", "condenser", 0, 160.01, 160.0, 100.0),
    ("HP_H2", "condenser", 1, 130.01, 130.0, 60.0),
    ("HP_C1", "evaporator", 0, 94.99, 95.0, 70.0),
    ("HP_C2", "evaporator", 1, 59.99, 60.0, 40.0),
]


def _two_by_two_case() -> PinchProblem:
    source = basic_source()
    for name, role, level, supply, target, duty in TWO_BY_TWO:
        source["streams"].append(
            {
                "zone": "Plant",
                "name": name,
                "t_supply": {"value": supply, "unit": "degC"},
                "t_target": {"value": target, "unit": "degC"},
                "heat_flow": {"value": duty, "unit": "kW"},
                "dt_cont": {"value": 1.0, "unit": "delta_degC"},
                "heat_pump": {"machine": "HP", "role": role, "level": level},
            }
        )
    return PinchProblem(source=source, project_name="block")


def test_a_block_over_a_side_costs_its_levels_together():
    # W12 row 12.3: the machine's work is each condenser level's heat times
    # its work per heat, 0.35 x 100 + 0.25 x 60 kW (the levels model since
    # the tied model went, W12b), and its compressor is sized on the
    # levels' 160 kW together.
    import pyomo.environ as pyo

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        heat_pump_block,
    )

    block = HeatPumpBlock(
        condenser=("Plant.HP_H1", "Plant.HP_H2"),
        evaporator=("Plant.HP_C1", "Plant.HP_C2"),
        model=_two_by_two_levels(),
        electricity_price=100.0,
        capital_price=50.0,
    )
    model = _model(_two_by_two_case(), heat_pumps=[block])

    cost = pyo.value(heat_pump_block.annual_cost(model))

    assert cost == pytest.approx(100.0 * (0.35 * 100.0 + 0.25 * 60.0) + 50.0 * 160.0)


def _two_by_two_levels():
    """A 2x2 machine's local model with each level free, by hand."""
    from OpenPinch.analysis.heat_pumps.local_model import LocalLevelsModel

    return LocalLevelsModel(
        condensing_temperatures=(160.0, 130.0),
        evaporating_temperatures=(95.0, 60.0),
        work_per_heat=(0.35, 0.25),
        d_condensing=(0.002, 0.001),
        d_evaporating=(-0.0015, -0.0005),
        draw_per_heat=((0.45, 0.5), (0.2, 0.25)),
        draw_d_condensing=((-0.0012, -0.0006), (-0.0008, -0.0004)),
        draw_d_evaporating=((0.001, 0.0003), (0.0005, 0.0002)),
    )


def test_each_level_moves_the_work_by_its_own_slope():
    # W12 row 12.7: each level is its own free stream, so moving the upper
    # condenser 5 K moves the work by that level's slope alone.
    import pyomo.environ as pyo

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        heat_pump_block,
    )
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        FreeStream,
    )

    levels = _two_by_two_levels()
    block = HeatPumpBlock(
        condenser=("Plant.HP_H1", "Plant.HP_H2"),
        evaporator=("Plant.HP_C1", "Plant.HP_C2"),
        model=levels,
        electricity_price=100.0,
        capital_price=50.0,
    )
    keys = ("Plant.HP_H1", "Plant.HP_H2", "Plant.HP_C1", "Plant.HP_C2")
    model = _model(
        _two_by_two_case(),
        free_streams={key: FreeStream(shift=10.0, scale=(0.5, 1.5)) for key in keys},
        heat_pumps=[block],
    )
    upper = model.solver_arrays.axis_maps["hot_process_streams"]["Plant.HP_H1"]
    model.T_h_by_period[0][upper][0].value = model.T_h_in_period[0][upper] + 5.0

    work = pyo.value(heat_pump_block.work(model, block, 0))

    assert work == pytest.approx(
        levels.work((165.0, 130.0), (95.0, 60.0), (100.0, 60.0))
    )


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_each_evaporator_level_takes_its_modelled_draw():
    # W12 row 12.7: the cycle sets each evaporator's draw, so each
    # evaporator stream's duty is its modelled draw at the solved levels;
    # the condensers' heat is then the work plus the draws.
    import pyomo.environ as pyo

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        free_streams,
    )
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        FreeStream,
    )

    levels = _two_by_two_levels()
    block = HeatPumpBlock(
        condenser=("Plant.HP_H1", "Plant.HP_H2"),
        evaporator=("Plant.HP_C1", "Plant.HP_C2"),
        model=levels,
        electricity_price=100.0,
        capital_price=50.0,
    )
    keys = ("Plant.HP_H1", "Plant.HP_H2", "Plant.HP_C1", "Plant.HP_C2")
    # Every level shifts and scales, each on its own: the network chooses
    # each condenser level's duty and the cycle the evaporators'.
    model = _model(
        _two_by_two_case(),
        free_streams={key: FreeStream(shift=5.0, scale=(0.5, 1.5)) for key in keys},
        heat_pumps=[block],
    )

    model.optimise(False)

    assert model.mSuccess == 1
    maps = model.solver_arrays.axis_maps
    hot = [maps["hot_process_streams"][k] for k in ("Plant.HP_H1", "Plant.HP_H2")]
    cold = [maps["cold_process_streams"][k] for k in ("Plant.HP_C1", "Plant.HP_C2")]

    def moved(side, index, start):
        return start + pyo.value(free_streams.shift(model, side, 0, index))

    drawn = [pyo.value(free_streams.duty(model, "cold", 0, j)) for j in cold]
    assert drawn == pytest.approx(
        list(
            levels.draws(
                tuple(
                    moved("hot", i, t)
                    for i, t in zip(hot, levels.condensing_temperatures)
                ),
                tuple(
                    moved("cold", j, t)
                    for j, t in zip(cold, levels.evaporating_temperatures)
                ),
                tuple(pyo.value(free_streams.duty(model, "hot", 0, i)) for i in hot),
            )
        ),
        rel=1e-6,
    )


def _two_kink_case() -> PinchProblem:
    """A heating profile with two kinks, 200 kW from 100 to 130 degC and
    100 kW from 170 to 180 degC, and a 2x1 machine's streams: condensers
    at 160 and 150 degC (100 and 200 kW), its evaporator at 80 degC on a
    hot stream from 110 to 60 degC. Steam at 200 $/MWh."""

    def degc(value):
        return {"value": value, "unit": "degC"}

    def stream(name, supply, target, duty, mark=None):
        record = {
            "zone": "Plant",
            "name": name,
            "t_supply": degc(supply),
            "t_target": degc(target),
            "heat_flow": {"value": duty, "unit": "kW"},
            "dt_cont": {"value": 1.0, "unit": "delta_degC"},
        }
        if mark is not None:
            role, level = mark
            record["heat_pump"] = {"machine": "HP", "role": role, "level": level}
        return record

    def utility(name, kind, supply, target, price):
        return {
            "name": name,
            "type": kind,
            "t_supply": degc(supply),
            "t_target": degc(target),
            "dt_cont": {"value": 1.0, "unit": "degC"},
            "price": {"value": price, "unit": "$/MWh"},
            "htc": {"value": 1.0, "unit": "kW/m^2/degC"},
        }

    return PinchProblem(
        {
            "streams": [
                stream("C1", 100.0, 130.0, 200.0),
                stream("C2", 170.0, 180.0, 100.0),
                stream("H1", 110.0, 60.0, 400.0),
                stream("HP_H1", 160.01, 160.0, 100.0, ("condenser", 0)),
                stream("HP_H2", 150.01, 150.0, 200.0, ("condenser", 1)),
                stream("HP_C1", 79.99, 80.0, 220.0, ("evaporator", 0)),
            ],
            "utilities": [
                utility("HU", "Hot", 260.0, 259.9, 200.0),
                utility("CU", "Cold", 10.0, 10.1, 10.0),
            ],
        },
        project_name="two kinks",
    )


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_a_two_by_one_machine_moves_its_condensers_apart_on_two_kinks():
    # W12 row 12.7, deferred to W12b: freed, each condenser level moves on
    # its own. The upper one rises to serve the 170 to 180 degC kink in
    # place of steam; the lower one need not rise as far, so the 10 K gap
    # between them widens (tied, they would move together). The stage
    # between them, under the 20 K minimum lift, may not close.
    import pyomo.environ as pyo

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        free_streams,
    )
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        FreeStream,
    )
    from OpenPinch.contracts.hpr_design_point import (
        HeatPumpDesignLevel,
        HeatPumpDesignPoint,
    )

    point = HeatPumpDesignPoint(
        cycle="Cascade Carnot cycles",
        condensers=(
            HeatPumpDesignLevel(temperature=160.0, duty=100.0),
            HeatPumpDesignLevel(temperature=150.0, duty=200.0),
        ),
        evaporators=(HeatPumpDesignLevel(temperature=80.0, duty=300.0),),
    )
    block = HeatPumpBlock(
        condenser=("Plant.HP_H1", "Plant.HP_H2"),
        evaporator="Plant.HP_C1",
        model=local_levels_model(point),
        electricity_price=100.0,
        capital_price=0.0,
        stage_slack=(0.0, 50.0),
    )
    model = _model(
        _two_kink_case(),
        free_streams={
            "Plant.HP_H1": FreeStream(shift=40.0),
            "Plant.HP_H2": FreeStream(shift=40.0),
            "Plant.HP_C1": FreeStream(scale=(0.3, 2.0)),
        },
        heat_pumps=[block],
    )

    model.optimise(False)

    assert model.mSuccess == 1
    hot = model.solver_arrays.axis_maps["hot_process_streams"]
    upper, lower = (
        pyo.value(free_streams.shift(model, "hot", 0, hot[key]))
        for key in ("Plant.HP_H1", "Plant.HP_H2")
    )
    # Measured 2026-12-20 on macOS: +40 K and +22 K. Asserted loosely, as a
    # local solve on CI's Linux may end elsewhere.
    assert upper > 20.0
    assert upper - lower > 5.0


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_a_two_by_one_vapour_compression_cascade_moves_its_condensers_apart():
    # R11: a water cascade's levels model, each level free, its stage
    # between the condensers following them (a 0 K link, one fluid). The
    # upper condenser rises to serve the 170 to 180 degC kink, the lower one
    # less far. Water evaporates at 80 degC under 0.5 bar, so the suction
    # floor is lowered to 0.4 bar for this machine.
    import pyomo.environ as pyo

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        free_streams,
    )
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        FreeStream,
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
        evaporators=(HeatPumpDesignLevel(temperature=80.0, duty=300.0),),
        state={
            "refrigerants": ["water", "water"],
            "subcooling": [0.0, 0.0],
            "ihx_gas_rise": [0.0, 0.0],
            "superheat": [0.0],
        },
        options={"HPR_SCREEN_MIN_SUCTION_PRESSURE": 0.4},
    )
    block = HeatPumpBlock(
        condenser=("Plant.HP_H1", "Plant.HP_H2"),
        evaporator="Plant.HP_C1",
        model=local_levels_model(point),
        electricity_price=100.0,
        capital_price=0.0,
        stage_slack=(0.0, 50.0),
    )
    model = _model(
        _two_kink_case(),
        free_streams={
            "Plant.HP_H1": FreeStream(shift=40.0),
            "Plant.HP_H2": FreeStream(shift=40.0),
            "Plant.HP_C1": FreeStream(scale=(0.3, 2.0)),
        },
        heat_pumps=[block],
    )

    model.optimise(False)

    assert model.mSuccess == 1
    hot = model.solver_arrays.axis_maps["hot_process_streams"]
    upper, lower = (
        pyo.value(free_streams.shift(model, "hot", 0, hot[key]))
        for key in ("Plant.HP_H1", "Plant.HP_H2")
    )
    # Measured 2026-12-22 on macOS: +40 K and +22 K. Asserted loosely, as a
    # local solve on CI's Linux may end elsewhere.
    assert upper > 20.0
    assert upper - lower > 5.0
