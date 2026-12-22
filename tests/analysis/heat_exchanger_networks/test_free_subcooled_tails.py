"""A free subcooled tail: a condenser's outlet free below its condensing.

R12 (subcooling free in the free heat pump's network): a vapour compression
condenser's subcooled liquid is the tail of its segmented stream past the
condensing segment. With its tail free the stream's outlet moves along the
tail's line, its heat capacity flowrate the cycle's, down to no lower than
its circuit's evaporating temperature plus the exchanger approach, and the
stream's duty follows: the network chooses the subcooling.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
    FreeStream,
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

KELVIN = 273.15
# V's tail: 1 kW/K of its 115 kW, its 139.99 degC outlet 21.99 K over its
# circuit's evaporating temperature, 118 degC (``FreeStream.tail``).
TAIL = (1.0 / 115.0, 139.99 - 118.0)


def _ipopt_available() -> bool:
    try:
        backend.require_solver_backend("ipopt-pyomo")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _degc(value: float) -> dict:
    return {"value": value, "unit": "degC"}


def _subcooled_condenser_problem(cooled: bool = False) -> PinchProblem:
    """A heat pump's condenser V, which no cold utility may cool: it
    desuperheats from 160 degC, condenses at 150 degC and is subcooled 10 K
    (1 kW/K), over C, 110 to 148 degC at 4 kW/K, which V cannot heat whole.
    ``cooled``: V a process stream, which cold utility may cool."""
    contribution = {"value": 1.0, "unit": "delta_degC"}
    role = {} if cooled else {"heat_pump": {"machine": "HP", "role": "condenser"}}
    return PinchProblem(
        source={
            "streams": [
                {
                    "zone": "Plant",
                    "name": "V",
                    "dt_cont": contribution,
                    "segments": [
                        {"t_supply": 160.0, "t_target": 150.0, "heat_flow": 5.0},
                        {"t_supply": 150.0, "t_target": 149.99, "heat_flow": 100.0},
                        {"t_supply": 149.99, "t_target": 139.99, "heat_flow": 10.0},
                    ],
                    **role,
                },
                {
                    "zone": "Plant",
                    "name": "C",
                    "t_supply": _degc(110.0),
                    "t_target": _degc(148.0),
                    "heat_flow": {"value": 152.0, "unit": "kW"},
                    "dt_cont": contribution,
                },
            ],
            "utilities": [
                {
                    "name": "HU",
                    "type": "Hot",
                    "t_supply": _degc(260.0),
                    "t_target": _degc(259.0),
                    "dt_cont": contribution,
                    "price": {"value": 50.0, "unit": "$/MWh"},
                    "heat_flow": None,
                },
                {
                    "name": "CU",
                    "type": "Cold",
                    "t_supply": _degc(20.0),
                    "t_target": _degc(25.0),
                    "dt_cont": contribution,
                    "price": {"value": 5.0, "unit": "$/MWh"},
                    "heat_flow": None,
                },
            ],
            "options": {"THERMAL_DT_CONT": 1.0},
        },
        project_name="subcooled-tail",
    )


def _model(free_streams, *, cooled: bool = False, **kwargs) -> StageWiseModel:
    return StageWiseModel(
        name="subcooled-tail",
        framework="ESM",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(
            _subcooled_condenser_problem(cooled), 2.0
        ),
        stages=1,
        dTmin=2.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="hot utility",
        non_isothermal_model=True,
        integers=False,
        tol=1e-6,
        free_streams=free_streams,
        **kwargs,
    )


def test_a_tail_a_cooler_may_meet_is_not_free():
    # A stream-end cooler holds the stream's target, which a free tail
    # leaves.
    with pytest.raises(ValueError, match="may meet a utility"):
        _model({"Plant.V": FreeStream(tail=TAIL)}, cooled=True)


def test_a_tails_solved_point_carries_its_heat_and_its_subcooling():
    # 5 K more subcooling: V gives 120 kW of its given 115, a scale of
    # 120 / 115 on the level's duty, and its subcooling moves 5 K.
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.free_streams import (
        solved_point,
    )

    model = _model({"Plant.V": FreeStream(tail=TAIL)})
    v = model.solver_arrays.axis_maps["hot_process_streams"]["Plant.V"]
    model.T_h_by_period[0][v][model.S].value = model.T_h_out_period[0][v] - 5.0
    model.Q_coordinate_h_by_period[0][v][model.S].value = 115.0 + 5.0

    ((shift, scale, subcooled),) = solved_point(model)["Plant.V"]

    assert shift == 0.0
    assert scale == pytest.approx(120.0 / 115.0, rel=1e-9)
    assert subcooled == pytest.approx(5.0, rel=1e-9)


def test_the_interior_cuts_read_a_tail_down_to_its_floor():
    # A match's branch may end anywhere on the tail, so the cuts read its
    # profile past the given outlet, to its floor.
    from OpenPinch.analysis.heat_exchanger_networks.models._base import (
        interior_approach,
    )

    model = _model({"Plant.V": FreeStream(tail=TAIL)})
    v = model.solver_arrays.axis_maps["hot_process_streams"]["Plant.V"]

    profile = interior_approach._solved_profile(model, "hot", v, 0)

    assert profile.temperatures_out[-1] == pytest.approx(120.0 + KELVIN)
    assert profile.total_duty == pytest.approx(115.0 + 19.99)


def test_a_tail_already_at_its_floor_runs_no_further():
    # A target may subcool a condenser to its circuit's evaporating
    # temperature (air_pinch's 3x2 ammonia condenser, 50 K, 2026-12-23):
    # its floor, the approach above that, sits over its given outlet, so
    # its tail adds nothing past it and the outlet stays its floor.
    from OpenPinch.analysis.heat_exchanger_networks.models._base import (
        interior_approach,
    )

    model = _model({"Plant.V": FreeStream(tail=(1.0 / 115.0, 1.0))})
    v = model.solver_arrays.axis_maps["hot_process_streams"]["Plant.V"]

    profile = interior_approach._solved_profile(model, "hot", v, 0)

    assert profile.temperatures_out[-1] == pytest.approx(139.99 + KELVIN)
    assert profile.total_duty == pytest.approx(115.0)


def test_a_tail_runs_no_further_than_its_reach():
    # The outer loop's step: a tail's outlet moves no further than its
    # reach from its given outlet in one solve, its floor 18 K below (the
    # levels model is measured over 10 K; air_pinch's 3x2 jumped 22.7 K,
    # 2026-12-23).
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        free_streams,
    )

    model = _model({"Plant.V": FreeStream(tail=TAIL, reach=1.0)})
    v = model.solver_arrays.axis_maps["hot_process_streams"]["Plant.V"]

    profile = free_streams.stream_profile(model, "hot", 0, v)

    assert profile.temperatures_out[-1] == pytest.approx(138.99 + KELVIN)
    assert profile.total_duty == pytest.approx(115.0 + 1.0)


def test_a_tail_comes_back_no_further_than_its_reach():
    # Its reach holds the other way too: the outlet rises no more than 1 K
    # towards its condensing end, 114 kW along V's profile (5 kW of
    # desuperheat, 100 kW condensing, 9 kW of subcooled liquid).
    model = _model({"Plant.V": FreeStream(tail=TAIL, reach=1.0)})
    v = model.solver_arrays.axis_maps["hot_process_streams"]["Plant.V"]

    assert model.Q_coordinate_h_by_period[0][v][model.S].lb == pytest.approx(114.0)


def test_a_tails_solve_starts_at_its_given_outlet():
    # The network starts where the stream is, not at its floor: the
    # outlet's heat coordinate starts at its given duty (a start at the
    # floor left Ipopt at a locally infeasible point on basic_pinch's 1x1
    # water machine, 2026-12-23).
    model = _model({"Plant.V": FreeStream(tail=TAIL)})
    v = model.solver_arrays.axis_maps["hot_process_streams"]["Plant.V"]

    assert model.Q_coordinate_h_by_period[0][v][model.S].value == pytest.approx(115.0)


def test_a_tails_heat_is_its_stages_alone():
    # A tail stream meets no cooler, so its duty is the heat its stages
    # take: a stream balance beside its stage balances repeats their sum.
    # Given both, Ipopt ended at a locally infeasible point on two of four
    # passes of basic_pinch's 1x1 water machine (2026-12-23); without it,
    # all four solved. The model drops that one balance.
    import pyomo.environ as pyo

    def equations(model) -> int:
        return len(
            list(model.m.model.component_data_objects(pyo.Constraint, active=True))
        )

    assert equations(_model({"Plant.V": FreeStream(tail=TAIL)})) == (
        equations(_model({})) - 1
    )


def _block(levels=None):
    """V's machine, C standing in for its evaporator: only expressions and
    bounds are read."""
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.heat_pump_block import (
        HeatPumpBlock,
    )
    from OpenPinch.analysis.heat_pumps.local_model import LocalLevelsModel

    return HeatPumpBlock(
        condenser="Plant.V",
        evaporator="Plant.C",
        model=levels
        or LocalLevelsModel(
            condensing_temperatures=(150.0,),
            evaporating_temperatures=(118.0,),
            work_per_heat=(0.25,),
            d_condensing=(0.0,),
            d_evaporating=(0.0,),
            draw_per_heat=((0.75,),),
            draw_d_condensing=((0.0,),),
            draw_d_evaporating=((0.0,),),
        ),
        electricity_price=100.0,
        capital_price=10.0,
    )


def test_a_machines_capacity_holds_its_tail_within_its_scale():
    # V may grow 50 % and subcool down to 120 degC, 19.99 kW more. Its
    # scale's upper bound caps the whole condenser, tail included: it holds
    # the full load and the capital budget (Codex review of #827; was
    # (115 + 19.99) x 1.5, which let a tail take the machine past them).
    block = _block()
    model = _model(
        {"Plant.V": FreeStream(scale=(0.5, 1.5), tail=TAIL)},
        heat_pumps=[block],
    )

    assert model.heat_pump_capacity[block].ub == pytest.approx(115.0 * 1.5, rel=1e-9)


def test_a_fixed_size_machines_capacity_holds_its_tail():
    # HENS_HEAT_PUMP_SIZE_RANGE 0: V's scale is fixed, but its tail could
    # still add heat (Codex review of #827): the machine gets a capacity,
    # bounded at its given 115 kW, which covers the condenser's duty.
    block = _block()
    model = _model({"Plant.V": FreeStream(tail=TAIL)}, heat_pumps=[block])

    assert model.heat_pump_capacity[block].ub == pytest.approx(115.0, rel=1e-9)


def test_the_machines_work_follows_its_tails_subcooling():
    # 5 K more subcooling at V's outlet: the levels model's work at the
    # level's heat to there and its subcooling 5 K more. C stands in for
    # the evaporator: only the work's expression is read.
    import pyomo.environ as pyo

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        heat_pump_block,
    )
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.heat_pump_block import (
        HeatPumpBlock,
    )
    from OpenPinch.analysis.heat_pumps.local_model import LocalLevelsModel

    levels = LocalLevelsModel(
        condensing_temperatures=(150.0,),
        evaporating_temperatures=(118.0,),
        work_per_heat=(0.25,),
        d_condensing=(0.0,),
        d_evaporating=(0.0,),
        draw_per_heat=((0.75,),),
        draw_d_condensing=((0.0,),),
        draw_d_evaporating=((0.0,),),
        subcooling=(10.0,),
        d_subcooling=(-0.002,),
        subcooled_capacity=(1.0 / 115.0,),
        draw_d_subcooling=((0.002,),),
    )
    block = HeatPumpBlock(
        condenser="Plant.V",
        evaporator="Plant.C",
        model=levels,
        electricity_price=100.0,
        capital_price=0.0,
    )
    model = _model({"Plant.V": FreeStream(tail=TAIL)}, heat_pumps=[block])
    v = model.solver_arrays.axis_maps["hot_process_streams"]["Plant.V"]
    model.T_h_by_period[0][v][model.S].value = model.T_h_out_period[0][v] - 5.0
    model.Q_coordinate_h_by_period[0][v][model.S].value = 115.0 + 5.0

    work = pyo.value(heat_pump_block.work(model, block, 0))

    assert work == pytest.approx(
        levels.work((150.0,), (118.0,), (120.0,), subcooling=(15.0,)), rel=1e-9
    )


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_a_cold_stream_below_the_condenser_pulls_its_outlet_down():
    # C wants more heat than V gives, and takes it down to 110 degC: V's
    # tail, free, runs on at 1 kW/K to its floor, its circuit's evaporating
    # temperature (118 degC) plus the pair's 2 K, 20 K more subcooling.
    import pyomo.environ as pyo

    model = _model(
        {"Plant.V": FreeStream(tail=TAIL)},
    )

    model.optimise(False)

    # Ipopt stops inside its bounds: 0.01 K (0.01 kW) is its interior.
    v = model.solver_arrays.axis_maps["hot_process_streams"]["Plant.V"]
    outlet = pyo.value(model.T_h_by_period[0][v][model.S])
    assert outlet == pytest.approx(120.0 + KELVIN, abs=1e-2)
    heated = sum(pyo.value(duty) for duty in model.Q_h_by_period[0][0])
    assert heated == pytest.approx(152.0 - (105.0 + 29.99), abs=1e-2)
