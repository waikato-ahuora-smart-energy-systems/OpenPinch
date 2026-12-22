"""A free superheated tail: an evaporator's outlet free above its evaporating.

R12 step 4 (superheat free in the free heat pump's network), the mirror of
the subcooled tail: a vapour compression evaporator's superheated vapour is
the tail of its segmented stream past the evaporating segment. With its
tail free the stream's outlet moves along the tail's line, its heat
capacity flowrate the cycle's, up to no higher than its circuit's
condensing temperature less the exchanger approach and down to no lower
than its fluid's least superheat, and the stream's duty follows: the
network chooses the superheat.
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
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)

KELVIN = 273.15
# E's tail: 1 kW/K of its 110 kW, its 90.01 degC outlet 29.99 K under its
# circuit's condensing temperature, 120 degC (``FreeStream.tail``).
TAIL = (1.0 / 110.0, 120.0 - 90.01)


def _degc(value: float) -> dict:
    return {"value": value, "unit": "degC"}


def _superheated_evaporator_problem(
    heated: bool = False, superheated: bool = True
) -> PinchProblem:
    """A heat pump's evaporator E, which no hot utility may heat: it
    evaporates at 80 degC and is superheated 10 K (1 kW/K), under H, 125 to
    85 degC at 4 kW/K, which E cannot cool whole. ``heated``: E a process
    stream, which hot utility may heat. ``superheated`` False: E is not
    superheated, its one segment the evaporating one."""
    contribution = {"value": 1.0, "unit": "delta_degC"}
    role = {} if heated else {"heat_pump": {"machine": "HP", "role": "evaporator"}}
    segments = [{"t_supply": 80.0, "t_target": 80.01, "heat_flow": 100.0}]
    if superheated:
        segments.append({"t_supply": 80.01, "t_target": 90.01, "heat_flow": 10.0})
    evaporator = (
        {"segments": segments}
        if superheated
        else {
            "t_supply": _degc(80.0),
            "t_target": _degc(80.01),
            "heat_flow": {"value": 100.0, "unit": "kW"},
        }
    )
    return PinchProblem(
        source={
            "streams": [
                {
                    "zone": "Plant",
                    "name": "E",
                    "dt_cont": contribution,
                    **evaporator,
                    **role,
                },
                {
                    "zone": "Plant",
                    "name": "H",
                    "t_supply": _degc(125.0),
                    "t_target": _degc(85.0),
                    "heat_flow": {"value": 160.0, "unit": "kW"},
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
        project_name="superheated-tail",
    )


def _model(
    free_streams, *, heated: bool = False, superheated: bool = True, **kwargs
) -> StageWiseModel:
    return StageWiseModel(
        name="superheated-tail",
        framework="ESM",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(
            _superheated_evaporator_problem(heated, superheated), 2.0
        ),
        stages=1,
        dTmin=2.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="cold utility",
        non_isothermal_model=True,
        integers=False,
        tol=1e-6,
        free_streams=free_streams,
        **kwargs,
    )


def _ipopt_available() -> bool:
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend
    from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
        MissingSynthesisDependencyError,
        MissingSynthesisSolverError,
    )

    try:
        backend.require_solver_backend("ipopt-pyomo")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_a_hot_stream_above_the_evaporator_pulls_its_outlet_up():
    # H has more heat than E takes, and cold utility costs: E's tail, free,
    # runs on at 1 kW/K to its ceiling, its circuit's condensing temperature
    # (120 degC) less the pair's 2 K, 27.99 K more superheat.
    import pyomo.environ as pyo

    model = _model({"Plant.E": FreeStream(tail=TAIL)})

    model.optimise(False)

    # Ipopt stops inside its bounds: 0.01 K (0.01 kW) is its interior.
    e = model.solver_arrays.axis_maps["cold_process_streams"]["Plant.E"]
    outlet = pyo.value(model.T_c_by_period[0][e][0])
    assert outlet == pytest.approx(118.0 + KELVIN, abs=1e-2)
    cooled = sum(pyo.value(duty) for duty in model.Q_c_by_period[0][0])
    assert cooled == pytest.approx(160.0 - (110.0 + 27.99), abs=1e-2)


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_an_evaporator_with_no_superheat_takes_a_tail_too():
    # A cycle's evaporator at no superheat is its evaporating segment
    # alone, one segment: its free tail makes it piecewise in the free
    # solve, and H pulls its outlet up to its ceiling, 118 degC, as for
    # the superheated one (1 kW/K of its 100 kW).
    import pyomo.environ as pyo

    model = _model(
        {"Plant.E": FreeStream(tail=(1.0 / 100.0, 120.0 - 80.01))},
        superheated=False,
    )

    model.optimise(False)

    # Ipopt stops inside its bounds: 0.01 K (0.01 kW) is its interior.
    e = model.solver_arrays.axis_maps["cold_process_streams"]["Plant.E"]
    outlet = pyo.value(model.T_c_by_period[0][e][0])
    assert outlet == pytest.approx(118.0 + KELVIN, abs=1e-2)
    cooled = sum(pyo.value(duty) for duty in model.Q_c_by_period[0][0])
    assert cooled == pytest.approx(160.0 - (100.0 + 37.99), abs=1e-2)


def test_the_machines_work_follows_its_tails_superheat():
    # 5 K more superheat at E's outlet: the levels model's work at its
    # superheat 5 K more. H stands in for the condenser: only the work's
    # expression is read.
    import pyomo.environ as pyo

    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        heat_pump_block,
    )
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise.heat_pump_block import (
        HeatPumpBlock,
    )
    from OpenPinch.analysis.heat_pumps.local_model import LocalLevelsModel

    levels = LocalLevelsModel(
        condensing_temperatures=(130.0,),
        evaporating_temperatures=(80.0,),
        work_per_heat=(0.25,),
        d_condensing=(0.0,),
        d_evaporating=(0.0,),
        draw_per_heat=((0.75,),),
        draw_d_condensing=((0.0,),),
        draw_d_evaporating=((0.0,),),
        superheat=(10.0,),
        d_superheat=(0.003,),
        superheated_capacity=(1.0 / 110.0,),
        draw_d_superheat=((-0.001,),),
    )
    block = HeatPumpBlock(
        condenser="Plant.H",
        evaporator="Plant.E",
        model=levels,
        electricity_price=100.0,
        capital_price=0.0,
    )
    model = _model({"Plant.E": FreeStream(tail=TAIL)}, heat_pumps=[block])
    e = model.solver_arrays.axis_maps["cold_process_streams"]["Plant.E"]
    model.T_c_by_period[0][e][0].value = model.T_c_out_period[0][e] + 5.0
    model.Q_coordinate_c_by_period[0][e][0].value = 110.0 + 5.0

    work = pyo.value(heat_pump_block.work(model, block, 0))

    assert work == pytest.approx(
        levels.work((130.0,), (80.0,), (160.0,), superheat=(15.0,)), rel=1e-9
    )


def test_a_solved_tail_a_hair_past_its_end_is_read_to_it():
    # Ipopt may leave a tail's temperatures a hair past its end, inside
    # its tolerance (air_pinch's 3x2 cascade, 4.6e-6 K, 2026-12-23): the
    # profile a solved model's areas read runs on to them.
    from OpenPinch.analysis.heat_exchanger_networks.models._stagewise import (
        free_streams,
    )

    model = _model({"Plant.E": FreeStream(tail=TAIL)})
    e = model.solver_arrays.axis_maps["cold_process_streams"]["Plant.E"]
    end = free_streams.tail_end(model, "cold", 0, e)
    for k in range(model.S + 1):
        model.T_c_by_period[0][e][k].value = end + 1e-5

    profile = free_streams.profile(model, "cold", 0, e)

    assert profile.temperatures_out[-1] == pytest.approx(end + 1e-5, abs=1e-9)


def test_an_evaporators_tail_comes_back_no_further_than_its_reach():
    # The outer loop's step: E's outlet falls no more than 1 K towards its
    # evaporating end in one solve, 109 kW along its profile.
    model = _model({"Plant.E": FreeStream(tail=TAIL, reach=1.0)})
    e = model.solver_arrays.axis_maps["cold_process_streams"]["Plant.E"]

    assert model.Q_coordinate_c_by_period[0][e][0].lb == pytest.approx(109.0)


def test_a_tail_keeps_its_fluids_least_superheat():
    # A fluid whose least superheat is 5 K: E's outlet goes no colder than
    # 85.01 degC, 105 kW along its profile.
    model = _model({"Plant.E": FreeStream(tail=TAIL, least=5.0)})
    e = model.solver_arrays.axis_maps["cold_process_streams"]["Plant.E"]

    assert model.Q_coordinate_c_by_period[0][e][0].lb == pytest.approx(105.0)


def test_a_tail_a_heater_may_meet_is_not_free():
    # A stream-end heater holds the stream's target, which a free tail
    # leaves.
    with pytest.raises(ValueError, match="may meet a utility"):
        _model({"Plant.E": FreeStream(tail=TAIL)}, heated=True)
