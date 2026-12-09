"""A heat pump block in the stage-wise model.

The free heat pump in evolution (row 10.10, the 2026-11-25 plan's row 6.4)
links one machine's condenser and evaporator streams in the network model:
the condenser's heat is the evaporator's plus the work, the work comes from
the machine's local model, and its electricity and compressor capital are
in the total-cost goals, as a design records them after the fact today.
"""

from __future__ import annotations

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
from OpenPinch.analysis.heat_pumps.local_model import local_model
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
        model=local_model(design_point(target)),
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
            block.model.condensing_temperature + 5.0,
            block.model.evaporating_temperature,
            model.Qtot_sh_period[0][condenser],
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
