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


def _ipopt_available() -> bool:
    try:
        backend.require_solver_backend("ipopt-pyomo")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


def _degc(value: float) -> dict:
    return {"value": value, "unit": "degC"}


def _subcooled_condenser_problem() -> PinchProblem:
    """A heat pump's condenser V, which no cold utility may cool: it
    desuperheats from 160 degC, condenses at 150 degC and is subcooled 10 K
    (1 kW/K), over C, 110 to 148 degC at 4 kW/K, which V cannot heat whole."""
    contribution = {"value": 1.0, "unit": "delta_degC"}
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
                    "heat_pump": {"machine": "HP", "role": "condenser"},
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


def _model(free_streams) -> StageWiseModel:
    return StageWiseModel(
        name="subcooled-tail",
        framework="ESM",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(_subcooled_condenser_problem(), 2.0),
        stages=1,
        dTmin=2.0,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="hot utility",
        non_isothermal_model=True,
        integers=False,
        tol=1e-6,
        free_streams=free_streams,
    )


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs ipopt")
def test_a_cold_stream_below_the_condenser_pulls_its_outlet_down():
    # C wants more heat than V gives, and takes it down to 110 degC: V's
    # tail, free, runs on at 1 kW/K to its floor, its circuit's evaporating
    # temperature (118 degC) plus the pair's 2 K, 20 K more subcooling.
    import pyomo.environ as pyo

    model = _model(
        {"Plant.V": FreeStream(tail=(1.0, 118.0 + KELVIN))},
    )

    model.optimise(False)

    # Ipopt stops inside its bounds: 0.01 K (0.01 kW) is its interior.
    v = model.solver_arrays.axis_maps["hot_process_streams"]["Plant.V"]
    outlet = pyo.value(model.T_h_by_period[0][v][model.S])
    assert outlet == pytest.approx(120.0 + KELVIN, abs=1e-2)
    heated = sum(pyo.value(duty) for duty in model.Q_h_by_period[0][0])
    assert heated == pytest.approx(152.0 - (105.0 + 29.99), abs=1e-2)
