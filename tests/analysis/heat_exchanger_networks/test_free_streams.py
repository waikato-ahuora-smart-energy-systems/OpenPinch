"""Free streams in the stage-wise model.

The free heat pump in evolution (row 10.10, the 2026-11-25 plan's row 6.3)
lets a heat pump's stream move inside a box: its temperatures shift and its
duty scales by model variables. The model's bounds, big-M values and
feasibility flags are taken over the box, so a box of zero width is the
model of today.
"""

from __future__ import annotations

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.models.stagewise import (
    FreeStream,
    StageWiseModel,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from tests.analysis.heat_exchanger_networks.test_heat_pump_case_pinch_split import (
    _half_load_case,
)

D_TMIN = 7.5
CONDENSER = "Plant.HP_H1"


def _model(free_streams=None) -> StageWiseModel:
    return StageWiseModel(
        name="free",
        framework="ESM",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(
            PinchProblem(source=_half_load_case(), project_name="half"), D_TMIN
        ),
        stages=2,
        dTmin=D_TMIN,
        z_restriction=None,
        min_dqda=0.0,
        minimisation_goal="total cost",
        non_isothermal_model=True,
        integers=False,
        tol=1e-6,
        **({} if free_streams is None else {"free_streams": free_streams}),
    )


def _nl(model: StageWiseModel, path) -> bytes:
    model.m.model.write(str(path), format="nl")
    return path.read_bytes()


def test_a_box_of_zero_width_builds_the_model_of_today(tmp_path):
    today = _nl(_model(), tmp_path / "today.nl")

    boxed = _nl(_model({CONDENSER: FreeStream()}), tmp_path / "boxed.nl")

    assert boxed == today
