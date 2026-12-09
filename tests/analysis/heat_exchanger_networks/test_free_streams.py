"""Free streams in the stage-wise model.

The free heat pump in evolution (row 10.10, the 2026-11-25 plan's row 6.3)
lets a heat pump's stream move inside a box: its temperatures shift and its
duty scales by model variables. The model's bounds, big-M values and
feasibility flags are taken over the box, so a box of zero width is the
model of today.
"""

from __future__ import annotations

import numpy as np
import pytest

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


def _moved_case(shift: float = 0.0, scale: float = 1.0) -> dict:
    """The half-load case with its condenser moved by ``shift`` K and its
    duty times ``scale``."""
    source = _half_load_case()
    (condenser,) = [s for s in source["streams"] if s["name"] == "HP_H1"]
    for end in ("t_supply", "t_target"):
        condenser[end]["value"] += shift
    condenser["heat_flow"]["value"] *= scale
    return source


def _model(free_streams=None, source=None) -> StageWiseModel:
    return StageWiseModel(
        name="free",
        framework="ESM",
        solver="ipopt-pyomo",
        solver_arrays=problem_to_solver_arrays(
            PinchProblem(source=source or _half_load_case(), project_name="half"),
            D_TMIN,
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


def test_duty_bounds_big_m_and_feasibility_flags_hold_over_the_box():
    # Each is the larger of today's values with the condenser at either
    # corner of its box: 5 K colder at half its duty, or 5 K hotter at one
    # and a half times it.
    corners = [
        _model(source=_moved_case(-5.0, 0.5)),
        _model(source=_moved_case(5.0, 1.5)),
    ]

    boxed = _model({CONDENSER: FreeStream(shift=5.0, scale=(0.5, 1.5))})

    largest = np.maximum(*(np.asarray(m.Q_max_period) for m in corners))
    assert np.asarray(boxed.Q_max_period) == pytest.approx(largest)
    largest = np.maximum(*(np.asarray(m.M_ij_period) for m in corners))
    assert np.asarray(boxed.M_ij_period) == pytest.approx(largest)
    assert (
        boxed.z_feasible
        == np.maximum(*(np.asarray(m.z_feasible) for m in corners)).tolist()
    )
