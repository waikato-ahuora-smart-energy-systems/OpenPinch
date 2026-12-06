"""An evolution solve stops at a time limit unless the user sets one.

Pinch design and the thermal derivative get default limits; evolution relied
on Ipopt's own wall-time cap, so SCIP as the evolution solver ran without one
and did not finish the four-stream case in 400 s (review finding 42). Every
evolution solve on a solver with a time-limit option now takes
``backend.EVOLUTION_TIME_LIMIT`` seconds, Ipopt's cap, unless the user gives
one.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from tests.analysis.heat_exchanger_networks.test_tdm_time_limit import _built_options


@pytest.mark.parametrize(
    ("solver", "option"), [("scip", "limits/time"), ("couenne", "time_limit")]
)
def test_an_evolution_solve_has_a_default_time_limit(solver, option):
    assert _built_options("ESM", solver) == {option: backend.EVOLUTION_TIME_LIMIT}
    assert backend.EVOLUTION_TIME_LIMIT == pytest.approx(
        backend.DEFAULT_IPOPT_PYOMO_OPTIONS["max_wall_time"]
    )
