"""An evolution solve stops at a time limit unless the user sets one.

Pinch design and the thermal derivative get default limits; evolution relied
on Ipopt's own time cap, so another evolution solver ran without one
(review finding 42). Every
evolution solve on a solver with a time-limit option now takes
``backend.EVOLUTION_TIME_LIMIT`` seconds, Ipopt's cap, unless the user gives
one.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.solver import backend
from tests.analysis.heat_exchanger_networks.test_tdm_time_limit import _built_options


@pytest.mark.parametrize(
    ("solver", "option"), [("mindtpy", "time_limit"), ("couenne", "time_limit")]
)
def test_an_evolution_solve_has_a_default_time_limit(solver, option):
    assert _built_options("ESM", solver) == {option: backend.EVOLUTION_TIME_LIMIT}
    # Ipopt's cap is CPU time since row 10.4 (it was wall time).
    assert backend.EVOLUTION_TIME_LIMIT == pytest.approx(
        backend.DEFAULT_IPOPT_PYOMO_OPTIONS["max_cpu_time"]
    )


def test_ipopts_default_cap_is_cpu_time_not_wall_time():
    # Review finding 10 (row 10.4): under load an eight-process site's
    # evolution solves passed the 120 s wall-clock cap (121.8 and 123.1 s
    # where they take 68 s alone) and ended unconverged, so the design
    # depended on what else the machine ran. CPU time does not stretch with
    # load: under the same load every solve finished, at the quiet result.
    options = backend.DEFAULT_IPOPT_PYOMO_OPTIONS

    assert options["max_cpu_time"] == pytest.approx(backend.EVOLUTION_TIME_LIMIT)
    assert "max_wall_time" not in options


@pytest.mark.parametrize(
    ("given", "kept"),
    [
        ({"max_wall_time": 600.0}, {"max_wall_time": 600.0}),
        ({"max_cpu_time": 600.0}, {"max_cpu_time": 600.0}),
        (
            {"max_wall_time": 600.0, "max_cpu_time": 300.0},
            {"max_wall_time": 600.0, "max_cpu_time": 300.0},
        ),
    ],
)
def test_a_time_limit_you_set_replaces_the_default_cap(given, kept):
    # A wall-clock limit of 600 s given to extend a solve kept the default
    # 120 s CPU cap beside it, which could stop the solve first (Codex
    # review of #709); the default cap applies only when no Ipopt time
    # limit is given.
    merged = backend._merge_solver_options(backend.DEFAULT_IPOPT_PYOMO_OPTIONS, given)

    limits = {k: v for k, v in merged.items() if k in ("max_wall_time", "max_cpu_time")}
    assert limits == kept
