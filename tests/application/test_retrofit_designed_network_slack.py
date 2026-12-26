"""A network a design returned retrofits at the default area tolerance.

Review finding 3 (G-HENR-1, 2026-12-16): a designed network records its
design rule, so its retrofit defaults to ``area_tolerance=0``. The
retrofit goal capped each existing unit at exactly its installed area,
where the rating goal widens it by a 1e-6 slack because Ipopt can find a
unit run at exactly its area infeasible; the retrofit then raised "does
not meet its targets at its installed areas". The fixture is the rank-1
network (ESM, multiplier 0.75) of the packaged Yee and Grossmann case's
default design, saved as its JSON.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import OpenPinch
from OpenPinch import PinchProblem
from tests.analysis.heat_exchanger_networks.heat_pump_levels_case import (
    solvers_available,
)
from tests.support.paths import FIXTURES_ROOT

CASE = (
    Path(OpenPinch.__file__).parent
    / "tutorials"
    / "sample_cases"
    / "Four-stream-Yee-and-Grossmann-1990-1.json"
)
NETWORK = (
    FIXTURES_ROOT / "retrofit" / "Four-stream-Yee-and-Grossmann-designed-rank-1.json"
)


@pytest.mark.solver
@pytest.mark.skipif(not solvers_available(), reason="needs Ipopt and Pyomo")
def test_a_designed_network_retrofits_at_the_default_tolerance():
    network = json.loads(NETWORK.read_text(encoding="utf-8"))
    problem = PinchProblem(str(CASE))

    result = problem.design.retrofit(network, max_modifications=0)

    # The slack widens each unit by 1e-6, so the base rates at most that
    # share below the design (74,736.157 against 74,736.167 $/y).
    assert result.frontier[0].utility_cost == pytest.approx(
        network["utility_cost"], rel=1e-5
    )
