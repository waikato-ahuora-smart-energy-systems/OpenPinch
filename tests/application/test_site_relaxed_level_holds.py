"""A site design holds no process's utility levels by default.

Held at the duties each process's own pinch design targeted, the two
processes of this site import 1,914.2 kW of hot utility, though their Total
Site target is 914.2 kW: neither can take steam the other raises (review
finding 50). Relaxed, the site utility balance prices what each takes.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from tests.application import test_site_heat_exchanger_network as site
from tests.support.paths import FIXTURES_ROOT
from tests.support.search import GREEDY_EVOLUTION

pytestmark = [
    pytest.mark.synthesis,
    pytest.mark.solver,
    pytest.mark.skipif(not site._solvers_available(), reason="needs highspy and ipopt"),
]


def test_a_relaxed_site_imports_well_below_its_held_levels():
    problem = PinchProblem(
        str(FIXTURES_ROOT / "site" / "two_process_site.json"), project_name="S2_1p"
    )

    view = problem.design.total_site_heat_exchanger_network(
        width=0, depth=1, options=GREEDY_EVOLUTION
    )

    network = view.selected_network
    (imported,) = network.source_metadata["site_utility_balance"].hot_utility
    # 1,121.5 kW measured, as at depth 1's two branches, in a tenth of the
    # time (1,091.8 at the default width and depth); the
    # Total Site target is 914.2 kW and the held levels import 1,914.2. A
    # cost optimum trades some utility for area, so the bound is not the
    # target; it leaves room for solver differences between platforms.
    assert imported < 1300.0
    # The joined process networks, at their held levels, cost 1,542,783 $/y.
    assert network.total_annual_cost < 1_542_783.0
