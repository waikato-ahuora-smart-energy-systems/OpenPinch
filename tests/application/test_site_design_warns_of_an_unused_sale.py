"""A site design says what buying steam to sell its heat would earn.

The site is served first (the user, 2026-12-27), so a design that puts heat
its mains could use on an outlet earns nothing for it. Where that outlet pays
more than steam costs, the total cost with all of it sold is given in a
warning, as the site's target gives its own.
"""

from __future__ import annotations

import re

import pytest

from tests.analysis.heat_exchanger_networks.test_heat_left_to_sell import _site
from tests.application import test_site_heat_exchanger_network as site

pytestmark = [
    pytest.mark.solver,
    pytest.mark.skipif(not site._solvers_available(), reason="needs highspy and ipopt"),
]


def test_a_site_design_warns_of_what_selling_its_heat_would_earn():
    # The joined process networks put 530 kW on district heating (A's hot
    # stream gives 20 to its cold one): 480 more than is left over, at 45
    # $/MWh over 8,300 h 179,280 $/y less than their 159,668.
    with pytest.warns(UserWarning, match="DH pays more than steam costs") as caught:
        view = _site().design.total_site_heat_exchanger_network(width=0, depth=0)

    (warning,) = [w for w in caught if "steam costs the site" in str(w.message)]
    found = re.findall(r"(-?[\d,]+) \$/y", str(warning.message))
    now, selling = (float(cost.replace(",", "")) for cost in found)
    assert warning.filename == __file__
    assert now == pytest.approx(view.selected_network.total_annual_cost, abs=1.0)
    assert selling == pytest.approx(159_668.0 - 179_280.0, rel=0.02)
