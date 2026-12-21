"""``calc_utility_cost`` is the utility cost targeting reports, carbon in.

Review 2026-12-16 Low G-ECON-6 (row R5.6): the public method summed the
utilities' costs without their carbon and wrote that back over the
target's ``utility_cost`` (10.8 to 8.1 $/h on zonal_site Chemical Plant O2).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from OpenPinch import PinchProblem

_CASES = Path(__file__).parents[2] / "OpenPinch" / "tutorials" / "sample_cases"


def _chemical_o2():
    source = json.loads((_CASES / "zonal_site.json").read_text())
    for n, utility in enumerate(source["utilities"]):
        utility["price"] = {"value": 10.0 + 7.0 * n, "unit": "$/MWh"}
        utility["emission_factor"] = 0.05 * (n + 1)
    source["options"] = {"COSTING_CARBON_PRICE": 50.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = PinchProblem(source)
        problem.target.all_heat_integration()
    return problem.master_zone.subzones["Chemical Plant[S]"].subzones["O2"]


def test_a_targets_calc_utility_cost_is_its_reported_utility_cost():
    target = _chemical_o2().targets["Direct Integration"]
    reported = target.utility_cost

    assert target.calc_utility_cost() == pytest.approx(reported, rel=1e-12)
    assert target.utility_cost == pytest.approx(reported, rel=1e-12)
