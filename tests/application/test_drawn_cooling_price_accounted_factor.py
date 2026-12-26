"""The heat pump design's drawn cooling price is the price the target charges.

Review 2026-12-16 finding 24 (row R5.3): the drawn price took each cold
utility's repriced price but its own emission factor, where the target
accounts a repriced cold utility (steam raising priced as the cooling water
it leaves through) at the ambient sink's factor.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps.common.prices import drawn_price

_CASES = Path(__file__).parents[2] / "OpenPinch" / "tutorials" / "sample_cases"
_CARBON = 50.0


def _chemical_o2_direct_target():
    source = json.loads((_CASES / "zonal_site.json").read_text())
    for n, utility in enumerate(source["utilities"]):
        utility["price"] = {"value": 10.0 + 7.0 * n, "unit": "$/MWh"}
        utility["emission_factor"] = 0.05 * (n + 1)
    source["options"] = {"COSTING_CARBON_PRICE": _CARBON}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = PinchProblem(source)
        problem.target.all_heat_integration()
    zone = problem.master_zone.subzones["Chemical Plant[S]"].subzones["O2"]
    return zone.targets["Direct Integration"]


def test_the_drawn_cooling_price_is_the_cooling_the_target_charges():
    target = _chemical_o2_direct_target()
    cold = target.cold_utilities
    duty = sum(float(u.heat_flow.value) for u in cold)

    # O2 draws only cold utility, so its utility cost ($/h) per MWh of its
    # cooling is its cooling price: 60 $/MWh, the cooling water's 45 plus
    # 50 $/t at its 0.30 kg/kWh.
    assert not any(float(u.heat_flow.value) for u in target.hot_utilities)
    assert drawn_price(cold, carbon_price=_CARBON) == pytest.approx(
        target.utility_cost / duty * 1000.0, rel=1e-9
    )
