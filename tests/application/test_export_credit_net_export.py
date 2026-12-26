"""A negative price on a ``Both`` steam main pays only the net export.

Review 2026-12-16 finding 23 (row R5.2). The user's answer (2026-12-21):
export earns money, import costs money. Each scope nets the main's level:
the steam it raises beyond what it uses earns the credit (its price and
negative factor), the steam it uses beyond what it raises costs the
credit's size, and steam used up to what it raises costs nothing. Before,
every kW drawn from the main earned the credit too, so a zone that only
imports LPS had a negative heating cost.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from OpenPinch import PinchProblem
from OpenPinch.domain.emission_accounting import accounted_emission_factor

_CASES = Path(__file__).parents[2] / "OpenPinch" / "tutorials" / "sample_cases"
_PRICE, _FACTOR, _CARBON = -20.0, -0.2, 50.0


def _zonal_site_with_an_lps_credit():
    source = json.loads((_CASES / "zonal_site.json").read_text())
    for utility in source["utilities"]:
        if utility["name"] == "LPS":
            utility["price"] = {"value": _PRICE, "unit": "$/MWh"}
            utility["emission_factor"] = _FACTOR
    source["options"] = {"COSTING_CARBON_PRICE": _CARBON}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = PinchProblem(source)
        problem.target.all_heat_integration()
    return problem


def _lps(target):
    """The LPS a target uses and raises (kW), and what LPS costs it ($/h,
    carbon in)."""
    used = sum(
        float(u.heat_flow.value) for u in target.hot_utilities if u.name == "LPS"
    )
    raised = sum(
        float(u.heat_flow.value) for u in target.cold_utilities if u.name == "LPS"
    )
    # Each stream's price on its duty plus its carbon, as targeting charges.
    cost = sum(
        float(u.utility_cost.value)
        + _CARBON * accounted_emission_factor(u, 0) * float(u.heat_flow.value) / 1e3
        for collection in (target.hot_utilities, target.cold_utilities)
        for u in collection
        if u.name == "LPS"
    )
    return used, raised, cost


def _zones(zone):
    yield zone
    for child in zone.subzones.values():
        yield from _zones(child)


def test_lps_costs_its_net_import_and_earns_on_its_net_export_in_every_target():
    problem = _zonal_site_with_an_lps_credit()
    effective = abs(_PRICE) + _CARBON * abs(_FACTOR)  # 30 $/MWh

    checked = 0
    for zone in _zones(problem.master_zone):
        for target in zone.targets.values():
            used, raised, cost = _lps(target)
            if used + raised < 1e-9:
                continue
            checked += 1
            # Route one: each LPS stream's cost. Route two: the scope's net
            # LPS, import less export, at the credit's size.
            assert cost == pytest.approx(
                effective * (used - raised) / 1000.0, abs=1e-9
            ), target.name
    assert checked
