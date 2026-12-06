"""Heat pump helpers that had two identical copies have one definition."""

from OpenPinch.analysis.heat_pumps import service
from OpenPinch.analysis.heat_pumps._multiperiod import preparation
from OpenPinch.analysis.heat_pumps._process_mvr import values
from OpenPinch.analysis.heat_pumps.common import units
from OpenPinch.analysis.heat_pumps.direct_mvr import units as direct_mvr_units


def test_shared_heat_pump_helpers_have_one_definition():
    one = units.enthalpy_delta_to_j_per_kg
    assert values.enthalpy_delta_to_j_per_kg is one
    assert direct_mvr_units.enthalpy_delta_to_j_per_kg is one
    assert service.hpr_search_budget is preparation.hpr_search_budget
    assert preparation.hpr_search_budget({}).maximum_iterations == 300
    assert one(2.0, 1.0, "kJ/kg") == 1000.0
