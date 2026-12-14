"""The carbon price and the utilities' emission factors (decided 2026-12-14).

A utility's cost per kWh is its price plus the carbon price times its
emission factor. The carbon price and every factor default to 0, so results
do not change until a user sets them.
"""

from __future__ import annotations

from OpenPinch.domain.configuration import Configuration


def test_the_carbon_price_and_every_emission_factor_default_to_zero():
    costing = Configuration().costing

    assert (
        costing.carbon_price,
        costing.utility_emission_factor,
        costing.ele_emission_factor,
        costing.hpr_cooling_water_emission_factor,
        costing.hpr_refrigeration_emission_factor,
        costing.orc_cooling_emission_factor,
    ) == (0.0,) * 6
