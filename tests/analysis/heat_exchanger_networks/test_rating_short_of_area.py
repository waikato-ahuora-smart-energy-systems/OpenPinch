"""A rating says which unit needs more area than it has (review finding V-39).

A cap on slices rests on Chen's mean, so away from its design point an
exchanger can need a little more on the exact mean than its installed area,
and reports what it needs. The rating said nothing.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks import duty_optimisation
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork


def _plant(area: float) -> HeatExchangerNetwork:
    network = HeatExchangerNetwork.from_structure(
        recovery=[("H1", "C1", 1)],
        heaters=["C1"],
        coolers=["H1"],
        hot_utility="ST",
        cold_utility="CW",
    )
    return network.model_copy(
        update={
            "exchangers": tuple(
                exchanger.model_copy(update={"area": area, "exchanger_id": f"E{n}"})
                if n == 0
                else exchanger
                for n, exchanger in enumerate(network.exchangers)
            )
        }
    )


def test_a_rating_names_a_unit_that_needs_more_than_its_installed_area():
    with pytest.warns(UserWarning, match=r"E0 needs 26\.10 m2 .* has 25\.99 m2"):
        duty_optimisation._warn_if_short_of_area(_plant(26.103), _plant(25.986), 0.0)
