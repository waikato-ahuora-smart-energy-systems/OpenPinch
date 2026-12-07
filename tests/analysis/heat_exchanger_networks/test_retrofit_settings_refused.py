"""A retrofit search refuses a tolerance or cost it cannot use.

Review finding 76 (G-HENR-7): ``area_tolerance=float("nan")`` gave the base
case of unlimited area (15,202.0 kW of heating instead of 17,518.7) with no
error, and costs of -1e6 gave a capital of -3,501,217 and a payback of
-2.02 years. Each is refused before any solve.
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.retrofit.search import (
    RetrofitSettings,
    run_retrofit_search,
)
from tests.analysis.heat_exchanger_networks.test_retrofit_search import (
    _existing_network,
    _problem,
)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("area_tolerance", float("nan")),
        ("area_tolerance", -0.1),
        ("new_unit_cost", -1e6),
        ("area_addition_cost", -1e6),
        ("split_cost", -1e6),
        ("relocation_cost", float("inf")),
        ("utility_switch_cost", -1.0),
    ],
)
def test_a_search_given_an_unusable_setting_is_refused(setting, value):
    with pytest.raises(ValueError, match=setting):
        run_retrofit_search(
            _problem(), _existing_network(), RetrofitSettings(**{setting: value})
        )
