"""Where a kink search places a machine's levels: on the profiles' kinks."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from CoolProp.CoolProp import PropsSI

from OpenPinch.analysis.heat_pumps.kink_search.levels import (
    machine_limit_levels,
    profile_levels,
)


def test_a_fluid_has_a_level_at_each_pressure_limit():
    args = SimpleNamespace(
        refrigerant_candidates=["Ammonia"],
        refrigerant_ls=["Ammonia"],
        max_discharge_pressure=60e5,
        max_discharge_pressure_co2=140e5,
        min_suction_pressure=1e5,
        dt_cascade_hx=5.0,
    )
    hottest = PropsSI("T", "P", 60e5, "Q", 0, "Ammonia") - 273.15
    coldest = PropsSI("T", "P", 1e5, "Q", 1, "Ammonia") - 273.15

    # Just inside each limit, and where the stage above then evaporates.
    assert machine_limit_levels(args) == pytest.approx(
        [coldest + 0.05, hottest - 5.05, hottest - 0.05], abs=1e-3
    )


def test_a_level_lies_exactly_on_its_kink():
    # Rounded to 0.001 K, an evaporator 0.00003 K too warm left 0.009 kW of
    # chocolate_factory's cooling unserved, and its design was refused.
    T = np.array([30.0, 18.00496])
    H = np.array([0.0, -500.0])

    assert min(profile_levels(T, H, side="source", count=8)) == 18.00496


def test_a_sink_is_served_from_the_hot_end_of_each_step():
    # Two steps of 400 and 600 kW, at 60 to 61 and 120 to 121 degC, and
    # 0.5 kW between them.
    T = np.array([121.0, 120.0, 61.0, 60.0])
    H = np.array([1000.5, 400.5, 400.0, 0.0])

    assert profile_levels(T, H, side="sink", count=8) == [61.0, 121.0]
