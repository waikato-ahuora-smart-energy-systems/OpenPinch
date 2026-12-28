"""A sensible hot utility (a hot water loop) is heated by a turbine stage
that condenses hot enough to heat it to its supply temperature (review
finding 23). The stage sat at its return temperature plus twice its
contribution: the pulp mill's HTHW (80 to 70 degC) condensed at 74 degC."""

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.power.service import _preprocess_utilities


def test_a_sensible_hot_utility_is_a_stage_hot_enough_to_heat_it():
    hot_water = SimpleNamespace(
        supply_temperature=[80.0],
        target_temperature=[70.0],
        heat_flow=[1000.0],
        effective_delta_t_contribution=[2.0],
        segments=(),
    )
    target = SimpleNamespace(hot_utilities=[hot_water])

    stages = _preprocess_utilities(target, {"P_in": 40.0}, idx=0)

    assert stages["stage_temperatures"].tolist() == pytest.approx([84.0])
