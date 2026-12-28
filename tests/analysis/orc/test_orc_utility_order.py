"""An ORC target retargets its residual utilities in the case's order."""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.orc import service as orc_service


def test_an_orc_target_retargets_its_utilities_in_the_cases_order(monkeypatch):
    # Codex review of #818: the ORC residual retargeted by price whatever
    # DIRECT_UTILITY_ORDER said, so an ORC that takes only below-pinch
    # surplus could move the heating split of a case targeted by
    # temperature.
    from OpenPinch.analysis.targeting.utilities import (
        retarget_residual_utilities as original,
    )
    from tests.application.test_carnot_orc_target import _problem

    seen = []

    def spy(**kwargs):
        seen.append(kwargs.get("by_price", True))
        return original(**kwargs)

    # The settlement heat pump targets use too, which closes the balance.
    monkeypatch.setattr(orc_service, "retarget_residual_utilities", spy, raising=False)
    source = _problem().to_problem_json()
    source["options"] = {"DIRECT_UTILITY_ORDER": "temperature"}

    PinchProblem(source, project_name="Site").target.carnot_orc(
        stages=2, maximum_iterations=50
    )

    assert seen
    assert not any(seen)


def test_an_orc_target_ranks_its_utilities_with_their_carbon():
    # Package review of 0.13.0 (V-09): the utilities an ORC leaves were
    # ranked on their price alone, though they are charged with their carbon.
    # HPS costs 130 $/MWh (30, and 1 kg/kWh at 100 $/t) and MPS 60, so MPS
    # keeps the heating, which an ORC on surplus below the pinch does not
    # touch.
    from tests.application.test_carnot_orc_target import _problem

    source = _problem().to_problem_json()
    source["streams"].append(
        {
            "zone": "Site",
            "name": "Hotter",
            "t_supply": 260.0,
            "t_target": 300.0,
            "heat_flow": 500.0,
        }
    )
    steam = {"type": "Hot", "t_supply": 350.0, "t_target": 349.9}
    source["utilities"] = [
        steam | {"name": "HPS", "price": 30.0, "emission_factor": 1.0},
        steam | {"name": "MPS", "price": 60.0, "t_supply": 330.0, "t_target": 329.9},
        {"name": "CU", "type": "Cold", "t_supply": 15.0, "t_target": 15.1},
    ]
    source["options"] = {"COSTING_CARBON_PRICE": 100.0}

    target = PinchProblem(source, project_name="Site").target.carnot_orc(
        stages=1, maximum_iterations=50
    )

    duties = {u.name: float(u.heat_flow[0]) for u in target.hot_utilities}
    assert duties["MPS"] == pytest.approx(500.0)
