"""An ORC target retargets its residual utilities in the case's order."""

from __future__ import annotations

from OpenPinch import PinchProblem
from OpenPinch.analysis.orc import service as orc_service


def test_an_orc_target_retargets_its_utilities_in_the_cases_order(monkeypatch):
    # Codex review of #818: the ORC residual retargeted by price whatever
    # DIRECT_UTILITY_ORDER said, so an ORC that takes only below-pinch
    # surplus could move the heating split of a case targeted by
    # temperature.
    from tests.application.test_carnot_orc_target import _problem

    seen = []
    original = orc_service.target_utilities_for_load_profiles

    def spy(**kwargs):
        seen.append(kwargs.get("by_price", True))
        return original(**kwargs)

    monkeypatch.setattr(orc_service, "target_utilities_for_load_profiles", spy)
    source = _problem().to_problem_json()
    source["options"] = {"DIRECT_UTILITY_ORDER": "temperature"}

    PinchProblem(source, project_name="Site").target.carnot_orc(
        stages=2, maximum_iterations=50
    )

    assert seen
    assert not any(seen)
