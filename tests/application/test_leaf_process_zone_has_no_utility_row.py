"""The default traversal gives no Total Site target to a process zone with no
child zones (review finding 9): it has nothing to integrate through
utilities, and its row read 0 kW hot and 0 kW cold."""

from pathlib import Path

import OpenPinch
from OpenPinch import PinchProblem

CASES = Path(OpenPinch.__file__).parent / "tutorials" / "sample_cases"


def test_a_process_zone_with_no_child_zones_gets_no_utility_row():
    problem = PinchProblem(str(CASES / "Four-stream-Yee-and-Grossmann-1990-1.json"))

    problem.target.all_heat_integration()

    rows = problem.summary_frame()
    scopes = rows[rows["Integration Type"] == "Utility"]["Scope"].tolist()
    assert scopes == ["Site"]


def test_a_leaf_process_zone_gets_no_utility_row_without_traversal_either():
    # all_heat_integration(include_subzones=False) called the Total Site
    # service on the zone itself, and "Site/Process A" kept its Utility row
    # (raised by the review of #586; seen failing at 868fd027).
    problem = PinchProblem(str(CASES / "Four-stream-Yee-and-Grossmann-1990-1.json"))

    problem.target.all_heat_integration(zone="Process A", include_subzones=False)

    rows = problem.summary_frame()
    assert rows[rows["Integration Type"] == "Utility"]["Scope"].tolist() == []


def test_the_traversal_still_gives_a_leaf_process_zone_to_other_indirect_services():
    # Only Total Site heat integration has nothing to do on a leaf process
    # zone; a utility heat pump or refrigeration service is valid on a single
    # zone, so the traversal must still call it there (raised by the review
    # of #586).
    from OpenPinch.application._problem.targeting.dispatch import (
        run_targeting_for_zone_and_subzones,
    )

    problem = PinchProblem(str(CASES / "Four-stream-Yee-and-Grossmann-1990-1.json"))
    leaf = problem._build_execution_master_zone().subzones["Process A"]
    seen = []

    run_targeting_for_zone_and_subzones(
        leaf, indirect_service_func=lambda zone, args: seen.append(zone.name)
    )

    assert seen == ["Process A"]
