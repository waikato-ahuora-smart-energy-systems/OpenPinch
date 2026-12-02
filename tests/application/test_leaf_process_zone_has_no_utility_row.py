"""The default traversal gives no Total Site target to a process zone with no
child zones (review finding 9): it has nothing to integrate through
utilities, and its row read 0 kW hot and 0 kW cold."""

from pathlib import Path

import pytest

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


@pytest.mark.parametrize("include_subzones", [False, True])
def test_a_utility_heat_pump_on_a_leaf_process_zone_still_has_its_base(
    include_subzones,
):
    # A utility heat pump builds on the zone's Total Site target. With the
    # Total Site service returning a leaf zone unchanged, it raised
    # KeyError: 'Indirect' (raised by the review of #586).
    problem = PinchProblem(str(CASES / "Four-stream-Yee-and-Grossmann-1990-1.json"))

    try:
        problem.target.carnot_heat_pump(
            zone="Process A",
            is_utility_heat_pump=True,
            include_subzones=include_subzones,
            maximum_evaluations=20,
            maximum_restarts=0,
        )
    except KeyError as error:
        raise AssertionError(f"no base Total Site target: {error}") from None


def test_a_leaf_unit_operation_gets_no_utility_row_without_traversal():
    # The leaf check knew only process zones, so a unit operation targeted
    # with include_subzones=False got a Utility row (raised by the review of
    # #586).
    def quantity(value, unit):
        return {"value": value, "unit": unit}

    def stream(zone, name, supply, target, heat_flow):
        return {
            "zone": zone,
            "name": name,
            "t_supply": quantity(supply, "degC"),
            "t_target": quantity(target, "degC"),
            "heat_flow": quantity(heat_flow, "kW"),
            "dt_cont": quantity(5.0, "delta_degC"),
            "htc": quantity(1.0, "kW/m^2/delta_degC"),
        }

    def utility(name, kind, supply, target, price):
        return {
            "name": name,
            "type": kind,
            "t_supply": quantity(supply, "degC"),
            "t_target": quantity(target, "degC"),
            "dt_cont": quantity(2.5, "delta_degC"),
            "price": quantity(price, "$/MWh"),
            "htc": quantity(1.0, "kW/m^2/delta_degC"),
            "heat_flow": None,
        }

    problem = PinchProblem(
        source={
            "streams": [
                stream("Site/A", "H1", 200.0, 60.0, 140.0),
                stream("Site/A", "C1", 50.0, 150.0, 100.0),
                stream("Site/A/U", "H2", 180.0, 90.0, 90.0),
                stream("Site/A/U", "C2", 40.0, 120.0, 60.0),
            ],
            "utilities": [
                utility("HPS", "Hot", 250.0, 249.9, 40.0),
                utility("CW", "Cold", 20.0, 25.0, 5.0),
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {
                        "name": "A",
                        "type": "Process Zone",
                        "children": [{"name": "U", "type": "Unit Operation"}],
                    }
                ],
            },
        }
    )

    problem.target.all_heat_integration(zone="Site/A/U", include_subzones=False)

    rows = problem.summary_frame()
    assert rows[rows["Integration Type"] == "Utility"]["Scope"].tolist() == []


def test_a_utility_refrigerator_on_a_leaf_process_zone_still_has_its_base():
    # As for a utility heat pump: it raised KeyError: 'Indirect'.
    problem = PinchProblem(str(CASES / "Four-stream-Yee-and-Grossmann-1990-1.json"))

    try:
        problem.target.carnot_refrigeration(
            zone="Process A",
            is_utility_refrigeration=True,
            maximum_evaluations=20,
            maximum_restarts=0,
        )
    except KeyError as error:
        raise AssertionError(f"no base Total Site target: {error}") from None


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
