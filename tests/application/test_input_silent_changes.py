"""Options changed when the problem is built say so (review finding 78).

THERMAL_DT_PHASE_CHANGE 0 became 0.01 and POWER_TURB_P_IN 300 became 200 with
no word; the input still said 0 and 300. The value is kept as changed (the
user chose warn, not reject) and a UserWarning names it.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem


def _payload(**options) -> dict:
    return {
        "streams": [
            {
                "zone": "Plant",
                "name": "H1",
                "t_supply": 150.0,
                "t_target": 60.0,
                "heat_flow": 100.0,
            },
            {
                "zone": "Plant",
                "name": "C1",
                "t_supply": 40.0,
                "t_target": 120.0,
                "heat_flow": 80.0,
            },
        ],
        "options": options,
    }


@pytest.mark.parametrize(
    ("options", "message", "read", "taken"),
    [
        (
            {"THERMAL_DT_PHASE_CHANGE": 0.0},
            r"THERMAL_DT_PHASE_CHANGE is 0; it is taken as 0\.01",
            lambda config: config.thermal.dt_phase_change,
            0.01,
        ),
        (
            {"POWER_TURBINE_WORK_ENABLED": True, "POWER_TURB_P_IN": 300.0},
            r"POWER_TURB_P_IN is 300; it is taken as 200",
            lambda config: config.power.turb_p_in,
            200.0,
        ),
    ],
)
def test_an_option_changed_on_build_warns_what_it_became(options, message, read, taken):
    with pytest.warns(UserWarning, match=message):
        problem = PinchProblem(_payload(**options))

    assert read(problem.master_zone.config) == pytest.approx(taken)


@pytest.mark.parametrize("name", [None, "", "   ", 7])
def test_a_project_name_that_is_not_a_name_is_refused(name):
    # None gave "No validated data load"; "" built and failed at targeting
    # with "scope or zone_name is required" (G-APP-9).
    with pytest.raises(ValueError, match="project_name must be a non-empty"):
        PinchProblem(_payload(), project_name=name)


def test_a_renamed_root_takes_the_name_a_rebuild_gives_it():
    # The setter wrote "Plant v1.2" onto the root, and the next rebuild
    # made it "Plant v1-2": result scopes changed under the user (G-APP-10).
    problem = PinchProblem(_payload())

    with pytest.warns(UserWarning, match="dots become dashes"):
        problem.project_name = "Plant v1.2"

    assert problem.master_zone.name == "Plant v1-2"
    problem.update_options({"THERMAL_DT_CONT": 5.0})
    assert problem.master_zone.name == "Plant v1-2"


@pytest.mark.parametrize("kind", ["", "Neutral"])
def test_a_utility_of_no_side_is_refused(kind):
    # Steam typed "" was accepted, reported valid and ignored: results used
    # the default HU at 100 $/MWh instead of Steam at 30 (G-APP-12).
    payload = _payload() | {
        "utilities": [
            {"name": "Steam", "type": kind, "t_supply": 180.0, "price": 30.0}
        ]
    }

    with pytest.raises(ValueError, match="'Hot', 'Cold' or 'Both'"):
        PinchProblem(payload)


@pytest.mark.parametrize("t_supply", [True, {"value": True, "unit": "degC"}])
def test_a_boolean_is_not_a_number(t_supply):
    # t_supply true read as 1.0 and turned H1 into a cold stream (G-APP-13).
    payload = _payload()
    payload["streams"][0]["t_supply"] = t_supply

    with pytest.raises(ValueError, match="boolean"):
        PinchProblem(payload)


def test_the_weighted_average_period_id_is_reserved():
    # A period of that id gave two summary rows with one Period ID, one a
    # real period and one the average (G-APP-14).
    with pytest.raises(ValueError, match="'weighted_average' is reserved"):
        PinchProblem(_payload(PROBLEM_PERIOD_IDS=["base", "weighted_average"]))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"COSTING_ANNUAL_OP_TIME": 1e6}, "COSTING_ANNUAL_OP_TIME must be"),
        ({"ENV_TEMPERATURE": -300.0}, "ENV_TEMPERATURE must be"),
    ],
)
def test_an_impossible_option_value_is_refused(options, message):
    # 1e6 operating hours a year and -300 C were accepted (G-APP-18).
    with pytest.raises(ValueError, match=message):
        PinchProblem(_payload(**options))


def test_a_zone_tree_too_deep_is_a_validation_error():
    # 2,000 levels raised RecursionError, reachable from a command (G-APP-21).
    tree = node = {"name": "Z0", "type": "Zone"}
    for level in range(1, 2000):
        child = {"name": f"Z{level}", "type": "Zone"}
        node["children"] = [child]
        node = child

    with pytest.raises(ValueError, match="zone_tree is nested deeper than 100"):
        PinchProblem(_payload() | {"zone_tree": tree})


def test_one_bad_value_raises_one_issue():
    # The raising path listed every branch of the value union, one issue
    # each, where the report path gave one (G-APP-20).
    payload = _payload()
    payload["streams"][0]["t_supply"] = "hot"

    with pytest.raises(ValueError) as raised:
        PinchProblem(payload)

    message = str(raised.value)
    assert "failed with 1 issue(s)" in message
    assert "ValueWithUnit" not in message and "function-before" not in message
