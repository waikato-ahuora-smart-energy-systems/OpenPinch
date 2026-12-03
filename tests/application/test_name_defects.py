"""Three name defects (review finding 56, G-APP/s22_confirm.py, s19_zones.py).

A dotted ``PROBLEM_TOP_ZONE_NAME`` built and targeted, then
``update_options``, ``set_dt_cont_multiplier`` and workspace scenarios
raised (the ``project_name`` route was fixed as old 32; the option was
not). A project name with "/" failed ``set_dt_cont_multiplier`` and
scenarios. Two zones whose names become equal after clean-up ("Unit 1.0",
"Unit 1-0") were merged, halving the site's utility row.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem


def _vu(value, unit):
    return {"value": value, "unit": unit}


def _case():
    def stream(name, supply, target, cp):
        return {
            "zone": "Plant",
            "name": name,
            "t_supply": _vu(supply, "degC"),
            "t_target": _vu(target, "degC"),
            "heat_flow": _vu(abs(supply - target) * cp, "kW"),
            "dt_cont": _vu(5, "delta_degC"),
            "htc": _vu(1, "kW/m^2/delta_degC"),
        }

    return {
        "streams": [
            stream("H1", 250, 40, 1.5),
            stream("H2", 200, 80, 2.5),
            stream("C1", 20, 180, 2.0),
            stream("C2", 140, 230, 3.0),
        ],
        "utilities": [
            {
                "name": "Steam",
                "type": "Hot",
                "t_supply": _vu(260, "degC"),
                "t_target": _vu(259, "degC"),
                "dt_cont": _vu(5, "delta_degC"),
                "price": _vu(30, "$/MWh"),
                "htc": _vu(5, "kW/m^2/delta_degC"),
            },
            {
                "name": "CW",
                "type": "Cold",
                "t_supply": _vu(15, "degC"),
                "t_target": _vu(25, "degC"),
                "dt_cont": _vu(5, "delta_degC"),
                "price": _vu(3, "$/MWh"),
                "htc": _vu(2, "kW/m^2/delta_degC"),
            },
        ],
        "options": {},
    }


def test_a_dotted_top_zone_name_option_survives_a_rebuild():
    case = _case()
    case["options"]["PROBLEM_TOP_ZONE_NAME"] = "Plant v1.2"
    problem = PinchProblem(case)
    before = problem.target.direct_heat_integration().hot_utility_target

    problem.update_options({"COSTING_ANNUAL_OP_TIME": 8000.0})

    after = problem.target.direct_heat_integration().hot_utility_target
    assert float(after) == pytest.approx(float(before))


def test_a_project_name_with_a_slash_takes_a_zone_multiplier():
    problem = PinchProblem(_case(), project_name="a/b")
    before = problem.target.direct_heat_integration().hot_utility_target

    problem.set_dt_cont_multiplier(2.0)

    after = problem.target.direct_heat_integration().hot_utility_target
    assert float(after) > float(before)


def test_two_zones_whose_cleaned_names_collide_are_refused():
    # "Unit 1.0" becomes "Unit 1-0", the other zone's name: the two were
    # merged and the site's utility row halved.
    case = _case()
    for index, zone in (
        (0, "Unit 1.0"),
        (2, "Unit 1.0"),
        (1, "Unit 1-0"),
        (3, "Unit 1-0"),
    ):
        case["streams"][index]["zone"] = zone

    with pytest.raises(ValueError, match="both become"):
        PinchProblem(case)


def test_colliding_zone_names_in_a_target_input_are_refused():
    # A TargetInput skips the record clean-up, so the check there did not
    # see it (raised by the review of #612).
    from OpenPinch.contracts.input import TargetInput

    case = _case()
    for index, zone in (
        (0, "Unit 1.0"),
        (2, "Unit 1.0"),
        (1, "Unit 1-0"),
        (3, "Unit 1-0"),
    ):
        case["streams"][index]["zone"] = zone

    with pytest.raises(ValueError, match="both become"):
        PinchProblem(TargetInput.model_validate(case))


def test_zone_tree_siblings_whose_names_collide_are_refused():
    from OpenPinch.contracts.input import TargetInput

    case = _case()
    for index, zone in ((0, "A"), (2, "A"), (1, "B"), (3, "B")):
        case["streams"][index]["zone"] = zone
    case["zone_tree"] = {
        "name": "Site",
        "type": "Site",
        "children": [
            {"name": "A", "type": "Process Zone"},
            {"name": "B", "type": "Process Zone"},
            {"name": "Unit 1.0", "type": "Process Zone"},
            {"name": "Unit 1-0", "type": "Process Zone"},
        ],
    }

    with pytest.raises(ValueError, match="both become"):
        PinchProblem(TargetInput.model_validate(case))
