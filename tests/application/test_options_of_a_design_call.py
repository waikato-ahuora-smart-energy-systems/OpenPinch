"""An option gives the same design in a call as stored in the case: the same
networks at the same cost, the same record of the cooler that set the price of
cooling and the same warnings, whatever the option. The targets that a design over
every period makes for itself are the case's own, and so are their warnings."""

from __future__ import annotations

import json
import warnings

import pytest

from OpenPinch import PinchProblem
from OpenPinch.application._problem.arguments import LOAD_TIME_OPTION_KEYS
from OpenPinch.domain.configuration_fields import (
    USER_CONFIG_FIELD_SPECS,
    UTILITY_OPTION_KEYS,
)
from tests.application.test_default_utility_warning import _solvers_available

pytestmark = [
    pytest.mark.solver,
    pytest.mark.skipif(not _solvers_available(), reason="needs highspy and ipopt"),
]

# What an option is set to where a tenth less than its default, or the other of
# two choices, would not change it or is no value of it.
_ANOTHER = {
    "COSTING_CARBON_PRICE": 300.0,
    "COSTING_HPR_COOLING_WATER_EMISSION_FACTOR": 0.1,
    "COSTING_HPR_ELE_PRICE": 40.0,
    "COSTING_HPR_PRICE_RATIO_COOLING_WATER_TO_ELE": 0.05,
    "COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE": 0.5,
    "COSTING_ORC_ELE_PRICE": 40.0,
    "COSTING_UTILITY_EMISSION_FACTOR": 0.3,
    "DIRECT_UTILITY_ORDER": "temperature",
    "ENV_TEMPERATURE": 0.0,
    "HENS_DT_CONT_MULTIPLIERS": [1.5],
    "HENS_OVERDESIGN_PERCENTAGE": 5.0,
    "HPR_CAPITAL_BUDGET": 1e6,
    "HPR_OBJECTIVE": "operating_cost",
    "POWER_ELE_PRICE": 40.0,
}
# How results are shown, the load, which the machine designed here has of its
# own, and the size of the search, kept small.
_NOT_OF_A_DESIGN = (
    "HENS_SEARCH_",
    "HPR_LOAD_",
    "OUTPUT_",
    "PROBLEM_",
    "REPORTING_",
)


def _another(name: str):
    default = USER_CONFIG_FIELD_SPECS[name].default
    if name in _ANOTHER:
        return _ANOTHER[name]
    if isinstance(default, bool):
        return not default
    if isinstance(default, int):
        return default + 1
    return default * 0.9 if default else 0.1


def _options_of_a_call() -> dict[str, dict]:
    """Each option a call allows that is a number or a switch, and those of
    ``_ANOTHER``: one by one where the utilities are prepared with it or a
    target is made with it, else those of a group at once."""
    groups: dict[str, dict] = {}
    for name, spec in USER_CONFIG_FIELD_SPECS.items():
        if name in LOAD_TIME_OPTION_KEYS or name.startswith(_NOT_OF_A_DESIGN):
            continue
        if name in _ANOTHER or isinstance(spec.default, int | float):
            alone = name in UTILITY_OPTION_KEYS or spec.group == "direct"
            key = name if alone else spec.group
            groups.setdefault(key, {})[name] = _another(name)
    return groups


_OPTIONS = _options_of_a_call()
_DESIGNS = {
    "over every period": {"design_basis": "all"},
    "fitted to every period": {"design_basis": "period", "period_id": "lo"},
    "with a refrigerator": {
        "heat_pump": {
            "cycle": "carnot",
            "duty": "refrigeration",
            "load": {"fraction": 0.5},
            "search": {"evaluations": 40, "restarts": 0},
        },
        "heat_pump_cost": 150.0,
    },
    "with a heat pump of any size": {
        "heat_pump": {
            "cycle": "carnot",
            "search": {"evaluations": 40, "restarts": 0},
        },
        "heat_pump_cost": 150.0,
    },
}


def _two_periods(**options) -> PinchProblem:
    """A process to cool below the river, which has room for some of it."""
    each = {"zone": "P", "dt_cont": 5.0, "htc": 1.0}
    streams = [
        ("H1", 90.0, 40.0, [700.0, 900.0]),
        ("H2", 25.0, 8.0, [300.0, 450.0]),
        ("C1", 60.0, 120.0, [800.0, 1100.0]),
        ("C2", 30.0, 80.0, [200.0, 150.0]),
    ]
    utilities = [
        ("HPS", "Hot", 250.0, 249.0, 40.0, 0.2, None),
        ("LPS", "Hot", 170.0, 169.0, 30.0, 0.3, None),
        ("River", "Cold", 3.0, 7.0, 1.0, 0.0, 150.0),
        ("CW", "Cold", 20.0, 25.0, 2.0, 0.0, 300.0),
        ("Chill", "Cold", -10.0, -8.0, 45.0, 0.0, None),
    ]
    return PinchProblem(
        {
            "streams": [
                {
                    **each,
                    "name": name,
                    "t_supply": supply,
                    "t_target": target,
                    "heat_flow": {"values": duties, "unit": "kW"},
                }
                for name, supply, target, duties in streams
            ],
            "utilities": [
                {
                    "name": name,
                    "type": kind,
                    "t_supply": supply,
                    "t_target": target,
                    "price": price,
                    "emission_factor": factor,
                    "maximum_heat_flow": most,
                    "dt_cont": 5.0,
                    "htc": 1.0,
                }
                for name, kind, supply, target, price, factor, most in utilities
            ],
            "options": {
                "PROBLEM_PERIOD_IDS": ["lo", "hi"],
                "COSTING_CARBON_PRICE": 50.0,
                "COSTING_HPR_ELE_PRICE": 60.0,
                "HENS_SEARCH_WIDTH": 0,
                "HENS_SEARCH_DEPTH": 0,
            }
            | options,
        }
    )


def _said(caught) -> set[str]:
    # That of a capped cooler comes when a case is loaded, before the call.
    return {str(w.message) for w in caught if "but is capped" not in str(w.message)}


def _said_by_its_targets(problem: PinchProblem, asked: dict) -> set[str]:
    """The warnings of the targets that a design over every period makes for
    itself, at the options that ``problem`` stores."""
    if asked.get("design_basis") != "all":
        return set()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        problem.target.all_periods.all_heat_integration()
    return _said(caught)


def _designed(problem: PinchProblem, asked: dict, **call):
    """The cost of each network, what the record names as setting the price of
    cooling, and the warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        view = problem.design.heat_exchanger_network(**asked, **call)
    costs = [
        figure
        for outcome in view.top(20)
        for figure in (
            outcome.network.total_annual_cost,
            outcome.network.utility_cost,
            *(pump.rejected_heat_cost or 0.0 for pump in outcome.network.heat_pumps),
        )
    ]
    sink = view.result.provenance.effective_settings.get("AMBIENT_SINK")
    return costs, json.dumps(sink), _said(caught)


@pytest.mark.parametrize(
    ("design", "group"),
    [
        (design, group)
        for design in _DESIGNS
        for group in _OPTIONS
        # A machine is designed at each of its sizes, which takes longer.
        if design != "with a heat pump of any size" or group in UTILITY_OPTION_KEYS
    ],
)
def test_an_option_gives_the_same_design_in_a_call_as_in_the_case(design, group):
    options, asked = _OPTIONS[group], _DESIGNS[design]
    stored = _designed(_two_periods(**options), asked)

    called = _designed(_two_periods(), asked, options=options)

    assert called[0] == pytest.approx(stored[0], rel=1e-6)
    assert called[1] == stored[1]
    # The targets stay on the problem, for later designs too, so they are the
    # case's own and name its own prices (recheck of PR 881, re_network-1).
    of_the_case = _said_by_its_targets(_two_periods(), asked)
    of_the_stored = _said_by_its_targets(_two_periods(**options), asked)
    assert of_the_case <= called[2]
    assert called[2] - of_the_case <= stored[2]
    assert stored[2] - of_the_stored <= called[2]
