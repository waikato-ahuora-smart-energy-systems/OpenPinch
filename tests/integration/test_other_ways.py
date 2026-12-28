"""The same problem written in another way gives the same answer.

A case is written in other ways that say the same thing (see
``tests/support/other_ways.py``), and every target and design must give the
same duties and costs for all of them. Which match a design chose is not
compared, and a machine is one of a few given designs, never the result of a
search. A way that changes an answer today is not here: the row that mends it
adds it.
"""

from __future__ import annotations

import json
from collections import Counter

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_exchanger_networks.solver.backend import (
    require_solver_backend,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
)
from OpenPinch.resources import read_sample_case
from tests.support import other_ways
from tests.support.every_call import (
    MACHINES,
    Place,
    give_the_searches_a_few_designs,
)
from tests.support.level_cases import level_case


def _figures(problem: PinchProblem, *, year: bool = False) -> dict[tuple, float]:
    """Every number of the last call's report, by row and column.

    The two halves of a cut utility are added up under its own name, and the
    row of a zone put on top of the case is left out.
    """
    frame = problem.summary_frame(detailed=True, include_weighted_average=year)
    figures: Counter = Counter()
    for row in frame.to_dict("records"):
        scope = row["Scope"].removeprefix("Over/")
        if scope == "Over":
            continue
        for column, value in row.items():
            if isinstance(value, (int, float)) and value == value:
                name = column.replace(" first (", " (").replace(" rest (", " (")
                key = (scope, row["Integration Type"], row["Target Method"], name)
                figures[key] += value
    return dict(figures)


def test_basic_pinch_with_its_rows_reversed_has_the_same_target() -> None:
    case = json.loads(read_sample_case("basic_pinch.json"))
    given, reversed_ = PinchProblem(case), PinchProblem(other_ways.rows_reversed(case))

    given.target.direct_heat_integration()
    reversed_.target.direct_heat_integration()

    figures = _figures(given)
    assert _figures(reversed_) == pytest.approx(figures)
    names = {name for *_row, name in figures}
    assert {"Qh (value)", "Utility Cost (value)", "Hot Pinch (value)"} <= names


WAYS = (
    other_ways.rows_reversed,
    other_ways.streams_renamed,
    other_ways.one_name_twice,
    other_ways.in_kelvin,
    other_ways.in_fahrenheit,
    other_ways.in_megawatts,
    other_ways.in_thousand_dollars,
    other_ways.streams_cut_in_two,
    other_ways.utilities_cut_in_two,
    other_ways.one_level_deeper,
    other_ways.no_zone_tree,
    other_ways.a_tiny_stream_far_away,
)
# Two halves are two exchangers, so a cut changes the number of units and with
# it the capital. The halves of a cut utility are two utilities of one price:
# the target may take all of its heat from one, at that one's temperatures.
_EQUIPMENT = ("Num Units", "Capital Cost", "Total Cost")
CHANGED_BY = {
    other_ways.streams_cut_in_two: _EQUIPMENT,
    other_ways.utilities_cut_in_two: (*_EQUIPMENT, "Area", "ETE", "Exergy"),
}
# By target method, the level of the case where it has something to say.
TARGETS = {
    "direct_heat_integration": "Site",
    "indirect_heat_integration": "Site",
    "heat_exchanger_area_and_cost": "Site",
    "energy_transfer": "Site",
    "exergy": "Site",
    "isentropic_cogeneration": "Site",
    "vapour_compression_heat_pump": "Site",
    "mvr_heat_pump": "Site",
    "carnot_heat_pump": "Process Zone",
    "carnot_refrigeration": "Process Zone",
    "vapour_compression_refrigeration": "Process Zone",
    "carnot_orc": "Process Zone",
    "organic_rankine_cycle": "Process Zone",
}


@pytest.mark.parametrize("method", TARGETS)
def test_a_target_is_the_same_in_every_way(method, monkeypatch) -> None:
    give_the_searches_a_few_designs(monkeypatch)
    case = level_case(TARGETS[method])
    given = _target(case, method)

    changed = {}
    for way in WAYS:
        found = _target(way(case), method)
        left_out = CHANGED_BY.get(way, ())
        moved = {
            key: (given.get(key), found.get(key))
            for key in given.keys() | found.keys()
            if not key[-1].startswith(left_out)
            and found.get(key) != pytest.approx(given.get(key), abs=1e-6)
        }
        if moved:
            changed[way.__name__] = moved
    assert changed == {}


def _target(case: dict, method: str, *, period: str | None = None) -> dict:
    """What ``method`` reports for the zone "Top", in one period or the year."""
    problem = PinchProblem(case, project_name="Top")
    deeper = case.get("zone_tree", {}).get("name") == "Over"
    place = Place(lambda: case, "Over/Top" if deeper else None, period)
    place.call(problem, method)
    figures = _figures(problem, year=period == "all")
    # A machine has a row of its own beside the case's heat exchange.
    assert len({row for _scope, _type, row, _name in figures}) > (method in MACHINES)
    return figures


# With periods, the given recompression designs do not pay.
YEARLY = [method for method in TARGETS if method != "mvr_heat_pump"]


@pytest.mark.parametrize("method", YEARLY)
def test_a_year_is_the_same_with_its_periods_cut_in_two(method, monkeypatch) -> None:
    give_the_searches_a_few_designs(monkeypatch)
    case = level_case(TARGETS[method], periods=True)

    given = _target(case, method, period="all")
    halves = _target(other_ways.periods_cut_in_two(case), method, period="all")

    assert halves == pytest.approx(given)


_COSTS = {
    "COSTING_HX_UNIT_COST": 4000.0,
    "COSTING_HX_AREA_COEFF": 500.0,
    "COSTING_HX_AREA_EXP": 0.83,
}
_ONE_APPROACH = {"HENS_DT_CONT_MULTIPLIERS": [1.0]}


@pytest.mark.parametrize("way", WAYS)
def test_a_pinch_design_is_the_same_in_every_way(way) -> None:
    given, found = (_pinch_network(_design_case(w))[1] for w in (None, way))

    assert found.utility_cost == pytest.approx(given.utility_cost)
    if way not in CHANGED_BY:
        assert found.total_annual_cost == pytest.approx(given.total_annual_cost)


def _design_case(way=None) -> dict:
    """Four streams and four utilities, with money for exchangers."""
    case = level_case("Process Zone")
    case["options"] |= _COSTS
    return case if way is None else way(case)


def _pinch_network(case: dict):
    problem = PinchProblem(case, project_name="Top")
    return problem, problem.design.pinch_design(options=_ONE_APPROACH).selected_network


# Cut streams need more exchangers. A pinch design leaves a stream this tiny out,
# and the designs that start from its network then refuse the case.
_SAME_NETWORK = [
    way
    for way in WAYS
    if way not in CHANGED_BY and way is not other_ways.a_tiny_stream_far_away
]
# By design method, the options that keep it to one short run.
WITH_A_SOLVER = {
    "optimise_duties": {},
    "thermal_derivative": {"options": _ONE_APPROACH},
    "network_evolution": {
        "options": {
            **_ONE_APPROACH,
            "HENS_EVM_N_AD_BRANCHES": 1,
            "HENS_EVM_N_RM_BRANCHES": 1,
        }
    },
}


@pytest.mark.solver
@pytest.mark.skipif("not _ipopt_available()", reason="needs the ipopt binary")
@pytest.mark.parametrize("method", WITH_A_SOLVER)
def test_a_solved_design_is_the_same_in_every_way(method) -> None:
    costs = {}
    for way in (None, *_SAME_NETWORK):
        problem, start = _pinch_network(_design_case(way))
        result = getattr(problem.design, method)(start, **WITH_A_SOLVER[method])
        network = getattr(result, "selected_network", result)
        costs[way and way.__name__] = network.total_annual_cost

    assert costs == pytest.approx(dict.fromkeys(costs, costs[None]), rel=1e-5)


def _ipopt_available() -> bool:
    try:
        require_solver_backend("ipopt-pyomo")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True
