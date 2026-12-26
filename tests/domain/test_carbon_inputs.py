"""The carbon price and the utilities' emission factors (decided 2026-12-14).

A utility's cost per kWh is its price plus the carbon price times its
emission factor. The carbon price and every factor default to 0, so results
do not change until a user sets them.
"""

from __future__ import annotations

import json

import pytest

from OpenPinch.domain.configuration import Configuration

_BASIC = "OpenPinch/tutorials/sample_cases/basic_pinch.json"


def test_a_utility_row_carries_its_own_emission_factor():
    from OpenPinch import PinchProblem

    with open(_BASIC) as handle:
        data = json.load(handle)
    data["utilities"][0]["emission_factor"] = 0.2

    zone = PinchProblem(data)._require_prepared_root_zone()

    (hot_utility,) = [s for s in zone.hot_utilities if s.name == "HU"]
    assert hot_utility.emission_factor == 0.2


def test_a_utilitys_emission_factor_converts_from_its_unit():
    # As a price does: 200 g/kWh is 0.2 kg/kWh.
    from OpenPinch import PinchProblem

    with open(_BASIC) as handle:
        data = json.load(handle)
    data["utilities"][0]["emission_factor"] = {"value": 200.0, "unit": "g/kWh"}

    zone = PinchProblem(data)._require_prepared_root_zone()

    (hot_utility,) = [s for s in zone.hot_utilities if s.name == "HU"]
    assert hot_utility.emission_factor == pytest.approx(0.2)


def test_an_empty_emission_factor_takes_the_default():
    # An empty workbook cell reads as a value of None with its unit.
    from OpenPinch import PinchProblem

    with open(_BASIC) as handle:
        data = json.load(handle)
    data["utilities"][0]["emission_factor"] = {"value": None, "unit": "kg/kWh"}
    data.setdefault("options", {})["COSTING_UTILITY_EMISSION_FACTOR"] = 0.05

    zone = PinchProblem(data)._require_prepared_root_zone()

    (hot_utility,) = [s for s in zone.hot_utilities if s.name == "HU"]
    assert hot_utility.emission_factor == pytest.approx(0.05)


def test_the_carbon_price_and_every_emission_factor_default_to_zero():
    costing = Configuration().costing

    # The heat pump's and the ORC's cooling factors are no longer here:
    # unset, each is the case's cooling water's (review 2026-12-16 finding 22).
    assert costing.hpr_cooling_water_emission_factor is None
    assert costing.orc_cooling_emission_factor is None
    assert (
        costing.carbon_price,
        costing.utility_emission_factor,
        costing.ele_emission_factor,
        costing.hpr_refrigeration_emission_factor,
    ) == (0.0,) * 4


def test_a_segmented_utility_carries_its_emission_factor_on_every_segment():
    # Raised by the Codex review of #766: the segmented path gave 0.
    from OpenPinch import PinchProblem

    with open(_BASIC) as handle:
        data = json.load(handle)
    data["utilities"][0] = {
        "name": "Segmented heating",
        "type": "Hot",
        "dt_cont": 1.0,
        "segments": [
            {"t_supply": 260.0, "t_target": 259.95, "heat_flow": 1.0},
            {"t_supply": 259.95, "t_target": 259.9, "heat_flow": 2.0},
        ],
        "maximum_heat_flow": 1000.0,
        "price": 10.0,
        "emission_factor": 0.2,
    }

    zone = PinchProblem(data)._require_prepared_root_zone()

    (utility,) = [s for s in zone.hot_utilities if s.name == "Segmented heating"]
    assert [utility.emission_factor] + [
        segment.emission_factor for segment in utility.segments
    ] == [pytest.approx(0.2)] * 3


def test_a_profiled_utility_carries_its_emission_factor_on_every_segment():
    from OpenPinch import PinchProblem

    with open(_BASIC) as handle:
        data = json.load(handle)
    data["utilities"][0] = {
        "name": "Profiled heating",
        "type": "Hot",
        "dt_cont": 1.0,
        "profile": {
            "points": [
                {"temperature": 260.0, "cumulative_heat": 0.0},
                {"temperature": 259.9, "cumulative_heat": 3.0},
            ]
        },
        "maximum_heat_flow": 1000.0,
        "price": 10.0,
        "emission_factor": 0.2,
    }

    zone = PinchProblem(data)._require_prepared_root_zone()

    (utility,) = [s for s in zone.hot_utilities if s.name == "Profiled heating"]
    factors = [segment.emission_factor for segment in utility.segments]
    assert factors and factors == [pytest.approx(0.2)] * len(factors)


def test_a_residual_case_keeps_its_utilities_emission_factors():
    # Raised by the Codex review of #766: the residual case rebuilt each
    # utility without its factor, so it took the default.
    from OpenPinch import PinchProblem

    with open(_BASIC) as handle:
        data = json.load(handle)
    data["utilities"][0]["emission_factor"] = 0.2
    problem = PinchProblem(data)
    hp = problem.target.carnot_heat_pump(
        # No lift limit, so a one-evaluation search finds a heat pump.
        options={"HPR_MAX_CARNOT_LIFT": None},
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=1,
    )

    residual = problem.residual_utility(base_target=hp)

    (hot_utility,) = [u for u in residual.hot_utilities if u.name == "HU"]
    assert hot_utility.emission_factor == pytest.approx(0.2)


def test_a_residual_case_ranks_its_utilities_with_their_carbon():
    # Package review of 0.13.0 (V-09): the residual case ranked utilities on
    # their price alone, though they are charged with their carbon, so it
    # split what a heat pump leaves differently from the heat pump's target.
    # HU costs 130 $/MWh (30, and 1 kg/kWh at 100 $/t), LPS 60.
    from OpenPinch import PinchProblem

    with open(_BASIC) as handle:
        data = json.load(handle)
    data["utilities"][0]["emission_factor"] = 1.0
    data["utilities"].insert(
        1,
        data["utilities"][0]
        | {
            "name": "LPS",
            "t_supply": {"value": 160, "unit": "degC"},
            "t_target": {"value": 159.9, "unit": "degC"},
            "price": {"value": 60, "unit": "$/MWh"},
            "emission_factor": 0.0,
        },
    )
    data["options"] = {"COSTING_CARBON_PRICE": 100.0, "HPR_MAX_CARNOT_LIFT": None}
    problem = PinchProblem(data)
    heat_pump = problem.target.carnot_heat_pump(
        load_fraction=0.05,
        condensers=1,
        evaporators=1,
        maximum_restarts=0,
        maximum_evaluations=1,
    )

    residual = problem.residual_utility(base_target=heat_pump)
    target = residual.target.direct_heat_integration()

    duties = {u.name: float(u.heat_flow[0]) for u in target.hot_utilities}
    expected = {u.name: float(u.heat_flow[0]) for u in heat_pump.hot_utilities}
    assert duties["LPS"] > 0.0
    # The residual case may add a default utility, which serves nothing.
    assert {name: duties[name] for name in expected} == pytest.approx(expected)
