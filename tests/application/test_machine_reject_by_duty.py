"""What a machine rejects to ambient is billed by its duty (review row S2.4).

A refrigerator condensing at 26.01 C rejects to air at 25 C, not to cooling
water that returns at 30 C. The reject was left in the residual profile at the
condenser's level, so it went by temperature to the brine: 1,158.83 kW at
60 $/MWh for 1,000 kW of chilling, 114.684 $/h where the search had counted
41.677 $/h. The search and the bill now agree.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from OpenPinch.domain.enums import ProblemTableLabel

pytestmark = pytest.mark.carnot_lift_unlimited

_SHORT = {
    "load_fraction": 1.0,
    "condensers": 1,
    "evaporators": 1,
    "maximum_restarts": 0,
    "maximum_evaluations": 50,
}


def _stream(name, supply, target, duty):
    return {
        "zone": "Plant",
        "name": name,
        "t_supply": {"value": supply, "unit": "degC"},
        "t_target": {"value": target, "unit": "degC"},
        "heat_flow": {"value": duty, "unit": "kW"},
        "dt_cont": {"value": 2, "unit": "degC"},
        "htc": {"value": 1, "unit": "kW/m^2/degC"},
    }


def _utility(name, kind, supply, target, price):
    return {
        "name": name,
        "type": kind,
        "t_supply": {"value": supply, "unit": "degC"},
        "t_target": {"value": target, "unit": "degC"},
        "price": {"value": price, "unit": "$/MWh"},
        "dt_cont": {"value": 1, "unit": "degC"},
        "htc": {"value": 1, "unit": "kW/m^2/degC"},
    }


def _problem(cold_stream, **options):
    return PinchProblem(
        source={
            "streams": [_stream("Chilled load", 12, 7, 1000), cold_stream],
            "utilities": [
                _utility("Steam", "Hot", 200, 199.9, 40),
                _utility("CW", "Cold", 20, 30, 5),
                _utility("Brine", "Cold", -5, 0, 60),
            ],
            "options": {"COSTING_HPR_ELE_PRICE": 100, **options},
        },
        project_name="chiller",
    )


def _duties(target):
    utilities = (*target.hot_utilities, *target.cold_utilities)
    return {utility.name: float(utility.heat_flow[0]) for utility in utilities}


def test_the_condensers_reject_is_cooling_water_whatever_its_return():
    problem = _problem(_stream("Hot load", 60, 90, 500))

    target = problem.target.carnot_refrigeration(**_SHORT)

    duties = _duties(target)
    reject = 1000.0 + target.hpr_work
    assert duties["Steam"] == pytest.approx(500.0, abs=1e-3)
    assert duties["CW"] == pytest.approx(reject, abs=1e-3)
    assert duties["Brine"] == pytest.approx(0.0, abs=1e-3)
    by_hand = (500.0 * 40 + reject * 5 + target.hpr_work * 100) / 1000
    assert target.utility_cost == pytest.approx(by_hand, abs=1e-4)


def test_each_period_of_a_shared_machine_books_its_own_reject():
    source = _problem(_stream("Hot load", 60, 90, 500)).to_problem_json()
    source["streams"][0]["heat_flow"] = {"values": [600, 1000], "unit": "kW"}
    source["options"] |= {
        "PROBLEM_PERIOD_IDS": ["low", "high"],
        "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
    }
    problem = PinchProblem(source=source, project_name="chiller")

    target = problem.target.carnot_refrigeration(period_id="low", **_SHORT)

    duties = _duties(target)
    assert duties["CW"] == pytest.approx(600.0 + target.hpr_work, abs=1e-3)
    assert duties["Brine"] == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("approach", [0.0, 4.0])
def test_a_condenser_keeps_its_approach_to_the_stream_it_warms(approach):
    # 10 kW/K from 20 C, or 22 C with its own 2 K: the condenser warms it up
    # to its own level less HPR_DT_CONT.
    problem = _problem(
        _stream("Feed water", 20, 160, 1400),
        HPR_DT_CONT=approach,
        COSTING_HPR_ELE_PRICE=60,
    )

    target = problem.target.carnot_refrigeration(**_SHORT)

    warmed = 10.0 * (float(target.hpr_details.T_cond[0]) - approach - 22.0)
    duties = _duties(target)
    assert duties["Steam"] == pytest.approx(1400.0 - warmed, abs=1e-2)
    assert duties["CW"] == pytest.approx(1000.0 + target.hpr_work - warmed, abs=1e-2)
    assert duties["Brine"] == pytest.approx(0.0, abs=1e-2)


def test_a_condenser_is_drawn_where_it_warms_the_process():
    # On the shifted axis: at its own level less HPR_DT_CONT (G-PRES-13).
    problem = _problem(_stream("Feed water", 20, 160, 1400), HPR_DT_CONT=4.0)

    target = problem.target.carnot_refrigeration(**_SHORT)

    heat = target.pt[ProblemTableLabel.H_HOT_RFRG]
    top = float(target.pt[ProblemTableLabel.T][heat == heat.max()].min())
    condenser = float(target.hpr_details.T_cond[0])
    assert top == pytest.approx(condenser - 4.0, abs=1e-4)


def test_the_residual_case_bills_what_the_target_does():
    problem = _problem(_stream("Feed water", 20, 160, 1400))
    target = problem.target.carnot_refrigeration(**_SHORT)

    residual = problem.residual_utility(base_target=target)

    left = residual.target.direct_heat_integration()
    duties, expected = _duties(left), _duties(target)
    for name in ("Steam", "CW", "Brine"):
        assert duties[name] == pytest.approx(expected[name], abs=1e-3)
    # The machine's electricity is the target's own.
    electricity = target.hpr_work * 100 / 1000
    assert left.utility_cost + electricity == pytest.approx(
        target.utility_cost, abs=1e-4
    )


@pytest.mark.parametrize("air", [True, False])
def test_the_utility_total_counts_heat_rejected_to_air_or_to_water(air):
    problem = _problem(
        _stream("Feed water", 20, 160, 1400), HPR_AMBIENT_AIR_ENABLED=air
    )

    target = problem.target.carnot_refrigeration(**_SHORT)

    bought = target.hot_utility_target + target.cold_utility_target + target.hpr_work
    assert target.hpr_utility_total == pytest.approx(bought, abs=1e-2)


def test_a_vapour_compression_total_counts_heat_rejected_to_air():
    problem = _problem(_stream("Hot load", 60, 90, 500))

    target = problem.target.vapour_compression_refrigeration(
        load_fraction=1.0,
        condensers=1,
        evaporators=1,
        refrigerants=["Ammonia"],
        maximum_evaluations=50,
    )

    bought = target.hot_utility_target + target.cold_utility_target + target.hpr_work
    assert target.hpr_utility_total == pytest.approx(bought, abs=1e-2)
