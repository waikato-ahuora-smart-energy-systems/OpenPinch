"""What a machine rejects to ambient is billed by its duty (review row S2.4).

A refrigerator condensing at 26.01 C rejects to air at 25 C, not to cooling
water that returns at 30 C. The reject was left in the residual profile at the
condenser's level, so it went by temperature to the brine: 1,158.83 kW at
60 $/MWh for 1,000 kW of chilling, 114.684 $/h where the search had counted
41.677 $/h. The search and the bill now agree.
"""

from __future__ import annotations

from functools import partial

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.targeting.utilities import charge_rejected_heat
from OpenPinch.domain.enums import ProblemTableLabel
from tests.support.search import give_heat_pump_design

pytestmark = pytest.mark.carnot_lift_unlimited

_WHOLE = {"load_fraction": 1.0, "condensers": 1, "evaporators": 1}
# Given machines, near what a search finds: a condenser at ambient beside the hot
# load, one that warms the feed water and rejects the rest, and one that has
# only the feed water to reject to.
_AT_AMBIENT = (0.88, 0.28, 0.61)
_WARMS_THE_FEED = (0.85, 0.34, 1.0)
_WITHOUT_AIR = (0.16, 0.28, 1.0)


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


@pytest.fixture
def given_design(monkeypatch):
    return partial(give_heat_pump_design, monkeypatch)


def test_the_condensers_reject_is_cooling_water_whatever_its_return(given_design):
    given_design(_AT_AMBIENT)
    problem = _problem(_stream("Hot load", 60, 90, 500))

    target = problem.target.carnot_refrigeration(**_WHOLE)

    duties = _duties(target)
    reject = 1000.0 + target.hpr_work
    assert duties["Steam"] == pytest.approx(500.0, abs=1e-3)
    assert duties["CW"] == pytest.approx(reject, abs=1e-3)
    assert duties["Brine"] == pytest.approx(0.0, abs=1e-3)
    by_hand = (500.0 * 40 + reject * 5 + target.hpr_work * 100) / 1000
    assert target.utility_cost == pytest.approx(by_hand, abs=1e-4)


def test_a_reject_beyond_the_waters_limit_goes_to_the_next_cooler(given_design):
    # The process has 1,000 kW to cool and water room for 1,050, so the water
    # sets the cooling price. The machine rejects more, which went to a default
    # CU at 100 $/MWh, past a second water at 9 without a limit.
    given_design(_AT_AMBIENT)
    source = _problem(_stream("Hot load", 60, 90, 500)).to_problem_json()
    source["utilities"][1]["maximum_heat_flow"] = {"value": 1050, "unit": "kW"}
    source["utilities"].append(_utility("CW2", "Cold", 22, 32, 9))
    problem = PinchProblem(source=source, project_name="chiller")

    target = problem.target.carnot_refrigeration(**_WHOLE)

    duties = _duties(target)
    beyond = 1000.0 + target.hpr_work - 1050.0
    assert (duties["CW"], duties["CW2"]) == pytest.approx((1050.0, beyond), abs=1e-3)
    by_hand = 500.0 * 40 + 1050.0 * 5 + beyond * 9 + target.hpr_work * 100
    assert target.utility_cost == pytest.approx(by_hand / 1000, abs=1e-4)


def test_a_reject_beyond_every_limit_goes_to_the_default_cooler_of_the_case():
    # A case with limited water has a default CU for the heat beyond it. A
    # second one, CU_1, was made for the 150 kW of a machine.
    zone = PinchProblem(
        source={
            "streams": [_stream("Waste heat", 80, 50, 1000)],
            "utilities": [
                _utility("CW", "Cold", 20, 30, 5)
                | {"maximum_heat_flow": {"value": 1050, "unit": "kW"}},
            ],
        },
        project_name="Plant",
    )._require_prepared_root_zone()

    with pytest.warns(UserWarning, match=r"150 kW .* default cold utility CU at"):
        booked = charge_rejected_heat(
            zone.cold_utilities,
            1200.0,
            zone.config,
            period_idx=0,
            machine="the machine",
            remedy="lower HPR_LOAD_FRACTION",
        )

    duties = {utility.name: float(utility.heat_flow[0]) for utility in booked}
    assert duties == pytest.approx({"CW": 1050.0, "CU": 150.0})


def test_the_warning_names_the_default_cooler_that_takes_the_reject(given_design):
    # Without the machine the water takes all the heat and the default CU of this
    # case is priced as refrigeration. The machine takes the case beyond the
    # water's limit: the CU then sets the cooling price at its own 100 $/MWh, as
    # in a case that needs that much by itself, and takes the reject. No second
    # cooler, CU_1, is made for it.
    given_design(_AT_AMBIENT)
    source = _problem(_stream("Hot load", 60, 90, 500)).to_problem_json()
    source["utilities"][1]["maximum_heat_flow"] = {"value": 1050, "unit": "kW"}
    problem = PinchProblem(source=source, project_name="chiller")

    with pytest.warns(UserWarning, match="default cold utility CU at") as caught:
        target = problem.target.carnot_refrigeration(**_WHOLE)

    duties = _duties(target)
    booked = duties["CU"]
    assert "CU_1" not in duties
    assert booked == pytest.approx(1000.0 + target.hpr_work - 1050.0, abs=1e-3)
    assert any(
        f"{booked:.6g} kW" in str(warning.message)
        and "default cold utility CU at" in str(warning.message)
        for warning in caught
    )


def test_a_warning_names_the_default_cooler_that_a_case_needed_already(given_design):
    # Water for 700 of the process's 1,000 kW: the default CU sets the cooling
    # price of this case, and took the reject beyond the water in silence.
    given_design(_AT_AMBIENT)
    source = _problem(_stream("Hot load", 60, 90, 500)).to_problem_json()
    source["utilities"][1]["maximum_heat_flow"] = {"value": 700, "unit": "kW"}
    problem = PinchProblem(source=source, project_name="chiller")

    with pytest.warns(UserWarning, match="default cold utility CU at") as caught:
        target = problem.target.carnot_refrigeration(**_WHOLE)

    booked = _duties(target)["CU"]
    assert booked == pytest.approx(1000.0 + target.hpr_work - 700.0, abs=1e-3)
    assert any(f"{booked:.6g} kW" in str(warning.message) for warning in caught)


def test_each_period_of_a_shared_machine_books_its_own_reject(given_design):
    given_design(_AT_AMBIENT)
    source = _problem(_stream("Hot load", 60, 90, 500)).to_problem_json()
    source["streams"][0]["heat_flow"] = {"values": [600, 1000], "unit": "kW"}
    source["options"] |= {
        "PROBLEM_PERIOD_IDS": ["low", "high"],
        "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
    }
    problem = PinchProblem(source=source, project_name="chiller")

    target = problem.target.carnot_refrigeration(period_id="low", **_WHOLE)

    duties = _duties(target)
    assert duties["CW"] == pytest.approx(600.0 + target.hpr_work, abs=1e-3)
    assert duties["Brine"] == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("approach", [0.0, 4.0])
def test_a_condenser_keeps_its_approach_to_the_stream_it_warms(given_design, approach):
    # 10 kW/K from 20 C, or 22 C with its own 2 K: the condenser warms it up
    # to its own level less HPR_DT_CONT.
    given_design(_WARMS_THE_FEED)
    problem = _problem(
        _stream("Feed water", 20, 160, 1400),
        HPR_DT_CONT=approach,
        COSTING_HPR_ELE_PRICE=60,
    )

    target = problem.target.carnot_refrigeration(**_WHOLE)

    warmed = 10.0 * (float(target.hpr_details.T_cond[0]) - approach - 22.0)
    duties = _duties(target)
    assert duties["Steam"] == pytest.approx(1400.0 - warmed, abs=1e-2)
    assert duties["CW"] == pytest.approx(1000.0 + target.hpr_work - warmed, abs=1e-2)
    assert duties["Brine"] == pytest.approx(0.0, abs=1e-2)


def test_a_condenser_is_drawn_where_it_warms_the_process(given_design):
    # On the shifted axis: at its own level less HPR_DT_CONT (G-PRES-13).
    given_design(_WARMS_THE_FEED)
    problem = _problem(_stream("Feed water", 20, 160, 1400), HPR_DT_CONT=4.0)

    target = problem.target.carnot_refrigeration(**_WHOLE)

    heat = target.pt[ProblemTableLabel.H_HOT_RFRG]
    top = float(target.pt[ProblemTableLabel.T][heat == heat.max()].min())
    condenser = float(target.hpr_details.T_cond[0])
    assert top == pytest.approx(condenser - 4.0, abs=1e-4)


def test_an_evaporator_is_drawn_where_it_cools_the_process(given_design):
    # As above on the cold side: at its own level plus HPR_DT_CONT.
    given_design(_WARMS_THE_FEED)
    problem = _problem(_stream("Feed water", 20, 160, 1400), HPR_DT_CONT=4.0)

    target = problem.target.carnot_refrigeration(**_WHOLE)

    heat = target.pt[ProblemTableLabel.H_COLD_RFRG]
    top = float(target.pt[ProblemTableLabel.T][heat == heat.max()].min())
    evaporator = float(target.hpr_details.T_evap[0])
    assert top == pytest.approx(evaporator + 4.0, abs=1e-4)


def test_the_residual_record_holds_the_cooling_the_case_needs(given_design):
    # The process's 1,500 kW and the machine's work, more than the water's 1,400.
    # The profile alone leaves out what the condensers reject to ambient, so the
    # residual case, which holds the water's limit against it, saw too little.
    given_design((0.7, 0.2, 0.7))
    problem = PinchProblem(
        source={
            "streams": [
                _stream("Wash", 70, 45, 1000),
                _stream("Chilled load", 10, 5, 500),
                _stream("Heated load", 75, 95, 900),
            ],
            "utilities": [
                _utility("Steam", "Hot", 200, 199.9, 40),
                _utility("CW", "Cold", 20, 25, 5) | {"maximum_heat_flow": 1400},
                _utility("Brine", "Cold", -5, 0, 60),
            ],
            "options": {"COSTING_HPR_ELE_PRICE": 100},
        },
        project_name="limited water",
    )
    target = problem.target.carnot_refrigeration(**_WHOLE)

    cooling = sum(float(u.heat_flow[0]) for u in target.cold_utilities)
    assert cooling > 1400.0
    assert target.hpr_residual.cooling_need == pytest.approx(cooling)


def test_the_residual_case_prices_brine_as_the_target_does(given_design):
    # The target's machine takes the case beyond the water's 1,400 kW, so its
    # brine's heat leaves at the default cooler's 100 $/MWh and the brine costs
    # 220 $/MWh. The residual case, which saw room beside the water, asked 68.
    given_design((0.7, 0.2, 0.7))
    problem = PinchProblem(
        source={
            "streams": [
                _stream("Wash", 70, 45, 1000),
                _stream("Chilled load", 10, 5, 500),
                _stream("Heated load", 75, 95, 900),
            ],
            "utilities": [
                _utility("Steam", "Hot", 200, 199.9, 40),
                _utility("CW", "Cold", 20, 25, 5) | {"maximum_heat_flow": 1400},
                _utility("Brine", "Cold", -5, 0, 60),
            ],
            "options": {"COSTING_HPR_ELE_PRICE": 100},
        },
        project_name="limited water",
    )
    target = problem.target.carnot_refrigeration(**_WHOLE)

    residual = problem.residual_utility(base_target=target)

    left = residual.target.direct_heat_integration()
    electricity = target.hpr_work * 100 / 1000
    assert left.utility_cost + electricity == pytest.approx(
        target.utility_cost, abs=1e-4
    )


def test_a_residual_case_buys_at_the_processs_levels_not_the_machines(given_design):
    # The profile runs on to the machine's evaporator, colder than any heat left:
    # a default cooler placed there is refrigeration, 67.84 $/h for 53.59.
    given_design((0.2, 0.1, 0.6))
    problem = PinchProblem(
        source={
            "streams": [_stream("Product", 60, 22, 7600), _stream("Feed", 80, 95, 400)],
            "utilities": [
                _utility("Steam", "Hot", 200, 199.9, 40),
                _utility("CW", "Cold", 20, 30, 5),
            ],
            "options": {"COSTING_HPR_ELE_PRICE": 100},
        },
        project_name="warm product",
    )
    machine = problem.target.carnot_heat_pump(**_WHOLE)

    residual = problem.residual_utility(base_target=machine)

    left = residual.target.direct_heat_integration()
    electricity = machine.hpr_work * 100 / 1000
    assert left.utility_cost + electricity == pytest.approx(machine.utility_cost)


def test_the_residual_case_bills_what_the_target_does(given_design):
    given_design(_WARMS_THE_FEED)
    problem = _problem(_stream("Feed water", 20, 160, 1400))
    target = problem.target.carnot_refrigeration(**_WHOLE)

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
def test_the_utility_total_counts_heat_rejected_to_air_or_to_water(given_design, air):
    given_design(_WARMS_THE_FEED if air else _WITHOUT_AIR)
    problem = _problem(
        _stream("Feed water", 20, 160, 1400), HPR_AMBIENT_AIR_ENABLED=air
    )

    target = problem.target.carnot_refrigeration(**_WHOLE)

    bought = target.hot_utility_target + target.cold_utility_target + target.hpr_work
    assert target.hpr_utility_total == pytest.approx(bought, abs=1e-2)


def test_a_vapour_compression_total_counts_heat_rejected_to_air(given_design):
    given_design((0.77, 0.4, 0.31, 1.0, 0.0))
    problem = _problem(_stream("Hot load", 60, 90, 500))

    target = problem.target.vapour_compression_refrigeration(
        refrigerants=["Ammonia"], **_WHOLE
    )

    bought = target.hot_utility_target + target.cold_utility_target + target.hpr_work
    assert target.hpr_utility_total == pytest.approx(bought, abs=1e-2)
