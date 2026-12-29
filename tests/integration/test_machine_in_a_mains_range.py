"""A machine that ends inside the range of a site's main.

Hot oil, hot water or a steam main written with a wide band runs over a range of
temperatures. A condenser part way along it serves the colder part, and what it
leaves is that main's to serve, at that main's price.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem
from tests.support.search import give_heat_pump_design


def _stream(name, supply, target, heat, zone) -> dict:
    return {
        "zone": zone,
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": heat,
        "dt_cont": 5.0,
        "htc": 1.0,
    }


def _utility(name, kind, supply, target, price) -> dict:
    return {
        "name": name,
        "type": kind,
        "t_supply": supply,
        "t_target": target,
        "price": price,
        "dt_cont": 5.0,
        "htc": 1.0,
    }


def _site_machine(monkeypatch, point, *, load=1.0, **options):
    """The Carnot heat pump at ``point`` on a site that wants 1,000 kW from hot
    oil at 40 $/MWh, between 130 and 120 degC, and has steam at 60 beside it."""
    give_heat_pump_design(monkeypatch, point)
    problem = PinchProblem(
        {
            "streams": [
                _stream("Waste heat", 70.0, 50.0, 1500.0, "P"),
                _stream("Load", 80.0, 100.0, 1000.0, "Q"),
            ],
            "utilities": [
                _utility("Steam", "Hot", 200.0, 199.9, 60.0),
                _utility("Oil", "Hot", 130.0, 120.0, 40.0),
                _utility("Hot water", "Both", 60.0, 45.0, 0.5),
                _utility("Cooling water", "Cold", 20.0, 30.0, 5.0),
            ],
            "options": {
                "COSTING_HPR_ELE_PRICE": 60.0,
                "HPR_OBJECTIVE": "total_annualised_cost",
            }
            | options,
        },
        project_name="Works",
    )
    target = problem.target.carnot_heat_pump(
        is_utility_heat_pump=True, load_fraction=load, condensers=1, evaporators=1
    )
    return problem, target


def test_a_main_serves_what_a_condenser_leaves_in_its_range(monkeypatch):
    # At 135.6 degC, 11 K of them approaches, the condenser gives 480 kW to the
    # oil up to 124.6. The steam served 20 of the 520 kW left.
    _, target = _site_machine(monkeypatch, (0.08, 0.2, 0.5))

    delivered = sum(float(s.heat_flow) for s in target.hpr_hot_streams)
    bought = {u.name: float(u.heat_flow) for u in target.hot_utilities}
    assert delivered == pytest.approx(480.0)
    assert (bought["Oil"], bought["Steam"]) == pytest.approx((520.0, 0.0), abs=1e-3)


def test_a_machine_part_way_along_a_main_is_warned_of(monkeypatch):
    # What it leaves is taken as spread over the oil's range. A process that runs
    # close beside the oil can need the dearer steam for some of it.
    with pytest.warns(UserWarning, match="part way along Oil.*may need Steam"):
        _site_machine(monkeypatch, (0.08, 0.2, 0.5))


def test_a_shared_machine_part_way_along_a_main_is_warned_of(monkeypatch):
    with pytest.warns(UserWarning, match="part way along Oil.*may need Steam"):
        _site_machine(
            monkeypatch,
            (0.08, 0.2, 0.5),
            PROBLEM_PERIOD_IDS=["day", "night"],
            HPR_MULTIPERIOD_OPTIMIZATION_ENABLED=True,
        )


def test_the_search_counts_what_the_main_serves_beside_the_condenser(monkeypatch):
    # The search billed the 20 kW at the steam's 60 $/MWh, and the target at the
    # oil's 40.
    problem, target = _site_machine(monkeypatch, (0.08, 0.2, 0.5))

    hours = problem.master_zone.config.costing.annual_op_time
    counted = float(target.hpr_operating_cost) / hours
    assert counted == pytest.approx(float(target.utility_cost))
