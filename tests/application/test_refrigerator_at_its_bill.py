"""A refrigerator that costs more than the case's own cooling (review row S4.1).

It is returned, as its load was asked for, with a warning that gives the bill
with it and without. Each machine is one given design, not a search's.
"""

from __future__ import annotations

import math
import warnings
from functools import partial

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps import optimisation_adapter
from OpenPinch.optimisation.models import OptimisationCandidate
from tests.support.search import give_heat_pump_design

_ONE_STAGE = {"condensers": 1, "evaporators": 1}


@pytest.fixture
def given_design(monkeypatch):
    return partial(give_heat_pump_design, monkeypatch)


def _utility(name, supply, target, price):
    return {
        "name": name,
        "type": "Cold",
        "t_supply": supply,
        "t_target": target,
        "price": price,
        "dt_cont": 5.0,
    }


def _chilled_load(brine_price, t_supply=12.0, t_target=7.0, *, several=False):
    """1,000 kW to cool, from 12 to 7 degC below what water at 20 degC can; in
    ``several`` periods 600 kW in a second one, and one machine for both."""
    duty = {"values": [1000.0, 600.0], "unit": "kW"} if several else 1000.0
    periods = {
        "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
        "PROBLEM_PERIOD_IDS": ["full", "part"],
    }
    load = {
        "zone": "P",
        "name": "H",
        "t_supply": t_supply,
        "t_target": t_target,
        "heat_flow": duty,
        "dt_cont": 5.0,
    }
    return PinchProblem(
        {
            "streams": [load],
            "utilities": [
                _utility("CW", 20.0, 25.0, 5.0),
                _utility("Brine", -5.0, 0.0, brine_price),
            ],
            "options": {
                "HPR_OBJECTIVE": "total_annualised_cost",
                "COSTING_HPR_ELE_PRICE": 100.0,
            }
            | (periods if several else {}),
        },
        project_name="Works",
    )


def _dearer(caught) -> list[str]:
    messages = [str(warning.message) for warning in caught]
    return [text for text in messages if "refrigerator costs more" in text]


@pytest.mark.parametrize("several", [False, True], ids=["a period", "periods"])
@pytest.mark.parametrize(
    ("brine", "warned"),
    [
        pytest.param(10.0, True, id="dearer than cheap brine"),
        pytest.param(60.0, False, id="cheaper than dear brine"),
    ],
)
def test_a_refrigerator_dearer_than_the_cases_cooling_comes_with_a_warning(
    given_design, brine, warned, several
):
    # Its power at 100 $/MWh and its cooling water are 32.45 $/h. The brine takes
    # the load at 15.50 $/h, or at 68.00 where it costs 60 $/MWh.
    given_design((0.1, 0.3, 1.0))
    problem = _chilled_load(brine, several=several)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        machine = problem.target.carnot_refrigeration(zone="P", **_ONE_STAGE)

    assert float(machine.utility_cost) == pytest.approx(32.45, abs=5e-3)
    dearer = _dearer(caught)
    assert len(dearer) == warned
    if warned:
        assert "P pays 32.45 $/h with it and 15.50 $/h without" in dearer[0]


def test_a_refrigerator_is_returned_where_none_pays(monkeypatch):
    # The first search ends at a design dearer than the brine at 1 $/MWh. The
    # target raised there; the load was asked for, so it is searched again for
    # what serves the whole of it.
    points = iter([(0.7, 0.4, 0.95), (0.1, 0.3, 1.0)])

    def search(**_kwargs):
        return (OptimisationCandidate(0.0, next(points)),)

    monkeypatch.setattr(optimisation_adapter, "run_hpr_candidate_search", search)
    problem = _chilled_load(1.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        machine = problem.target.carnot_refrigeration(zone="P", **_ONE_STAGE)

    assert float(machine.hpr_load.cycle_cooling) == pytest.approx(1000.0)
    assert len(_dearer(caught)) == 1


def test_a_refrigerator_asked_for_takes_the_heat_that_water_could(monkeypatch):
    # The water cools 60 to 40 degC for 5.00 $/h, so no machine is the better of
    # the two designs. What it leaves to the water counts as unserved once a
    # refrigerator must serve the load.
    idle, machine = (0.2, 0.5, 0.0), (0.2, 0.5, 1.0)

    def search(*, objective, args, **_kwargs):
        def cost(point):
            design = optimisation_adapter.evaluate_hpr_candidate(
                objective=objective, point=point, args=args
            )
            return design.obj

        return (OptimisationCandidate(0.0, min((idle, machine), key=cost)),)

    monkeypatch.setattr(optimisation_adapter, "run_hpr_candidate_search", search)
    problem = _chilled_load(1.0, t_supply=60.0, t_target=40.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        target = problem.target.carnot_refrigeration(zone="P", **_ONE_STAGE)

    assert float(target.hpr_load.cycle_cooling) == pytest.approx(1000.0)
    assert "with it and 5.00 $/h without" in _dearer(caught)[0]


@pytest.mark.parametrize(
    ("limit", "cost"),
    [pytest.param(None, 12.10, id="all"), pytest.param(300.0, 12.32, id="part")],
)
def test_a_refrigerator_without_air_rejects_to_the_cases_cooling_water(
    given_design, limit, cost
):
    # 400 kW down to 0 degC is evaporated at -6 and condensed at 31, 1 K above
    # the water's return: 400 x 37 / (267.15 x 0.5) = 110.8 kW at 100 $/MWh,
    # and 510.8 kW to water at 2 $/MWh. It was refused, for want of air. Heat
    # beyond the water's limit is booked on the next cooler, at 3 $/MWh.
    given_design((0.4997, 0.25, 1.0))
    water = _utility("CW", 25.0, 30.0, 2.0) | {"dt_cont": 0.0}
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "P",
                    "name": "H",
                    "t_supply": 20.0,
                    "t_target": 0.0,
                    "heat_flow": 400.0,
                    "dt_cont": 5.0,
                }
            ],
            "utilities": [
                water | ({} if limit is None else {"maximum_heat_flow": limit}),
                _utility("Tower", 40.0, 45.0, 3.0),
                _utility("Glycol", -10.0, -9.9, 40.0),
            ],
            "options": {
                "HPR_AMBIENT_AIR_ENABLED": False,
                "COSTING_HPR_ELE_PRICE": 100.0,
            },
        },
        project_name="Works",
    )

    machine = problem.target.carnot_refrigeration(zone="P", **_ONE_STAGE)

    assert machine.hpr_details.T_cond == pytest.approx([31.0], abs=0.02)
    assert float(machine.hpr_work) == pytest.approx(110.8, abs=0.1)
    assert float(machine.utility_cost) == pytest.approx(cost, abs=5e-3)
    assert float(machine.hpr_ambient_cold) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("cycle", "design"),
    [
        ("carnot_refrigeration", (0.1, 0.3, 1.0)),
        ("vapour_compression_refrigeration", (0.1, 0.3, 0.0, 1.0, 0.0)),
    ],
)
def test_a_refrigerator_pays_for_its_water_cooled_condenser(
    given_design, monkeypatch, cycle, design
):
    # Its condenser meets the case's water. Sized as if the process took the heat,
    # which wants none here, it cost nothing.
    from OpenPinch.analysis.heat_pumps.common import shared

    coolers = []
    process_side_areas = shared.process_side_areas

    def record(*args, **kwargs):
        areas = process_side_areas(*args, **kwargs)
        coolers.append(areas[2])
        return areas

    given_design(design)
    monkeypatch.setattr(shared, "process_side_areas", record)
    problem = _chilled_load(60.0)
    problem.update_options({"HPR_AMBIENT_AIR_ENABLED": False})

    machine = getattr(problem.target, cycle)(zone="P", **_ONE_STAGE)

    details = machine.hpr_details
    # Condensing against water at 20 to 25 degC, at 2 kW/(m2 K); ammonia's
    # vapour, which is cooled first, takes more.
    warm, cold = details.T_cond[0] - 20.0, details.T_cond[0] - 25.0
    area = details.Q_water_condenser / 2.0 * math.log(warm / cold) / (warm - cold)
    assert 0.99 * area < coolers[-1] < 1.2 * area


@pytest.mark.parametrize(
    ("cycle", "design"),
    [
        ("carnot_refrigeration", (0.1, 0.3, 1.0)),
        ("vapour_compression_refrigeration", (0.1, 0.3, 0.0, 1.0, 0.0)),
    ],
)
def test_the_heat_to_cooling_water_is_part_of_the_external_utility(
    given_design, cycle, design
):
    # As the guide states the fields: the total is the work, air's part and the
    # external utility, which holds the cooling water used in place of air.
    given_design(design)
    problem = _chilled_load(60.0)
    problem.update_options({"HPR_AMBIENT_AIR_ENABLED": False})

    machine = getattr(problem.target, cycle)(zone="P", **_ONE_STAGE)

    to_water = machine.hpr_details.Q_water_condenser
    assert to_water > 1000.0
    assert machine.hpr_external_utility == pytest.approx(to_water)
    assert machine.hpr_utility_total == pytest.approx(machine.hpr_work + to_water)
