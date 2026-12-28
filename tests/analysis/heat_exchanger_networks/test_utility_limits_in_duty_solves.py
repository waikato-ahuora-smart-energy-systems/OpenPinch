"""A network at hand keeps to each utility's ``maximum_heat_flow``.

H1 gives its 250 kW to C1, whose other 750 kW are steam: LPS at 10 $/MWh,
limited to 300 kW, and HPS at 40. By hand 3 + 18 = 21 $/h, 174,300 $/y at
8,300 h (review finding V-66).
"""

from __future__ import annotations

import pytest

import OpenPinch.analysis.heat_exchanger_networks.duty_optimisation as module
from OpenPinch.application.problem import PinchProblem
from tests.support.scipy_nlp import scipy_fixed_structure_model


@pytest.fixture(autouse=True)
def _scipy(monkeypatch):
    original = module.FixedStructureDutyExecutor
    factory = scipy_fixed_structure_model()
    monkeypatch.setattr(
        module,
        "FixedStructureDutyExecutor",
        lambda request: original(request, model_factory=factory),
    )


def _stream(name, supply, target, heat_flow) -> dict:
    return {
        "zone": "P",
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": heat_flow,
        "dt_cont": 5.0,
        "htc": 1.0,
    }


def _utility(name, kind, supply, target, price, **limit) -> dict:
    return {
        "name": name,
        "type": kind,
        "t_supply": supply,
        "t_target": target,
        "price": price,
        "dt_cont": 5.0,
        "htc": 1.0,
        **limit,
    }


def _problem(limit: float) -> PinchProblem:
    return PinchProblem(
        {
            "streams": [
                _stream("H1", 90.0, 40.0, 250.0),
                _stream("C1", 30.0, 130.0, 1000.0),
            ],
            "utilities": [
                _utility("LPS", "Hot", 150.0, 149.9, 10.0, maximum_heat_flow=limit),
                _utility("HPS", "Hot", 200.0, 199.9, 40.0),
                _utility("CW", "Cold", 15.0, 20.0, 1.0),
            ],
        },
        project_name="P",
    )


def _steam(network) -> dict[str, float]:
    return {
        e.source_stream.split(".")[-1]: e.period_states[0].duty
        for e in network.exchangers
        if e.kind.value == "hot_utility"
    }


PLANT = {
    "recovery": [{"hot": "H1", "cold": "C1", "stage": 1, "area": 30.0, "id": "E1"}],
    "heaters": [
        {"stream": "C1", "utility": "LPS", "area": 40.0, "id": "E2"},
        {"stream": "C1", "utility": "HPS", "area": 20.0, "id": "E3"},
    ],
    "coolers": [],
}


@pytest.mark.parametrize("objective", ["cost", "rating"])
def test_a_network_takes_no_more_of_a_utility_than_its_limit(objective) -> None:
    network = (
        _problem(300.0)
        .design.optimise_duties(PLANT, objective=objective)
        .selected_network
    )

    assert _steam(network) == pytest.approx({"LPS": 300.0, "HPS": 450.0}, abs=0.01)
    assert network.utility_cost == pytest.approx(174_300.0, rel=1e-4)


def test_a_rating_names_the_utility_that_a_plant_overdraws() -> None:
    plant = PLANT | {"heaters": PLANT["heaters"][:1]}

    with pytest.raises(
        RuntimeError, match=r"LPS carries 750\.00 kW, over its limit of 300\.00 kW"
    ):
        _problem(300.0).design.optimise_duties(plant, objective="rating")


def test_a_retrofit_shows_a_plant_over_a_limit_and_lets_no_step_draw_more(
    monkeypatch,
) -> None:
    from OpenPinch.analysis.heat_exchanger_networks.models import fixed_structure
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend

    model = scipy_fixed_structure_model()
    monkeypatch.setattr(fixed_structure, "FixedStructureModel", model)
    monkeypatch.setattr(backend, "require_solver_backend", lambda _name: None)
    plant = PLANT | {"heaters": PLANT["heaters"][:1]}

    with pytest.warns(
        UserWarning, match=r"LPS carries 750\.00 kW, over its limit of 300\.00 kW"
    ):
        frontier = _problem(300.0).design.retrofit(plant, max_modifications=1).frontier

    assert _steam(frontier[0].network) == pytest.approx({"LPS": 750.0}, abs=0.01)
    assert all(_steam(d.network).get("LPS", 0.0) <= 750.01 for d in frontier)


def test_a_plant_over_a_limit_is_shown_at_the_duties_it_records(monkeypatch) -> None:
    # At LPS's old limit of 400 kW the 8.2 m2 of HPS carry the other 350. They
    # cannot carry 450, and with no limit at all LPS would take all 750.
    from OpenPinch.analysis.heat_exchanger_networks.models import fixed_structure
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend

    heaters = [PLANT["heaters"][0], PLANT["heaters"][1] | {"area": 8.2}]
    plant = (
        _problem(400.0)
        .design.optimise_duties(PLANT | {"heaters": heaters}, objective="rating")
        .selected_network
    )
    model = scipy_fixed_structure_model()
    monkeypatch.setattr(fixed_structure, "FixedStructureModel", model)
    monkeypatch.setattr(backend, "require_solver_backend", lambda _name: None)

    with pytest.warns(UserWarning, match=r"LPS carries 400\.00 kW, over its limit"):
        frontier = _problem(300.0).design.retrofit(plant, max_modifications=0).frontier

    drawn = _steam(frontier[0].network)
    assert drawn == pytest.approx({"LPS": 400.0, "HPS": 350.0}, abs=0.01)
