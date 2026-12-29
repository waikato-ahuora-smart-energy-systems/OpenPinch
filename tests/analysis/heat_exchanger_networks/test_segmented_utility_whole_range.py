"""A utility in segments is used over its whole range, as one in a line is.

H1 90 -> 40 degC at 1 kW/K gives its 50 kW to C1, 30 -> 180 degC at 2 kW/K,
and hot oil from 200 to 120 degC gives C1 the other 250 kW. By hand the
heater's mean temperature difference is 45 / ln(65 / 20) = 38.18 K and its
coefficient 1 / (1 / 5 + 1) = 0.8333 kW/m2/K, so it needs 7.858 m2. At
20 $/MWh over 8,000 h the oil costs 40,000 $/y (review finding V-33).
"""

from __future__ import annotations

import pytest

import OpenPinch.analysis.heat_exchanger_networks.duty_optimisation as module
from OpenPinch.application.problem import PinchProblem
from tests.analysis.heat_exchanger_networks.test_segmented_streams import (
    _segmented_problem,
)
from tests.support.scipy_nlp import scipy_fixed_structure_model

STRUCTURE = {"recovery": [("H1", "C1", 1)], "heaters": ["C1"], "coolers": []}


@pytest.fixture(autouse=True)
def _scipy(monkeypatch):
    original = module.FixedStructureDutyExecutor
    factory = scipy_fixed_structure_model()
    monkeypatch.setattr(
        module,
        "FixedStructureDutyExecutor",
        lambda request: original(request, model_factory=factory),
    )


def _problem(oil: dict) -> PinchProblem:
    def stream(name, supply, target, heat_flow):
        return {
            "zone": "Plant",
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": heat_flow,
            "dt_cont": 2.5,
            "htc": 1.0,
        }

    def utility(name, kind, price, **rest):
        return {
            "name": name,
            "type": kind,
            "price": price,
            "dt_cont": 2.5,
            "htc": 5.0,
            **rest,
        }

    return PinchProblem(
        {
            "streams": [
                stream("H1", 90.0, 40.0, 50.0),
                stream("C1", 30.0, 180.0, 300.0),
            ],
            "utilities": [
                utility("OIL", "Hot", 20.0, **oil),
                utility("CW", "Cold", 2.0, t_supply=15.0, t_target=20.0),
            ],
            "options": {"COSTING_ANNUAL_OP_TIME": 8000.0},
        },
        project_name="Plant",
    )


def _in_segments(first_price: float, second_price: float) -> dict:
    return {
        "segments": [
            {"t_supply": start, "t_target": end, "heat_flow": 50.0, "price": price}
            for start, end, price in (
                (200.0, 160.0, first_price),
                (160.0, 120.0, second_price),
            )
        ]
    }


@pytest.mark.parametrize("prices", [(20.0, 20.0), (30.0, 10.0), (10.0, 30.0)])
@pytest.mark.parametrize("objective", ["cost", "utility", "area"])
def test_oil_in_segments_leaves_a_heater_at_its_end(objective, prices) -> None:
    limit = {"max_hot_utility": 250.0} if objective == "area" else {}

    network = (
        _problem(_in_segments(*prices))
        .design.optimise_duties(STRUCTURE, objective=objective, **limit)
        .selected_network
    )

    heater = next(e for e in network.exchangers if e.kind.value == "hot_utility")
    outlet = heater.period_states[0].source_outlet_temperature
    assert outlet == pytest.approx(393.15, abs=1e-6)
    assert heater.area == pytest.approx(7.858, rel=1e-3)
    assert network.utility_cost == pytest.approx(40_000.0, rel=1e-6)


def _plant(heater_area: float) -> dict:
    return {
        "recovery": [{"hot": "H1", "cold": "C1", "stage": 1, "area": 5.02, "id": "E1"}],
        "heaters": [{"stream": "C1", "area": heater_area, "id": "E2"}],
        "coolers": [],
    }


OIL_IN_A_LINE = {"t_supply": 200.0, "t_target": 120.0}


@pytest.mark.parametrize("oil", [OIL_IN_A_LINE, _in_segments(20.0, 20.0)])
def test_a_rating_names_the_heater_that_is_too_small(oil) -> None:
    large = _problem(oil).design.optimise_duties(_plant(7.9), objective="rating")
    heater = next(e for e in large.selected_network.exchangers if e.area == 7.9)
    outlet = heater.period_states[0].source_outlet_temperature
    assert outlet == pytest.approx(393.15, abs=1e-6)

    # By hand 7.858 m2 are needed.
    with pytest.raises(RuntimeError, match=r"2\.36 m2 more on E2 \(5\.50 m2"):
        _problem(oil).design.optimise_duties(_plant(5.5), objective="rating")


@pytest.mark.parametrize(
    ("area", "given", "advised"), [(7.82, 0.0, 0.01), (7.4476, 0.05, 0.06)]
)
def test_a_rating_does_not_name_a_heater_half_a_percent_short(
    area, given, advised
) -> None:
    # The heater needs 7.858 m2 and has 7.82, or that with 5 % on it. The error
    # read "would run with 0.04 m2 more on E2", and "0.00 m2 more" on small
    # units whose network a solve just missed (review finding synthesis-3). The
    # tolerance advised is above the one given (limits-rating-warn-2).
    with pytest.raises(RuntimeError, match="found no solution") as raised:
        _problem(OIL_IN_A_LINE).design.optimise_duties(
            _plant(area), objective="rating", area_tolerance=given
        )

    assert "more on E2" not in str(raised.value)
    assert f"area_tolerance, such as {advised:g}," in str(raised.value)


@pytest.mark.parametrize("tolerance", [0.0, 0.05])
def test_a_rating_that_no_area_cures_advises_no_tolerance(tolerance) -> None:
    # H1 leaves 10 K above the inlet of C1, where 15 K are asked for. The error
    # advised "a small area_tolerance, such as 0.01" (review finding
    # limits-rating-warn-2).
    with pytest.raises(RuntimeError, match="found no solution") as raised:
        _problem(OIL_IN_A_LINE).design.optimise_duties(
            _plant(7.9),
            objective="rating",
            min_approach_temperature=15.0,
            area_tolerance=tolerance,
        )

    assert "area_tolerance" not in str(raised.value)


@pytest.mark.parametrize("oil", [OIL_IN_A_LINE, _in_segments(20.0, 20.0)])
def test_a_retrofit_names_the_heater_that_is_too_small(oil, monkeypatch) -> None:
    from OpenPinch.analysis.heat_exchanger_networks.models import fixed_structure
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend

    model = scipy_fixed_structure_model()
    monkeypatch.setattr(fixed_structure, "FixedStructureModel", model)
    monkeypatch.setattr(backend, "require_solver_backend", lambda _name: None)

    with pytest.raises(ValueError, match=r"2\.36 m2 more on E2 \(5\.50 m2"):
        _problem(oil).design.retrofit(_plant(5.5), max_modifications=0)


def test_an_idle_heater_on_oil_in_segments_is_removed() -> None:
    # The two streams balance, so the recovery match leaves the heater nothing
    # to do: it raised "Piecewise profile duties must be positive".
    view = _segmented_problem(segmented_utility=True).design.optimise_duties(
        {
            "recovery": [("Hot parent", "Cold parent", 1)],
            "heaters": ["Cold parent"],
            "coolers": [],
        },
        objective="utility",
        min_approach_temperature=10.0,
    )

    assert view.total_heat_recovery == pytest.approx(150.0, abs=1e-3)
    assert [e.kind.value for e in view.selected_network.exchangers] == ["recovery"]
