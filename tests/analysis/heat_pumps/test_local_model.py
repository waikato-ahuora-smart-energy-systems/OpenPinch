"""A heat pump's local model: work per unit of condenser heat, first order in
its two temperatures.

The free heat pump in evolution (row 10.10, the 2026-11-25 plan's row 6.2)
lets a network move a machine's condensing and evaporating temperatures
within a range; inside the network model the work is the condenser duty
times a work per unit heat that is linear in the two temperatures. Its
slopes come from finite differences of the design point evaluator, so any
evaluator behind the interface gives its own local model.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem

pytestmark = [
    pytest.mark.heat_at_electricity_price,
    pytest.mark.carnot_lift_unlimited,
]

BASIC_PINCH = "OpenPinch/tutorials/sample_cases/basic_pinch.json"


def _carnot_point():
    from OpenPinch.analysis.heat_pumps.design_point import design_point

    problem = PinchProblem(BASIC_PINCH, project_name="Local")
    target = problem.target.carnot_heat_pump(
        condensers=1, evaporators=1, maximum_restarts=0, maximum_evaluations=50
    )
    return design_point(target), target


def test_a_carnot_machines_slopes_are_the_analytic_ones():
    # Heating COP 1 + eta Te / (Tc - Te), so the work per unit heat is
    # (Tc - Te) / (Tc - (1 - eta) Te), in kelvin.
    from OpenPinch.analysis.heat_pumps.local_model import local_model

    point, target = _carnot_point()
    eta = float(target.config.hpr.eta_ii_carnot)
    Tc = point.condensers[0].temperature + 273.15
    Te = point.evaporators[0].temperature + 273.15
    D = Tc - (1.0 - eta) * Te

    model = local_model(point)

    assert model.work_per_heat == pytest.approx((Tc - Te) / D)
    # A central difference at 0.5 K is off the slope by its truncation
    # error, about 2e-6 of it here.
    assert model.d_condensing == pytest.approx(eta * Te / D**2, rel=1e-5)
    assert model.d_evaporating == pytest.approx(-eta * Tc / D**2, rel=1e-5)
