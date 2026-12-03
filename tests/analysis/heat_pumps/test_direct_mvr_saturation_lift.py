"""A vapour's MVR stage lift is a lift of its saturation temperature.

``mvr_stage_t_lift`` raised the superheated discharge temperature, so the
default 20 K on steam at 100 degC condensed only 4.5 K higher, for 18.2 kW
of work on 1,000 kW. As a saturation lift it condenses at 120 degC, for
about 85 kW (review finding 35, answer 8). A gas, with no condensing
temperature to raise, keeps a rise of its discharge temperature.
"""

from __future__ import annotations

import json
import os

import pytest

import OpenPinch
from OpenPinch import PinchProblem

_CASE = os.path.join(
    os.path.dirname(OpenPinch.__file__), "tutorials", "sample_cases", "process_mvr.json"
)


def _steam_at_100_c(tmp_path) -> PinchProblem:
    data = json.load(open(_CASE))
    data["streams"][0].update(
        {
            "t_supply": 100.0,
            "t_target": 99.5,
            "p_supply": 101.325,
            "heat_flow": 1000.0,
            "fluid_name": "Water",
            "fluid_phase": "vapour",
        }
    )
    path = tmp_path / "steam.json"
    path.write_text(json.dumps(data))
    return PinchProblem(str(path), project_name="Site")


def test_a_vapours_stage_lift_raises_its_saturation_temperature(tmp_path):
    from CoolProp.CoolProp import PropsSI

    component = _steam_at_100_c(tmp_path).components.add_process_mvr(
        "Evaporator vapour", liquid_injection=False, mvr_stage_t_lift=20.0
    )

    (stage, *_rest) = next(iter(component.stage_results_by_period.values()))
    condensing = PropsSI("T", "P", stage.p_out * 1000.0, "Q", 1, "Water") - 273.15
    assert condensing == pytest.approx(120.0, abs=0.05)


def test_a_supercritical_vapour_keeps_a_rise_of_its_discharge_temperature(
    tmp_path,
):
    # Water at 400 degC and 30 MPa is above its critical pressure: it has no
    # saturation temperature to raise, so the lift raises the discharge
    # temperature as a gas's does (raised by the review of #606).
    data = json.load(open(_CASE))
    data["streams"][0].update(
        {
            "t_supply": 400.0,
            "t_target": 390.0,
            "p_supply": 30000.0,
            "heat_flow": 1000.0,
            "fluid_name": "Water",
            "fluid_phase": "vapour",
        }
    )
    path = tmp_path / "supercritical.json"
    path.write_text(json.dumps(data))
    problem = PinchProblem(str(path), project_name="Site")

    component = problem.components.add_process_mvr(
        "Evaporator vapour", liquid_injection=False, mvr_stage_t_lift=20.0
    )

    (stage, *_rest) = next(iter(component.stage_results_by_period.values()))
    assert stage.t_discharge - stage.t_in == pytest.approx(20.0, abs=0.5)


def test_a_vapour_below_its_triple_point_keeps_a_rise_of_its_discharge_temperature(
    tmp_path,
):
    # Water at 0.1 kPa is below its triple-point pressure (0.61 kPa): it has
    # no liquid to condense to, so the lift raises the discharge temperature
    # (raised by the review of #606).
    data = json.load(open(_CASE))
    data["streams"][0].update(
        {
            "t_supply": 20.0,
            "t_target": 10.0,
            "p_supply": 0.1,
            "heat_flow": 10.0,
            "fluid_name": "Water",
            "fluid_phase": "vapour",
        }
    )
    path = tmp_path / "sub_triple.json"
    path.write_text(json.dumps(data))
    problem = PinchProblem(str(path), project_name="Site")

    component = problem.components.add_process_mvr(
        "Evaporator vapour", liquid_injection=False, mvr_stage_t_lift=20.0
    )

    (stage, *_rest) = next(iter(component.stage_results_by_period.values()))
    assert stage.t_discharge - stage.t_in == pytest.approx(20.0, abs=0.5)
