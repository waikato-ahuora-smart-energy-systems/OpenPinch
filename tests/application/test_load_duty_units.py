"""A duty typed in a heat pump call is read in the case's heat flow unit."""

import pytest

from OpenPinch import PinchProblem
from OpenPinch.application._problem.accessors.target import TargetAccessor
from OpenPinch.domain.value import Value


class _Asked(Exception):
    """Stops a call once its target is asked for; carries the configuration."""


@pytest.fixture
def asked(monkeypatch):
    """The configuration that a call on a case with duties in MW asks for."""

    def stop(self, **kwargs):
        raise _Asked(kwargs["configuration"])

    monkeypatch.setattr(TargetAccessor, "_execute", stop)
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "C1",
                    "t_supply": 20.0,
                    "t_target": 80.0,
                    "heat_flow": 1.0,
                }
            ],
            "utilities": [],
            "options": {"INPUT_UNIT_HEAT_FLOW": "MW"},
        }
    )

    def ask(**load):
        with pytest.raises(_Asked) as stopped:
            problem.target.carnot_heat_pump(**load)
        return stopped.value.args[0]

    return ask


def test_a_bare_load_duty_is_in_the_heat_flow_unit_of_the_case(asked):
    # 0.4 beside duties in MW asked for 0.4 kW and left 999.6 of 1,000 kW.
    assert asked(load_duty=0.4)["HPR_LOAD_DUTY"] == pytest.approx(400.0)


def test_a_load_duty_given_as_a_value_keeps_its_unit(asked):
    # The unit was dropped: a case in MW would read Value(400, "kW") as 400 MW.
    load_duty = Value(400.0, "kW")

    assert asked(load_duty=load_duty)["HPR_LOAD_DUTY"] == pytest.approx(400.0)


def test_a_load_duty_may_carry_its_own_unit(asked):
    # A duty with a unit was a validation error.
    load_duty = {"value": 0.36, "unit": "GJ/h"}

    assert asked(load_duty=load_duty)["HPR_LOAD_DUTY"] == pytest.approx(100.0)
