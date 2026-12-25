"""An air-source heat pump that must serve its whole load is found."""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem


def _value(value: float, unit: str) -> dict:
    return {"value": value, "unit": unit}


def test_one_condenser_on_air_serves_a_fixed_heating_load():
    # 1,000 kW of space heating from 34 to 44 degC, with no waste heat: air is
    # the source. The search stopped a millionth short of the load, and the
    # target refused the design for the heat it left.
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Space heating",
                    "t_supply": _value(34.0, "degC"),
                    "t_target": _value(44.0, "degC"),
                    "heat_flow": _value(1000.0, "kW"),
                    "dt_cont": _value(5.0, "delta_degC"),
                    "htc": _value(1.0, "kW/m^2/K"),
                }
            ],
            "utilities": [
                {
                    "name": "Steam",
                    "type": "Hot",
                    "t_supply": _value(150.0, "degC"),
                    "t_target": _value(149.0, "degC"),
                    "dt_cont": _value(5.0, "delta_degC"),
                    "htc": _value(5.0, "kW/m^2/K"),
                    "price": _value(90.0, "$/MWh"),
                }
            ],
            "options": {"HPR_ENFORCE_HEATING_DUTY": True},
        },
        project_name="Site",
    )

    target = problem.target.vapour_compression_heat_pump(
        refrigerants=["ammonia"],
        condensers=1,
        evaporators=1,
        maximum_evaluations=150,
    )

    assert sum(target.hpr_details.Q_heat) == pytest.approx(1000.0, rel=1e-7)
