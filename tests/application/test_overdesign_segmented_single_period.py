"""Overdesign finishes on a single-period case with a condensing segment
(review finding 40).

Every rating of a synthesised network failed as infeasible, so
``heat_exchanger_network(overdesign_percentage=...)`` raised "no synthesised
heat exchanger network could be fitted to every period and rated". The
rating held the network's slice areas on profiles rounded over the
condensing segment's boundaries, which displaced 0.5 % of its heat (review
finding 39); rounded over a width set by the heat capacity step, the
ratings hold.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem

pytestmark = pytest.mark.solver


def _t(value):
    return {"value": value, "unit": "degC"}


def _htc(value):
    return {"value": value, "unit": "kW/m^2/degC"}


def _case() -> dict:
    # A condensing plateau (600 kW over 1 K) in the middle of a hot stream.
    return {
        "options": {
            "COSTING_ANNUAL_OP_TIME": 8000.0,
            "COSTING_DISCOUNT_RATE": 0.0,
            "COSTING_SERVICE_LIFE": 1.0,
            "COSTING_HX_UNIT_COST": 4000.0,
            "COSTING_HX_AREA_COEFF": 500.0,
            "COSTING_HX_AREA_EXP": 0.8,
            "HENS_LOG_LEVEL": "WARNING",
        },
        "streams": [
            {
                "zone": "Plant",
                "name": "H1",
                "dt_cont": _t(5),
                "segments": [
                    {
                        "t_supply": 200.0,
                        "t_target": 150.0,
                        "heat_flow": 100.0,
                        "htc": 1.0,
                    },
                    {
                        "t_supply": 150.0,
                        "t_target": 149.0,
                        "heat_flow": 600.0,
                        "htc": 5.0,
                    },
                    {
                        "t_supply": 149.0,
                        "t_target": 100.0,
                        "heat_flow": 98.0,
                        "htc": 1.0,
                    },
                ],
            },
            {
                "zone": "Plant",
                "name": "H2",
                "t_supply": _t(120),
                "t_target": _t(60),
                "heat_flow": {"value": 180, "unit": "kW"},
                "dt_cont": _t(5),
                "htc": _htc(1.0),
            },
            {
                "zone": "Plant",
                "name": "C1",
                "t_supply": _t(90),
                "t_target": _t(190),
                "heat_flow": {"value": 750, "unit": "kW"},
                "dt_cont": _t(5),
                "htc": _htc(1.0),
            },
            {
                "zone": "Plant",
                "name": "C2",
                "t_supply": _t(30),
                "t_target": _t(110),
                "heat_flow": {"value": 200, "unit": "kW"},
                "dt_cont": _t(5),
                "htc": _htc(1.0),
            },
        ],
        "utilities": [
            {
                "name": "Steam",
                "type": "Hot",
                "t_supply": _t(250),
                "t_target": _t(249),
                "dt_cont": _t(5),
                "price": {"value": 30, "unit": "$/MWh"},
                "htc": _htc(5.0),
            },
            {
                "name": "CW",
                "type": "Cold",
                "t_supply": _t(20),
                "t_target": _t(30),
                "dt_cont": _t(5),
                "price": {"value": 2, "unit": "$/MWh"},
                "htc": _htc(1.0),
            },
        ],
    }


def test_overdesign_finishes_on_a_single_period_segmented_case() -> None:
    problem = PinchProblem(_case(), project_name="Condensing")

    design = problem.design.heat_exchanger_network(
        width=0, depth=0, overdesign_percentage=0.0
    )

    network = design.selected_network
    assert network.overdesign is not None
    assert network.overdesign.percentage == pytest.approx(0.0)
