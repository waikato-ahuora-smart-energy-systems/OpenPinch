"""An ORC target prices its cooling at the case's cooling water.

Review 2026-12-16 finding 22 (row R5.1): an ORC's cooling cost change was
priced at ``COSTING_ORC_COOLING_PRICE`` (2.5 $/MWh), while the target's own
utility cost priced the same cooling at the case's cooling water.
"""

from __future__ import annotations

import warnings

import pytest

from OpenPinch import PinchProblem


def test_orc_cooling_cost_change_is_its_utility_cost_change_over_the_year():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = PinchProblem("crude_preheat_train.json")
        base = problem.target.direct_heat_integration()
        orc = problem.target.carnot_orc()
    hours = problem.master_zone.config.costing.annual_op_time

    # One design, two routes: the ORC's own costing and the change in the
    # target's utility cost (its cooling, as the power is not in it).
    assert float(orc.orc_cooling_cost_change) == pytest.approx(
        (float(orc.utility_cost) - float(base.utility_cost)) * hours, rel=1e-9
    )


def test_a_shared_orc_prices_each_periods_cooling_at_that_periods_price():
    # Codex review of #821: a shared multiperiod ORC priced the whole year's
    # cooling at the requested period's price, so the year's cost depended
    # on which period was asked for.
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Hot",
                    "t_supply": 250.0,
                    "t_target": 40.0,
                    "heat_flow": 20000.0,
                },
                {
                    "zone": "Site",
                    "name": "Cold",
                    "t_supply": 20.0,
                    "t_target": 200.0,
                    "heat_flow": 5000.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 270.0, "t_target": 269.9},
                {
                    "name": "CU",
                    "type": "Cold",
                    "t_supply": 15.0,
                    "t_target": 15.1,
                    "price": {"values": [40.0, 10.0], "unit": "$/MWh"},
                },
            ],
            "options": {
                "PROBLEM_PERIOD_IDS": ["summer", "winter"],
                "ORC_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
            },
        },
        project_name="Site",
    )

    summer, winter = (
        problem.target.carnot_orc(stages=1, maximum_iterations=20, period_id=period)
        for period in ("summer", "winter")
    )

    # One machine for the year: its cost is the same whichever period asks.
    assert float(summer.orc_cooling_cost_change) == pytest.approx(
        float(winter.orc_cooling_cost_change), rel=1e-9
    )
