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
