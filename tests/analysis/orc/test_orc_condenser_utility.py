"""An ORC's condenser reject is cooling a utility must take (finding 25).

The ORC target dropped the cold utility by the whole evaporator duty and
put the condenser's duty in no utility: on basic_pinch the cold utility fell
from 1,000 to 0 kW while the ORC rejected 917 kW at 30 degC. By the rule
that net heat to ambient is charged, only the net power leaves the cooling.
"""

from __future__ import annotations

from copy import deepcopy

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.orc.carnot import OrcDesign
from OpenPinch.analysis.orc.service import _residual_utility_summary
from OpenPinch.domain.enums import TargetType
from tests.application.test_carnot_orc_target import _problem


def test_the_condenser_reject_stays_on_the_cold_utility() -> None:
    problem: PinchProblem = _problem()
    problem.target.direct_heat_integration()
    base = problem.master_zone.targets[TargetType.DI.value]
    design = OrcDesign(
        T_evap_shifted=(100.0,),
        T_evap=(95.0,),
        T_cond=30.0,
        Q_in=(1000.0,),
        W_net=(100.0,),
    )

    summary = _residual_utility_summary(
        pt=deepcopy(base.pt),
        base_target=base,
        design=design,
        dt_phase_change=0.01,
        dt_cont=5.0,
        period_idx=0,
        costing=problem.master_zone.config.costing,
    )

    assert summary["hot_utility_target"] == pytest.approx(base.hot_utility_target)
    assert summary["cold_utility_target"] == pytest.approx(
        base.cold_utility_target - design.W_net_total
    )
