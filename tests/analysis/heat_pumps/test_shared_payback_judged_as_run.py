"""A shared payback machine is judged period by period on what it was run on.

The capital is sunk once the machine is installed, so each period runs on its
yearly cost with its load fixed. Its objective is then in $/y, not in years,
and the final check must read it so (review of #880, payback-1 and payback-2).
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps._multiperiod import carnot
from OpenPinch.analysis.heat_pumps._multiperiod.execution import (
    solve_design_and_operate,
)
from OpenPinch.analysis.heat_pumps.common.bundles import (
    HPRBackendResult,
    HPRPeriodCase,
    MultiPeriodHPRTargetInputs,
)
from OpenPinch.contracts.hpr import HPRTargetingError
from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

from .test_hpr_component_capital import _target_inputs


def _shared_inputs(**options) -> MultiPeriodHPRTargetInputs:
    cycle = HeatPumpAndRefrigerationCycle.CascadeCarnot.value
    args = _target_inputs({"HPR_OBJECTIVE": "payback", **options})
    args.hpr_type = cycle
    return MultiPeriodHPRTargetInputs(
        period_cases=[
            HPRPeriodCase(period_id=name, period_idx=idx, weight=0.5, args=args)
            for idx, name in enumerate(("base", "peak"))
        ],
        selected_period_id="base",
        selected_period_idx=0,
        hpr_type=cycle,
        max_multi_start=1,
        bb_minimiser=args.bb_minimiser,
    )


def _shared_refrigerator() -> MultiPeriodHPRTargetInputs:
    args = _shared_inputs()
    for case in args.period_cases:
        case.args.is_heat_pumping = False
    return args


def _operation(**updates) -> HPRBackendResult:
    """A period's operation that serves its whole 50 kW for 5,000 $/y."""
    return HPRBackendResult(
        obj=5000.0,
        utility_tot=10.0,
        w_net=10.0,
        Q_ext_heat=0.0,
        Q_ext_cold=0.0,
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
        Q_cond=np.array([50.0]),
        Q_evap=np.array([40.0]),
    ).with_updates(**updates)


def _judged(args: MultiPeriodHPRTargetInputs, **periods) -> HPRBackendResult:
    """The shared design of ``periods``, which pays back in 2.7 years, as the
    final check returns it."""
    shared = _operation(obj=2.7, period_outputs=periods)
    return solve_design_and_operate(
        f_obj=None,
        x0_ls=None,
        bnds=[(0.0, 1.0)],
        args=args,
        designer=lambda **_kwargs: shared,
    )


def test_a_yearly_cost_over_1000_dollars_is_not_read_as_1000_years():
    # The peak runs for 5,000 $/y, 200 of it a penalty its year already pays.
    peak = _operation(feasibility_penalty=200.0)

    judged = _judged(_shared_inputs(), base=_operation(), peak=peak)

    assert judged.success
    assert judged.obj == 2.7


def test_a_shared_refrigerator_that_leaves_a_periods_cold_room_warm_is_refused():
    # Neither air nor water can take the 20 kW the peak's operation leaves.
    peak = _operation(Q_refrigeration=20.0)

    # The refusal says how much and when (payback-3).
    with pytest.raises(HPRTargetingError, match="In period 'peak'.* leaves 20 kW"):
        _judged(_shared_refrigerator(), base=_operation(), peak=peak)


def test_an_installed_refrigerator_is_run_with_its_cold_load_fixed(monkeypatch):
    # Told only at the end that the cold room must be served, a period would
    # pick a cheaper operation that leaves it, and the machine be refused.
    asked = {}
    monkeypatch.setattr(carnot, "operate_within", lambda **kwargs: asked.update(kwargs))

    carnot.operate_installed_carnot(
        carnot.CarnotMachine(
            condenser_duties=(50.0,), evaporator_duties=(40.0,), work=10.0
        ),
        objective=None,
        initial_points=None,
        bounds=[(0.0, 1.0)],
        args=_shared_refrigerator().period_cases[0].args,
    )

    assert asked["args"].enforce_cold_cooling
