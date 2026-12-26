"""A cascade's warm start sits inside every stage fluid's limits.

The default vapour compression call on ``basic_pinch`` (water over three
ammonia stages) was seeded from a Carnot target condensing at 236 degC:
both upper ammonia stages sat just below ammonia's critical point, far over
the 60 bar discharge limit, every start the search had was penalised, and the
call reported no heat pump that beats the baseline while one saves
73,796 $/y (review finding 7, row 10.1).
"""

from __future__ import annotations

from types import SimpleNamespace

import CoolProp.CoolProp as CoolProp
import numpy as np
import pytest

import OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression as hp_cascade
from OpenPinch import PinchProblem

from .helpers import _base_args

# The warm start of the default call on basic_pinch: all the heat in the
# coldest of three condensers, at the top of the sink profile.
_BASIC_PINCH_CARNOT_SEED = SimpleNamespace(
    T_cond=np.array([256.0, 246.0, 236.0]),
    T_evap=np.array([-6.01, -16.01]),
    Q_cond=np.array([0.0, 0.0, 750.0]),
    Q_evap=np.array([266.7, 0.0]),
    Q_amb_hot=0.0,
    Q_amb_cold=0.0,
)
SAMPLE_CASES = "OpenPinch/tutorials/sample_cases"
_MAX_DISCHARGE = 6.0e6
_MIN_SUCTION = 5.0e4
_MAX_RATIO = 15.0
_MIN_LIFT = 10.0
_DT_CASCADE = 5.0


def _basic_pinch_args():
    return _base_args(
        n_cond=3,
        n_evap=2,
        Q_hpr_target=750.0,
        T_cold=np.array([236.0, 150.0, 16.0]),
        H_cold=np.array([750.0, 400.0, 0.0]),
        T_hot=np.array([154.0, 60.0, -6.01]),
        H_hot=np.array([0.0, -500.0, -1000.0]),
        refrigerant_ls=["WATER", "AMMONIA", "AMMONIA", "AMMONIA"],
        max_pressure_ratio=_MAX_RATIO,
        max_discharge_pressure=_MAX_DISCHARGE,
        min_suction_pressure=_MIN_SUCTION,
        min_stage_lift=_MIN_LIFT,
        dt_cascade_hx=_DT_CASCADE,
        dt_phase_change=0.01,
    )


def _stage_temperatures(T_cond, T_evap, n_cond):
    """Each stage's condensing and evaporating temperature, hottest first.

    Stage ``i`` lifts level ``i + 1`` to level ``i``; a stage condensing in a
    cascade exchanger at an evaporator level sits ``dt_cascade_hx`` above it,
    and one evaporating below a condenser level sits that far below it.
    """
    levels = np.concatenate([T_cond, T_evap])
    stages = []
    for stage in range(levels.size - 1):
        t_cond = levels[stage] + (_DT_CASCADE if stage >= n_cond else 0.0)
        t_evap = levels[stage + 1] - (_DT_CASCADE if stage + 1 < n_cond else 0.0)
        stages.append((t_cond, t_evap))
    return stages


def test_the_basic_pinch_warm_start_is_inside_every_stage_limit():
    args = _basic_pinch_args()
    x0, _ = hp_cascade._get_cascade_hp_opt_setup(_BASIC_PINCH_CARNOT_SEED, args)

    state = hp_cascade._parse_cascade_hp_state_variables(x0, args)

    relative = 1e-6
    for fluid, (t_cond, t_evap) in zip(
        args.refrigerant_ls,
        _stage_temperatures(state.T_cond, state.T_evap, args.n_cond),
        strict=True,
    ):
        p_hi = CoolProp.PropsSI("P", "T", t_cond + 273.15, "Q", 0, fluid)
        p_lo = CoolProp.PropsSI("P", "T", t_evap + 273.15, "Q", 1, fluid)
        assert p_hi <= _MAX_DISCHARGE * (1 + relative), (fluid, t_cond)
        assert p_lo >= _MIN_SUCTION * (1 - relative), (fluid, t_evap)
        assert p_hi / p_lo <= _MAX_RATIO * (1 + relative), (fluid, t_cond, t_evap)
        assert t_cond - t_evap >= _MIN_LIFT * (1 - relative), (fluid, t_cond, t_evap)


def test_a_one_fluid_link_is_fitted_with_no_approach():
    # Stages of one fluid meet at 0 K (user 2026-12-18): the stage below the
    # 110 C evaporator level condenses at it, so the minimum lift puts the
    # next level 20 K under it, not 20 K under 115 C.
    from OpenPinch.analysis.heat_pumps.common.shared import fit_cascade_stage_limits

    args = _base_args(
        refrigerant_ls=["water", "water"], dt_cascade_hx=5.0, min_stage_lift=20.0
    )

    _, T_evap = fit_cascade_stage_limits(
        np.array([150.0]), np.array([110.0, 105.0]), args
    )

    np.testing.assert_allclose(T_evap, [110.0, 90.0])


def test_a_warm_start_is_fitted_to_the_fluids_its_stages_would_run_on():
    # Today's default Carnot levels on basic_pinch. Fitted to the positional
    # ammonia, the three lower stages were pulled under ammonia's 60 bar
    # discharge limit, to 97.9, 92.9, 82.9 and 77.9 C, far from the Carnot
    # design. Water can work every stage at the Carnot levels, so they stay.
    seed = SimpleNamespace(
        T_cond=np.array([176.0, 165.8, 155.8]),
        T_evap=np.array([141.1, 131.1]),
        Q_cond=np.array([300.0, 200.0, 250.0]),
        Q_evap=np.array([300.0, 200.0]),
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
    )
    # Sorted, as the default HPR_REFRIGERANT_SORT_ENABLED is: the listed
    # fluids are candidates, not one per stage.
    args = _basic_pinch_args()
    args.do_refrigerant_sort = True

    x0, _ = hp_cascade._get_cascade_hp_opt_setup(seed, args)

    state = hp_cascade._parse_cascade_hp_state_variables(x0, args)
    np.testing.assert_allclose(state.T_cond, [176.0, 165.8, 155.8], atol=0.05)
    np.testing.assert_allclose(state.T_evap, [141.1, 131.1], atol=0.05)


def test_a_tespy_warm_start_keeps_the_fluid_tespy_chose(monkeypatch):
    # TESPy has chosen its working fluid before the warm start; choosing
    # stage fluids again (with CoolProp) refused a weighted mixture TESPy
    # runs (review of #754).
    def must_not_choose(*_args, **_kwargs):
        raise AssertionError("TESPy keeps its chosen fluid")

    monkeypatch.setattr(hp_cascade, "stage_refrigerants", must_not_choose)
    seed = SimpleNamespace(
        T_cond=np.array([176.0, 165.8, 155.8]),
        T_evap=np.array([141.1, 131.1]),
        Q_cond=np.array([300.0, 200.0, 250.0]),
        Q_evap=np.array([300.0, 200.0]),
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
    )
    args = _basic_pinch_args()
    args.do_refrigerant_sort = True
    args.simulation_backend = "tespy"
    args.refrigerant_ls = ["WATER"] * 4

    x0, _ = hp_cascade._get_cascade_hp_opt_setup(seed, args)

    assert x0 is not None


# The review's case priced heat at the electricity price. At the case's own
# heat price (0.3 of electricity, the default since 2026-12-03) the baseline
# is 207,500 $/y; with fluids given by stage position alone no water and
# ammonia cascade beat it, and since each stage may take a listed fluid that
# can work there (2026-12-12) the default call finds 200,320 $/y at seed 0.
# Here that change took the default call from 567,444 to 286,222 $/y.
_REVIEW_PRICES = {"COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE": 1.0}
# 750 kW of heat at the electricity price and 1,000 kW of cooling water.
_NO_HEAT_PUMP_COST = 643_250.0
# The review's design polished from a hand point (G-HPC/s20); the default
# search finds 567,444 $/y here. The 1 % above it allows for another
# platform's search, not for a search stuck at no heat pump.
_POLISHED_COST = 569_454.0


@pytest.mark.performance
def test_the_default_call_on_basic_pinch_finds_its_heat_pump():
    problem = PinchProblem(f"{SAMPLE_CASES}/basic_pinch.json")

    target = problem.target.vapour_compression_heat_pump(options=_REVIEW_PRICES)

    cost = target.hpr_total_annualized_cost.value
    assert cost < _NO_HEAT_PUMP_COST
    assert cost <= _POLISHED_COST * 1.01
