"""A cascade Carnot result is the cycle at its placed idle levels.

Idle levels (under 1 % of their side's duty) are moved to defined
temperatures after the cycle is solved, and the result reports the cycle at
those levels. Where every idle level has no duty to give, moving it changes
no duty, so the cycle need not be solved again; each sampled point's result
must equal the one solved again regardless.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.targeting import _carnot_common, cascade_carnot
from OpenPinch.analysis.heat_pumps.targeting._carnot_common import carnot_opt_setup

from .helpers import _base_args

FIELDS = ("obj", "feasibility_penalty", "w_net", "Q_ext_heat", "Q_ext_cold")


def _point(seed: int, args) -> np.ndarray:
    _x0, bounds = carnot_opt_setup(args)
    rng = np.random.default_rng(seed)
    x = np.array([rng.uniform(low, high) for low, high in bounds])
    # A split share at zero leaves its level without duty, as the search
    # often does.
    x[rng.random(x.size) < 0.3] = 0.0
    return x


def test_idle_levels_with_no_duty_to_give_are_moved_without_a_second_solve(
    monkeypatch,
):
    # The heat split gives the hot condenser nothing, so it is idle and is
    # moved; moving it can change no duty. A second solve was most of the
    # repeat solves of a default search.
    from OpenPinch.analysis.heat_pumps.cycles.carnot_cycles import (
        CascadeCarnotCycle,
    )

    args = _base_args(n_cond=2, n_evap=2, min_stage_lift=5.0)
    solves = []
    real = CascadeCarnotCycle.solve

    def counting(self, **kwargs):
        solves.append(kwargs["T_cond"])
        return real(self, **kwargs)

    monkeypatch.setattr(CascadeCarnotCycle, "solve", counting)

    result = cascade_carnot._compute_cascade_carnot_cycle_obj(
        np.array([0.1, 0.1, 0.3, 0.2, 0.0, 1.0]), args
    )

    np.testing.assert_allclose(result.T_cond, [116.0, 111.0], atol=1e-9)
    assert len(solves) == 1


def test_moving_an_empty_level_that_admits_a_heat_pump_source_solves_again(
    monkeypatch,
):
    # The empty 150 degC condenser is the only one above the 120 degC
    # evaporator, which so joins the heat pumps' source pool. Placed at
    # 55 degC it admits it no longer: the duties change (review of #737).
    from OpenPinch.analysis.heat_pumps.common.bundles import HPRParsedState
    from OpenPinch.analysis.heat_pumps.common.shared import (
        evaluate_carnot_hpr_result,
    )
    from OpenPinch.analysis.heat_pumps.cycles.carnot_cycles import (
        CascadeCarnotCycle,
    )

    args = _base_args(
        n_cond=2,
        n_evap=2,
        min_stage_lift=5.0,
        eta_ii_hpr_carnot=0.5,
        eta_ii_he_carnot=0.3,
    )
    state = HPRParsedState(
        T_cond=np.array([150.0, 50.0]),
        T_evap=np.array([120.0, 20.0]),
        Q_heat_base=180.0,
        x_heat_split=np.array([1.0, 1.0]),
        Q_heat_available=np.array([0.0, 180.0]),
        Q_cool_available=np.array([70.0, 190.0]),
    )

    def objective():
        return _carnot_common.compute_carnot_objective(
            np.zeros(1),
            args,
            topology=cascade_carnot._CASCADE_CARNOT,
            parse_state=lambda *_: state,
            cycle_cls=CascadeCarnotCycle,
            evaluate=evaluate_carnot_hpr_result,
        )

    result = objective()
    monkeypatch.setattr(
        _carnot_common,
        "_idle_levels_have_no_duty_to_give",
        lambda *_args, **_kwargs: False,
    )
    solved_again = objective()

    np.testing.assert_allclose(result.T_cond, solved_again.T_cond)
    assert result.w_net == pytest.approx(solved_again.w_net, rel=1e-9)
    np.testing.assert_allclose(result.Q_evap, solved_again.Q_evap, rtol=1e-9)


@pytest.mark.parametrize("seed", range(40))
def test_the_result_matches_the_cycle_solved_again(monkeypatch, seed):
    args = _base_args(n_cond=3, n_evap=2, min_stage_lift=5.0)
    x = _point(seed, args)

    result = cascade_carnot._compute_cascade_carnot_cycle_obj(x, args)
    monkeypatch.setattr(
        _carnot_common,
        "_idle_levels_have_no_duty_to_give",
        lambda *_args, **_kwargs: False,
        raising=False,
    )
    solved_again = cascade_carnot._compute_cascade_carnot_cycle_obj(x, args)

    assert result.success == solved_again.success
    if not result.success:
        return
    for field in FIELDS:
        assert float(getattr(result, field)) == pytest.approx(
            float(getattr(solved_again, field)), rel=1e-9, abs=1e-9
        ), field
    for field in ("T_cond", "T_evap", "Q_cond", "Q_evap"):
        np.testing.assert_allclose(
            getattr(result, field),
            getattr(solved_again, field),
            rtol=1e-9,
            atol=1e-9,
            err_msg=field,
        )
