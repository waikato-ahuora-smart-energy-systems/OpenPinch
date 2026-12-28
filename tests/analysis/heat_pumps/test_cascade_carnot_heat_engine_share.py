"""The cascade Carnot cycle runs its heat engines at the best share.

Heat-engine and recovery pairs take a share ``x`` of their duty and the heat
pumps the rest of the pools; the cycle picks the share with the least net
work. Each seeded state is checked against a dense scan of the share.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.common.encoding import (
    DutyAllocationRequest,
    StageDutyRequest,
)
from OpenPinch.analysis.heat_pumps.cycles.carnot_cycles import CascadeCarnotCycle

ETA_HPR = 0.5


def _state(seed: int, eta_he: float):
    rng = np.random.default_rng(seed)
    n_cond, n_evap = rng.integers(1, 4, size=2)
    return dict(
        T_cond=np.sort(rng.uniform(60.0, 180.0, n_cond))[::-1],
        T_evap=np.sort(rng.uniform(20.0, 150.0, n_evap))[::-1],
        Q_cond=rng.uniform(10.0, 200.0, n_cond),
        Q_evap=rng.uniform(10.0, 200.0, n_evap),
        eta_he=eta_he,
    )


def _solve(state) -> CascadeCarnotCycle:
    cycle = CascadeCarnotCycle()
    cycle.solve(
        T_cond=state["T_cond"],
        T_evap=state["T_evap"],
        duty_allocation=DutyAllocationRequest(
            heat=StageDutyRequest(
                Q_base=float(state["Q_cond"].sum()),
                x_split=np.ones_like(state["Q_cond"]),
                Q_available=state["Q_cond"],
            ),
            cool=StageDutyRequest(Q_available=state["Q_evap"]),
        ),
        eta_ii_hpr_carnot=ETA_HPR,
        eta_ii_he_carnot=state["eta_he"],
        args=SimpleNamespace(min_stage_lift=0.0, max_carnot_lift=None),
    )
    return cycle


def _scanned_least_work(state) -> float:
    """The least net work over 2001 shares, scanned again at 2001 shares
    around the best, from the cycle's own duty rules. The work can have a
    kink at its least, so one coarse scan steps over it."""
    cycle = CascadeCarnotCycle()
    cycle._T_cond, cycle._T_evap = state["T_cond"], state["T_evap"]
    is_hp = np.subtract.outer(state["T_cond"], state["T_evap"]) > 1e-6
    Qc_he, Qe_he = cycle._get_heat_engine_and_recovery_duty(
        is_on=~is_hp,
        Qc_pool=state["Q_cond"],
        Qe_pool=state["Q_evap"],
        eta_ii_he_carnot=state["eta_he"],
    )

    def work(x: float) -> float:
        Qc_hpr, Qe_hpr = cycle._get_heat_pump_duty(
            is_on=is_hp,
            Qc_pool=state["Q_cond"] - Qc_he * x,
            Qe_pool=state["Q_evap"] - Qe_he * x,
            eta_ii_hpr_carnot=ETA_HPR,
        )
        return (Qc_hpr.sum() - Qe_hpr.sum()) - (Qe_he.sum() - Qc_he.sum()) * x

    coarse = np.linspace(0.0, 1.0, 2001)
    best = coarse[int(np.argmin([work(x) for x in coarse]))]
    fine = np.linspace(max(best - 5e-4, 0.0), min(best + 5e-4, 1.0), 2001)
    return float(min(work(x) for x in np.concatenate((coarse, fine))))


def test_a_heat_engine_makes_its_share_of_the_heat_it_draws():
    """An engine from 160 to 60 degC at half the Carnot efficiency:
    0.5 x (1 - 333.15 / 433.15) = 0.11543. To give 100 kW at 60 degC it draws
    100 / (1 - 0.11543) = 113.05 kW and makes 13.05 kW of work; 0.11543 of
    the heat it gives, not of what it draws, would be 11.54."""
    from OpenPinch.analysis.heat_pumps.cycles.carnot_cycles import ParallelCarnotCycles

    cycle = ParallelCarnotCycles()
    cycle.solve(
        T_cond=np.array([60.0]),
        T_evap=np.array([160.0]),
        eta_ii_hpr_carnot=0.5,
        eta_ii_he_carnot=0.5,
        args=SimpleNamespace(
            T_hot=np.array([200.0, 100.0]),
            T_cold=np.array([80.0, 40.0]),
            eta_ii_hpr_carnot=0.5,
            eta_ii_he_carnot=0.5,
        ),
        duty_allocation=DutyAllocationRequest(
            heat=StageDutyRequest(
                Q_base=100.0, x_split=np.ones(1), Q_available=np.array([100.0])
            ),
            cool=StageDutyRequest(Q_available=np.array([1000.0])),
        ),
    )

    assert cycle.w_he.sum() == pytest.approx(13.0497, abs=1e-4)
    assert cycle.Q_evap_he.sum() == pytest.approx(113.0497, abs=1e-4)


def test_a_cycle_with_no_heat_engine_duty_scans_no_share(monkeypatch):
    # The 120 degC evaporator could feed the 80 degC condenser, but it has
    # nothing to give, so no pair takes heat-engine or recovery duty and the
    # share multiplies nothing. Every solve of a default search was so.
    def refused(*_args, **_kwargs):
        raise AssertionError("the share was scanned")

    monkeypatch.setattr(CascadeCarnotCycle, "_net_work_at_shares", refused)
    state = dict(
        T_cond=np.array([80.0]),
        T_evap=np.array([120.0, 20.0]),
        Q_cond=np.array([100.0]),
        Q_evap=np.array([0.0, 100.0]),
        eta_he=0.3,
    )

    cycle = _solve(state)

    assert cycle.solved
    assert not cycle.Q_cond_he.any() and not cycle.Q_evap_he.any()


def test_the_share_is_found_without_a_scalar_minimiser(monkeypatch):
    # scipy's bounded minimiser took about 25 calls a solve and two fifths
    # of a default Carnot search; the work is cheap to scan as arrays.
    from OpenPinch.analysis.heat_pumps.cycles import carnot_cycles

    def refused(*_args, **_kwargs):
        raise AssertionError("minimize_scalar was called")

    monkeypatch.setattr(carnot_cycles, "minimize_scalar", refused, raising=False)
    state = _state(0, 0.3)

    cycle = _solve(state)

    assert cycle.solved


@pytest.mark.parametrize("eta_he", [0.0, 0.3, 0.6])
@pytest.mark.parametrize("seed", range(20))
def test_the_heat_engines_run_at_the_share_of_least_work(seed, eta_he):
    state = _state(seed, eta_he)

    cycle = _solve(state)

    # Within 1e-6 of the duty handled: the scan's step bounds how close it
    # comes to an interior minimum.
    scale = float(state["Q_cond"].sum() + state["Q_evap"].sum())
    assert cycle.work == pytest.approx(_scanned_least_work(state), abs=1e-6 * scale)
