"""Carnot-family HPR backend classes."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from ....domain.configuration import tol
from ....domain.stream_collection import StreamCollection
from ..common.encoding import DutyAllocationRequest
from ..common.shared import (
    calc_carnot_heat_engine_eta,
    calc_carnot_heat_pump_cop,
    compute_entropic_mean_temperature,
    satisfies_second_law,
)
from ..common.streams import get_carnot_hpr_cycle_streams

__all__ = ["CascadeCarnotCycle", "ParallelCarnotCycles"]


def _entropic_means(T: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """``compute_entropic_mean_temperature`` of ``T`` (degC) for each row of
    duties ``Q``, in K."""
    if T.var() < tol:
        return np.full(Q.shape[0], T[0] + 273.15)
    S = (Q / (T + 273.15)).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = Q.sum(axis=1) / S
    return np.where(S > 0, mean, T.mean() + 273.15)


class ParallelCarnotCycles:
    """Parallel simple Carnot heat-pump, heat-engine, and recovery stages."""

    def __init__(self):
        self._solved = False
        self._T_cond = np.empty(0, dtype=float)
        self._T_evap = np.empty(0, dtype=float)
        self._Q_cond = np.empty(0, dtype=float)
        self._Q_evap = np.empty(0, dtype=float)
        self._Q_cond_he = np.empty(0, dtype=float)
        self._Q_evap_he = np.empty(0, dtype=float)
        self._w_hpr = np.empty(0, dtype=float)
        self._w_he = np.empty(0, dtype=float)
        self._heat_recovery = 0.0
        self._Q_evap_hpr = 0.0
        self._penalty = np.empty(0, dtype=float)
        self._lift_excess = 0.0
        self._args: Any = None

    @property
    def solved(self) -> bool:
        return self._solved

    @property
    def T_cond(self) -> np.ndarray:
        return self._T_cond

    @property
    def T_evap(self) -> np.ndarray:
        return self._T_evap

    @property
    def Q_heat(self) -> np.ndarray:
        return self._Q_cond

    @property
    def Q_cool(self) -> np.ndarray:
        return self._Q_evap

    @property
    def Q_cond(self) -> np.ndarray:
        return self._Q_cond

    @property
    def Q_evap(self) -> np.ndarray:
        return self._Q_evap

    @property
    def Q_cond_he(self) -> np.ndarray:
        return self._Q_cond_he

    @property
    def Q_evap_he(self) -> np.ndarray:
        return self._Q_evap_he

    @property
    def w_hpr(self) -> np.ndarray:
        return self._w_hpr

    @property
    def w_he(self) -> np.ndarray:
        return self._w_he

    @property
    def heat_recovery(self) -> float:
        return self._heat_recovery

    @property
    def work(self) -> float:
        return float(self._w_hpr.sum() - self._w_he.sum())

    @property
    def work_arr(self) -> np.ndarray:
        return self._w_hpr - self._w_he

    @property
    def penalty(self) -> np.ndarray:
        return self._penalty

    @property
    def lift_excess(self) -> float:
        """Duty carried past ``max_carnot_lift`` times its relative excess."""
        return self._lift_excess

    @property
    def COP_h(self) -> float:
        w_hpr = float(self._w_hpr.sum())
        return float(self._Q_cond.sum() / w_hpr) if w_hpr > tol else 0.0

    @property
    def COP_c(self) -> float:
        # Only heat-pump stages take compressor work; recovery and heat-engine
        # stages would inflate the ratio.
        w_hpr = float(self._w_hpr.sum())
        return float(self._Q_evap_hpr / w_hpr) if w_hpr > tol else 0.0

    @property
    def eta_he(self) -> float:
        q_cond = float(self._Q_cond.sum())
        return float(self._w_he.sum() / (q_cond + 1e-6)) if q_cond != 0 else 0.0

    def solve(
        self,
        *,
        T_cond: np.ndarray,
        T_evap: np.ndarray,
        duty_allocation: DutyAllocationRequest,
        eta_ii_hpr_carnot: float,
        eta_ii_he_carnot: float,
        args: Any,
    ) -> float:
        self._solved = False
        self._args = args
        self._T_cond = T_cond
        self._T_evap = T_evap
        allocation = duty_allocation.heat.allocate("heat")
        Q_cond = allocation.Q_model
        Q_cool_available = np.maximum(duty_allocation.cool.Q_available, 0.0)
        if self._T_cond.size != self._T_evap.size or Q_cond.size != self._T_cond.size:
            raise ValueError("Parallel Carnot stage arrays must have matching sizes.")
        if Q_cool_available.size != self._T_evap.size:
            raise ValueError("Q_cool_available must match Carnot stage count.")

        # Duty above availability is capped (and stages scaled to their
        # source below); capped designs are valid, so no stage is penalised.
        self._penalty = np.zeros_like(Q_cond)
        self._Q_cond_he = np.zeros_like(Q_cond)
        self._Q_evap_he = np.zeros_like(Q_cond)
        Qc_hx = np.zeros_like(Q_cond)
        Qe_hx = np.zeros_like(Q_cond)
        Qc_hpr = np.zeros_like(Q_cond)
        Qe_hpr = np.zeros_like(Q_cond)
        self._w_hpr = np.zeros_like(Q_cond)
        self._w_he = np.zeros_like(Q_cond)

        T_diff = self._T_cond - self._T_evap
        T_cond_abs = self._T_cond + 273.15
        T_evap_abs = self._T_evap + 273.15

        is_hp = T_diff >= tol
        if np.any(is_hp):
            cop_hp = calc_carnot_heat_pump_cop(
                T_cond_abs[is_hp],
                T_evap_abs[is_hp],
                eta_ii_hpr_carnot,
            )
            Qc_hpr[is_hp] = Q_cond[is_hp]
            self._w_hpr[is_hp] = Qc_hpr[is_hp] / cop_hp
            Qe_hpr[is_hp] = Qc_hpr[is_hp] - self._w_hpr[is_hp]

        is_he = (T_diff <= -tol) & (eta_ii_he_carnot >= tol)
        if np.any(is_he):
            eff_he = calc_carnot_heat_engine_eta(
                T_evap_abs[is_he],
                T_cond_abs[is_he],
                eta_ii_he_carnot,
            )
            self._Q_cond_he[is_he] = Q_cond[is_he]
            self._w_he[is_he] = self._Q_cond_he[is_he] * eff_he / (1 - eff_he)
            self._Q_evap_he[is_he] = self._Q_cond_he[is_he] + self._w_he[is_he]

        is_hx = ((T_diff > -tol) | (eta_ii_he_carnot < tol)) & (T_diff < tol)
        if np.any(is_hx):
            Qc_hx[is_hx] = Q_cond[is_hx]
            Qe_hx[is_hx] = Qc_hx[is_hx]

        Q_allocated = 0.0
        # Each stage's availability is the source heat between it and the
        # stage above, so a stage reaches what has passed every stage down
        # to it, less what the stages above took.
        Q_reachable = 0.0
        for i in np.argsort(-self._T_evap, kind="stable"):
            Q_reachable += Q_cool_available[i]
            Q_stage = self._Q_evap_he[i] + Qe_hx[i] + Qe_hpr[i]
            if Q_stage < tol:
                self._Q_cond_he[i] = 0.0
                self._Q_evap_he[i] = 0.0
                Qc_hx[i] = 0.0
                Qe_hx[i] = 0.0
                Qc_hpr[i] = 0.0
                Qe_hpr[i] = 0.0
                self._w_he[i] = 0.0
                self._w_hpr[i] = 0.0
                continue

            Q_available = Q_reachable - Q_allocated
            scale = 0.0 if Q_available < tol else min(Q_available / Q_stage, 1.0)
            self._Q_cond_he[i] *= scale
            self._Q_evap_he[i] *= scale
            Qc_hx[i] *= scale
            Qe_hx[i] *= scale
            Qc_hpr[i] *= scale
            Qe_hpr[i] *= scale
            self._w_he[i] *= scale
            self._w_hpr[i] *= scale
            Q_allocated += self._Q_evap_he[i] + Qe_hx[i] + Qe_hpr[i]

        self._Q_cond = self._Q_cond_he + Qc_hx + Qc_hpr
        self._Q_evap = self._Q_evap_he + Qe_hx + Qe_hpr
        self._heat_recovery = float(Qc_hx.sum())
        self._Q_evap_hpr = float(Qe_hpr.sum())
        # A heat pump lifting more than the maximum is penalised by the duty
        # it carries times its relative excess, as a cascade stage is
        # (review finding 28).
        max_lift = getattr(args, "max_carnot_lift", None)
        self._lift_excess = 0.0
        if max_lift is not None:
            self._penalty = np.minimum(Qc_hpr, Qe_hpr) * np.maximum(
                T_diff / float(max_lift) - 1.0, 0.0
            )
            self._lift_excess = float(self._penalty.sum())
        self._solved = bool(
            np.isclose(
                self._Q_cond.sum() + self._w_he.sum(),
                self._Q_evap.sum() + self._w_hpr.sum(),
                atol=tol,
            )
        ) and satisfies_second_law(
            self._T_cond, self._Q_cond, self._T_evap, self._Q_evap
        )
        return self.work

    def build_stream_collection(self) -> StreamCollection:
        if self._args is None:
            return StreamCollection()
        return get_carnot_hpr_cycle_streams(
            self._T_cond,
            self._Q_cond,
            self._T_evap,
            self._Q_evap,
            self._args,
        )


class CascadeCarnotCycle:
    """Cascade Carnot backend with shared solve-state properties."""

    def __init__(self):
        self._solved = False
        self._T_cond = np.empty(0, dtype=float)
        self._T_evap = np.empty(0, dtype=float)
        self._Q_cond = np.empty(0, dtype=float)
        self._Q_evap = np.empty(0, dtype=float)
        self._Q_cond_he = np.empty(0, dtype=float)
        self._Q_evap_he = np.empty(0, dtype=float)
        self._w_hpr = 0.0
        self._w_he = 0.0
        self._cop = 1.0
        self._cop_c = 1.0
        self._penalty = np.empty(0, dtype=float)
        self._lift_excess = 0.0
        self._args: Any = None

    @property
    def solved(self) -> bool:
        return self._solved

    @property
    def T_cond(self) -> np.ndarray:
        return self._T_cond

    @property
    def T_evap(self) -> np.ndarray:
        return self._T_evap

    @property
    def Q_heat(self) -> np.ndarray:
        return self._Q_cond

    @property
    def Q_cool(self) -> np.ndarray:
        return self._Q_evap

    @property
    def Q_cond(self) -> np.ndarray:
        return self._Q_cond

    @property
    def Q_evap(self) -> np.ndarray:
        return self._Q_evap

    @property
    def Q_cond_he(self) -> np.ndarray:
        return self._Q_cond_he

    @property
    def Q_evap_he(self) -> np.ndarray:
        return self._Q_evap_he

    @property
    def w_hpr(self) -> float:
        return self._w_hpr

    @property
    def w_he(self) -> float:
        return self._w_he

    @property
    def heat_recovery(self) -> np.ndarray:
        return self._Q_cond_he

    @property
    def work(self) -> float:
        return float(self._w_hpr - self._w_he)

    @property
    def work_arr(self) -> np.ndarray:
        return np.array([self.work], dtype=float)

    @property
    def penalty(self) -> np.ndarray:
        return self._penalty

    @property
    def lift_excess(self) -> float:
        """Duty carried past ``max_carnot_lift`` times its relative excess."""
        return self._lift_excess

    @property
    def COP_h(self) -> float:
        return self._cop

    @property
    def COP_c(self) -> float:
        return self._cop_c

    def solve(
        self,
        *,
        T_cond: np.ndarray,
        T_evap: np.ndarray,
        duty_allocation: DutyAllocationRequest,
        eta_ii_hpr_carnot: float,
        eta_ii_he_carnot: float,
        args: Any,
    ) -> float:
        self._solved = False
        self._args = args
        self._T_cond = T_cond
        self._T_evap = T_evap
        heat_allocation = duty_allocation.heat.allocate("heat")
        Q_cond = heat_allocation.Q_model
        Q_evap = np.maximum(duty_allocation.cool.Q_available, 0.0)
        if Q_cond.size != self._T_cond.size or Q_evap.size != self._T_evap.size:
            raise ValueError("Cascade Carnot pool sizes are inconsistent.")
        # Duty above availability is capped; the capped design is not penalised.
        T_diff = np.subtract.outer(self._T_cond, self._T_evap)
        is_hp = T_diff > tol
        self._Q_cond_he, self._Q_evap_he = self._get_heat_engine_and_recovery_duty(
            is_on=~is_hp,
            Qc_pool=Q_cond,
            Qe_pool=Q_evap,
            eta_ii_he_carnot=eta_ii_he_carnot,
        )

        # With no heat-engine or recovery duty the share multiplies nothing.
        if self._Q_cond_he.any() or self._Q_evap_he.any():
            share = self._least_work_share(
                is_hp=is_hp,
                Q_cond=Q_cond,
                Q_evap=Q_evap,
                eta_ii_hpr_carnot=eta_ii_hpr_carnot,
            )
            self._Q_cond_he *= share
            self._Q_evap_he *= share

        Qc_hpr, Qe_hpr = self._get_heat_pump_duty(
            is_on=is_hp,
            Qc_pool=Q_cond - self._Q_cond_he,
            Qe_pool=Q_evap - self._Q_evap_he,
            eta_ii_hpr_carnot=eta_ii_hpr_carnot,
        )
        self._w_he = float(self._Q_evap_he.sum() - self._Q_cond_he.sum())
        self._w_hpr = float(Qc_hpr.sum() - Qe_hpr.sum())
        self._cop = float(Qc_hpr.sum() / self._w_hpr) if self._w_hpr > 0 else 1.0
        self._cop_c = float(Qe_hpr.sum() / self._w_hpr) if self._w_hpr > 0 else 1.0
        self._Q_cond = Qc_hpr + self._Q_cond_he
        self._Q_evap = Qe_hpr + self._Q_evap_he
        self._penalty = self._stage_lift_violations(
            float(getattr(args, "min_stage_lift", 0.0) or 0.0),
            getattr(args, "max_carnot_lift", None),
        )
        self._solved = bool(
            np.isclose(
                self._Q_cond_he.sum() + Qc_hpr.sum() + self._w_he,
                self._Q_evap_he.sum() + Qe_hpr.sum() + self._w_hpr,
                atol=tol,
            )
        ) and satisfies_second_law(
            self._T_cond, self._Q_cond, self._T_evap, self._Q_evap
        )
        return self.work

    def move_idle_levels(self, *, T_cond: np.ndarray, T_evap: np.ndarray) -> None:
        """Move the solved cycle's levels to ``T_cond`` and ``T_evap``, for
        levels the cycle gives no duty wherever they are: every duty and the
        work stand, and the stage lifts and second-law check follow the move.
        """
        self._T_cond, self._T_evap = T_cond, T_evap
        self._penalty = self._stage_lift_violations(
            float(getattr(self._args, "min_stage_lift", 0.0) or 0.0),
            getattr(self._args, "max_carnot_lift", None),
        )
        self._solved = self._solved and satisfies_second_law(
            self._T_cond, self._Q_cond, self._T_evap, self._Q_evap
        )

    def _stage_lift_violations(
        self, min_lift: float, max_lift: float | None = None
    ) -> np.ndarray:
        """Return each cascade stage's shortfall from ``min_lift``, and its
        excess over ``max_lift`` (``None``: no limit), in kW.

        The levels form one chain in layout order (condensers, then
        evaporators, each hottest first) and each stage lifts from one level
        to the next. A stage carries at most the condenser duty above it and
        the evaporator duty below it, the smaller of the two; one lifting
        less than ``min_lift`` is penalised by that duty times its relative
        shortfall, as a vapour compression stage is. A stage that carries
        nothing is not penalised. One lifting more than ``max_lift`` is
        penalised by that duty times its relative excess: a Carnot cycle has
        a COP at any lift, which no machine has (review finding 28).
        """
        T = np.concatenate([self._T_cond, self._T_evap])
        Q_above = np.cumsum(np.concatenate([self._Q_cond, np.zeros_like(self._T_evap)]))
        Q_below = np.cumsum(
            np.concatenate([np.zeros_like(self._T_cond), self._Q_evap])[::-1]
        )[::-1]
        carried = np.minimum(Q_above[:-1], Q_below[1:])
        lift = T[:-1] - T[1:]
        violation = np.zeros_like(carried)
        self._lift_excess = 0.0
        if min_lift > 0.0:
            violation += np.maximum(1.0 - lift / min_lift, 0.0)
        if max_lift is not None:
            excess = carried * np.maximum(lift / float(max_lift) - 1.0, 0.0)
            self._lift_excess = float(excess.sum())
            return carried * violation + excess
        return carried * violation

    def _least_work_share(
        self,
        *,
        is_hp: np.ndarray,
        Q_cond: np.ndarray,
        Q_evap: np.ndarray,
        eta_ii_hpr_carnot: float,
    ) -> float:
        """The share of the heat-engine and recovery duty with the least net
        work, the heat pumps taking what is left of the pools.

        The work is scanned at 101 shares, then three more times at 101
        shares between the best one's neighbours (to about 4e-6). It can have
        a kink at its least, and is often flat; of equal least works the
        largest share is taken.
        """
        low, high = 0.0, 1.0
        for _ in range(4):
            shares = np.linspace(low, high, 101)
            work = self._net_work_at_shares(
                shares,
                is_hp=is_hp,
                Q_cond=Q_cond,
                Q_evap=Q_evap,
                eta_ii_hpr_carnot=eta_ii_hpr_carnot,
            )
            tie = 1e-12 * max(1.0, float(np.abs(work).max()))
            best = int(np.flatnonzero(work <= work.min() + tie)[-1])
            low, high = shares[max(best - 1, 0)], shares[min(best + 1, 100)]
        return float(shares[best])

    def _net_work_at_shares(
        self,
        shares: np.ndarray,
        *,
        is_hp: np.ndarray,
        Q_cond: np.ndarray,
        Q_evap: np.ndarray,
        eta_ii_hpr_carnot: float,
    ) -> np.ndarray:
        """``_get_heat_pump_duty``'s work less the heat engines' at each share."""
        w_he = (self._Q_evap_he.sum() - self._Q_cond_he.sum()) * shares
        w_hpr = np.zeros_like(shares)
        if np.any(is_hp) and 0.0 < eta_ii_hpr_carnot <= 1.0:
            i_c, i_e = self._get_unique_idx(is_hp)
            Qc = Q_cond[i_c] - np.outer(shares, self._Q_cond_he[i_c])
            Qe = Q_evap[i_e] - np.outer(shares, self._Q_evap_he[i_e])
            Qc_sum, Qe_sum = Qc.sum(axis=1), Qe.sum(axis=1)
            T_h = _entropic_means(self._T_cond[i_c], Qc)
            T_l = _entropic_means(self._T_evap[i_e], Qe)
            on = (Qc_sum * Qe_sum > tol) & (T_h > T_l)
            with np.errstate(divide="ignore", invalid="ignore"):
                cop = np.asarray(
                    calc_carnot_heat_pump_cop(T_h, T_l, eta_ii_hpr_carnot), float
                )
                Qe_used = np.minimum(Qe_sum, Qc_sum * (cop - 1.0) / cop)
                w_hpr = np.where(on, Qe_used / (cop - 1.0), 0.0)
        return w_hpr - w_he

    def _get_unique_idx(self, is_on: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        i_c, i_e = np.nonzero(is_on)
        return np.unique(i_c), np.unique(i_e)

    def _get_heat_engine_and_recovery_duty(
        self,
        *,
        is_on: np.ndarray,
        Qc_pool: np.ndarray,
        Qe_pool: np.ndarray,
        eta_ii_he_carnot: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Allocate heat-engine and recovery duty pair by pair.

        Heat only moves downhill, from an evaporator to a condenser at or
        below its temperature (``is_on[i_c, i_e]``). Condensers are served
        hottest first, each from the coolest evaporator hot enough for it, so
        hot sources stay free for the condensers only they can serve. With a
        heat-engine efficiency the pair earns work between its own two
        temperatures; otherwise it is plain heat recovery.
        """
        Qc_he = np.zeros_like(Qc_pool)
        Qe_he = np.zeros_like(Qe_pool)
        Qc_left = np.maximum(np.asarray(Qc_pool, dtype=float), 0.0)
        Qe_left = np.maximum(np.asarray(Qe_pool, dtype=float), 0.0)
        use_engine = 1 >= eta_ii_he_carnot > 0
        for i_c in np.argsort(-self._T_cond, kind="stable"):
            on_evap = np.flatnonzero(is_on[i_c])
            for i_e in on_evap[np.argsort(self._T_evap[on_evap], kind="stable")]:
                if Qc_left[i_c] <= tol:
                    break
                if Qe_left[i_e] <= tol:
                    continue
                eta_he = (
                    calc_carnot_heat_engine_eta(
                        self._T_evap[i_e] + 273.15,
                        self._T_cond[i_c] + 273.15,
                        eta_ii_he_carnot,
                    )
                    if use_engine
                    else 0.0
                )
                Qe_used = min(Qe_left[i_e], Qc_left[i_c] / (1.0 - eta_he))
                Qc_used = Qe_used * (1.0 - eta_he)
                Qc_he[i_c] += Qc_used
                Qe_he[i_e] += Qe_used
                Qc_left[i_c] -= Qc_used
                Qe_left[i_e] -= Qe_used
        return Qc_he, Qe_he

    def _get_heat_pump_duty(
        self,
        *,
        is_on: np.ndarray,
        Qc_pool: np.ndarray,
        Qe_pool: np.ndarray,
        eta_ii_hpr_carnot: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        Qc_hpr = np.zeros_like(Qc_pool)
        Qe_hpr = np.zeros_like(Qe_pool)
        if np.any(is_on):
            i_c, i_e = self._get_unique_idx(is_on)
            Qc_pool_sum, Qe_pool_sum = Qc_pool[i_c].sum(), Qe_pool[i_e].sum()
            if (Qc_pool_sum * Qe_pool_sum > tol) and (1 >= eta_ii_hpr_carnot >= 0):
                T_h = compute_entropic_mean_temperature(
                    self._T_cond[i_c],
                    Qc_pool[i_c],
                )
                T_l = compute_entropic_mean_temperature(
                    self._T_evap[i_e],
                    Qe_pool[i_e],
                )
                if T_h > T_l and eta_ii_hpr_carnot > 0.0:
                    cop = calc_carnot_heat_pump_cop(T_h, T_l, eta_ii_hpr_carnot)
                    Qe_used = min(Qe_pool_sum, Qc_pool_sum * (cop - 1.0) / cop)
                    w_hpr = Qe_used / (cop - 1.0)
                    Qc_used = Qe_used + w_hpr
                    Qc_hpr[i_c] = Qc_pool[i_c] * (Qc_used / Qc_pool_sum)
                    Qe_hpr[i_e] = Qe_pool[i_e] * (Qe_used / Qe_pool_sum)
        return Qc_hpr, Qe_hpr

    def build_stream_collection(self) -> StreamCollection:
        if self._args is None:
            return StreamCollection()
        return get_carnot_hpr_cycle_streams(
            self._T_cond,
            self._Q_cond,
            self._T_evap,
            self._Q_evap,
            self._args,
        )
