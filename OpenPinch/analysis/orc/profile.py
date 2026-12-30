"""Heat available to an ORC from the process surplus below the pinch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .bill import OrcBill

__all__ = ["OrcHeatSource", "orc_heat_source_from_gcc", "share_at"]


@dataclass(frozen=True)
class OrcHeatSource:
    """The grand composite curve below the pinch, on shifted temperatures.

    ``T`` falls from the pinch to the coldest interval and ``H`` is the heat
    cascaded down through each temperature (zero at the pinch). An ORC
    evaporator is a heat sink: taking ``Q`` at shifted temperature ``T_s``
    lowers the cascade by ``Q`` at every temperature below ``T_s``, so the
    total an ORC can take at or above ``T_s`` without adding hot utility is
    the smallest cascaded heat at or below ``T_s``.
    """

    T: np.ndarray
    H: np.ndarray
    # The period's utility bill (``OrcBill``); None where an ORC's cooling has
    # a price of its own.
    bill: OrcBill | None = None

    def __post_init__(self) -> None:
        T = np.asarray(self.T, dtype=float)
        H = np.asarray(self.H, dtype=float)
        if T.ndim != 1 or T.shape != H.shape or T.size < 2:
            raise ValueError("ORC heat source needs matching T and H arrays.")
        if np.any(np.diff(T) > 0.0):
            raise ValueError("ORC heat source temperatures must fall.")
        object.__setattr__(self, "T", T)
        object.__setattr__(self, "H", np.maximum(H, 0.0))

    @property
    def T_pinch(self) -> float:
        """Shifted pinch temperature, the hottest an ORC may take heat at."""
        return float(self.T[0])

    @property
    def T_min(self) -> float:
        """Coldest shifted temperature of the surplus."""
        return float(self.T[-1])

    @property
    def surplus(self) -> float:
        """Heat rejected to cold utility below the pinch, in kW."""
        return float(self.H[-1])

    def bill_change(self, design) -> float | None:
        """The change of the utility bill ($/y) with an ORC of ``design``, or
        ``None`` where the source has no bill."""
        return None if self.bill is None else self.bill.change(self, design)

    def heat_at(self, T_s: float) -> float:
        """Cascaded heat at shifted temperature ``T_s`` (linear in T)."""
        return float(np.interp(T_s, self.T[::-1], self.H[::-1]))

    def capacity(self, T_s: float) -> float:
        """Most heat sinks at or above ``T_s`` can take without hot utility."""
        if T_s >= self.T_pinch:
            return 0.0
        below = self.H[self.T <= T_s]
        at = self.heat_at(max(T_s, self.T_min))
        return float(min(at, below.min())) if below.size else at

    def max_sink_duty(
        self,
        T_profile: np.ndarray,
        share: np.ndarray,
        taken: tuple[tuple[np.ndarray, np.ndarray, float], ...] = (),
    ) -> float:
        """Most heat a sink with this profile can take without hot utility.

        ``T_profile`` is the sink's shifted temperatures (falling) and
        ``share`` the fraction of its heat taken at or above each (0 at the
        hottest, 1 at the coldest). ``taken`` lists sinks already placed as
        ``(T_profile, share, duty)``. Both the cascade and the shares are
        linear in T between breakpoints, so checking the breakpoints is exact.
        """
        T_profile = np.asarray(T_profile, dtype=float)
        share = np.asarray(share, dtype=float)
        if T_profile.size == 0 or float(T_profile[0]) > self.T_pinch + 1e-9:
            return 0.0
        grids = [self.T, T_profile, *(np.asarray(t[0], dtype=float) for t in taken)]
        grid = np.unique(np.concatenate(grids))
        grid = grid[grid <= self.T_pinch]
        available = np.interp(grid, self.T[::-1], self.H[::-1])
        for T_j, share_j, duty_j in taken:
            available -= duty_j * share_at(grid, T_j, share_j)
        unit = share_at(grid, T_profile, share)
        mask = unit > 1e-12
        if not np.any(mask):
            return 0.0
        return float(max(np.min(available[mask] / unit[mask]), 0.0))


def share_at(T: np.ndarray, T_profile: np.ndarray, share: np.ndarray) -> np.ndarray:
    """Share of a sink's heat taken at or above each temperature in ``T``."""
    T_profile = np.asarray(T_profile, dtype=float)
    share = np.asarray(share, dtype=float)
    return np.interp(T, T_profile[::-1], share[::-1], left=1.0, right=0.0)


def orc_heat_source_from_gcc(
    T_vals: np.ndarray,
    H_net: np.ndarray,
    *,
    tol: float = 1e-6,
) -> OrcHeatSource | None:
    """Return the GCC below the pinch, or ``None`` if there is no surplus.

    ``T_vals`` are the problem table's shifted temperatures (falling) and
    ``H_net`` its grand composite curve. The pinch is the coldest zero of the
    curve, so a threshold problem with no hot utility starts at the top.
    """
    T = np.asarray(T_vals, dtype=float)
    H = np.asarray(H_net, dtype=float)
    if T.size < 2 or T.shape != H.shape:
        return None
    order = np.argsort(-T, kind="stable")
    T, H = T[order], H[order]
    zeros = np.flatnonzero(H <= tol)
    if zeros.size == 0:
        return None
    start = int(zeros[-1])
    T_below, H_below = T[start:], H[start:]
    # Collapse repeated temperatures, keeping the lowest cascaded heat.
    keep = np.ones(T_below.size, dtype=bool)
    for i in range(1, T_below.size):
        if abs(T_below[i] - T_below[i - 1]) <= tol:
            H_below[i] = min(H_below[i], H_below[i - 1])
            keep[i - 1] = False
    T_below, H_below = T_below[keep], H_below[keep]
    if T_below.size < 2 or float(H_below.max()) <= tol:
        return None
    return OrcHeatSource(T=T_below, H=H_below)
