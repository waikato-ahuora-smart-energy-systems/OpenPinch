"""The utility bill of a case with an ORC in place.

The search charges every candidate here and the finished target serves its
utilities from the same cascade: the grand composite curve with the evaporators
as sinks and the condenser's reject as a source.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np

from ...domain.configuration import Configuration, tol
from ...domain.stream import Stream
from ...domain.stream_collection import StreamCollection
from ..targeting.cooling_bill import Cooling, case_cooling, without_pockets
from ..targeting.utilities import (
    ambient_sink,
    compute_utility_cost,
    cooling_margin,
    utility_side,
    with_ambient_sink,
)
from .carnot import OrcDesign
from .inputs import OrcTargetInputs
from .profile import OrcHeatSource, share_at

__all__ = [
    "OrcBill",
    "orc_bill",
    "orc_residual_gcc",
    "orc_streams",
    "rejects_by_duty",
]


@dataclass(frozen=True, eq=False)
class OrcBill:
    """What an ORC makes of one period's utility bill.

    ``within`` charges the cooling left while it comes to no more than ``room``
    (kW), up to which a limited cooler sets the ambient price, and ``beyond``
    what is more. ``without`` is the cooling's cost ($/h) with no ORC. The
    condenser's heat goes to ambient ``by_duty`` where the cooler returns too
    warm for it, else by temperature.
    """

    within: Cooling
    beyond: Cooling
    room: float
    without: float
    annual_hours: float
    dt_cont: float
    dt_phase_change: float
    by_duty: bool

    def change(self, source: OrcHeatSource, design: OrcDesign) -> float:
        """The change of the bill ($/y) with ``design`` on ``source``."""
        dt_pc = self.dt_phase_change
        T, H = orc_residual_gcc(source.T, source.H, design, dt_pc)
        rejected = design.Q_out_total if self.by_duty else 0.0
        if not self.by_duty:
            T, H = with_condenser(
                T, H, design, dt_cont=self.dt_cont, dt_phase_change=dt_pc
            )
        T, offered = without_pockets(T[::-1], np.maximum(H, 0.0)[::-1])
        over = float(offered[0]) + rejected > self.room
        cooling = self.beyond if over else self.within
        cost, _emissions = cooling.charge(T[::-1], offered[::-1], rejected)
        return (float(cost) / 1000.0 - self.without) * self.annual_hours


def orc_bill(
    base_target, config: Configuration, inputs: OrcTargetInputs, period_idx: int
) -> OrcBill:
    """The ``OrcBill`` of ``base_target``'s utilities in a period."""
    carbon_price = float(config.costing.carbon_price)
    cold_utilities = base_target.cold_utilities
    cooling = partial(
        case_cooling,
        cold_utilities,
        config,
        period_idx,
        side=partial(
            utility_side,
            idx=period_idx,
            is_hot=False,
            is_real_temperatures=False,
            by_price=config.direct.utility_order == "price",
            carbon_price=carbon_price,
        ),
    )
    within = cooling(need=0.0)
    margin = cooling_margin(cold_utilities, period_idx)
    return OrcBill(
        within=within,
        beyond=within if margin is None else cooling(need=np.inf),
        room=np.inf
        if margin is None
        else margin.room + float(base_target.cold_utility_target),
        without=compute_utility_cost(
            cold_utilities, period_idx=period_idx, carbon_price=carbon_price
        ),
        annual_hours=float(inputs.annual_hours),
        dt_cont=float(inputs.dt_cont),
        dt_phase_change=float(inputs.dt_phase_change),
        by_duty=rejects_by_duty(
            with_ambient_sink(cold_utilities, config, period_idx),
            inputs.T_cond,
            dt_cont=inputs.dt_cont,
            dt_phase_change=inputs.dt_phase_change,
            period_idx=period_idx,
        ),
    )


def condenser_needed(cooler, dt_cont: float, *, period_idx: int) -> float:
    """The lowest temperature (degC) at which a condenser gives all its heat
    to ``cooler``: the cooler's return plus both approaches (its shifted
    maximum temperature is its return plus its own)."""
    return float(cooler.shifted_maximum_temperature[period_idx]) + float(dt_cont)


def rejects_by_duty(
    cold_utilities,
    T_cond: float,
    *,
    dt_cont: float,
    dt_phase_change: float,
    period_idx: int,
) -> bool:
    """Whether the ambient cooler returns too warm to take a condenser's heat
    by temperature (V-06)."""
    cooler = ambient_sink(cold_utilities, period_idx)
    return cooler is not None and (
        condenser_needed(cooler, dt_cont, period_idx=period_idx)
        > float(T_cond) - dt_phase_change + tol
    )


def _orc_profiles(design: OrcDesign, dt_phase_change: float):
    """Each unit's evaporator profile; a step where the design has none."""
    return design.profiles or tuple(
        ((T_s, T_s - dt_phase_change), (0.0, 1.0)) for T_s in design.T_evap_shifted
    )


def _not_on(T: np.ndarray, temperatures) -> np.ndarray:
    """Those of ``temperatures``, rising, that ``T`` has no row at."""
    extra = np.unique(np.asarray(temperatures, dtype=float))
    return extra[(np.abs(T[:, None] - extra) > tol).all(axis=0)]


def orc_columns(
    T_vals: np.ndarray,
    columns: dict,
    design: OrcDesign,
    dt_phase_change: float,
) -> tuple[np.ndarray, dict, np.ndarray]:
    """Put ``columns`` on the problem table grid plus the evaporator points.

    Returns the falling grid, the columns on it (original rows keep their
    values; inserted rows are interpolated) and the heat the ORC takes at or
    above each grid temperature.
    """
    profiles = _orc_profiles(design, dt_phase_change)
    T = np.asarray(T_vals, dtype=float)
    new_T = _not_on(T, [t for T_profile, _ in profiles for t in T_profile])
    grid = np.concatenate([T, new_T])
    order = np.argsort(-grid, kind="stable")
    grid = grid[order]
    ascending = np.argsort(T, kind="stable")
    projected = {}
    for label, values in columns.items():
        values = np.asarray(values, dtype=float)
        projected[label] = np.concatenate(
            [values, np.interp(new_T, T[ascending], values[ascending])]
        )[order]
    taken = np.zeros_like(grid)
    for (T_profile, share), Q in zip(profiles, design.Q_in, strict=True):
        taken = taken + Q * share_at(grid, np.asarray(T_profile), np.asarray(share))
    return grid, projected, taken


def orc_residual_gcc(
    T_vals: np.ndarray,
    H_net: np.ndarray,
    design: OrcDesign,
    dt_phase_change: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the GCC with the ORC evaporators as sinks, on shifted T.

    Each evaporator takes its heat along its profile, so the cascade falls by
    the heat taken at or above each temperature. Designs without profiles
    take each unit's heat over ``dt_phase_change`` below its temperature.
    """
    grid, columns, taken = orc_columns(T_vals, {"H": H_net}, design, dt_phase_change)
    return grid, columns["H"] - taken


def orc_streams(
    design: OrcDesign, *, dt_cont: float, dt_phase_change: float
) -> tuple[StreamCollection, StreamCollection]:
    """The condensers and the evaporators of ``design`` as hot and cold streams
    on real temperatures, one for each step of an evaporator's profile. A
    machine that stands idle has none."""
    hot, cold = StreamCollection(), StreamCollection()

    def add(collection, name, supply, target, heat):
        if heat > tol:
            collection.add(
                Stream(
                    name=name,
                    supply_temperature=supply,
                    target_temperature=target,
                    heat_flow=heat,
                    is_process_stream=False,
                )
            )

    T_cond = design.T_cond
    add(hot, "ORC_H1", T_cond, T_cond - dt_phase_change, design.Q_out_total)
    profiles = _orc_profiles(design, dt_phase_change)
    for unit, ((T, share), Q) in enumerate(zip(profiles, design.Q_in, strict=True), 1):
        for step, heat in enumerate(Q * np.diff(share), 1):
            warm, cool = T[step - 1] - dt_cont, T[step] - dt_cont
            add(cold, f"ORC_C{unit}_{step}", cool, warm, float(heat))
    return hot, cold


def with_condenser(
    T_vals: np.ndarray,
    H_net: np.ndarray,
    design: OrcDesign,
    *,
    dt_cont: float,
    dt_phase_change: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Add the condenser's reject to a cascade as a source at its temperature."""
    T_shifted = float(design.T_cond) - float(dt_cont)
    T_profile = (T_shifted, T_shifted - dt_phase_change)
    T = np.asarray(T_vals, dtype=float)
    H = np.asarray(H_net, dtype=float)
    new_T = _not_on(T, T_profile)
    grid = np.concatenate([T, new_T])
    order = np.argsort(-grid, kind="stable")
    ascending = np.argsort(T, kind="stable")
    values = np.concatenate([H, np.interp(new_T, T[ascending], H[ascending])])
    grid = grid[order]
    # The cascade gains the reject at and below the condenser.
    rejected = design.Q_out_total * share_at(
        grid, np.asarray(T_profile), np.asarray((0.0, 1.0))
    )
    return grid, values[order] + rejected
