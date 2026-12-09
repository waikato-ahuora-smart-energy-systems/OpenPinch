"""Free streams: a stream whose temperatures shift and whose duty scales.

The free heat pump in evolution (review row 10.10, the 2026-11-25 plan's row
6.3) lets a heat pump's condenser or evaporator move inside a box. Its
supply and target temperatures shift together by a model variable within
``shift`` K either way, and its duty and heat capacity flowrate scale by a
model variable within ``scale``. A box of zero width is the model of today.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FreeStream:
    """The box a free stream moves in: its temperatures within ``shift`` K
    of the given ones, its duty within ``scale`` (lower, upper) times the
    given one."""

    shift: float = 0.0
    scale: tuple[float, float] = (1.0, 1.0)


def index_boxes(owner) -> None:
    """Hold each free stream's box by its side and position in the arrays:
    ``free_hot`` and ``free_cold``. A box of zero width is left out."""
    maps = owner.solver_arrays.axis_maps
    moving = {
        key: box
        for key, box in owner.free_streams.items()
        if box.shift != 0.0 or box.scale != (1.0, 1.0)
    }
    owner.free_hot = {
        maps["hot_process_streams"][key]: box
        for key, box in moving.items()
        if key in maps["hot_process_streams"]
    }
    owner.free_cold = {
        maps["cold_process_streams"][key]: box
        for key, box in moving.items()
        if key in maps["cold_process_streams"]
    }


def corners(owner, side: str, n: int, index: int) -> tuple[tuple[float, ...], ...]:
    """A stream's (supply, target, heat capacity flowrate, duty) at each
    corner of its box in period ``n``; today's values alone when it is
    fixed. A bound taken over a box is its largest over these."""
    if side == "hot":
        values = (
            owner.T_h_in_period[n][index],
            owner.T_h_out_period[n][index],
            owner.f_h_period[n][index],
            owner.Qtot_sh_period[n][index],
        )
        box = owner.free_hot.get(index)
    else:
        values = (
            owner.T_c_in_period[n][index],
            owner.T_c_out_period[n][index],
            owner.f_c_period[n][index],
            owner.Qtot_sc_period[n][index],
        )
        box = owner.free_cold.get(index)
    if box is None:
        return (values,)
    supply, target, cp, duty = values
    return tuple(
        (supply + shift, target + shift, cp * scale, duty * scale)
        for shift in (-box.shift, box.shift)
        for scale in box.scale
    )
