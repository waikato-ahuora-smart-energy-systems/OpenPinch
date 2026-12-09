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
