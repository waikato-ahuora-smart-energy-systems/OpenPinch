"""Where the heat of utilities goes: one settlement for every target.

Pure array functions: they know temperatures, kilowatts and prices, and
nothing of zones or streams, so each target can ask them.
"""

from __future__ import annotations

import numpy as np

__all__ = ["net_heat"]


def net_heat(uses, raises) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What is left of the heat that utilities give and take once raised
    steam has served every use it is hot enough for.

    ``uses`` (heat taken from utilities) and ``raises`` (heat given to them)
    are pieces ``(high, low, kW)`` at the utilities' own temperatures, each
    spread evenly over its range. Heat flows down to the uses, the nearest
    first, so what is left over is as hot as it can be. Returns the falling
    temperatures, the heat still wanted below each and the heat still on
    offer above each.
    """
    grid = np.array(
        sorted({float(t) for piece in (*uses, *raises) for t in piece[:2]})[::-1]
    )
    wanted, offered = (_by_interval(grid, pieces) for pieces in (uses, raises))
    for k in range(len(wanted)):
        for j in range(k, -1, -1):
            served = min(wanted[k], offered[j])
            wanted[k] -= served
            offered[j] -= served
            if wanted[k] <= 0.0:
                break
    return (
        grid,
        np.append(np.cumsum(wanted[::-1])[::-1], 0.0),
        np.insert(np.cumsum(offered), 0, 0.0),
    )


def _by_interval(grid: np.ndarray, pieces) -> np.ndarray:
    """The heat (kW) of ``pieces`` in each interval of the falling ``grid``."""
    upper, lower = grid[:-1], grid[1:]
    heat = np.zeros(len(upper))
    for high, low, duty in pieces:
        shared = np.clip(np.minimum(upper, high) - np.maximum(lower, low), 0.0, None)
        heat += duty * shared / (high - low)
    return heat
