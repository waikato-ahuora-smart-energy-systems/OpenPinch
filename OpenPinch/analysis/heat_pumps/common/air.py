"""Ambient air and cooling water as utilities inside an HPR heat cascade.

Air can take heat from the cascade at or above its sink temperature and
give heat at or below its source temperature. How much it takes or gives is
an outcome of the cascade, not a decision: air that is not needed is simply
not used, so it never creates a utility demand. Cooling water, when given,
then takes what heat it can at its own level; whatever is left at the bottom
of the cascade needs refrigeration.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "CascadeWithAir",
    "ambient_sink_temperature",
    "ambient_source_temperature",
    "cascade_with_air",
    "process_air_sink_temperature",
    "process_air_source_temperature",
    "cooling_water_sink_temperature",
    "utility_bands",
]


def ambient_source_temperature(args) -> float:
    """Temperature at or below which air can supply heat to the machine.

    The machine's levels are at their real temperatures and the cascade's
    hot background is shifted down by ``HPR_DT_CONT``; air as a source is
    shifted down by its own contribution and that, so a machine stands off
    air by the sum of both (review finding 37).
    """
    return (
        float(args.T_env)
        - float(getattr(args, "dt_env_cont", 0.0))
        - float(getattr(args, "dtcont_hp", 0.0))
    )


def ambient_sink_temperature(args) -> float:
    """Temperature at or above which air can take heat from the machine,
    its own contribution and ``HPR_DT_CONT`` above ``ENV_TEMPERATURE``."""
    return (
        float(args.T_env)
        + float(getattr(args, "dt_env_cont", 0.0))
        + float(getattr(args, "dtcont_hp", 0.0))
    )


def water_sink_temperature(args) -> float | None:
    """Temperature at or above which the case's cooling water can take heat
    from a refrigerator's condensers: where it returns, its own contribution
    and ``HPR_DT_CONT`` above; ``None`` for a heat pump and without water."""
    water = getattr(getattr(args, "bill", None), "water", None)
    if water is None or getattr(args, "is_heat_pumping", True):
        return None
    return water.level + float(getattr(args, "dtcont_hp", 0.0))


def process_air_source_temperature(args) -> float:
    """Temperature at or below which air can warm a cold process stream.

    The cold process background is already shifted up by ``HPR_DT_CONT``, so
    air beside the process stands off it by its own contribution alone; the
    sum is the machine's standoff (raised by the review of #607).
    """
    return float(args.T_env) - float(getattr(args, "dt_env_cont", 0.0))


def process_air_sink_temperature(args) -> float:
    """Temperature at or above which air can cool a hot process stream, its
    own contribution above ``ENV_TEMPERATURE`` (the hot background is
    already shifted down by ``HPR_DT_CONT``)."""
    return float(args.T_env) + float(getattr(args, "dt_env_cont", 0.0))


def cooling_water_sink_temperature(args) -> float | None:
    """Shifted temperature at or above which cooling water can take heat.

    Returns ``None`` when no cooling water is defined.
    """
    if getattr(args, "T_cooling_water", None) is None:
        return None
    return (
        float(args.T_cooling_water)
        + float(getattr(args, "dt_cooling_water", 0.0))
        - float(getattr(args, "dtcont_hp", 0.0))
    )


@dataclass(frozen=True)
class CascadeWithAir:
    """External duties of a heat cascade after ambient air is used.

    ``Q_ext_top`` is the heat still needed at the top of the cascade and
    ``Q_ext_bottom`` the heat still to be removed at the bottom, after air
    and any cooling water. ``Q_air_source`` is the heat air supplies,
    ``Q_air_sink`` the heat air takes and ``Q_cooling_water`` the heat cooling
    water takes. ``flows`` is the heat (kW) that runs down through each of the
    falling ``temperatures`` once air has given its heat, before any is taken.
    """

    Q_ext_top: float
    Q_ext_bottom: float
    Q_air_source: float
    Q_air_sink: float
    Q_cooling_water: float = 0.0
    temperatures: np.ndarray | None = field(default=None, compare=False)
    flows: np.ndarray | None = field(default=None, compare=False)


# Utility levels are modelled as narrow bands, usually 0.1 K. One on an air or
# cooling-water level ends just past it, so it counts as at the level; otherwise
# its width would move the whole duty to a dearer service.
UTILITY_BAND_MAX_SPAN_K = 0.1 + 1e-6


def utility_bands(T: np.ndarray) -> list[tuple[float, float]]:
    """Return the narrow steps of a descending utility background profile."""
    T = np.asarray(T, dtype=float)
    return [
        (float(hi), float(lo))
        for hi, lo in zip(T[:-1], T[1:])
        if 0.0 < hi - lo <= UTILITY_BAND_MAX_SPAN_K
    ]


def cascade_with_air(
    T: np.ndarray,
    H_net: np.ndarray,
    *,
    T_air_source: float | None,
    T_air_sink: float | None,
    T_cooling_water: float | None = None,
    utility_bands: Sequence[tuple[float, float]] = (),
    air: bool = True,
    water_first: bool = False,
) -> CascadeWithAir:
    """Place ambient air in a feasible cascade and return external duties.

    ``T`` descends and ``H_net`` is the heat flowing down through each
    temperature, with ``H_net[0]`` the heat needed at the top and
    ``H_net[-1]`` the heat left at the bottom (both non-negative). Supplying
    heat at a level lowers every flow above it, and rejecting heat at a level
    lowers every flow below it, so each is limited by the smallest flow on
    its side. Air heat can only meet deficits below its level, and air can
    only take heat released above its level, so heat merely passing through
    the cascade is never swapped for air. Air first supplies heat, which
    saves the dearer hot utility, then takes heat from what flows on.
    Cooling water at ``T_cooling_water`` then takes heat the same way from
    what is left, or ``water_first`` before air takes any. A level inside
    one of ``utility_bands``, each ``(upper, lower)``,
    moves to the end of that band, so the band counts as at the level. With
    ``air`` false no air is placed and only cooling water acts; air without a
    ``T_air_source`` supplies nothing and without a ``T_air_sink`` takes none.
    """
    T = np.asarray(T, dtype=float)
    H_net = np.maximum(np.asarray(H_net, dtype=float), 0.0)
    if T.size == 0:
        return CascadeWithAir(0.0, 0.0, 0.0, 0.0)

    if T_air_source is not None:
        T_air_source = _level_covering_band(T_air_source, utility_bands, is_source=True)
    if T_air_sink is not None:
        T_air_sink = _level_covering_band(T_air_sink, utility_bands)
    if T_cooling_water is not None:
        T_cooling_water = _level_covering_band(T_cooling_water, utility_bands)
    levels = tuple(
        level
        for level in (T_air_source, T_air_sink, T_cooling_water)
        if level is not None
    )
    T_grid, H_grid = _with_levels(T, H_net, levels)

    # Air heat enters at the source level and can only meet deficits below it;
    # it also lowers every flow above that level, which must stay non-negative.
    Q_air_source = 0.0
    remaining = H_grid
    if air and T_air_source is not None and T_air_source > T_grid[-1]:
        above = T_grid >= T_air_source
        at = float(np.interp(T_air_source, T_grid[::-1], H_grid[::-1]))
        absorbed_below = at - float(H_grid[T_grid <= T_air_source].min())
        flow_limit = float(H_grid[above].min()) if above.any() else float(H_grid[0])
        Q_air_source = max(min(flow_limit, absorbed_below), 0.0)
        given = np.where(_at_or_above(T_grid, T_air_source), Q_air_source, 0.0)
        remaining = H_grid - given
    flows = remaining
    sinks = [T_air_sink if air else None, T_cooling_water]
    taken = [0.0, 0.0]
    for i in (1, 0) if water_first else (0, 1):
        if sinks[i] is not None:
            taken[i] = _sink_duty(T_grid, remaining, sinks[i])
            remaining = remaining - np.where(
                _at_or_below(T_grid, sinks[i]), taken[i], 0.0
            )
    Q_air_sink, Q_cooling_water = taken

    return CascadeWithAir(
        Q_ext_top=float(H_net[0]) - Q_air_source,
        Q_ext_bottom=max(float(H_net[-1]) - Q_air_sink - Q_cooling_water, 0.0),
        Q_air_source=Q_air_source,
        Q_air_sink=Q_air_sink,
        Q_cooling_water=Q_cooling_water,
        temperatures=T_grid,
        flows=np.maximum(flows, 0.0),
    )


def _level_covering_band(
    level: float,
    bands: Sequence[tuple[float, float]],
    *,
    is_source: bool = False,
) -> float:
    """Move ``level`` to the far end of the utility band it lies in, if any."""
    for upper, lower in bands:
        if is_source and lower <= level < upper:
            return upper
        if not is_source and lower < level <= upper:
            return lower
    return level


def _at_or_above(T_grid: np.ndarray, level: float) -> np.ndarray:
    """Flows a heat input at ``level`` lowers: those above it, else the top one."""
    mask = T_grid >= level
    if not mask.any():
        mask[0] = True
    return mask


def _at_or_below(T_grid: np.ndarray, level: float) -> np.ndarray:
    """Flows a heat output at ``level`` lowers: those below it, else the bottom one."""
    mask = T_grid <= level
    if not mask.any():
        mask[-1] = True
    return mask


def _sink_duty(T_grid: np.ndarray, flows: np.ndarray, T_sink: float) -> float:
    """Heat a sink at ``T_sink`` can take from the cascade flows.

    The sink can only take heat released above its level, and it lowers
    every flow below that level, which must stay non-negative.
    """
    if T_sink >= T_grid[0]:
        return 0.0
    below = T_grid <= T_sink
    at = float(np.interp(T_sink, T_grid[::-1], flows[::-1]))
    released_above = at - float(flows[T_grid >= T_sink].min())
    flow_limit = float(flows[below].min()) if below.any() else float(flows[-1])
    return max(min(flow_limit, released_above), 0.0)


def _with_levels(
    T: np.ndarray,
    H_net: np.ndarray,
    levels: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Add the cascade's flow at each air level that lies inside its range.

    A level is added unless it is exactly on the grid: the duties compare
    temperatures exactly, so a grid point only close to a level (once
    ``np.isclose``, 2.5e-4 K at 25 C) was counted on the wrong side of it.
    """
    extra = [lvl for lvl in levels if T[-1] < lvl < T[0] and not (T == lvl).any()]
    if not extra:
        return T, H_net
    T_all = np.concatenate([T, np.asarray(extra, dtype=float)])
    H_all = np.concatenate([H_net, np.interp(extra, T[::-1], H_net[::-1])])
    order = np.argsort(-T_all, kind="stable")
    return T_all[order], H_all[order]
