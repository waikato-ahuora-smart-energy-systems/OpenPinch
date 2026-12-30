"""The exergy account of a target.

Every stream that gives or takes heat is counted at its real temperatures: the
process streams of the target's zone and all zones below it, the utilities the
target itself reports, and its machine's streams. Air that a machine draws on
is left out: heat at ambient temperature carries no exergy.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from ...domain.configuration import C_to_K
from ...domain.stream_collection import StreamCollection
from ..utility_placement.thermodynamics import stream_entropy_change

__all__ = ["exergy_transfer", "zones_left_out"]

# The share of its heat by which an account may be out of balance: a target's
# grid merges close temperatures, which moves up to 5e-5 of it.
_UNBALANCED = 1e-3


def exergy_transfer(target: Any, zone: Any) -> tuple[float, float]:
    """The exergy gained and released (kW) in the heat transfer of ``target``,
    a target of ``zone``, relative to ``ENV_TEMPERATURE``.

    Above ambient a hot stream releases exergy and a cold one gains it; below
    ambient it is the other way round, since cooling a stream there raises its
    exergy. What is released and not gained is destroyed.
    """
    ambient = float(target.config.environment.temperature) + C_to_K
    hot, cold = _sides(target, zone)
    gained = released = 0.0
    for collections, is_hot in ((hot, True), (cold, False)):
        for duty, supply, end in _slices(collections, target.period_idx):
            for part, warm, cool in _split(duty, supply, end, ambient):
                exergy = abs(part - ambient * stream_entropy_change(part, cool, warm))
                if is_hot == (warm > ambient):
                    released += exergy
                else:
                    gained += exergy
    return gained, released


def zones_left_out(target: Any, zone: Any) -> list[str]:
    """The zones, ``zone`` and those below it, with streams of their own beside
    their sub-zones, where the hot and the cold heat of ``target``'s account
    differ: a Total Site target leaves those streams out."""
    hot, cold = (
        sum(duty for duty, _, _ in _slices(side, target.period_idx))
        for side in _sides(target, zone)
    )
    if abs(hot - cold) <= _UNBALANCED * max(hot, cold):
        return []
    return _zones_with_streams_of_their_own(zone)


def _zones_with_streams_of_their_own(zone: Any) -> list[str]:
    if not zone.subzones:
        return []
    below = {
        id(stream)
        for part in zone.subzones.values()
        for stream in (*part.hot_streams, *part.cold_streams)
    }
    own = any(
        id(stream) not in below for stream in (*zone.hot_streams, *zone.cold_streams)
    )
    return [zone.address] * own + [
        address
        for part in zone.subzones.values()
        for address in _zones_with_streams_of_their_own(part)
    ]


def _sides(target: Any, zone: Any) -> tuple[tuple, tuple]:
    """The hot and the cold streams that the account of ``target`` counts."""
    machine_hot, machine_cold = _machine_streams(target)
    return (
        (zone.hot_streams, target.hot_utilities, machine_hot),
        (zone.cold_streams, target.cold_utilities, machine_cold),
    )


def _machine_streams(target: Any) -> tuple:
    """The hot and the cold streams of ``target``'s machine; none without one."""
    if getattr(target, "hpr_hot_streams", None) is not None:
        return target.hpr_hot_streams, target.hpr_cold_streams
    if getattr(target, "orc_hot_streams", None) is not None:
        return target.orc_hot_streams, target.orc_cold_streams
    return (), ()


def _slices(
    collections: tuple, period_idx: int | None
) -> Iterator[tuple[float, float, float]]:
    """The duty (kW) and the end temperatures (K) of every stream, segment by
    segment."""
    for streams in collections:
        for stream in streams:
            if not stream.is_active:
                continue
            for part in stream.segments or (stream,):
                duty, supply, end = (
                    StreamCollection._value_at_idx(value, period_idx)
                    for value in (
                        part.heat_flow,
                        part.supply_temperature,
                        part.target_temperature,
                    )
                )
                if duty > 0.0:
                    yield duty, supply + C_to_K, end + C_to_K


def _split(
    duty: float, first: float, second: float, ambient: float
) -> list[tuple[float, float, float]]:
    """``duty`` as parts that do not cross ``ambient``: each one's duty and its
    warm and cool ends (K)."""
    warm, cool = max(first, second), min(first, second)
    if not cool < ambient < warm:
        return [(duty, warm, cool)]
    above = duty * (warm - ambient) / (warm - cool)
    return [(above, warm, ambient), (duty - above, ambient, cool)]
