"""A cycle's hot and cold utility streams as plain numbers.

A search scores thousands of candidates and reads only each stream segment's
temperatures and heat, so its cycles fill these segments instead of building
``Stream`` objects with units. A final design keeps its streams.
"""

from __future__ import annotations

import numpy as np

from ....domain._stream_collection.numeric_view import StreamCollectionNumericView
from ....domain.configuration import MIN_SEGMENT_SPAN, tol
from ....domain.stream_collection import StreamCollection
from ....domain.stream_linearisation import (
    build_segmented_stream_from_profile,
    segment_profile_points,
)

__all__ = ["LinearSegments", "add_profile_stream"]


class LinearSegments:
    """The linear segments of a cycle's utility streams.

    Each stream is ``(is_hot, delta_t_contribution, segments)`` with segments
    of ``(supply temperature, target temperature, heat flow)`` in degC and kW.
    It answers what a candidate's evaluation asks of a ``StreamCollection``.
    """

    def __init__(self, streams=()) -> None:
        self._streams = list(streams)

    def __len__(self) -> int:
        return len(self._streams)

    def __add__(self, other: LinearSegments) -> LinearSegments:
        return LinearSegments([*self._streams, *other._streams])

    def add_profile(
        self,
        *,
        profile,
        is_hot_stream: bool,
        heat_scale: float = 1.0,
        delta_t_contribution: float = 0.0,
    ) -> None:
        """Add one stream from its ordered ``[heat, temperature]`` profile.

        A profile a ``Stream`` would refuse is refused here too.
        """
        points = segment_profile_points(profile, is_hot_stream=is_hot_stream)
        heat_steps = np.abs(np.diff(points[:, 0]))
        heat = heat_steps * float(heat_scale)
        if np.any(heat_steps <= tol) or np.any(heat <= tol):
            raise ValueError("Segment heat flows must be finite and positive.")
        spans = np.abs(np.diff(points[:, 1]))
        if np.any(spans < MIN_SEGMENT_SPAN * (1.0 - 1e-9)):
            raise ValueError("Each segment must span a non-zero temperature range.")
        temperatures = points[:, 1]
        segments = np.column_stack((temperatures[:-1], temperatures[1:], heat))
        is_hot = bool(temperatures[0] > temperatures[-1])
        self._streams.append((is_hot, float(delta_t_contribution), segments))

    def get_hot_utility_streams(self) -> LinearSegments:
        """The hot streams alone."""
        return LinearSegments(s for s in self._streams if s[0])

    def get_cold_utility_streams(self) -> LinearSegments:
        """The cold streams alone."""
        return LinearSegments(s for s in self._streams if not s[0])

    def levels(self) -> list[list[tuple[float, float, float]]]:
        """Each stream's segments as ``(hot end, cold end, heat)``."""
        return [
            [(max(a, b), min(a, b), heat) for a, b, heat in segments.tolist()]
            for _, _, segments in self._streams
        ]

    def segment_numeric_view(
        self, idx: int | None = None
    ) -> StreamCollectionNumericView:
        """The segments as a cascade reads them, the same in every period."""
        if not self._streams:
            none = np.empty(0)
            no = np.empty(0, dtype=bool)
            return StreamCollectionNumericView(*[none] * 8, no, no, no)
        counts = [len(segments) for _, _, segments in self._streams]
        supply, target, heat = np.concatenate([s[2] for s in self._streams]).T
        is_hot = np.repeat([s[0] for s in self._streams], counts)
        dt_cont = np.repeat([s[1] for s in self._streams], counts)
        t_min, t_max = np.minimum(supply, target), np.maximum(supply, target)
        shift = np.where(is_hot, -dt_cont, dt_cont)
        cp = heat / (t_max - t_min)
        return StreamCollectionNumericView(
            t_min=t_min,
            t_max=t_max,
            t_min_star=t_min + shift,
            t_max_star=t_max + shift,
            cp=cp,
            # At a Stream's default heat transfer coefficient of 1 kW/m2K.
            rcp=cp,
            heat_flow=heat,
            dt_cont=dt_cont,
            is_hot=is_hot,
            is_cold=~is_hot,
            active=np.ones(heat.size, dtype=bool),
        )


def add_profile_stream(
    streams: StreamCollection | LinearSegments,
    *,
    name: str,
    is_process_stream: bool = True,
    **profile,
) -> None:
    """Add one linearised profile to either kind of collection."""
    if isinstance(streams, LinearSegments):
        streams.add_profile(**profile)
        return
    streams.add(
        build_segmented_stream_from_profile(
            name=name, is_process_stream=is_process_stream, **profile
        )
    )
