"""Which process zone each stream of a problem belongs to."""

from __future__ import annotations

from ....domain.enums import ZoneType
from ....domain.zone import is_made_below_the_top


def process_zones(zone) -> list:
    """The outermost ``Process Zone``s at or below ``zone``."""

    if str(getattr(zone, "type", "")) == ZoneType.P.value:
        return [zone]
    return [
        process
        for child in (zone.subzones or {}).values()
        for process in process_zones(child)
    ]


def own_process_zones(zone) -> list:
    """The ``process_zones`` that the case has itself: the streams of a zone
    below the top one stand beside its processes, though a process is made for
    them (it counts as one more beside two or more of the case's own)."""

    return [
        each
        for each in process_zones(zone)
        if each is zone or not is_made_below_the_top(each)
    ]


def stream_process_zones(zone) -> dict[str, str]:
    """Each stream key of ``zone`` mapped to the address of its process
    zone (``Site/Heating``), which tells apart process zones that share a
    name under different parents.

    A stream belongs to the outermost ``Process Zone`` at or below ``zone``
    that holds it; a stream outside every process zone is left out. Keys are
    ``zone``'s own stream keys (``Heating.H1``), as the solver arrays use.
    """

    keys = {
        id(stream): str(key)
        for streams in (zone.hot_streams, zone.cold_streams)
        for key, stream in streams.items()
    }
    found: dict[str, str] = {}

    for process in process_zones(zone):
        for streams in (process.hot_streams, process.cold_streams):
            for _key, stream in streams.items():
                if id(stream) in keys:
                    found.setdefault(keys[id(stream)], str(process.address))
    return found


__all__ = ["own_process_zones", "process_zones", "stream_process_zones"]
