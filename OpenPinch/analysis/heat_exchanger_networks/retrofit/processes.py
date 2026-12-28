"""Which process zone each stream of a problem belongs to."""

from __future__ import annotations

from ....domain.enums import ZoneType


def process_zones(zone) -> list:
    """The outermost ``Process Zone``s at or below ``zone``."""

    if str(getattr(zone, "type", "")) == ZoneType.P.value:
        return [zone]
    return [
        process
        for child in (zone.subzones or {}).values()
        for process in process_zones(child)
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


__all__ = ["process_zones", "stream_process_zones"]
