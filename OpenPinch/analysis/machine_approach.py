"""The approach of a machine that exchanges heat with a zone.

``HPR_DT_CONT``, the approach of a heat pump's or refrigerator's working
fluid, ``ORC_DT_CONT``, that of an ORC's, and ``HPR_DT_ENV_CONT``, outside
air's, are temperature contributions as a stream's ``dt_cont`` is, so the
zone's dt_cont multiplier scales them as it scales the streams'. This is the
one place that does: a machine is built from the configuration given here.
"""

from __future__ import annotations

from copy import deepcopy

from ..domain.configuration import Configuration
from ..domain.enums import ZoneType
from ..domain.zone import Zone, is_made_below_the_top

__all__ = ["machine_configuration", "machine_multiplier", "scaled_approaches"]


def scaled_approaches(config: Configuration, multiplier: float) -> Configuration:
    """``config`` with every contribution a machine is built with times
    ``multiplier``, as a copy; ``config`` itself at 1. ``THERMAL_DT_CONT``,
    the process streams', is among them: the machine's exchangers are sized
    on temperatures already shifted by it."""
    if multiplier == 1.0:
        return config
    scaled = deepcopy(config)
    scaled.update_values(
        HPR_DT_CONT=float(config.hpr.dt_cont) * float(multiplier),
        HPR_DT_ENV_CONT=float(config.hpr.dt_env_cont) * float(multiplier),
        ORC_DT_CONT=float(config.orc.dt_cont) * float(multiplier),
        THERMAL_DT_CONT=float(config.thermal.dt_cont) * float(multiplier),
    )
    return scaled


def machine_multiplier(zone: Zone) -> float:
    """The dt_cont multiplier of a machine targeted on ``zone``: that of the
    process zones at or below it, which scales the streams the machine
    meets, and ``zone``'s own where they differ."""
    found = {
        float(each.dt_cont_multiplier)
        for each in _process_zones(zone)
        if each is zone or not is_made_below_the_top(each)
    }
    return found.pop() if len(found) == 1 else float(zone.dt_cont_multiplier)


def _process_zones(zone: Zone) -> list[Zone]:
    if zone.type == ZoneType.P.value:
        return [zone]
    return [
        process for child in zone.subzones.values() for process in _process_zones(child)
    ]


def machine_configuration(zone: Zone, *, on_process: bool = True) -> Configuration:
    """``zone``'s configuration as a machine targeted on it is built from: on
    the utility system, at the zone's own multiplier, which shifts its
    utilities."""
    multiplier = machine_multiplier(zone) if on_process else zone.dt_cont_multiplier
    return scaled_approaches(zone.config, float(multiplier))
