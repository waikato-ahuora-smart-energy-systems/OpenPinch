"""The suction gas heating that keeps a compressor's discharge dry.

A dry fluid, such as pentane, compressed from saturated vapour can condense in
the compressor, which the cycles penalise. An internal heat exchanger that
heats the suction gas enough prevents it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .vapour_compression_cycle import VapourCompressionCycle

__all__ = ["dry_discharge_gas_rise"]

# The rise is set this far past the dew point (K): a discharge less than a
# millikelvin above it gives a condenser segment too short to build.
_PAST_DEW_POINT_K = 5e-3
_FIRST_RISE_K = 1.0
_SETTLED_K = 1e-6
_STEPS = 8


def dry_discharge_gas_rise(
    *,
    refrigerant: str,
    T_evap: float,
    T_cond: float,
    eta_comp: float | Callable[[Any], float],
) -> float:
    """The least gas-side temperature rise of the internal heat exchanger (K)
    that a stage between ``T_evap`` and ``T_cond`` (degC) discharges dry with;
    0 where it needs none.

    Raises ``ValueError`` where the stage does not solve.
    """

    def above_dew_point(rise: float) -> float:
        cycle = VapourCompressionCycle()
        cycle.solve(
            T_evap=T_evap,
            T_cond=T_cond,
            dtcont=0.0,
            refrigerant=refrigerant,
            eta_comp=eta_comp,
            dT_ihx_gas_side=rise,
        )
        return cycle.discharge_above_dew_point

    last, last_above = 0.0, above_dew_point(0.0)
    if last_above >= 0.0:
        return 0.0
    rise = min(_FIRST_RISE_K, T_cond - T_evap)
    # The discharge enthalpy is close to linear in the rise: a few secant steps.
    for _ in range(_STEPS):
        above = above_dew_point(rise)
        if above == last_above or abs(rise - last) < _SETTLED_K:
            break
        last, last_above, rise = (
            rise,
            above,
            rise - above * (rise - last) / (above - last_above),
        )
    return rise + _PAST_DEW_POINT_K
