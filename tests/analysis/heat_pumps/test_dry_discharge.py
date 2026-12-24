"""The internal heat exchange that keeps a compressor's discharge dry."""

from __future__ import annotations

from OpenPinch.analysis.heat_pumps.cycles.dry_discharge import dry_discharge_gas_rise
from OpenPinch.analysis.heat_pumps.cycles.vapour_compression_cycle import (
    VapourCompressionCycle,
)

_PENTANE_STAGE = {"refrigerant": "R601", "T_evap": 53.957, "T_cond": 76.777}


def _breaches(gas_rise: float) -> tuple[str, ...]:
    cycle = VapourCompressionCycle()
    cycle.solve(**_PENTANE_STAGE, eta_comp=0.7, dtcont=0.0, dT_ihx_gas_side=gas_rise)
    return cycle.limit_breaches


def test_a_dry_fluid_needs_its_suction_gas_heated():
    # Compressed from saturated vapour, pentane condenses in the compressor.
    rise = dry_discharge_gas_rise(**_PENTANE_STAGE, eta_comp=0.7)

    assert _breaches(rise) == ()
    assert _breaches(rise - 0.02) == ("wet discharge",)
