"""A vapour compression cycle solves the same whatever it solved before.

A search solves one cycle object at many points. Each solve must give the
same results, to the last bit, as a fresh cycle solving that point alone,
for pure fluids, a transcritical CO2 cycle and a mixture.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.cycles.vapour_compression_cycle import (
    VapourCompressionCycle,
)

FIGURES = (
    "work",
    "Q_heat",
    "Q_cool",
    "COP_h",
    "m_dot",
    "suction_volume_flow",
    "shaft_power",
    "ihx_duty",
    "liquid_injection_ratio",
    "T_evap_sat_vap",
    "T_cond_sat_liq",
)

CASES = [
    ("water", (60.0, 120.0, 5.0), (80.0, 150.0, 0.0)),
    ("Ammonia", (-5.0, 45.0, 0.0), (10.0, 70.0, 5.0)),
    ("Propane", (0.0, 50.0, 3.0), (20.0, 60.0, 0.0)),
    ("R134a", (-15.0, 35.0, 5.0), (5.0, 55.0, 2.0)),
    ("CO2", (0.0, 25.0, 0.0), (10.0, 28.0, 5.0)),
    ("HEOS::Propane[0.5]&IsoButane[0.5]", (0.0, 40.0, 0.0), (10.0, 50.0, 2.0)),
]


def _solve(cycle, point, refrigerant):
    T_evap, T_cond, superheat = point
    cycle.solve(
        T_evap=T_evap,
        T_cond=T_cond,
        dtcont=0.0,
        dT_superheat=superheat,
        dT_ihx_gas_side=5.0,
        eta_comp=0.75,
        refrigerant=refrigerant,
        Q_heat=500.0,
        is_heat_pump=True,
    )
    return cycle


def test_a_cycle_reuses_its_coolprop_state_from_point_to_point(monkeypatch):
    # Each flash built a CoolProp state of its own: about 22 a solve and a
    # quarter of a default vapour compression search's time.
    from OpenPinch.analysis.heat_pumps.cycles import vapour_compression_cycle

    cycle = _solve(VapourCompressionCycle(), CASES[1][1], "Ammonia")
    built = []
    real = vapour_compression_cycle.build_coolprop_abstract_state

    def counting(value):
        built.append(value)
        return real(value)

    monkeypatch.setattr(
        vapour_compression_cycle, "build_coolprop_abstract_state", counting
    )

    _solve(cycle, CASES[1][2], "Ammonia")

    assert len(built) <= 1


@pytest.mark.parametrize(("refrigerant", "first", "second"), CASES)
def test_a_cycle_solves_as_a_fresh_one_after_another_point(refrigerant, first, second):
    reused = _solve(
        _solve(VapourCompressionCycle(), first, refrigerant), second, refrigerant
    )
    fresh = _solve(VapourCompressionCycle(), second, refrigerant)

    for figure in FIGURES:
        assert getattr(reused, figure) == getattr(fresh, figure), figure
    assert reused.state_points == fresh.state_points
    assert reused.limit_breaches == fresh.limit_breaches
    np.testing.assert_array_equal(
        np.asarray(reused.build_stream_collection().segment_numeric_view(0).cp),
        np.asarray(fresh.build_stream_collection().segment_numeric_view(0).cp),
    )
