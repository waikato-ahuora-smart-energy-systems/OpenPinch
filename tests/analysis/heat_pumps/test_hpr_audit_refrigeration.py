"""Regression tests for the refrigeration redesign (audit area 3c)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.common.bundles import HPRBackendResult
from OpenPinch.analysis.heat_pumps.common.preprocessing import (
    construct_HPRTargetInputs,
)
from OpenPinch.analysis.heat_pumps.common.shared import (
    refrigeration_allowance,
    refrigeration_load,
)
from OpenPinch.analysis.heat_pumps.optimisation_adapter import solve_hpr_placement
from OpenPinch.contracts.hpr import HPRTargetingError
from OpenPinch.domain.configuration import Configuration
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection
from OpenPinch.optimisation.models import OptimisationCandidate


def _args(streams, Q_hpr_target, **overrides) -> SimpleNamespace:
    values = {
        "is_heat_pumping": False,
        "bckgrd_hot_streams": streams,
        "Q_hpr_target": Q_hpr_target,
        "T_hot": None,
        "refrigeration_allowance": None,
        "T_env": 15.0,
        "dt_env_cont": 10.0,
        "dtcont_hp": 0.0,
        "T_cooling_water": 20.0,
        "dt_cooling_water": 5.0,
        "period_idx": 0,
    }
    return SimpleNamespace(**(values | overrides))


def _cooling(*segments) -> StreamCollection:
    streams = StreamCollection()
    for name, supply, target, duty in segments:
        streams.add(
            Stream(
                name,
                supply_temperature=supply,
                target_temperature=target,
                heat_flow=duty,
            )
        )
    return streams


def test_warm_untargeted_cooling_needs_no_refrigeration_allowance():
    # The targeted coldest 40 kW is 12 -> 2 degC; the rest, 80 -> 40 degC, is
    # all above the 25 degC cooling-water level.
    cooling = _cooling(("Warm", 80.0, 40.0, 100.0), ("Cold", 12.0, 2.0, 40.0))
    args = _args(cooling, 40.0)

    assert refrigeration_allowance(args) == pytest.approx(0.0)


def test_sub_ambient_untargeted_cooling_is_allowed_for():
    # The targeted coldest 50 kW is 2 -> -8 degC; the rest, 12 -> 2 degC, is
    # below both cooling water and air (25 degC here): only default
    # refrigeration can serve it, so it is not the design's shortfall.
    cooling = _cooling(("Cold rest", 12.0, 2.0, 40.0), ("Coldest", 2.0, -8.0, 50.0))
    args = _args(cooling, 50.0)

    allowance = refrigeration_allowance(args)

    assert allowance == pytest.approx(40.0)
    assert args.refrigeration_allowance == pytest.approx(40.0)  # cached


def test_allowance_is_exact_when_the_split_falls_off_the_temperature_grid():
    # 300 kW released between 0 and -0.1 degC (3000 kW/K, like a utility
    # level). The coldest 112.3456789 kW ends at -0.0625514... degC, which the
    # problem table rounds; the allowance must still be the exact rest.
    Q_target = 112.3456789
    args = construct_HPRTargetInputs(
        Q_target,
        np.array([10.0, 0.0, -0.1]),
        np.array([0.0, 0.0, -300.0]),
        np.zeros(3),
        is_heat_pumping=False,
        config=Configuration(),
    )

    assert refrigeration_allowance(args) == pytest.approx(300.0 - Q_target, rel=1e-12)


def test_the_load_to_serve_is_the_target_or_the_need_where_that_is_less():
    # Air and cooling water take the 40 kW released down to 25 degC, so 50 kW
    # is left. A 90 kW target asks for more than is needed.
    cooling = _cooling(("Warm", 80.0, 40.0, 40.0), ("Cold", 12.0, 2.0, 50.0))

    assert refrigeration_load(_args(cooling, 90.0)) == pytest.approx(50.0)
    assert refrigeration_load(_args(cooling, 30.0)) == pytest.approx(30.0)


def test_heat_pumping_has_no_refrigeration_allowance():
    args = _args(_cooling(("Cold rest", 12.0, 2.0, 40.0)), 40.0, is_heat_pumping=True)

    assert refrigeration_allowance(args) == 0.0


def test_a_payback_carnot_refrigerator_that_leaves_the_cold_room_is_refused():
    # Air and cooling water take the 900 kW, and only the brine the cold
    # room's 280 kW. The machine takes 408 kW of the warm cooling, leaves all
    # of the cold room and paid back in 2.52 years (C-13).
    cooling = _cooling(("Warm", 95.0, 40.0, 900.0), ("Cold room", 12.0, -2.0, 280.0))
    args = _args(
        cooling,
        1180.0,
        hpr_type="Cascade Carnot cycles",
        objective="payback",
        debug=False,
    )
    design = HPRBackendResult(
        obj=2.52,
        utility_tot=960.6,
        w_net=188.6,
        Q_ext_heat=0.0,
        Q_ext_cold=771.7,
        Q_refrigeration=280.0,
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
        Q_evap=np.array([408.3]),
        Q_cond=np.array([596.9]),
    )

    with pytest.raises(HPRTargetingError, match="280 kW"):
        solve_hpr_placement(
            f_obj=lambda _point, _args, debug=False: design,
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=args,
            candidate_search=lambda **_kwargs: (
                OptimisationCandidate(objective=2.52, point=(0.5,)),
            ),
        )
