"""A machine's design in degC and kW, and as a search's design vector."""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.kink_search.designs import (
    CascadeMachine,
    Design,
    Unit,
)
from OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression import (
    _cascade_layout,
    _parse_cascade_hp_state_variables,
)

from .helpers import _base_args


def test_a_cascade_design_reads_back_from_its_vector():
    # Two working condensers of three: the idle one is parked above them.
    args = _base_args(n_cond=3, n_evap=2)
    machine = CascadeMachine(
        args, _cascade_layout(args), _parse_cascade_hp_state_variables
    )
    design = Design(
        units=(Unit(95.0, 85.0, 20.0), Unit(80.0, 80.0, 25.0)),
        evaporators=(60.0, 45.0),
        cool_splits=(0.5,),
        ihx=(0.0, 0.25, 0.0, 1.0),
    )

    state = _parse_cascade_hp_state_variables(machine.vector(design), args)

    duties = state.x_heat_split * state.Q_heat_available
    np.testing.assert_allclose(state.T_cond[1:], [95.0, 80.0])
    np.testing.assert_allclose(
        (state.T_cond - state.dT_subcool)[1:], [85.0, 80.0], rtol=1e-6
    )
    np.testing.assert_allclose(duties, [0.0, 20.0, 25.0], atol=1e-9)
    np.testing.assert_allclose(state.T_evap, [60.0, 45.0])
    assert state.x_cool_split == pytest.approx([0.5])
    assert state.T_cond[0] > 95.0
