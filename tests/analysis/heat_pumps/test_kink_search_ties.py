"""An evaporator level that just suffices moves with the duty it carries."""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_pumps.cycles.linear_segments import LinearSegments
from OpenPinch.analysis.heat_pumps.kink_search.designs import (
    CascadeMachine,
    Design,
    Unit,
)
from OpenPinch.analysis.heat_pumps.kink_search.duty import DutyLimits
from OpenPinch.analysis.heat_pumps.kink_search.ties import EvaporatorTies
from OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression import (
    _cascade_layout,
    _parse_cascade_hp_state_variables,
)

from .helpers import _base_args


def test_a_tied_evaporator_sits_where_the_source_above_it_is_its_duty():
    # The source gives 80 kW from 140 to 90 degC: the 48 kW the machine takes
    # lies above 110 degC.
    args = _base_args(n_cond=1, n_evap=1)

    def streams_of(x):
        duty = _parse_cascade_hp_state_variables(x, args).Q_heat_base
        streams = LinearSegments()
        streams.add_profile(profile=[[duty, 125.0], [0.0, 124.9]], is_hot_stream=True)
        streams.add_profile(profile=[[0.0, 60.0], [duty, 60.1]], is_hot_stream=False)
        return streams

    machine = CascadeMachine(
        args, _cascade_layout(args), _parse_cascade_hp_state_variables
    )
    ties = EvaporatorTies(machine, DutyLimits(args, streams_of))
    design = Design(units=(Unit(125.0, 125.0, 48.0),), evaporators=(60.0,), ihx=(0.0,))

    assert ties.tied(design, frozenset({0})).evaporators == pytest.approx((110.0,))
    assert ties.tied(design, frozenset()) == design
