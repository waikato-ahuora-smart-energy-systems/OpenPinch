"""A design's cost is taken at the duty where its source or sink ends."""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_pumps.cycles.linear_segments import LinearSegments
from OpenPinch.analysis.heat_pumps.kink_search.costs import KinkCosts
from OpenPinch.analysis.heat_pumps.kink_search.designs import (
    CascadeMachine,
    Design,
    Unit,
)
from OpenPinch.analysis.heat_pumps.kink_search.duty import DutyLimits
from OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression import (
    _cascade_layout,
    _parse_cascade_hp_state_variables,
)

from .helpers import _base_args


def _duty(x, args) -> float:
    return _parse_cascade_hp_state_variables(x, args).Q_heat_base


def _costs(args, *, source_share: float, cost) -> KinkCosts:
    """A machine that takes ``source_share`` of its duty at 40 degC and gives
    the duty at 90 degC, for ``cost(duty)``."""

    def streams_of(x):
        duty = _duty(x, args)
        streams = LinearSegments()
        streams.add_profile(profile=[[duty, 90.0], [0.0, 89.9]], is_hot_stream=True)
        streams.add_profile(
            profile=[[0.0, 40.0], [source_share * duty, 40.1]], is_hot_stream=False
        )
        return streams

    machine = CascadeMachine(
        args, _cascade_layout(args), _parse_cascade_hp_state_variables
    )
    return KinkCosts(
        machine, DutyLimits(args, streams_of), lambda x: cost(_duty(x, args))
    )


def test_a_cascade_is_also_costed_where_its_lower_evaporator_would_start():
    # 48 kW of source lies above the upper evaporator, at 110 degC. The
    # machine, which takes its whole duty from the source, is cheapest there.
    args = _base_args(n_cond=1, n_evap=2)
    costs = _costs(args, source_share=1.0, cost=lambda duty: abs(duty - 48.0))
    design = Design(
        units=(Unit(125.0, 125.0, 60.0),),
        evaporators=(110.0, 40.0),
        cool_splits=(1.0,),
        ihx=(0.0, 0.0),
    )

    cost, costed = costs.at(design)

    assert costed.units[0].heat == pytest.approx(48.0, rel=1e-5)


def test_every_unit_can_take_all_the_heat_it_can_reach():
    # The sink takes 60 kW up to 60 degC and 100 kW from there to 110 degC.
    args = _base_args(n_cond=3, n_evap=1)
    costs = _costs(args, source_share=0.1, cost=lambda duty: 1000.0 - duty)
    design = Design(
        units=(Unit(110.0, 110.0, 30.0), Unit(60.0, 60.0, 20.0)),
        evaporators=(40.0,),
        ihx=(0.0, 0.0, 0.0),
    )

    cost, full = costs.full(design)

    assert [unit.heat for unit in full.units] == pytest.approx([100.0, 60.0])
    assert cost == pytest.approx(1000.0 - 160.0)


def test_one_unit_alone_can_be_taken_to_its_kink():
    # The unit at 60 degC keeps its 20 kW; the other takes the rest of the
    # 106.7 kW the source gives.
    args = _base_args(n_cond=2, n_evap=1)
    costs = _costs(args, source_share=1.5, cost=lambda duty: 1000.0 - duty)
    design = Design(
        units=(Unit(110.0, 110.0, 30.0), Unit(60.0, 60.0, 20.0)),
        evaporators=(40.0,),
        ihx=(0.0, 0.0),
    )

    cost, filled = costs.fill(design, 0)

    assert [unit.heat for unit in filled.units] == pytest.approx(
        [160.0 / 1.5 - 20.0, 20.0], rel=1e-5
    )
    assert cost == pytest.approx(1000.0 - 160.0 / 1.5, rel=1e-5)


def test_a_design_can_be_costed_at_the_duty_that_fills_its_sink_too():
    # The sink takes 120 kW below 90 degC, past the 106.7 kW the source gives.
    args = _base_args(n_cond=1, n_evap=1)
    costs = _costs(args, source_share=1.5, cost=lambda duty: abs(duty - 120.0))
    design = Design(units=(Unit(110.0, 110.0, 30.0),), evaporators=(40.0,), ihx=(0.0,))

    assert costs.at(design)[1].units[0].heat == pytest.approx(160.0 / 1.5, rel=2e-6)
    assert costs.at(design, every_kink=True)[1].units[0].heat == pytest.approx(
        120.0, rel=2e-6
    )


def test_a_design_is_costed_at_the_duty_that_empties_its_source():
    # 160 kW of source lies above 40 degC.
    args = _base_args(n_cond=1, n_evap=1)
    costs = _costs(args, source_share=1.5, cost=lambda duty: 1000.0 - duty)
    design = Design(units=(Unit(110.0, 110.0, 30.0),), evaporators=(40.0,), ihx=(0.0,))

    cost, costed = costs.at(design)

    assert costed.units[0].heat == pytest.approx(160.0 / 1.5, rel=2e-6)
    assert cost == pytest.approx(1000.0 - 160.0 / 1.5, rel=2e-6)
