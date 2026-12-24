"""A machine's design in degC and kW, and as a search's design vector."""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.kink_search.designs import (
    CascadeMachine,
    Design,
    MvrMachine,
    RefrigeratorMachine,
    Unit,
)
from OpenPinch.analysis.heat_pumps.kink_search.duty import HeatFlows
from OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression import (
    _cascade_layout,
    _parse_cascade_hp_state_variables,
)
from OpenPinch.analysis.heat_pumps.targeting.vapour_compression_mvr import (
    _parse_vc_mvr_state_variables,
    _vc_mvr_layout,
)

from .helpers import _base_args


def test_a_refrigerators_design_holds_shares_of_its_source_and_sink():
    # The top condenser takes the balance of the heat, so it has no share.
    args = _base_args(n_cond=2, n_evap=2, is_heat_pumping=False)
    machine = RefrigeratorMachine(
        args, _cascade_layout(args), _parse_cascade_hp_state_variables
    )
    design = Design(
        units=(Unit(95.0, 90.0, 0.0), Unit(80.0, 80.0, 0.3)),
        evaporators=(60.0, 45.0),
        cool_splits=(1.0, 0.6),
        ihx=(0.0, 0.25, 0.0),
    )

    state = _parse_cascade_hp_state_variables(machine.vector(design), args)

    np.testing.assert_allclose(state.T_cond, [95.0, 80.0])
    np.testing.assert_allclose(state.T_cond - state.dT_subcool, [90.0, 80.0])
    np.testing.assert_allclose(state.T_evap, [60.0, 45.0])
    np.testing.assert_allclose(state.x_heat_split, [0.3])
    np.testing.assert_allclose(state.x_cool_split, [1.0, 0.6])
    # Its duty is on its evaporators, each up to all it can reach.
    x = machine.vector(design)
    assert machine.scaled(design, x, 0.5).cool_splits == (0.5, 0.3)
    assert machine.scaled(design, x, 1.5).cool_splits == pytest.approx((1.0, 0.9))
    np.testing.assert_allclose(machine.vector(design)[machine.duty_splits], [1.0, 0.6])


def test_an_mvr_units_evaporator_lies_a_lift_below_its_own_condenser():
    args = _base_args(n_cond=2, n_evap=2, n_mvr=1)
    machine = MvrMachine(args, _vc_mvr_layout(args), _parse_vc_mvr_state_variables)
    design = Design(units=(Unit(95.0, 85.0, 8.0, 60.0), Unit(80.0, 80.0, 5.0, 45.0)))

    assert machine.lifts(design) == [35.0, 35.0]
    # The source's coldest level is 40 degC.
    assert machine.evaporators(machine.at_lifts(design, [20.0, 50.0])) == (75.0, 40.0)


def test_the_hottest_mvr_unit_in_order_has_the_hottest_evaporator():
    args = _base_args(n_cond=2, n_evap=2, n_mvr=1)
    machine = MvrMachine(args, _vc_mvr_layout(args), _parse_vc_mvr_state_variables)
    design = Design(
        units=(Unit(80.0, 80.0, 5.0, evaporator=60.0), Unit(95.0, 85.0, 8.0, 45.0))
    )

    assert machine.in_order(design).units == (
        Unit(95.0, 85.0, 8.0, evaporator=60.0),
        Unit(80.0, 80.0, 5.0, evaporator=45.0),
    )


def test_each_mvr_unit_carries_its_own_evaporator():
    args = _base_args(n_cond=2, n_evap=2, n_mvr=1)
    machine = MvrMachine(args, _vc_mvr_layout(args), _parse_vc_mvr_state_variables)
    design = Design(
        units=(Unit(95.0, 85.0, 8.0, evaporator=60.0), Unit(80.0, 80.0, 5.0, 45.0))
    )
    # 70 kW at 60 to 61 degC and 30 kW at 45 to 46 degC.
    taken = HeatFlows(
        np.array([61.0, 46.0]), np.array([60.0, 45.0]), np.array([70, 30])
    )

    moved = machine.with_evaporators(design, machine.spaced(design, [97.0, 30.0]))

    assert machine.evaporators(design) == (60.0, 45.0)
    # Each evaporator keeps the shortest lift to its own condenser and stays
    # within the source, whose coldest level is 40 degC.
    assert machine.evaporators(moved) == pytest.approx((94.98, 40.0))
    assert machine.duty_above((60.0, 45.0), taken) == pytest.approx([70.0, 100.0])


def test_an_mvr_design_reads_back_with_an_idle_unit_on_each_side():
    # The second unit of three works, below an idle one that feeds the MVR
    # stage and above another.
    args = _base_args(n_cond=3, n_evap=3, n_mvr=1)
    machine = MvrMachine(args, _vc_mvr_layout(args), _parse_vc_mvr_state_variables)
    design = Design(
        units=(Unit(95.0, 85.0, 8.0, evaporator=60.0),),
        ihx=(0.0, 0.25, 0.0),
        idle_above=1,
        mvr=(0.4, 0.3),
        mvr_subcool=(0.5,),
    )

    state = _parse_vc_mvr_state_variables(machine.vector(design), args)

    duties = state.x_heat_split * state.Q_heat_available
    np.testing.assert_allclose(duties, [0.0, 8.0, 0.0], atol=1e-9)
    # The MVR stage's level comes first, then the units'. The lower idle unit
    # waits 30 K over the evaporator.
    np.testing.assert_allclose(state.T_cond[1:], [98.0, 95.0, 90.0])
    assert state.T_cond[2] - state.dT_subcool[2] == pytest.approx(85.0)
    assert state.T_evap[2] == pytest.approx(60.0)
    assert machine.stage_of(design, 0) == 1
    assert machine.proportional
    assert state.x_mvr_source_split == pytest.approx(0.4)
    assert state.dT_subcool[0] == pytest.approx(0.5 * 0.3 * 20.0)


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
