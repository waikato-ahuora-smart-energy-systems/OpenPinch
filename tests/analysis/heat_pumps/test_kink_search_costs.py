"""A design's cost is taken at the duty where its source or sink ends."""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_pumps.kink_search.costs import KinkCosts
from OpenPinch.analysis.heat_pumps.kink_search.designs import Design, Unit
from OpenPinch.analysis.heat_pumps.kink_search.duty import DutyLimits
from OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression import (
    _cascade_layout,
)

from .helpers import _base_args
from .kink_search_helpers import cascade_machine, stand_in_costs, stand_in_streams


def _costs(args, *, source_share: float, cost) -> KinkCosts:
    """The stand-in cascade, for ``cost(duty)``."""
    return stand_in_costs(
        args, source_share=source_share, cost=lambda state: cost(state.Q_heat_base)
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


def test_a_design_is_costed_with_its_suction_gas_heated():
    args = _base_args(n_cond=1, n_evap=1)
    exchangers = _cascade_layout(args).ihx_slice

    def heated(x):
        x = x.copy()
        x[exchangers] = 0.25
        return x

    seen = []
    costs = KinkCosts(
        cascade_machine(args),
        DutyLimits(args, lambda x: stand_in_streams(x, args, source_share=0.5)),
        lambda x: seen.append(x[exchangers].item()) or 1.0,
        suction=heated,
    )

    costs.at(Design(units=(Unit(100.0, 100.0, 50.0),), evaporators=(40.0,), ihx=(0.0,)))

    assert set(seen) == {0.25}


def test_a_unit_asked_for_more_than_it_can_reach_keeps_the_heat_it_was_costed_at():
    # It can reach 160 kW, and the source allows 40 kW.
    args = _base_args(n_cond=1, n_evap=1)
    costs = _costs(args, source_share=4.0, cost=lambda duty: 1000.0 - duty)
    design = Design(units=(Unit(110.0, 110.0, 320.0),), evaporators=(40.0,), ihx=(0.0,))

    cost, costed = costs.at(design)

    assert cost == pytest.approx(1000.0 - 40.0, rel=2e-6)
    assert costed.units[0].heat == pytest.approx(40.0, rel=2e-6)


def test_an_idle_unit_that_is_filled_keeps_the_heat_it_was_costed_at():
    # It can reach 160 kW, and the source allows 40 kW.
    args = _base_args(n_cond=1, n_evap=1)
    costs = _costs(args, source_share=4.0, cost=lambda duty: 1000.0 - duty)
    design = Design(units=(Unit(110.0, 110.0, 0.0),), evaporators=(40.0,), ihx=(0.0,))

    cost, filled = costs.fill(design, 0)

    assert cost == pytest.approx(1000.0 - 40.0, rel=2e-6)
    assert filled.units[0].heat == pytest.approx(40.0, rel=2e-6)


def test_a_unit_moved_past_another_keeps_its_own_heat():
    # 1.6 times the 50 kW asked for takes the 80 kW the source gives.
    args = _base_args(n_cond=2, n_evap=1)
    costs = _costs(args, source_share=2.0, cost=lambda duty: 1000.0 - duty)
    design = Design(
        units=(Unit(60.0, 60.0, 20.0), Unit(110.0, 110.0, 30.0)),
        evaporators=(40.0,),
        ihx=(0.0, 0.0),
    )

    cost, costed = costs.at(design)

    assert cost == pytest.approx(1000.0 - 80.0, rel=2e-6)
    assert [unit.level for unit in costed.units] == [110.0, 60.0]
    assert [unit.heat for unit in costed.units] == pytest.approx([48.0, 32.0], rel=2e-6)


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


def test_a_fixed_load_is_costed_at_every_kink_and_with_every_unit_full():
    # Only both units taking all they can reach serves the 160 kW load.
    args = _base_args(n_cond=2, n_evap=1)
    costs = stand_in_costs(
        args,
        source_share=0.1,
        cost=lambda state: abs(state.Q_heat_base - 160.0),
        every_kink=True,
    )
    design = Design(
        units=(Unit(110.0, 110.0, 30.0), Unit(60.0, 60.0, 5.0)),
        evaporators=(40.0,),
        ihx=(0.0, 0.0),
    )

    cost, costed = costs.at(design)

    assert cost == pytest.approx(0.0, abs=1e-6)
    assert [unit.heat for unit in costed.units] == pytest.approx([100.0, 60.0])


def test_one_unit_on_air_serves_a_fixed_load_whole():
    # Air does not run out, so only the load ends the duty. A design that
    # leaves a millionth of a fixed load is refused: the one unit takes all of
    # the 160 kW it can reach.
    args = _base_args(n_cond=1, n_evap=1, ambient_air_enabled=True)
    costs = stand_in_costs(
        args,
        source_share=0.1,
        cost=lambda state: 160.0 - state.Q_heat_base,
        every_kink=True,
    )
    design = Design(units=(Unit(110.0, 110.0, 30.0),), evaporators=(40.0,), ihx=(0.0,))

    unserved, costed = costs.at(design)

    assert unserved == pytest.approx(0.0, abs=1e-6)
    assert costed.units[0].heat == pytest.approx(160.0, rel=1e-8)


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


def test_a_machine_with_no_source_is_costed_filling_its_sink():
    # The machine would run on bought heat. That can still pay where displaced
    # utility plant is credited: a water machine over a source below 0.01 degC
    # did (Feng et al. case study 1). The sink takes 120 kW below 90 degC.
    args = _base_args(n_cond=1, n_evap=1)
    args.H_hot = 0.0 * args.H_hot
    costs = _costs(args, source_share=1.5, cost=lambda duty: 1000.0 - duty)
    design = Design(units=(Unit(110.0, 110.0, 30.0),), evaporators=(40.0,), ihx=(0.0,))

    cost, costed = costs.at(design)

    assert costed.units[0].heat == pytest.approx(120.0, rel=2e-6)
    assert cost == pytest.approx(1000.0 - 120.0, rel=2e-6)


def test_duties_that_are_the_same_but_for_rounding_are_costed_once(monkeypatch):
    # The unit has all it can reach, which also fills the sink and, but for
    # rounding, empties the source: the duty just short of that, and its own.
    args = _base_args(n_cond=1, n_evap=1)
    costs = stand_in_costs(
        args, source_share=0.1, cost=lambda state: 1.0, every_kink=True
    )
    monkeypatch.setattr(
        costs.limits, "factors", lambda *_args, **_kwargs: (1.0 + 1e-15, 1.0)
    )
    design = Design(units=(Unit(110.0, 110.0, 160.0),), evaporators=(40.0,), ihx=(0.0,))

    costs.at(design)

    assert costs.evaluations == 2


def test_a_design_is_costed_at_the_duty_that_empties_its_source():
    # 160 kW of source lies above 40 degC.
    args = _base_args(n_cond=1, n_evap=1)
    costs = _costs(args, source_share=1.5, cost=lambda duty: 1000.0 - duty)
    design = Design(units=(Unit(110.0, 110.0, 30.0),), evaporators=(40.0,), ihx=(0.0,))

    cost, costed = costs.at(design)

    assert costed.units[0].heat == pytest.approx(160.0 / 1.5, rel=2e-6)
    assert cost == pytest.approx(1000.0 - 160.0 / 1.5, rel=2e-6)
