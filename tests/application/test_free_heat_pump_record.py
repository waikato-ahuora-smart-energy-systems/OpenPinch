"""A machine the free heat pump moved is recorded as it now runs.

The network keeps the machine's record: its work and heat in each period, its
COP, its load and what it costs at the point the loop moved it to.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.application.workflows.heat_pump_free import _record_at
from OpenPinch.domain.heat_exchanger_network import NetworkHeatPump


def _side(duty: float) -> tuple:
    return (SimpleNamespace(duty=duty),)


def _performance(condenser: float, evaporator: float) -> SimpleNamespace:
    return SimpleNamespace(
        condensers=_side(condenser),
        evaporators=_side(evaporator),
        work=condenser - evaporator,
    )


def _record(**fields) -> NetworkHeatPump:
    return NetworkHeatPump(
        **{
            "machine": "HP",
            "cycle": "carnot",
            "condenser_duty": 600.0,
            "evaporator_duty": 368.062,
            "work": 231.938,
            "cop": 600.0 / 231.938,
            "electricity_cost": 1000.0,
            "capital_cost": 145_059.0,
            "annual_capital_cost": 14_505.9,
        }
        | fields
    )


def test_a_priced_carnot_machine_is_recorded_with_the_motor_it_has():
    # A motor's price goes with its work to the 0.65: 145,059 $ at 231.938 kW
    # is 133,705 $ at 204.605 kW, whatever its condenser gives. It was scaled
    # by the condenser's duty (review 2026-12-25, V-42).
    from OpenPinch.contracts.hpr_design_point import HeatPumpCompressor

    moved = _performance(600.0, 600.0 - 204.605)
    moved.compressors = (
        HeatPumpCompressor(fluid="R134a", volume_flow=0.0, shaft_power=204.605),
    )
    moved.internal_areas = ()

    record = _record_at(_record(), [moved], (), (1.0,), priced=True)

    assert record.capital_cost == pytest.approx(133_705.0, abs=1.0)
    assert record.annual_capital_cost == pytest.approx(13_370.5, abs=0.1)


def test_a_moved_refrigerator_is_recorded_on_its_cooling():
    # From 150 kW of cooling, half of what there is, to 282.33 kW at 139.61 kW
    # of work: a COP of 2.022 and 0.941 of the cooling. They were the heat it
    # rejects over its work, 3.022, and a load share of 1 (V-45).
    record = _record(
        condenser_duty=200.0, evaporator_duty=150.0, work=50.0, load_fraction=0.5
    )

    moved = _record_at(
        record,
        [_performance(282.33 + 139.61, 282.33)],
        (),
        (1.0,),
        refrigeration=True,
    )

    assert moved.cop == pytest.approx(2.022, abs=1e-3)
    assert moved.load_fraction == pytest.approx(0.941, abs=1e-3)


def test_a_moved_refrigerator_pays_for_the_heat_it_rejects_to_air_there():
    # From 200 kW to air at 20 $/MWh over 8,300 h to 300 kW: 49,800 $/y.
    record = _record(
        rejected_heat=200.0,
        rejected_by_period=(200.0,),
        rejected_heat_price=20.0,
        rejected_heat_cost=33_200.0,
    )

    moved = _record_at(
        record,
        [_performance(420.0, 280.0)],
        (),
        (1.0,),
        refrigeration=True,
        rejected=(300.0,),
        air=(((20.0, 0.0),), SimpleNamespace(annual_op_time=8300.0)),
    )

    assert moved.rejected_by_period == (300.0,)
    assert moved.rejected_heat == pytest.approx(300.0)
    assert moved.rejected_heat_cost == pytest.approx(49_800.0)


def test_a_moved_refrigerator_keeps_the_heat_to_air_of_a_period_of_no_weight():
    # It rejects 200 kW in the second period, which its year does not count, and
    # 300 where it is moved to. The record kept the 200, for any year that does
    # (the lead on Codex's point on #878, 2026-12-31).
    record = _record(rejected_by_period=(0.0, 200.0), rejected_heat_price=20.0)

    moved = _record_at(
        record,
        [_performance(400.0, 280.0), _performance(420.0, 280.0)],
        (),
        (1.0, 0.0),
        refrigeration=True,
        rejected=(0.0, 300.0),
        air=(((20.0, 0.0),) * 2, SimpleNamespace(annual_op_time=8300.0)),
    )

    assert moved.rejected_by_period == (0.0, 300.0)
    assert (moved.rejected_heat, moved.rejected_heat_cost) == (0.0, 0.0)


def _air_priced_by_period():
    """A refrigerator shared by two periods, half a year each, whose
    condensers reject to outside air at 10 $/MWh in one and 20 in the other."""
    from OpenPinch import PinchProblem
    from OpenPinch.application.workflows.heat_pump_design import (
        heat_pump_design_case,
    )
    from tests.application.test_refrigerator_at_its_bill import _chilled_load

    source = _chilled_load(200.0, several=True).to_problem_json()
    # The cooling water is too warm for the machine: it only prices the air.
    source["utilities"][0].update(
        t_supply=40.0, t_target=45.0, price={"values": [10.0, 20.0], "unit": "$/MWh"}
    )
    source["options"]["HPR_AMBIENT_AIR_ENABLED"] = True
    return heat_pump_design_case(
        PinchProblem(source, project_name="Works"),
        1.0,
        duty="refrigeration",
        levels={"condensers": 1, "evaporators": 1},
        search={"restarts": 0, "evaluations": 1},
        machine="R1",
    )


def test_a_moved_refrigerators_heat_to_air_costs_each_periods_price():
    # Half as much again in the period of 20 $/MWh costs 20 $/MWh, not the
    # 13.75 the machine paid on average before it moved.
    from OpenPinch.analysis.heat_pumps.design_point import (
        evaluate_design_point,
        period_points,
    )
    from OpenPinch.application.workflows.heat_pump_free import run_at_point

    run = _air_priced_by_period()
    start = period_points(run.target)
    larger = start[1].model_copy(
        update={
            "evaporators": tuple(
                level.model_copy(update={"duty": 1.5 * level.duty})
                for level in start[1].evaporators
            ),
            "condensers": tuple(
                level.model_copy(update={"duty": 1.5 * level.duty})
                for level in start[1].condensers
            ),
            "air_duty": 1.5 * start[1].air_duty,
        }
    )
    point = (start[0], larger)

    moved = run_at_point(run, start, point, tuple(map(evaluate_design_point, point)))

    full, part = (one.air_duty for one in point)
    assert moved.record.rejected_heat_cost == pytest.approx(
        (0.5 * full * 10.0 + 0.5 * part * 20.0) * 8.3
    )


def test_a_moved_refrigerators_heat_to_air_costs_what_its_design_is_costed_at():
    # A design's own options, here 4,000 h a year, not the case's 8,300 h.
    from dataclasses import replace

    from OpenPinch.analysis.heat_pumps.design_point import (
        evaluate_design_point,
        period_points,
    )
    from OpenPinch.application.workflows.heat_pump_free import run_at_point

    run = _air_priced_by_period()
    costing = replace(run.target.config.costing, annual_op_time=4000.0)
    start = period_points(run.target)

    moved = run_at_point(
        run, start, start, tuple(map(evaluate_design_point, start)), costing=costing
    )

    assert moved.record.rejected_heat_cost == pytest.approx(
        run.record.rejected_heat_cost * 4000.0 / 8300.0
    )


def test_the_loop_prices_heat_to_air_by_period_at_its_designs_options(monkeypatch):
    # 10 and 20 $/MWh over the 4,000 h a year the design asks for, in what the
    # free solve minimises and in the machine recorded where it moves to.
    from OpenPinch.application.workflows import heat_pump_free

    run = _air_priced_by_period()
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [
            SimpleNamespace(
                network=SimpleNamespace(total_annual_cost=1000.0, exchangers=[])
            )
        ],
    )
    seen, moved = {}, []
    place = heat_pump_free.run_at_point

    def placed(*args, **kwargs):
        moved.append(place(*args, **kwargs).record.rejected_heat_cost)
        return place(*args, **kwargs)

    monkeypatch.setattr(heat_pump_free, "run_at_point", placed)
    monkeypatch.setattr(
        heat_pump_free, "free_heat_pump_point", lambda *_args, **kw: seen.update(kw)
    )

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={
            "options": {"HENS_HEAT_PUMP_FREE": True, "COSTING_ANNUAL_OP_TIME": 4000.0}
        },
    )

    assert seen["rejection_prices"] == pytest.approx((40.0, 80.0))
    assert moved[0] == pytest.approx(run.record.rejected_heat_cost * 4000.0 / 8300.0)


def _limited_water(monkeypatch):
    """The refrigerator of ``_air_priced_by_period`` with 1,500 kW of water,
    of which its best network's own cooler takes 300 kW in the first period:
    1,341 kW to air has 1,200 kW of room there, and 804 kW all it needs in
    the second."""
    from dataclasses import replace

    from OpenPinch.application.workflows import heat_pump_free
    from OpenPinch.domain.enums import HeatExchangerKind

    run = _air_priced_by_period()
    source = run.case.to_problem_json()
    source["utilities"][0]["maximum_heat_flow"] = {"value": 1500.0, "unit": "kW"}
    run = replace(run, case=type(run.case)(source, project_name="Works"))
    utilities = run.case._require_prepared_root_zone().cold_utilities
    (water,) = [key for key, one in utilities.items() if one.name == "CW"]
    cooler = SimpleNamespace(
        kind=HeatExchangerKind.COLD_UTILITY,
        source_stream="Plant.H1",
        sink_stream=water,
        stage=None,
        area=10.0,
        period_states=[
            SimpleNamespace(period_id=period, duty=duty, active=True)
            for period, duty in zip(run.case.period_ids, (300.0, 0.0), strict=True)
        ],
    )
    network = SimpleNamespace(total_annual_cost=1000.0, exchangers=[cooler])
    monkeypatch.setattr(
        heat_pump_free,
        "ranked_networks",
        lambda result: [SimpleNamespace(network=network)],
    )
    return run


def test_the_free_solve_pays_what_the_last_kw_to_air_costs(monkeypatch):
    # 100 $/MWh beyond the water's limit in the first period, the water's 20
    # in the second, over 8,300 h.
    from OpenPinch.application.workflows import heat_pump_free

    run = _limited_water(monkeypatch)
    seen = {}
    monkeypatch.setattr(
        heat_pump_free, "free_heat_pump_point", lambda *_args, **kw: seen.update(kw)
    )

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    assert seen["rejection_prices"] == pytest.approx((830.0, 166.0))


def test_the_loop_compares_networks_at_the_room_each_leaves_the_machine(monkeypatch):
    # Half a year of 1,200 kW at 10 $/MWh with 140.8 kW at 100, and half of
    # 804.5 kW at 20: the machine alone has all of the water to itself.
    from OpenPinch.application.workflows import heat_pump_free

    run = _limited_water(monkeypatch)
    compared = []

    def looped(start, incumbent, **_settings):
        compared.append(incumbent.cost)
        return SimpleNamespace(network=None)

    monkeypatch.setattr(heat_pump_free, "run_outer_loop", looped)

    heat_pump_free.free_heat_pump(
        run,
        SimpleNamespace(result=None),
        arguments={"options": {"HENS_HEAT_PUMP_FREE": True}},
    )

    first, second = run.record.rejected_by_period
    air = (1200.0 * 10.0 + (first - 1200.0) * 100.0 + second * 20.0) / 2.0 * 8.3
    alone = run.record.annual_cost - run.record.rejected_heat_cost
    assert compared == pytest.approx([1000.0 + alone + air])


def test_a_refrigerator_grows_to_all_its_cooling_and_no_further():
    # At 0.8 of its cooling it may grow by a quarter, on its evaporator; its
    # condenser takes that and the work, whose share moves with the
    # temperatures. A heat pump is bounded the other way round.
    from OpenPinch.application.workflows.heat_pump_free import _largest_sizes

    record = _record(load_fraction=0.8)

    condenser, evaporator = _largest_sizes(
        record, 0.5, 0.1, capital_budget=None, refrigeration=True
    )
    assert (condenser, evaporator) == pytest.approx((1.375, 1.25))

    condenser, evaporator = _largest_sizes(
        record, 0.5, 0.1, capital_budget=None, refrigeration=False
    )
    assert (condenser, evaporator) == pytest.approx((1.25, 1.375))


def test_a_checked_point_over_the_capital_budget_is_refused():
    # The free solve bounds a linear price; the law at the point decides. A
    # start already over the budget may still move to a cheaper machine.
    from OpenPinch.application.workflows.heat_pump_free import _over_budget

    start = _record(capital_cost=100_000.0)

    assert not _over_budget(_record(capital_cost=119_000.0), start, 120_000.0)
    assert _over_budget(_record(capital_cost=121_000.0), start, 120_000.0)
    assert not _over_budget(_record(capital_cost=121_000.0), start, None)

    dear = _record(capital_cost=150_000.0)

    assert not _over_budget(_record(capital_cost=140_000.0), dear, 120_000.0)
    assert _over_budget(_record(capital_cost=160_000.0), dear, 120_000.0)


def test_a_moved_machine_keeps_its_work_and_heat_in_each_period():
    # Moved from 300 and 600 kW of heat to 400 and 500: a call at other
    # weights prices the work of the new point, not of the target's.
    record = NetworkHeatPump(
        machine="HP",
        cycle="carnot",
        condenser_duty=600.0,
        evaporator_duty=450.0,
        work=112.5,
        cop=4.0,
        electricity_cost=100.0,
        capital_cost=1000.0,
        annual_capital_cost=100.0,
        period_ids=("a", "b"),
        work_by_period=(75.0, 150.0),
        duty_by_period=(300.0, 600.0),
    )

    moved = _record_at(
        record, [_performance(400.0, 300.0), _performance(500.0, 380.0)], (), (0.5, 0.5)
    )

    assert moved.work_by_period == pytest.approx((100.0, 120.0))
    assert moved.duty_by_period == pytest.approx((400.0, 500.0))
