"""A heat pump over several periods is priced on what it does in each.

Its electricity is its work in each period for that period's share of the
year. Its compressor is bought once, for the largest condenser duty any
period asks of it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from OpenPinch.analysis.heat_exchanger_networks.heat_pump_cost import (
    heat_pump_record,
)
from OpenPinch.analysis.targeting.utilities import AmbientRates
from OpenPinch.domain.stream import Stream

COSTING = SimpleNamespace(
    hpr_ele_price=100.0, annual_op_time=8300.0, discount_rate=0.07, service_life=20.0
)


def _period(condenser: float, evaporator: float, work: float) -> dict:
    return {
        "hpr_hot_streams": {
            "HP_H1": Stream(
                name="HP_H1",
                supply_temperature=230.0,
                target_temperature=229.99,
                heat_flow=condenser,
            )
        },
        "hpr_cold_streams": {
            "HP_C1": Stream(
                name="HP_C1",
                supply_temperature=100.0,
                target_temperature=100.01,
                heat_flow=evaporator,
            )
        },
        "w_net": work,
    }


def test_electricity_follows_the_period_weights_and_capital_the_largest_duty():
    low, high = _period(300.0, 200.0, 100.0), _period(600.0, 400.0, 200.0)
    target = SimpleNamespace(
        hpr_cycle="Cascade Carnot cycles",
        # The target's own fields hold one period: the first.
        hpr_work=100.0,
        hpr_cop=3.0,
        hpr_hot_streams=low["hpr_hot_streams"],
        hpr_cold_streams=low["hpr_cold_streams"],
        hpr_details=SimpleNamespace(period_outputs={"low": low, "high": high}),
    )

    record = heat_pump_record(
        target,
        machine="HP",
        costing=COSTING,
        cost_per_kw=200.0,
        period_weights={"low": 0.25, "high": 0.75},
    )

    # 0.25 x 100 kW + 0.75 x 200 kW, at 100 $/MWh over 8300 h.
    assert record.work == pytest.approx(175.0)
    assert record.electricity_cost == pytest.approx(175.0 * 100.0 * 8.3)
    # The machine's capacity: the largest duty of any period.
    assert (record.condenser_duty, record.evaporator_duty) == (600.0, 400.0)
    assert record.capital_cost == pytest.approx(200.0 * 600.0)
    # Heat delivered over work drawn, both weighted over the periods.
    assert record.cop == pytest.approx((0.25 * 300.0 + 0.75 * 600.0) / 175.0)


def _three_period_record(weights: tuple[float, float, float]):
    """A machine that gives 300, 600 and 200 kW for 100, 150 and 100 kW of
    work: a COP of 3, 4 and 2."""
    outputs = {
        "turndown": _period(300.0, 200.0, 100.0),
        "base": _period(600.0, 450.0, 150.0),
        "peak": _period(200.0, 100.0, 100.0),
    }
    first = outputs["turndown"]
    target = SimpleNamespace(
        hpr_cycle="Cascade Carnot cycles",
        hpr_work=100.0,
        hpr_cop=3.0,
        hpr_hot_streams=first["hpr_hot_streams"],
        hpr_cold_streams=first["hpr_cold_streams"],
        hpr_details=SimpleNamespace(period_outputs=outputs),
    )
    return heat_pump_record(
        target,
        machine="HP",
        costing=COSTING,
        cost_per_kw=200.0,
        period_weights=dict(zip(outputs, weights)),
    )


def test_a_call_prices_the_rejected_heat_at_its_own_rejector_and_weights():
    # 0.9 x 300 + 0.1 x 600 kW at the 5 $/MWh the call's case pays; without
    # that case's rates the machine keeps the price it was recorded at.
    from OpenPinch.analysis.heat_exchanger_networks.costing import priced_heat_pumps

    record = _three_period_record((0.2, 0.6, 0.2)).model_copy(
        update={
            "rejected_heat": 450.0,
            "rejected_by_period": (100.0, 300.0, 600.0),
            "rejected_heat_price": 20.0,
            "rejected_heat_cost": 1.0,
        }
    )
    year = {"turndown": 0.0, "base": 0.9, "peak": 0.1}

    (machine,) = priced_heat_pumps(
        [record], COSTING, year, ambient=(AmbientRates((), (5.0, 0.0)),) * 3
    )
    (kept,) = priced_heat_pumps([record], COSTING, year)

    assert machine.rejected_heat == pytest.approx(330.0)
    assert machine.rejected_heat_cost == pytest.approx(330.0 * 5.0 * 8.3)
    assert kept.rejected_heat_cost == pytest.approx(330.0 * 20.0 * 8.3)


def test_rejected_heat_keeps_its_recorded_mean_without_a_cases_weights():
    # 0.2 x 100 + 0.6 x 300 + 0.2 x 600 = 320 kW at 20 $/MWh, as recorded:
    # not the first period's 100 kW.
    from OpenPinch.analysis.heat_exchanger_networks.costing import priced_heat_pumps

    record = _three_period_record((0.2, 0.6, 0.2)).model_copy(
        update={
            "rejected_heat": 320.0,
            "rejected_by_period": (100.0, 300.0, 600.0),
            "rejected_heat_price": 20.0,
            "rejected_heat_cost": 1.0,
        }
    )

    (machine,) = priced_heat_pumps([record], COSTING)

    assert machine.rejected_heat == pytest.approx(320.0)
    assert machine.rejected_heat_cost == pytest.approx(320.0 * 20.0 * 8.3)
    assert machine.rejected_by_period == (100.0, 300.0, 600.0)


def test_a_years_cop_is_the_years_heat_over_the_years_work():
    # 0.2 x 300 + 0.6 x 600 + 0.2 x 200 = 460 kW of heat for
    # 0.2 x 100 + 0.6 x 150 + 0.2 x 100 = 130 kW of work: 3.538, where the
    # first period alone has 3 and the mean of the periods' own COPs is 3.4.
    record = _three_period_record((0.2, 0.6, 0.2))

    assert record.work == pytest.approx(130.0, rel=1e-12)
    assert record.cop == pytest.approx(460.0 / 130.0, rel=1e-12)


def test_a_refrigerators_year_cop_is_its_cooling_over_its_work():
    # 0.25 x 200 + 0.75 x 400 = 350 kW of cooling for 175 kW of work: 2, not
    # the 3 its condensers' heat gives.
    low, high = _period(300.0, 200.0, 100.0), _period(600.0, 400.0, 200.0)
    target = SimpleNamespace(
        hpr_cycle="Cascade Carnot cycles",
        hpr_work=100.0,
        hpr_cop=2.0,
        hpr_hot_streams=low["hpr_hot_streams"],
        hpr_cold_streams=low["hpr_cold_streams"],
        hpr_details=SimpleNamespace(period_outputs={"low": low, "high": high}),
    )

    record = heat_pump_record(
        target,
        machine="R1",
        costing=COSTING,
        cost_per_kw=200.0,
        period_weights={"low": 0.25, "high": 0.75},
        refrigeration=True,
    )

    assert record.cop == pytest.approx(2.0)
    assert record.duty_by_period == (200.0, 400.0)


def test_heat_rejected_to_air_costs_each_periods_price_for_its_share():
    # 0.25 x 300 kW at 20 $/MWh and 0.75 x 600 kW at 10: 6 $/h over 8,300 h;
    # its CO2 factor is that of the heat, (75 x 0.02 + 450 x 0.04) / 525.
    low = _period(300.0, 200.0, 100.0) | {"Q_amb_cold_condenser": 300.0}
    high = _period(600.0, 400.0, 200.0) | {"Q_amb_cold_condenser": 600.0}
    target = SimpleNamespace(
        hpr_cycle="Cascade Carnot cycles",
        hpr_work=100.0,
        hpr_cop=2.0,
        hpr_hot_streams=low["hpr_hot_streams"],
        hpr_cold_streams=low["hpr_cold_streams"],
        hpr_details=SimpleNamespace(period_outputs={"low": low, "high": high}),
    )

    record = heat_pump_record(
        target,
        machine="R1",
        costing=COSTING,
        cost_per_kw=200.0,
        period_weights={"low": 0.25, "high": 0.75},
        refrigeration=True,
        ambient=(AmbientRates((), (20.0, 0.02)), AmbientRates((), (10.0, 0.04))),
    )

    assert record.rejected_by_period == (300.0, 600.0)
    assert record.rejected_heat == pytest.approx(525.0)
    assert record.rejected_heat_cost == pytest.approx(6.0 * 8300.0)
    assert record.rejected_heat_emission_factor == pytest.approx(19.5 / 525.0)


def test_heat_rejected_in_a_period_of_no_weight_is_kept_for_another_year():
    # Nothing leaves in the year recorded. At equal weights 0.5 x 300 kW do, at
    # the 20 $/MWh of that period, also where a call has no rates of its own: the
    # record held no heat, and it was free (Codex on #878, 2026-12-31).
    from OpenPinch.analysis.heat_exchanger_networks.costing import priced_heat_pumps

    low = _period(300.0, 200.0, 100.0) | {"Q_amb_cold_condenser": 0.0}
    high = _period(300.0, 200.0, 100.0) | {"Q_amb_cold_condenser": 300.0}
    target = SimpleNamespace(
        hpr_cycle="Cascade Carnot cycles",
        hpr_work=100.0,
        hpr_cop=2.0,
        hpr_hot_streams=low["hpr_hot_streams"],
        hpr_cold_streams=low["hpr_cold_streams"],
        hpr_details=SimpleNamespace(period_outputs={"low": low, "high": high}),
    )
    rates = (AmbientRates((), (10.0, 0.0)), AmbientRates((), (20.0, 0.0)))

    record = heat_pump_record(
        target,
        machine="R1",
        costing=COSTING,
        cost_per_kw=200.0,
        period_weights={"low": 1.0, "high": 0.0},
        refrigeration=True,
        ambient=rates,
    )

    year = {"low": 0.5, "high": 0.5}
    assert (record.rejected_heat, record.rejected_heat_cost) == (0.0, 0.0)
    for ambient in (rates, None):
        (machine,) = priced_heat_pumps([record], COSTING, year, ambient=ambient)
        assert machine.rejected_heat_cost == pytest.approx(150.0 * 20.0 * 8.3)


def test_period_weights_that_do_not_sum_to_one_are_shares_of_the_year():
    # Weights of 1, 1 and 1 are a third of the year each: 350 / 3 kW of work
    # at 100 $/MWh over 8,300 h is 96,833 $/y, not three times that.
    record = _three_period_record((1.0, 1.0, 1.0))

    assert record.work == pytest.approx(350.0 / 3.0, rel=1e-12)
    assert record.electricity_cost == pytest.approx(96_833.33, abs=0.01)


def test_a_priced_machine_over_several_periods_is_bought_at_its_largest_capital():
    # Each machine is installed for the period that needs it largest, as a
    # retrofit's machine is: the target's own costs are one period's alone.
    low = _period(300.0, 200.0, 100.0) | {
        "hpr_machine_internal_capital_costs": (30_000.0, 9_000.0)
    }
    high = _period(600.0, 400.0, 200.0) | {
        "hpr_machine_internal_capital_costs": (50_000.0, 6_000.0)
    }
    target = SimpleNamespace(
        hpr_cycle="Vapour compression",
        hpr_work=100.0,
        hpr_cop=3.0,
        hpr_hot_streams=low["hpr_hot_streams"],
        hpr_cold_streams=low["hpr_cold_streams"],
        hpr_details=SimpleNamespace(
            period_outputs={"low": low, "high": high},
            hpr_machine_internal_capital_costs=(30_000.0, 9_000.0),
        ),
    )

    record = heat_pump_record(
        target,
        machine="HP",
        costing=COSTING,
        cost_per_kw=200.0,
        period_weights={"low": 0.25, "high": 0.75},
    )

    assert record.capital_cost == pytest.approx(50_000.0 + 9_000.0)


def test_a_machine_costed_at_other_weights_draws_its_work_at_those():
    # 100 kW in one period and 200 in the other, recorded at half a year
    # each. A year of 0.9 and 0.1 draws 0.9 x 100 + 0.1 x 200 = 110 kW: one
    # recorded mean kept 150 at any weights (review 2026-12-25, D-02).
    from OpenPinch.analysis.heat_exchanger_networks.costing import priced_heat_pumps

    low, high = _period(300.0, 200.0, 100.0), _period(600.0, 400.0, 200.0)
    target = SimpleNamespace(
        hpr_cycle="Cascade Carnot cycles",
        hpr_work=100.0,
        hpr_cop=3.0,
        hpr_hot_streams=low["hpr_hot_streams"],
        hpr_cold_streams=low["hpr_cold_streams"],
        hpr_details=SimpleNamespace(period_outputs={"low": low, "high": high}),
    )
    record = heat_pump_record(
        target,
        machine="HP",
        costing=COSTING,
        cost_per_kw=200.0,
        period_weights={"low": 0.5, "high": 0.5},
    )

    (machine,) = priced_heat_pumps([record], COSTING, {"low": 0.9, "high": 0.1})

    assert machine.work == pytest.approx(110.0)
    assert machine.electricity_cost == pytest.approx(110.0 * 100.0 * 8.3)


def test_a_machine_costed_at_other_weights_has_the_cop_of_that_year():
    # Half a year at 300 kW for 100 and half at 600 kW for 150: 450 kW of
    # heat for 125 kW of work, a COP of 3.6, where its own year has 3.538.
    from OpenPinch.analysis.heat_exchanger_networks.costing import priced_heat_pumps

    record = _three_period_record((0.2, 0.6, 0.2))

    (machine,) = priced_heat_pumps(
        [record], COSTING, {"turndown": 0.5, "base": 0.5, "peak": 0.0}
    )

    assert machine.cop == pytest.approx(450.0 / 125.0, rel=1e-12)
