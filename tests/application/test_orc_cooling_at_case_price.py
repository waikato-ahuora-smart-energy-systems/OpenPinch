"""An ORC target prices its cooling at the case's cooling water.

Review 2026-12-16 finding 22 (row R5.1): an ORC's cooling cost change was
priced at ``COSTING_ORC_COOLING_PRICE`` (2.5 $/MWh), while the target's own
utility cost priced the same cooling at the case's cooling water.
"""

from __future__ import annotations

import warnings

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.orc.search import OrcTargetingError


def test_orc_cooling_cost_change_is_its_utility_cost_change_over_the_year():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = PinchProblem("crude_preheat_train.json")
        base = problem.target.direct_heat_integration()
        orc = problem.target.carnot_orc()
    hours = problem.master_zone.config.costing.annual_op_time

    # One design, two routes: the ORC's own costing and the change in the
    # target's utility cost (its cooling, as the power is not in it).
    assert float(orc.orc_cooling_cost_change) == pytest.approx(
        (float(orc.utility_cost) - float(base.utility_cost)) * hours, rel=1e-9
    )


def test_a_case_with_only_a_main_cools_its_orc_at_the_default_price():
    # J4 (review of the joined 0.13.1): the main at 140 degC takes all the
    # process heat, so the case has no cooler for the 858.2 kW the ORC
    # rejects at 30 degC. They were in no bill: 0 kW, 0 $/h and a cooling
    # cost change of 0 although the bill fell from 10 $/h.
    def utility(name, kind, supply, target, price):
        return {
            "name": name,
            "type": kind,
            "t_supply": supply,
            "t_target": target,
            "price": price,
            "dt_cont": 5.0,
        }

    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "P",
                    "name": "H",
                    "t_supply": 200.0,
                    "t_target": 160.0,
                    "heat_flow": 1000.0,
                    "dt_cont": 5.0,
                }
            ],
            "utilities": [
                utility("HPS", "Hot", 250.0, 249.0, 40.0),
                utility("LPS", "Both", 140.0, 139.0, 10.0),
            ],
            "options": {"COSTING_UTILITY_PRICE": 12.0},
        },
        project_name="P",
    )
    base = problem.target.direct_heat_integration()
    with pytest.warns(UserWarning, match="COSTING_UTILITY_PRICE"):
        orc = problem.target.carnot_orc()
    hours = problem.master_zone.config.costing.annual_op_time

    reject = float(orc.orc_condenser_duty)
    assert float(orc.cold_utility_target) == pytest.approx(reject, rel=1e-6)
    assert float(orc.utility_cost) == pytest.approx(reject * 0.012, rel=1e-6)
    assert float(orc.orc_cooling_cost_change) == pytest.approx(
        (float(orc.utility_cost) - float(base.utility_cost)) * hours, rel=1e-6
    )


def test_an_orc_fills_the_cheaper_cooler_before_the_dearer_one():
    # J5 (review of the joined 0.13.1): the ORC frees 144 of the 400 kW the
    # cheap air may take, but its whole reject was booked on the water. The
    # bill rose by 605 $/y while the cooling cost change was -588 $/y.
    def cooler(name, price, **limit):
        return {
            "name": name,
            "type": "Cold",
            "t_supply": 20.0,
            "t_target": 30.0,
            "price": price,
            "dt_cont": 5.0,
            **limit,
        }

    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "P",
                    "name": "H",
                    "t_supply": 150.0,
                    "t_target": 60.0,
                    "heat_flow": 750.0,
                    "dt_cont": 5.0,
                }
            ],
            "utilities": [
                cooler("Air", 1.0, maximum_heat_flow=400.0),
                cooler("CW", 2.0),
            ],
        },
        project_name="P",
    )
    base = problem.target.direct_heat_integration()
    orc = problem.target.carnot_orc()
    hours = problem.master_zone.config.costing.annual_op_time

    duties = {u.name: float(u.heat_flow.value) for u in orc.cold_utilities}
    assert duties["Air"] == pytest.approx(400.0, rel=1e-6)
    assert float(orc.orc_cooling_cost_change) == pytest.approx(
        (float(orc.utility_cost) - float(base.utility_cost)) * hours, rel=1e-6
    )


def _two_mains(low=(2.0, 0.0), high=(20.0, 0.0), **options):
    """1,000 kW at 200 to 80 degC on two mains, each a (price, factor)."""

    def utility(name, kind, supply, target, price, factor=0.0):
        return {
            "name": name,
            "type": kind,
            "t_supply": supply,
            "t_target": target,
            "price": price,
            "dt_cont": 5.0,
            "emission_factor": factor,
        }

    return PinchProblem(
        {
            "streams": [
                {
                    "zone": "P",
                    "name": "H",
                    "t_supply": 200.0,
                    "t_target": 80.0,
                    "heat_flow": 1000.0,
                    "dt_cont": 5.0,
                }
            ],
            "utilities": [
                utility("HPS", "Hot", 250.0, 249.0, 40.0),
                utility("LPS", "Cold", 139.0, 140.0, *low),
                utility("HW", "Cold", 60.0, 70.0, *high),
            ],
            "options": {"COSTING_UTILITY_PRICE": 12.0, **options},
        },
        project_name="P",
    )


def test_an_orc_that_relieves_the_cheaper_main_counts_that_mains_price():
    # K3 (second review of 0.13.1): the relieved heat counted at the mains'
    # mean price, 12.35 $/MWh, though most of it was on LPS at 2 $/MWh: a
    # cost change of -9,196 $/y where the bill rises by 6,396 $/y.
    problem = _two_mains()
    base = problem.target.direct_heat_integration()
    orc = problem.target.carnot_orc()
    hours = problem.master_zone.config.costing.annual_op_time

    assert float(orc.orc_cooling_cost_change) == pytest.approx(
        (float(orc.utility_cost) - float(base.utility_cost)) * hours, rel=1e-6
    )


def test_an_orc_that_loses_money_on_the_bill_is_refused():
    # K3: at half load the bill rises by 24,119 $/y, so the ORC loses 7,721
    # $/y; it was returned as saving 24,026 $/y.
    problem = _two_mains(ORC_LOAD_FRACTION=0.5)

    with pytest.raises(OrcTargetingError, match="ORC_LOAD_FRACTION"):
        problem.target.carnot_orc()


def test_an_orcs_co2_change_is_that_of_the_utilities():
    # K3: with only HW emitting (0.2 kg/kWh), the relieved heat counted at
    # the mains' mean factor.
    problem = _two_mains((10.0, 0.0), (10.0, 0.2), COSTING_ELE_EMISSION_FACTOR=0.0)
    base = problem.target.direct_heat_integration()
    orc = problem.target.carnot_orc()

    assert float(orc.orc_emissions_change.value) == pytest.approx(
        float(orc.utility_emissions.value) - float(base.utility_emissions.value),
        rel=1e-6,
    )


def _main_and_coolers(*coolers, **options):
    """1,000 kW at 200 to 160 degC on a main, beside ``coolers`` at 20 to
    30 degC, each a (name, price, maximum_heat_flow)."""

    def utility(name, supply, target, price, **limit):
        return {
            "name": name,
            "type": "Cold",
            "t_supply": supply,
            "t_target": target,
            "price": price,
            "dt_cont": 5.0,
            **limit,
        }

    return PinchProblem(
        {
            "streams": [
                {
                    "zone": "P",
                    "name": "H",
                    "t_supply": 200.0,
                    "t_target": 160.0,
                    "heat_flow": 1000.0,
                    "dt_cont": 5.0,
                }
            ],
            "utilities": [
                utility("LPS", 139.0, 140.0, 10.0),
                *(
                    utility(name, 20.0, 30.0, price, maximum_heat_flow=limit)
                    for name, price, limit in coolers
                ),
            ],
            "options": options,
        },
        project_name="P",
    )


def test_an_orc_leaves_what_a_limited_cooler_cannot_take_to_the_default_one():
    # K4 (second review of 0.13.1): the main takes the process heat, so the
    # case has no default cooler, and all 858.2 kW of the ORC's heat went on
    # cooling water limited to 100 kW.
    problem = _main_and_coolers(("CW", 2.0, 100.0), COSTING_UTILITY_PRICE=8.0)

    with pytest.warns(UserWarning, match="maximum_heat_flow.*COSTING_UTILITY_PRICE"):
        orc = problem.target.carnot_orc()

    duties = {u.name: float(u.heat_flow.value) for u in orc.cold_utilities}
    assert duties["CW"] == pytest.approx(100.0, rel=1e-6)
    assert duties["CU"] == pytest.approx(float(orc.orc_condenser_duty) - 100.0)


def test_an_orc_fills_every_limited_cooler_before_the_default_one():
    # K4: with two limited coolers all 858.2 kW went on the air, which may
    # take 50 kW, and none on the cooling water.
    problem = _main_and_coolers(
        ("Air", 1.0, 50.0), ("CW", 2.0, 100.0), COSTING_UTILITY_PRICE=8.0
    )
    orc = problem.target.carnot_orc()

    duties = {u.name: float(u.heat_flow.value) for u in orc.cold_utilities}
    assert (duties["Air"], duties["CW"]) == pytest.approx((50.0, 100.0), rel=1e-6)


def _beside_a_compressor(**options):
    """Two zones and two periods on two mains; zone P holds a process MVR."""

    def stream(zone, name, supply, target, duty, **fluid):
        return {
            "zone": zone,
            "name": name,
            "t_supply": supply,
            "t_target": target,
            "heat_flow": duty,
            "dt_cont": 5.0,
            **fluid,
        }

    def utility(name, kind, supply, target, price, factor):
        return {
            "name": name,
            "type": kind,
            "t_supply": supply,
            "t_target": target,
            "price": price,
            "dt_cont": 5.0,
            "emission_factor": factor,
        }

    water = {"fluid_name": "water", "fluid_phase": "vapour"}
    problem = PinchProblem(
        {
            "streams": [
                stream("P", "H", 200.0, 80.0, {"values": [1000, 900], "unit": "kW"}),
                stream("P", "V", 100.0, 99.9, 800.0, **water),
                stream("P", "W", 60.0, 120.0, 850.0),
                stream("Q", "H2", 200.0, 80.0, 500.0),
            ],
            "utilities": [
                utility("HPS", "Hot", 250.0, 249.0, 40.0, 0.0),
                utility("LPS", "Cold", 139.0, 140.0, 2.0, 0.0),
                utility("HW", "Cold", 60.0, 70.0, 20.0, 0.01),
            ],
            "options": {
                "PROBLEM_PERIOD_IDS": ["a", "b"],
                "COSTING_UTILITY_PRICE": 12.0,
                "COSTING_ELE_EMISSION_FACTOR": 0.1,
                "COSTING_CARBON_PRICE": 5.0,
                **options,
            },
        },
        project_name="S",
    )
    problem.components.add_process_mvr("V", mvr_stage_t_lift=10)
    return problem


@pytest.mark.parametrize("zone", [None, "P"])
@pytest.mark.parametrize("shared", [False, True])
def test_an_orcs_changes_are_the_same_after_an_earlier_target(zone, shared):
    # L3 (last check of 0.13.1): the earlier target holds the electricity of
    # the zone's process compressor, 32.6 kW, and the ORC's bill did not yet:
    # the ORC was credited with all of it, 27,216 $/y and 27.1 t/y.
    def changes(problem):
        periods = problem.target.all_periods.carnot_orc(
            zone=zone, maximum_restarts=1, maximum_iterations=20
        )
        return [
            float(value.value)
            for period in periods.values()
            for row in period.targets
            if row.orc_emissions_change is not None
            for value in (
                row.orc_cooling_cost_change,
                row.orc_total_annualized_cost_change,
                row.orc_emissions_change,
            )
        ]

    options = {"ORC_MULTIPERIOD_OPTIMIZATION_ENABLED": shared}
    alone = changes(_beside_a_compressor(**options))
    later = _beside_a_compressor(**options)
    later.target.all_periods.direct_heat_integration(zone=zone)

    assert len(alone) == 6
    assert changes(later) == pytest.approx(alone, rel=1e-6)


def test_a_losing_orc_is_refused_after_an_earlier_target_too():
    # L3: at half load it loses money on the bill, but the compressor's
    # electricity, counted as its saving, made it pay.
    problem = _beside_a_compressor(ORC_LOAD_FRACTION=0.5)
    problem.target.direct_heat_integration(zone="P")

    with pytest.raises(OrcTargetingError, match="ORC_LOAD_FRACTION"):
        problem.target.carnot_orc(zone="P")


def test_a_shared_orc_with_only_a_main_counts_the_years_bill():
    # J4: one machine for both periods was still searched with free cooling:
    # its periods took no price from the default cooler, here 12 $/MWh,
    # against a main at 10 and 6 $/MWh.
    def quantity(values, unit):
        return {"values": values, "unit": unit}

    source = {
        "streams": [
            {
                "zone": "P",
                "name": "H",
                "t_supply": 200.0,
                "t_target": 160.0,
                "heat_flow": quantity([1000.0, 600.0], "kW"),
                "dt_cont": 5.0,
            }
        ],
        "utilities": [
            {
                "name": "LPS",
                "type": "Cold",
                "t_supply": 139.0,
                "t_target": 140.0,
                "price": quantity([10.0, 6.0], "$/MWh"),
                "dt_cont": 5.0,
            },
        ],
        "options": {
            "PROBLEM_PERIOD_IDS": ["a", "b"],
            "ORC_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
            "COSTING_UTILITY_PRICE": 12.0,
        },
    }
    changes = []
    for period in ("a", "b"):
        problem = PinchProblem(source, project_name="P")
        base = problem.target.direct_heat_integration(period_id=period)
        with pytest.warns(UserWarning, match="COSTING_UTILITY_PRICE"):
            orc = problem.target.carnot_orc(period_id=period)
        hours = problem.master_zone.config.costing.annual_op_time
        changes.append((float(orc.utility_cost) - float(base.utility_cost)) * hours)

    assert float(orc.orc_cooling_cost_change) == pytest.approx(
        sum(changes) / 2.0, rel=1e-6
    )


def test_a_shared_orc_prices_each_periods_cooling_at_that_periods_price():
    # Codex review of #821: a shared multiperiod ORC priced the whole year's
    # cooling at the requested period's price, so the year's cost depended
    # on which period was asked for.
    problem = PinchProblem(
        {
            "streams": [
                {
                    "zone": "Site",
                    "name": "Hot",
                    "t_supply": 250.0,
                    "t_target": 40.0,
                    "heat_flow": 20000.0,
                },
                {
                    "zone": "Site",
                    "name": "Cold",
                    "t_supply": 20.0,
                    "t_target": 200.0,
                    "heat_flow": 5000.0,
                },
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 270.0, "t_target": 269.9},
                {
                    "name": "CU",
                    "type": "Cold",
                    "t_supply": 15.0,
                    "t_target": 15.1,
                    "price": {"values": [40.0, 10.0], "unit": "$/MWh"},
                },
            ],
            "options": {
                "PROBLEM_PERIOD_IDS": ["summer", "winter"],
                "ORC_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
            },
        },
        project_name="Site",
    )

    summer, winter = (
        problem.target.carnot_orc(stages=1, maximum_iterations=20, period_id=period)
        for period in ("summer", "winter")
    )

    # One machine for the year: its cost is the same whichever period asks.
    assert float(summer.orc_cooling_cost_change) == pytest.approx(
        float(winter.orc_cooling_cost_change), rel=1e-9
    )
