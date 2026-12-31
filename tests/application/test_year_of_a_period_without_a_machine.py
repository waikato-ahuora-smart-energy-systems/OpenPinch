"""The year of a machine that one period has a use for and another has none.

Each period has its own row: with the machine, or without one and with the
reason. The year buys the machine once and lets it stand in the other period,
whose row keeps what that period was asked for and pays. It holds no figure
that no period's row of the machine holds (review of #880, batch-1, idle-2,
idle-3, answers-2 and answers-3).
"""

from __future__ import annotations

from itertools import permutations

import pytest

from OpenPinch.application._problem.periods.aggregation import weighted_average_output
from OpenPinch.contracts.output import TargetOutput
from OpenPinch.contracts.reporting import PinchTemp, TargetResults
from OpenPinch.domain.value import Value

_REASON = "Site in period 'off' has no heat pump that pays for its 400 kW."


def _row(period: str, method: str, **fields) -> TargetResults:
    return TargetResults(
        scope="Site",
        zone_type="Process Zone",
        integration_type="Process",
        target_method=method,
        period_id=period,
        Qh=Value(100.0, "kW"),
        Qc=Value(50.0, "kW"),
        Qr=Value(20.0, "kW"),
        utility_cost=Value(10.0, "$/h"),
        pinch_temp=PinchTemp(hot_temp=None, cold_temp=None),
        hot_utilities=[],
        cold_utilities=[],
        **fields,
    )


def _direct(period: str) -> TargetResults:
    """The heat exchange row, with what an area and a turbine call add."""
    return _row(
        period,
        "Heat Exchange",
        area=Value(100.0, "m^2"),
        num_units=4.0,
        capital_cost=Value(1000.0, "$"),
        annualized_capital_cost=Value(100.0, "$/y"),
        total_cost=Value(900.0, "$/y"),
        work_target=Value(15.0, "kW"),
        power_value_change=Value(300.0, "$/y"),
    )


def _heat_pump(period: str, load: float, work: float, **fields) -> TargetResults:
    return _row(
        period,
        "Heat Pump",
        hpr_cycle="Cascade Carnot cycles",
        hpr_shared_design=False,
        hpr_selected_load=Value(load, "kW"),
        hpr_work=Value(work, "kW"),
        hpr_operating_cost=Value(80_000.0, "$/y"),
        hpr_annualized_capital_cost=Value(0.0, "$/y"),
        **fields,
    )


def _year(
    on: TargetResults, *off: TargetResults, low: TargetResults | None = None
) -> TargetResults:
    """The machine's year, each period with its direct row, "off" at twice the
    weight; ``off`` is that period's own row of the machine, where it has one,
    and ``low`` the machine's in a third period."""
    periods = {"on": [on], "off": list(off), **({"low": [low]} if low else {})}
    year = weighted_average_output(
        [
            TargetOutput(name="Site", period_id=name, targets=[_direct(name), *rows])
            for name, rows in periods.items()
        ],
        [2.0 if name == "off" else 1.0 for name in periods],
        annual_op_time=8000.0,
    )
    return next(row for row in year.targets if row.target_method == on.target_method)


def test_the_year_counts_the_load_of_a_period_in_which_nothing_pays():
    # 500 kW for a third of the year and 400 kW for the rest: 433.3 kW asked
    # for, not the 166.7 kW of the machine alone.
    row = _year(
        _heat_pump("on", 500.0, 120.0),
        _heat_pump("off", 400.0, 0.0, no_machine_reason=_REASON),
    )

    assert row.hpr_selected_load.value == pytest.approx(1300.0 / 3.0)
    assert row.hpr_work.value == pytest.approx(40.0)
    assert row.no_machine_reason is None


@pytest.mark.parametrize("objective", ["operating_cost", "least_work"])
def test_the_years_objective_per_kw_is_that_of_the_periods_with_a_machine(objective):
    # 0.24 on 500 kW and 0.5 on 300 kW are 270 kW over 800 kW. The period
    # without a machine has no objective to weigh its 400 kW by.
    ranked = {"hpr_objective_name": objective, "hpr_objective_unit": "kW/kW"}
    machine = ranked | {"hpr_success": True}
    row = _year(
        _heat_pump("on", 500.0, 120.0, hpr_objective=0.24, **machine),
        _heat_pump("off", 400.0, 0.0, no_machine_reason=_REASON, **ranked),
        low=_heat_pump("low", 300.0, 150.0, hpr_objective=0.5, **machine),
    )

    assert row.hpr_weighted_objective == pytest.approx(270.0 / 800.0)


@pytest.mark.parametrize("own_row", [True, False], ids=["own row", "no row"])
def test_the_years_machine_has_no_area_or_turbine_that_no_period_gives_it(own_row):
    # "off" has 100 m2 and a turbine on its direct row, not on the machine's.
    off = _heat_pump("off", 400.0, 0.0, no_machine_reason=_REASON)

    row = _year(_heat_pump("on", 500.0, 120.0), *([off] if own_row else []))

    assert (row.area, row.num_units, row.total_cost) == (None, None, None)
    assert (row.work_target, row.power_value_change) == (None, None)


@pytest.mark.parametrize("own_row", [True, False], ids=["own row", "no row"])
def test_the_years_orc_has_no_area_that_no_period_gives_it(own_row):
    orc = "Organic Rankine Cycle"
    off = _row("off", orc, no_machine_reason="No ORC pays for its 60 kW.")

    row = _year(
        _row("on", orc, orc_net_power=Value(30.0, "kW")), *([off] if own_row else [])
    )

    assert row.orc_net_power.value == pytest.approx(10.0)
    assert (row.area, row.work_target, row.no_machine_reason) == (None, None, None)


def test_the_year_pays_for_the_boiler_of_a_period_without_a_machine():
    # COSTING_HPR_UTILITY_CAPITAL_RECOVERY_ENABLED: the machine leaves no hot
    # utility in "on", and "off" needs a boiler of 28,318 $/y for its 400 kW.
    def boiler(cost: float) -> dict[str, Value]:
        return {
            "hpr_hot_utility_annualized_capital_cost": Value(cost, "$/y"),
            "hpr_refrigeration_annualized_capital_cost": Value(0.0, "$/y"),
            "hpr_utility_annualized_capital_cost": Value(cost, "$/y"),
        }

    row = _year(
        _heat_pump("on", 500.0, 120.0, **boiler(0.0)),
        _heat_pump("off", 400.0, 0.0, no_machine_reason=_REASON, **boiler(28_318.0)),
    )

    assert row.hpr_utility_annualized_capital_cost.value == pytest.approx(28_318.0)
    assert row.hpr_total_annualized_cost.value == pytest.approx(80_000.0 + 28_318.0)


_TURBINE = {"work_target": 44.0, "power_value_change": 880.0}
_OWN_TURBINE = {"work_target": 370.0, "power_value_change": 7400.0}


def _turbine(figures: dict[str, float]) -> dict[str, Value]:
    return {
        "work_target": Value(figures["work_target"], "kW"),
        "power_value_change": Value(figures["power_value_change"], "$/y"),
    }


def _kind_row(kind: str, period: str, **fields) -> TargetResults:
    """A row of ``kind``: a machine's, or the Total Site's."""
    if kind == "Total Site":
        row = _row(period, "Heat Exchange", **fields)
        return row.model_copy(update={"integration_type": "Utility"})
    if kind == "Heat Pump":
        return _heat_pump(period, 500.0, 120.0, **fields)
    return _row(period, kind, orc_net_power=Value(30.0, "kW"), **fields)


@pytest.mark.parametrize("order", list(permutations(["no steam", "steam", "off"])))
@pytest.mark.parametrize("own_row", [True, False], ids=["own row", "no row"])
@pytest.mark.parametrize("kind", ["Heat Pump", "Organic Rankine Cycle", "Total Site"])
def test_a_filled_row_keeps_its_own_figures_and_only_those_of_its_kind(
    kind, own_row, order
):
    # A row of the period itself is kept as it is: its turbine makes 370 kW. One
    # made from the direct row holds that row's turbine of 15 kW, since rows of
    # this kind hold one, and not its area, since none does. A turbine that
    # stands still in the period listed first takes neither away (second check
    # of #880, re_year-1 and re_year-2).
    reason = {} if kind == "Total Site" else {"no_machine_reason": _REASON}
    rows = {
        "no steam": [_kind_row(kind, "no steam")],
        "steam": [_kind_row(kind, "steam", **_turbine(_TURBINE))],
        "off": [_kind_row(kind, "off", **_turbine(_OWN_TURBINE), **reason)]
        if own_row
        else [],
    }

    year = weighted_average_output(
        [
            TargetOutput(
                name="Site", period_id=name, targets=[_direct(name), *rows[name]]
            )
            for name in order
        ],
        [2.0 if name == "off" else 1.0 for name in order],
        annual_op_time=8000.0,
    )

    row = year.targets[1]
    off = 370.0 if own_row else 15.0
    assert row.work_target.value == pytest.approx((44.0 + 2.0 * off) / 4.0)
    assert (row.area, row.num_units, row.total_cost) == (None, None, None)
