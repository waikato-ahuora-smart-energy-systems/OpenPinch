"""A shared multiperiod heat pump target runs one installed machine.

Design-and-operate (review finding 19, decided 2026-11-28): a vapour
compression heat pump shared by several periods is one installed machine,
which each period runs within its sizes and turndown. Targets still search
the shared design vector, which knows no duty turndown, so this test fails
until targets use design-and-operate: on the crude preheat train (water,
one condenser and one evaporator, a quarter of the load) the turndown
period runs the shared design (13 to 14 kW of work at small budgets) although
it needs under a tenth of the peak-sized compressor's volume, below
HPR_TURNDOWN_DUTY 0.3; the base and peak periods can run it.
"""

from __future__ import annotations

import pytest

from OpenPinch import PinchProblem

# Heat pump mechanics with a small search: heat at the electricity price,
# the default before it was drawn from the case (tests/conftest.py).
pytestmark = pytest.mark.heat_at_electricity_price


def _work(output) -> float:
    return float(output["w_net"] if isinstance(output, dict) else output.w_net)


def test_a_shared_heat_pump_target_is_off_where_it_cannot_turn_down():
    problem = PinchProblem("crude_preheat_train_multiperiod.json", project_name="x")

    target = problem.target.vapour_compression_heat_pump(
        period_id="base",
        options={
            "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
            # At 0.3 the turndown period can run the machine too.
            "HPR_TURNDOWN_DUTY": 0.5,
            # The peak machine alone: a smaller one the turndown period could
            # run is not what is tested.
            "HPR_SIZE_SEARCH_EVALUATIONS": 0,
            # The duty axis alone: the turndown period's own design lifts at
            # a ratio of 11, which at the default 0.25 would hold the peak's
            # own design (2.5) below the floor too.
            "HPR_TURNDOWN_PRESSURE_RATIO": 0.0,
        },
        refrigerants=["water"],
        load_fraction=0.25,
        condensers=1,
        evaporators=1,
        # At 10 the base and peak periods find no operation within the cycle
        # limits.
        maximum_evaluations=50,
    )

    outputs = target.hpr_details.period_outputs
    assert _work(outputs["turndown"]) == 0.0
    assert _work(outputs["peak"]) > 0.0


def test_a_shared_heat_pump_no_period_can_run_is_no_target():
    # At four evaluations and the default pressure-ratio turndown no period
    # can run the installed machine; the target returned it anyway, all
    # three periods idle and its capital charged. (Six, before the search
    # started from every period's warm starts, review finding 8: at six it
    # now finds the peak period's operation.)
    problem = PinchProblem("crude_preheat_train_multiperiod.json", project_name="x")

    with pytest.warns(UserWarning, match="have no machine"):
        target = problem.target.vapour_compression_heat_pump(
            period_id="base",
            options={
                "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
                "HPR_TURNDOWN_DUTY": 0.9,
                # Since review row R1.1 the peak period finds an operation
                # at the default pressure-ratio turndown; held to 0.99 of
                # its design pressure ratio, no period can run it.
                "HPR_TURNDOWN_PRESSURE_RATIO": 0.99,
                # The peak machine alone: a period can run its own machine,
                # which the size search starts from too.
                "HPR_SIZE_SEARCH_EVALUATIONS": 0,
            },
            refrigerants=["water"],
            load_fraction=0.25,
            condensers=1,
            evaporators=1,
            # At 10 the base and peak designs are poor enough for the turndown
            # period to run the machine alone.
            maximum_evaluations=50,
        )
    assert "found no heat pump design" in target.no_machine_reason
    assert target.hpr_capital_cost == 0.0
