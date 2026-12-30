"""What follows a heat pump target that has no machine."""

import pytest

from OpenPinch.application.workflows.hpr_fluid_set_runs import (
    _PlannedRun,
    run_fluid_sets,
)
from OpenPinch.contracts.hpr_performance_map import HprPerformanceMapRequest
from OpenPinch.contracts.hpr_refrigerant_screen import RefrigerantScreenLayout
from OpenPinch.presentation.reporting.hpr import screen_heat_pump
from tests.application.test_hpr_fluid_set_runs import SINGLE_HOT
from tests.application.test_hpr_period_batch_boundaries import _washing
from tests.support.search import give_heat_pump_design

NO_HEATING = r"no machine.*: Site has no heating to serve \(0 kW\)\."

FOLLOWING = {
    "streams": lambda problem, target: problem.with_heat_pump_streams(target),
    "screen": lambda problem, target: problem.target.hpr_refrigerant_screen(
        target=target
    ),
    "map": lambda problem, target: problem.target.hpr_performance_map(
        target=target,
        request=HprPerformanceMapRequest(
            map_id="none",
            source_temperatures=(40.0,),
            sink_temperatures=(90.0,),
            load_fractions=(1.0,),
        ),
    ),
}


@pytest.mark.parametrize("name", FOLLOWING)
def test_what_needs_a_machine_says_why_there_is_none(name):
    problem = _washing({"0": 0.0}, shared=False)
    with pytest.warns(UserWarning, match="have no machine"):
        target = problem.target.carnot_heat_pump()

    with pytest.raises(ValueError, match=NO_HEATING):
        FOLLOWING[name](problem, target)


def test_a_fluid_set_without_a_machine_is_no_run_to_choose():
    problem = _washing({"0": 0.0}, shared=False)
    with pytest.warns(UserWarning, match="have no machine"):
        target = problem.target.carnot_heat_pump()
    layout = RefrigerantScreenLayout.model_validate(SINGLE_HOT)
    planned = _PlannedRun(layout.method, 1, 1, None, ("Ammonia",), [layout])

    result = run_fluid_sets([planned], lambda _: target)

    assert result.runs[0].error == "Site has no heating to serve (0 kW)."
    assert (result.runs[0].success, result.runs[0].target) == (False, None)
    assert result.best is None


def test_the_graph_is_that_of_the_period_with_a_machine(monkeypatch):
    # A period without a load has a target too, which left none to choose.
    give_heat_pump_design(monkeypatch, (0.1, 0.1, 0.8))
    problem = _washing({"off": 0.0, "run": 500.0}, shared=False)
    with pytest.warns(UserWarning, match="1 of 2 targets have no machine"):
        problem.target.all_periods.carnot_heat_pump(condensers=1, evaporators=1)

    figure = problem.plot.grand_composite_curve_with_heat_pump()

    assert "[run]" in figure.layout.title.text


def test_a_screen_gives_the_reason_for_no_machine():
    # The summary of such a target read "feasible", its objective not a number.
    problem = _washing({"off": 0.0, "run": 500.0}, shared=False)
    with pytest.warns(UserWarning, match="has no heating to serve"):
        summary = screen_heat_pump(
            problem.target.carnot_heat_pump, "Carnot", period_id="off"
        )

    assert summary["status"] == "no machine"
    assert "in period 'off' has no heating to serve (0 kW)" in summary["reason"]
    assert summary["objective"] is None
