"""What follows a heat pump target that has no machine."""

import pytest

from OpenPinch.analysis.orc.search import OrcTargetingError
from OpenPinch.application import targeting
from OpenPinch.application.workflows.hpr_fluid_set_runs import (
    _PlannedRun,
    run_fluid_sets,
)
from OpenPinch.contracts.hpr_performance_map import HprPerformanceMapRequest
from OpenPinch.contracts.hpr_refrigerant_screen import RefrigerantScreenLayout
from OpenPinch.presentation.reporting.hpr import screen_heat_pump
from tests.application.test_batches_keep_what_they_solved import _site
from tests.application.test_hpr_fluid_set_runs import SINGLE_HOT, _screen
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


def test_a_fluid_set_whose_own_zone_fails_carries_that_zones_error(monkeypatch):
    # It read "AttributeError: 'NoneType' object has no attribute 'hpr_success'"
    # where only zones below had an answer (review of #880).
    solve = targeting.compute_direct_heat_pump_or_refrigeration_target

    def refused(zone, **kwargs):
        if zone.name == "Site":
            raise OrcTargetingError("The search was refused.")
        return solve(zone, **kwargs)

    monkeypatch.setattr(
        targeting, "compute_direct_heat_pump_or_refrigeration_target", refused
    )
    problem = _site()

    with pytest.warns(UserWarning, match="Site: The search was refused"):
        result = problem.target.vapour_compression_heat_pump(
            refrigerants=_screen(SINGLE_HOT), load_fraction=0.0, include_subzones=True
        )

    assert {run.error for run in result.runs} == {
        "OrcTargetingError: The search was refused."
    }
    assert problem.results is None


def test_a_period_whose_fluid_sets_all_fail_is_no_period_without_a_machine(
    monkeypatch,
):
    solve = targeting.compute_direct_heat_pump_or_refrigeration_target

    def refused(zone, *, args, **kwargs):
        if args["period_id"] == "hot":
            raise OrcTargetingError("The search was refused.")
        return solve(zone, args=args, **kwargs)

    monkeypatch.setattr(
        targeting, "compute_direct_heat_pump_or_refrigeration_target", refused
    )
    problem = _washing({"hot": 500.0, "warm": 400.0}, shared=False)
    with pytest.warns(UserWarning, match="Site in period 'hot': The search was"):
        outputs = problem.target.all_periods.vapour_compression_heat_pump(
            refrigerants=_screen(SINGLE_HOT), load_fraction=0.0
        )
    assert list(outputs) == ["warm"]

    problem.target.all_periods.direct_heat_integration()

    with pytest.warns(UserWarning, match="Heat Pump target leaves out period 'hot'"):
        problem.summary_frame(include_weighted_average=True)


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
