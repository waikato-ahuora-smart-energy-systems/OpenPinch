"""A call for many zones or periods keeps what it solved and names the rest."""

from __future__ import annotations

import pandas as pd
import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.orc import search
from OpenPinch.analysis.orc.search import OrcTargetingError
from OpenPinch.application import targeting
from OpenPinch.application._problem.periods import aggregation
from OpenPinch.optimisation.errors import NoOptimisationCandidatesError

_ORC = "Organic Rankine Cycle"


def _stream(zone, name, supply, target, heat_flow):
    return {
        "zone": zone,
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_flow": heat_flow,
        "dt_cont": 5.0,
        "htc": 1.0,
    }


def _site(*, options=None, kiln_heat=30000.0) -> PinchProblem:
    """A dryer and a kiln, each with heat to spare below its pinch."""
    return PinchProblem(
        {
            "streams": [
                _stream("Site/Dryer", "D hot", 200.0, 40.0, 20000.0),
                _stream("Site/Dryer", "D cold", 20.0, 150.0, 6000.0),
                _stream("Site/Kiln", "K hot", 220.0, 60.0, kiln_heat),
                _stream("Site/Kiln", "K cold", 30.0, 180.0, 9000.0),
            ],
            "utilities": [
                {"name": "HU", "type": "Hot", "t_supply": 270.0, "t_target": 269.9},
                {"name": "CU", "type": "Cold", "t_supply": 15.0, "t_target": 15.1},
            ],
            "options": dict(options or {}),
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {"name": "Dryer", "type": "Process Zone"},
                    {"name": "Kiln", "type": "Process Zone"},
                ],
            },
        },
        project_name="Site",
    )


@pytest.fixture
def refuse(monkeypatch):
    """``refuse(place, ...)`` gives each ORC the best of its starting designs,
    and refuses it in the zones, the periods or the ``"zone period"`` named."""

    def no_search(*_args, **_kwargs):
        raise NoOptimisationCandidatesError("not searched")

    monkeypatch.setattr(search, "run_multistart_minimisation", no_search)
    solve = targeting.compute_direct_orc_target

    def names(*places):
        def compute(zone, args=None):
            period = (args or {}).get("period_id")
            if {zone.name, period, f"{zone.name} {period}"} & set(places):
                raise OrcTargetingError("The search was refused.")
            return solve(zone, args)

        monkeypatch.setattr(targeting, "compute_direct_orc_target", compute)

    return names


def _orc_rows(problem) -> dict[str, float]:
    return {
        row.scope: float(row.orc_net_power)
        for row in problem.results.targets
        if row.target_method == _ORC
    }


def test_a_zone_that_fails_leaves_the_rows_of_the_others(refuse):
    alone = _site()
    refuse("Kiln")
    alone.target.carnot_orc(zone="Dryer")
    problem = _site()

    with pytest.warns(UserWarning, match="Site/Kiln.*The search was refused"):
        problem.target.carnot_orc(include_subzones=True)

    rows = _orc_rows(problem)
    assert set(rows) == {"Site", "Site/Dryer"}
    assert rows["Site/Dryer"] == pytest.approx(_orc_rows(alone)["Site/Dryer"])


def test_a_call_whose_own_zone_fails_keeps_the_rows_below_it(refuse):
    # It ended in "Targeting did not produce target ...", without the reason.
    problem = _site()
    refuse("Site")

    with pytest.warns(UserWarning, match="Site: The search was refused"):
        target = problem.target.carnot_orc(include_subzones=True)

    assert target is None
    assert set(_orc_rows(problem)) == {"Site/Dryer", "Site/Kiln"}


_PERIODS = {"PROBLEM_PERIOD_IDS": ["spring", "summer", "winter"]}


@pytest.mark.parametrize("off", _PERIODS["PROBLEM_PERIOD_IDS"])
def test_a_period_that_fails_leaves_the_others(refuse, off):
    problem = _site(options=_PERIODS)
    refuse(off)

    with pytest.warns(UserWarning, match=f"'{off}'.*The search was refused"):
        outputs = problem.target.all_periods.carnot_orc(zone="Dryer")

    assert list(outputs) == [p for p in _PERIODS["PROBLEM_PERIOD_IDS"] if p != off]
    assert all(
        [row.scope for row in output.targets if row.target_method == _ORC]
        == ["Site/Dryer"]
        for output in outputs.values()
    )


def test_a_call_without_any_answer_raises_the_error_with_its_place(refuse):
    problem = _site(options=_PERIODS)
    refuse("Dryer")

    with pytest.raises(OrcTargetingError, match="The search was refused") as caught:
        problem.target.carnot_orc(zone="Dryer", period_id="summer")

    assert (caught.value.zone, caught.value.period_id) == ("Site/Dryer", "summer")


def test_the_year_leaves_out_a_period_without_an_answer_and_says_so(refuse):
    problem = _site(
        options={**_PERIODS, "PROBLEM_PERIOD_WEIGHTS": [1.0, 3.0, 2.0]},
        kiln_heat={"values": [30000.0, 24000.0, 20000.0], "unit": "kW"},
    )
    refuse("Kiln winter")
    with pytest.warns(UserWarning, match="No answer for 1 of 9 targets"):
        problem.target.all_periods.carnot_orc(include_subzones=True)

    with pytest.warns(UserWarning, match="Site/Kiln.*leaves out period 'winter'"):
        rows = aggregation.summary_results(
            problem, periods="all_with_weighted_average"
        ).targets

    kiln = {
        row.period_id: float(row.orc_net_power)
        for row in rows
        if row.scope == "Site/Kiln" and row.target_method == _ORC
    }
    assert list(kiln) == ["spring", "summer", "weighted_average"]
    assert kiln["weighted_average"] == pytest.approx(
        (kiln["spring"] + 3.0 * kiln["summer"]) / 4.0
    )


@pytest.mark.parametrize("zone", [None, "Kiln"])
def test_a_later_call_still_knows_of_the_failure(refuse, zone):
    # The failure was known only to the results of its own call: after the next
    # one the year counted the period as running no machine (review of #880).
    problem = _site(options=_PERIODS)
    refuse("Kiln winter")
    with pytest.warns(UserWarning, match="Site/Kiln in period 'winter'"):
        problem.target.all_periods.carnot_orc(zone=zone, include_subzones=True)

    problem.target.all_periods.direct_heat_integration(include_subzones=True)

    with pytest.warns(UserWarning, match="Site/Kiln.*leaves out period 'winter'"):
        year = aggregation.summary_results(problem, periods="weighted_average")
    spring = problem.period_results["spring"].targets
    [kiln], [alone] = (
        [
            float(row.orc_net_power)
            for row in rows
            if row.scope == "Site/Kiln" and row.target_method == _ORC
        ]
        for rows in (year.targets, spring)
    )
    assert kiln == pytest.approx(alone)


def test_a_failure_keeps_the_heat_rows_and_drops_the_machine_before_it(refuse):
    # The period's heat rows went with it, and the ORC of the earlier call came
    # back into the year beside the new ones (review of #880).
    problem = _site(options=_PERIODS)
    problem.target.all_periods.carnot_orc(zone="Dryer")
    refuse("winter")
    with pytest.warns(UserWarning, match="Site/Dryer in period 'winter'"):
        problem.target.all_periods.carnot_orc(zone="Dryer")

    after = problem.period_results
    problem.target.all_periods.direct_heat_integration(zone="Dryer")
    later = problem.period_results

    for results in (after, later):
        assert {
            period: sorted(row.target_method for row in output.targets)
            for period, output in results.items()
        } == {
            "spring": ["Heat Exchange", _ORC],
            "summer": ["Heat Exchange", _ORC],
            "winter": ["Heat Exchange"],
        }


def test_a_target_solved_again_is_no_longer_known_as_failed(refuse):
    problem = _site(options=_PERIODS)
    refuse("winter")
    with pytest.warns(UserWarning, match="Site/Dryer in period 'winter'"):
        problem.target.all_periods.carnot_orc(zone="Dryer")
    assert problem.period_results["winter"]._unanswered

    refuse()
    problem.target.all_periods.carnot_orc(zone="Dryer")

    assert not problem.period_results["winter"]._unanswered


def test_the_year_names_a_period_in_which_nothing_was_answered(refuse):
    problem = _site(options=_PERIODS)
    refuse("winter")
    with pytest.warns(UserWarning, match="No answer for 1 of 3 targets"):
        problem.target.all_periods.carnot_orc(zone="Dryer")

    with pytest.warns(UserWarning, match="Site/Dryer.*leaves out period 'winter'"):
        problem.summary_frame(include_weighted_average=True)


def test_every_report_of_a_year_names_the_period_that_it_leaves_out(refuse, tmp_path):
    # The warning was gone once the file was written, and it said "has no answer"
    # also where winter was solved alone since (second check of #880).
    problem = _site(options=_PERIODS)
    refuse("winter")
    with pytest.warns(UserWarning, match="No answer for 1 of 3 targets"):
        problem.target.all_periods.carnot_orc(zone="Dryer")
    refuse()
    problem.target.carnot_orc(zone="Dryer", period_id="winter")

    with pytest.warns(UserWarning, match="leaves out period 'winter'"):
        report = problem.report(include_weighted_average=True)
        table = problem.summary_frame(include_weighted_average=True)
        path = problem.export_excel(tmp_path, include_weighted_average=True)

    gap = (
        "Site/Dryer: the weighted average of its Organic Rankine Cycle target "
        "leaves out period 'winter', which had no answer in the last all_periods "
        "call. A period solved alone enters with the next target.all_periods call."
    )
    assert report.warnings.count(gap) == 1
    assert list(table["Periods Left Out"].dropna()) == [gap]
    sheets = pd.read_excel(path, sheet_name=None, header=None)
    assert any((sheet == gap).any(axis=None) for sheet in sheets.values())


def test_a_zone_whose_answers_carry_no_weight_has_no_year(refuse):
    problem = _site(options={**_PERIODS, "PROBLEM_PERIOD_WEIGHTS": [0.0, 1.0, 0.0]})
    refuse("Kiln summer")
    with pytest.warns(UserWarning, match="No answer for 1 of 9 targets"):
        problem.target.all_periods.carnot_orc(include_subzones=True)

    with pytest.warns(UserWarning, match="leaves out period 'summer'"):
        year = aggregation.summary_results(problem, periods="weighted_average")

    assert [row.scope for row in year.targets if row.target_method == _ORC] == [
        "Site",
        "Site/Dryer",
    ]


def test_a_year_whose_periods_with_an_answer_carry_no_weight_has_no_machine(refuse):
    # The summary failed with "At least one period weight must be positive"
    # (Codex on #880). The heat rows of the period that carries it are kept.
    problem = _site(options={**_PERIODS, "PROBLEM_PERIOD_WEIGHTS": [0.0, 1.0, 0.0]})
    refuse("summer")
    with pytest.warns(UserWarning, match="No answer for 1 of 3 targets"):
        problem.target.all_periods.carnot_orc(zone="Dryer")

    with pytest.warns(UserWarning, match="leaves out period 'summer'"):
        rows = aggregation.summary_results(
            problem, periods="all_with_weighted_average"
        ).targets

    periods = {
        method: [row.period_id for row in rows if row.target_method == method]
        for method in (_ORC, "Heat Exchange")
    }
    assert periods == {
        _ORC: ["spring", "winter"],
        "Heat Exchange": [*_PERIODS["PROBLEM_PERIOD_IDS"], "weighted_average"],
    }
