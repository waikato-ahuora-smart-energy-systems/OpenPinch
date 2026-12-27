"""Turbine stage records reach the cogeneration target and its result rows."""

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.thermodynamics.water import psat_T
from OpenPinch.contracts.reporting import TargetResults
from OpenPinch.contracts.turbine import TurbineSolveResult


def _level(name, kind, temperature):
    # A cold utility warms from its supply, so its 0.5 K span runs up to
    # ``temperature``.
    low, high = temperature - 0.5, temperature
    supply, target = (high, low) if kind == "Hot" else (low, high)
    return {
        "name": name,
        "type": kind,
        "t_supply": {"value": supply, "unit": "degC"},
        "t_target": {"value": target, "unit": "degC"},
        "dt_cont": {"value": 1, "unit": "degC"},
        "price": {"value": 10, "unit": "$/MWh"},
        "htc": {"value": 1, "unit": "kW/m^2/degC"},
        "heat_flow": None,
    }


def _stream(name, t_supply, t_target, heat_flow):
    return {
        "zone": "Plant",
        "name": name,
        "t_supply": {"value": t_supply, "unit": "degC"},
        "t_target": {"value": t_target, "unit": "degC"},
        "heat_flow": heat_flow,
        "dt_cont": {"value": 5, "unit": "degC"},
        "htc": {"value": 1, "unit": "kW/m^2/degC"},
    }


def _problem(*, cold_duty, hot_levels=(("LP", 90.0),), options=None):
    return PinchProblem(
        {
            "streams": [
                _stream("Cold", 40, 70, cold_duty),
                _stream("Hot", 35, 30, {"value": 100, "unit": "kW"}),
            ],
            "utilities": [
                *(_level(name, "Hot", t) for name, t in hot_levels),
                _level("CU", "Cold", 10.1),
            ],
            "options": options or {},
        }
    )


def _turbine_rows(rows):
    return [row for row in rows if row.turbine_result is not None]


@pytest.fixture(scope="module")
def solved():
    problem = _problem(cold_duty={"value": 6000, "unit": "kW"})
    target = problem.target.cogeneration()
    return problem, target


def test_target_keeps_the_validated_solve_result(solved):
    _, target = solved

    result = target.turbine_result

    assert isinstance(result, TurbineSolveResult)
    assert result.mode == "above_pinch"
    assert result.converged is target.turbine_converged
    assert result.total_work == pytest.approx(target.work_target, rel=1e-12)
    assert len(result.stages) == 1


def test_stage_records_are_in_the_documented_units(solved):
    _, target = solved
    result = target.turbine_result
    stage = result.stages[0]

    # kW
    assert stage.process_duty == pytest.approx(6000.0, rel=1e-6)
    assert stage.work_actual == pytest.approx(target.work_target, rel=1e-9)
    # degC and bar
    assert stage.temperature == pytest.approx(89.5, abs=1e-9)
    assert stage.pressure_out == pytest.approx(psat_T(89.5), rel=1e-9)
    assert stage.pressure_in == pytest.approx(result.inlet_pressure, rel=1e-9)
    # kg/s times kJ/kg gives kW
    assert stage.mass_flow_extracted * (
        stage.enthalpy_out - stage.condensate_enthalpy
    ) == pytest.approx(stage.process_duty, rel=1e-5)


def test_result_row_carries_the_record_as_a_copy(solved):
    problem, target = solved

    row = _turbine_rows(problem.results.targets)[0]

    assert row.turbine_result == target.turbine_result
    assert row.turbine_result is not target.turbine_result
    assert row.turbine_result.stages[0] is not target.turbine_result.stages[0]


def test_record_survives_a_json_round_trip(solved):
    problem, _ = solved
    row = _turbine_rows(problem.results.targets)[0]

    restored = TargetResults.model_validate_json(row.model_dump_json())

    assert restored.turbine_result == row.turbine_result


def test_rows_without_a_turbine_run_have_no_record(solved):
    problem, _ = solved

    rows = problem.results.targets

    assert all(
        (row.turbine_result is None) == (row.turbine_converged is None) for row in rows
    )


def test_cogeneration_target_can_be_the_base_of_another(solved):
    problem, target = solved

    again = problem.target.sun_smith_cogeneration(base_target=target)

    assert again.turbine_result.turbine_model == "Sun & Smith (2015)"
    assert target.turbine_result.turbine_model != "Sun & Smith (2015)"


def test_each_period_row_has_its_own_record_and_the_average_has_none():
    problem = _problem(
        cold_duty={"values": [5000.0, 6000.0], "unit": "kW"},
        options={
            "PROBLEM_PERIOD_IDS": ["low", "high"],
            "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
        },
    )
    problem.target.all_periods.cogeneration()

    report = problem.report(include_periods=True, include_weighted_average=True)

    rows = {
        row.period_id: row
        for row in report.targets
        if row.turbine_converged is not None
    }
    assert rows["low"].turbine_result.stages[0].process_duty == pytest.approx(
        5000.0, rel=1e-6
    )
    assert rows["high"].turbine_result.stages[0].process_duty == pytest.approx(
        6000.0, rel=1e-6
    )
    assert rows["weighted_average"].turbine_result is None


_NO_VIABLE_STAGE = {"POWER_TURB_P_IN": 0.01}

_NO_TURBINE_STATE = {
    "work_target": None,
    "turbine_efficiency_target": None,
    "turbine_converged": None,
    "turbine_diagnostics": [],
    "turbine_result": None,
}


def _turbine_state(target):
    return {name: getattr(target, name) for name in _NO_TURBINE_STATE}


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("cogeneration", {}),
        ("sun_smith_cogeneration", {}),
        ("varbanov_small_turbine_cogeneration", {}),
        ("varbanov_large_turbine_cogeneration", {}),
        ("isentropic_cogeneration", {"efficiency": 0.8}),
    ],
)
def test_rerun_with_no_viable_stage_matches_a_run_from_the_thermal_base(method, kwargs):
    problem = _problem(cold_duty={"value": 6000, "unit": "kW"})
    base = getattr(problem.target, method)(**kwargs)
    base_work = base.work_target
    assert base_work > 0.0

    again = getattr(problem.target, method)(
        base_target=base, options=_NO_VIABLE_STAGE, **kwargs
    )

    fresh_problem = _problem(cold_duty={"value": 6000, "unit": "kW"})
    fresh = getattr(fresh_problem.target, method)(options=_NO_VIABLE_STAGE, **kwargs)
    assert _turbine_state(fresh) == _NO_TURBINE_STATE
    assert _turbine_state(again) == _NO_TURBINE_STATE
    assert base.work_target == base_work
    assert _turbine_rows(problem.results.targets) == []
    assert all(row.work_target is None for row in problem.results.targets)


def _steam_main(*parts):
    """100 MW to a reboiler at 80 degC from one main, given as ``parts`` of
    (supply, target, share of its duty)."""

    def level(t_supply, t_target):
        return {
            "t_supply": {"value": t_supply, "unit": "degC"},
            "t_target": {"value": t_target, "unit": "degC"},
            "dt_cont": {"value": 5, "unit": "degC"},
            "htc": {"value": 1, "unit": "kW/m^2/degC"},
        }

    main = {
        "name": "MP",
        "type": "Hot",
        "price": {"value": 20, "unit": "$/MWh"},
        **level(parts[0][0], parts[-1][1]),
    }
    if len(parts) > 1:
        main["segments"] = [
            {**level(high, low), "heat_flow": {"value": share * 1e5, "unit": "kW"}}
            for high, low, share in parts
        ]
    return PinchProblem(
        {
            "streams": [
                _stream("Reboiler", 80, 81, {"value": 1e5, "unit": "kW"}),
                _stream("Effluent", 60, 40, {"value": 100, "unit": "kW"}),
            ],
            "utilities": [main, _level("CU", "Cold", 25.0)],
        }
    )


@pytest.mark.parametrize(
    "parts",
    [
        ((230, 181, 0.1), (181, 180, 0.9)),
        ((230, 181, 0.1), (181, 180, 0.75), (180, 100, 0.15)),
        ((400, 181, 0.2), (181, 180, 0.8)),
    ],
    ids=["superheat", "superheat and subcooling", "superheat past critical"],
)
@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("cogeneration", {}),
        ("sun_smith_cogeneration", {}),
        ("varbanov_small_turbine_cogeneration", {}),
        ("varbanov_large_turbine_cogeneration", {}),
        ("isentropic_cogeneration", {"efficiency": 0.75}),
    ],
)
@pytest.mark.filterwarnings("ignore:.*is outside its range:UserWarning")
def test_a_steam_main_given_with_its_superheat_exhausts_at_its_own_pressure(
    method, kwargs, parts
):
    # Review of 0.13.0 (critic-4): the superheat made the main a hot water
    # loop, with a stage 10 K above it at 240 degC: 9,957 kW of isentropic
    # work where the plain main gives 18,726.
    plain = getattr(_steam_main((181, 180, 1.0)).target, method)(**kwargs)

    target = getattr(_steam_main(*parts).target, method)(**kwargs)

    (stage,) = target.turbine_result.stages
    assert stage.temperature == pytest.approx(180.0)
    assert stage.pressure_out == pytest.approx(psat_T(180.0))
    assert target.work_target == pytest.approx(plain.work_target, rel=1e-3)


@pytest.mark.parametrize("option", ["POWER_ETA_MECH", "POWER_LOAD_FRACTION"])
def test_a_percentage_given_for_a_turbine_fraction_warns(option):
    # The service cut the value to 1 before the check that warns of it
    # (review of 0.13.0, G-APP-22); POWER_MIN_EFF did warn.
    problem = _problem(cold_duty={"value": 6000, "unit": "kW"}, options={option: 95.0})

    with pytest.warns(UserWarning, match=option):
        problem.target.cogeneration()


@pytest.mark.parametrize(
    ("parts", "stage"),
    [
        (((182, 180, 1.0),), 192),
        (((230, 181, 0.6), (181, 180, 0.4)), 240),
    ],
    ids=["2 K wide", "mostly sensible"],
)
def test_a_hot_utility_taken_for_a_hot_water_loop_says_so(parts, stage):
    # A narrow hot water loop looks the same as a wide steam main, so the
    # stage stands 10 K above the hot end as before, and the user is told.
    problem = _steam_main(*parts)

    with pytest.warns(
        UserWarning, match=f"'MP'.*hot water loop.*condenses at {stage} degC"
    ):
        target = problem.target.isentropic_cogeneration(efficiency=0.75)

    assert target.turbine_result.stages[0].temperature == pytest.approx(stage)


@pytest.mark.filterwarnings("error::UserWarning")
def test_a_plain_hot_water_loop_draws_no_warning():
    # Nobody takes a loop that cools by 30 K for a steam main.
    loop = _steam_main((200, 170, 1.0))

    target = loop.target.isentropic_cogeneration(efficiency=0.75)

    assert target.turbine_result.stages[0].temperature == pytest.approx(210)


def test_a_hot_utility_the_turbine_cannot_feed_is_named():
    # Review of 0.13.0 (G-UTIL-21): 20 bar steam cannot feed a main that
    # condenses at 250 degC; the work came from the other main alone, and
    # nothing said so.
    problem = PinchProblem(
        {
            "streams": [
                _stream("High", 235, 240, {"value": 1400, "unit": "kW"}),
                _stream("Low", 100, 130, {"value": 1000, "unit": "kW"}),
                _stream("Hot", 35, 30, {"value": 100, "unit": "kW"}),
            ],
            "utilities": [
                _level("HPS", "Hot", 250.0),
                _level("LPS", "Hot", 150.0),
                _level("CU", "Cold", 10.1),
            ],
        }
    )

    with pytest.warns(UserWarning, match=r"leaves out 'HPS' \(1400 kW\).*20 bar"):
        target = problem.target.isentropic_cogeneration(
            efficiency=0.8,
            options={"POWER_TURB_P_IN": 20.0, "POWER_TURB_T_IN": 300.0},
        )

    (stage,) = target.turbine_result.stages
    assert stage.temperature == pytest.approx(149.5)
