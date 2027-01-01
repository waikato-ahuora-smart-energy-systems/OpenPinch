"""A heat pump load given in one place holds in the others.

It is stored in the case, given in the ``options`` of a call or named by it,
and it is one load: a fraction, a duty or a duty by period.
"""

from __future__ import annotations

import json
import re
from importlib.resources import files

import pytest

from OpenPinch import PinchProblem
from OpenPinch.analysis.heat_pumps import service
from OpenPinch.analysis.heat_pumps._multiperiod import preparation
from OpenPinch.application._problem.accessors.design import DesignAccessor
from OpenPinch.application.workflows import heat_pump_design
from OpenPinch.contracts.hpr import HPRTargetingError
from tests.support.search import give_heat_pump_design

SAMPLES = files("OpenPinch.tutorials.sample_cases")


def _sample(name: str, **options) -> PinchProblem:
    case = json.loads((SAMPLES / name).read_text())
    case["options"] = (case.get("options") or {}) | options
    return PinchProblem(case)


@pytest.mark.parametrize(
    "name", sorted(f.name for f in SAMPLES.iterdir() if f.name.endswith(".json"))
)
def test_a_case_takes_its_own_options_back(name):
    problem = _sample(name)
    options = dict(problem.config)

    problem.update_options(options)

    assert dict(problem.config) == options


@pytest.mark.parametrize(
    "load",
    [
        {"HPR_LOAD_MODE": "duty", "HPR_LOAD_DUTY": 100.0},
        {"HPR_LOAD_MODE": "period_values", "HPR_LOAD_PERIOD_VALUES": {"0": 100.0}},
    ],
)
def test_a_case_with_a_load_takes_its_own_options_back(load):
    """It writes the other loads at their defaults, which ask for nothing."""
    problem = _sample("basic_pinch.json", **load)
    options = dict(problem.config)

    problem.update_options(options)

    assert dict(problem.config) == options


def _selected(problem: PinchProblem, **call) -> float:
    """The load (kW) that a Carnot heat pump is sized for."""
    target = problem.target.carnot_heat_pump(condensers=1, evaporators=1, **call)
    return float(target.hpr_load.selected)


DUTY = {"HPR_LOAD_MODE": "duty", "HPR_LOAD_DUTY": 100.0}
BY_PERIOD = {"HPR_LOAD_MODE": "period_values", "HPR_LOAD_PERIOD_VALUES": {"0": 100.0}}


@pytest.mark.parametrize(
    ("stored", "given"),
    [
        (DUTY, {"HPR_LOAD_DUTY": 200.0}),
        (BY_PERIOD, {"HPR_LOAD_PERIOD_VALUES": {"0": 200.0}}),
    ],
)
def test_a_load_in_the_options_of_a_call_is_read_with_the_stored_mode(
    monkeypatch, stored, given
):
    """It was checked against the default mode, a fraction, and refused."""
    give_heat_pump_design(monkeypatch, (0.1, 0.45, 1.0))
    problem = _sample("basic_pinch.json", **stored)

    assert _selected(problem, options=given) == pytest.approx(200.0)


@pytest.mark.parametrize("stored", [DUTY, BY_PERIOD])
def test_a_case_given_another_load_mode_drops_the_load_it_had(stored):
    """A case that held a duty could not go back to a fraction."""
    problem = _sample("basic_pinch.json", **stored)

    problem.update_options({"HPR_LOAD_MODE": "fraction", "HPR_LOAD_FRACTION": 0.5})

    loads = {k: v for k, v in problem.config.items() if k.startswith("HPR_LOAD_")}
    assert loads == {
        "HPR_LOAD_MODE": "fraction",
        "HPR_LOAD_FRACTION": 0.5,
        "HPR_LOAD_DUTY": None,
        "HPR_LOAD_PERIOD_VALUES": {},
    }


def _stored(problem, options):
    problem.update_options(options)


def _in_a_call(problem, options):
    _selected(problem, options=options)


def _beside_a_named_duty(problem, options):
    _selected(problem, options=options, load_duty=300.0)


@pytest.mark.parametrize("give", [_stored, _in_a_call, _beside_a_named_duty])
@pytest.mark.parametrize("stored", [DUTY, BY_PERIOD])
def test_a_full_load_beside_a_duty_is_refused_as_any_fraction_is(stored, give):
    """1.0 is the default, and was left out without a word."""
    problem = _sample("basic_pinch.json", **stored)

    with pytest.raises(ValueError, match="HPR_LOAD_FRACTION cannot be supplied"):
        give(problem, {"HPR_LOAD_FRACTION": 1.0})


def test_duties_by_period_beside_one_duty_are_said_to_be_left_out(monkeypatch):
    """They were left out without a word. A stored case may hold both, so it is
    not refused."""
    give_heat_pump_design(monkeypatch, (0.1, 0.45, 1.0))
    problem = _sample("basic_pinch.json", **DUTY)

    with pytest.warns(UserWarning, match="HPR_LOAD_PERIOD_VALUES is not read"):
        load = _selected(problem, options={"HPR_LOAD_PERIOD_VALUES": {"0": 200.0}})

    assert load == pytest.approx(100.0)


def _kilowatts(duty: float) -> dict:
    return {"value": duty, "unit": "kW"}


FULL = {"HPR_LOAD_MODE": "fraction", "HPR_LOAD_FRACTION": 1.0}
EVERY_SIZE = [{"fraction": 0.4}, {"fraction": 1.0}]


@pytest.mark.parametrize(
    ("stored", "options", "asked"),
    [
        (DUTY, {}, [{"duty": _kilowatts(100.0)}]),
        (DUTY, {"HPR_LOAD_DUTY": 200.0}, [{"duty": _kilowatts(200.0)}]),
        (BY_PERIOD, {}, [{"period_loads": {"0": _kilowatts(100.0)}}]),
        ({"HPR_LOAD_FRACTION": 0.5}, {}, [{"fraction": 0.5}]),
        (FULL, {}, EVERY_SIZE),
        ({}, FULL, EVERY_SIZE),
        (DUTY, FULL, EVERY_SIZE),
    ],
)
def test_a_design_takes_the_load_in_its_options(monkeypatch, stored, options, asked):
    """It sought every size worth trying instead, without a word. A full load is
    the default and asks for no size, in the case or in a call. No network is
    made here, and no machine sought."""
    loads = []

    def targeted(*_args, load, **_kwargs):
        loads.append(load)
        raise HPRTargetingError("none", diagnostics=None)

    def nothing(*_args, **_kwargs):
        return None

    monkeypatch.setattr(heat_pump_design, "heat_pump_design_case", targeted)
    monkeypatch.setattr(DesignAccessor, "heat_exchanger_network", nothing)
    monkeypatch.setattr(heat_pump_design, "heat_pump_design_view", nothing)

    with pytest.warns(UserWarning, match="No heat pump network"):
        heat_pump_design.design_with_heat_pump(
            _sample("basic_pinch.json", **stored),
            "carnot",
            cost_per_kw=1.0,
            multipliers=[1.0],
            arguments={"options": options},
        )

    assert loads == asked


@pytest.mark.parametrize(
    "call",
    [
        {"load_duty": 900.0},
        {"period_loads": {"0": 900.0}},
        {"options": {**DUTY, "HPR_LOAD_DUTY": 900.0}},
    ],
)
def test_a_duty_over_what_there_is_is_said_to_be_cut(monkeypatch, call):
    """The case takes 750 kW of heat at most. The smaller machine was returned
    without a word."""
    sizes = []

    def sized(*_args, Q_hpr_target, **_kwargs):
        sizes.append(Q_hpr_target)
        raise StopIteration

    monkeypatch.setattr(service, "_get_hpr_targets", sized)

    with (
        pytest.warns(UserWarning, match="900 kW .* 750 kW"),
        pytest.raises(StopIteration),
    ):
        _sample("basic_pinch.json").target.carnot_heat_pump(**call)

    assert sizes == pytest.approx([750.0])


@pytest.mark.parametrize(
    "call",
    [{}, {"options": {"HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True}}],
)
def test_a_duty_that_is_cut_names_its_zone_and_period(monkeypatch, call):
    """A call for every zone gave several that could not be told apart. The
    machine of one period and one that the periods share are sized apart."""

    def sized(*_args, **_kwargs):
        raise StopIteration

    monkeypatch.setattr(service, "_get_hpr_targets", sized)
    monkeypatch.setattr(preparation, "construct_HPRTargetInputs", sized)
    case = json.loads((SAMPLES / "zonal_site.json").read_text())
    case["options"] = {"PROBLEM_PERIOD_IDS": ["day", "night"]}
    problem = PinchProblem(case, project_name="Site")
    (zone, *_rest) = problem.master_zone.subzones.values()
    place = re.escape(f"{zone.address} in period 'day': the heat pump load")

    with (
        pytest.warns(UserWarning, match=f"^{place}"),
        pytest.raises(StopIteration),
    ):
        problem.target.carnot_heat_pump(zone=zone.address, load_duty=1e6, **call)
