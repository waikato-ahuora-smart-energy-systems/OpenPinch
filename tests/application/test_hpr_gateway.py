"""target.heat_pump_and_refrigeration: one gateway for every registered cycle.

The seven named heat pump and refrigeration methods are wrappers over it.
Golden tests pin the targeting call each named method makes (surface, target,
configuration, runtime options and service): it is what the target depends
on, and it must not change.
"""

from __future__ import annotations

import inspect
import warnings
from types import SimpleNamespace

import pytest

from OpenPinch import PinchProblem
from OpenPinch.application._problem.accessors import target as target_module
from OpenPinch.contracts.hpr import (
    CarnotCycleOptions,
    HprLevels,
    HprLoad,
    HprSearchLimits,
    HprTargetRequest,
    MvrCycleOptions,
    VapourCompressionCycleOptions,
)

# Heat pump mechanics with a small search: heat at the electricity price,
# the default before it was drawn from the case (tests/conftest.py).
pytestmark = pytest.mark.heat_at_electricity_price


LEGACY_CALLS = {
    "carnot_heat_pump": dict(
        is_utility_heat_pump=True,
        is_cascade_cycle=False,
        load_fraction=0.5,
        condensers=2,
        evaporators=1,
        second_law_efficiency=0.7,
        minimum_approach_temperature=3.0,
        maximum_restarts=4,
        maximum_iterations=50,
        maximum_evaluations=1000,
    ),
    "carnot_refrigeration": dict(load_duty=120.0, condensers=1, evaporators=2),
    "vapour_compression_heat_pump": dict(
        is_cascade_cycle=True,
        refrigerants=["Ammonia", "Water"],
        initialize_from_carnot=False,
        sort_refrigerants=True,
        simulation_backend="coolprop",
        condensers=2,
        evaporators=1,
        compressor_efficiency=0.75,
        minimum_approach_temperature=4.0,
    ),
    "vapour_compression_refrigeration": dict(
        is_utility_refrigeration=True,
        is_cascade_cycle=False,
        refrigerants=["Propane"],
        load_fraction=0.8,
    ),
    "mvr_heat_pump": dict(
        refrigerants=["Ammonia"],
        mvr_fluids=["Water"],
        mvr_compressor_efficiency=0.7,
        mvr_stages=2,
        motor_efficiency=0.95,
        condensers=1,
        evaporators=1,
        maximum_iterations=20,
    ),
}

GOLDEN = {
    "carnot_heat_pump": {
        "surface": "carnot_heat_pump",
        "target_id": "Indirect Heat Pump",
        "configuration": {
            "HPR_DT_CONT": 3.0,
            "HPR_ETA_II_CARNOT": 0.7,
            "HPR_LOAD_FRACTION": 0.5,
            "HPR_LOAD_MODE": "fraction",
            "HPR_MAX_MULTISTART": 4,
            "HPR_N_COND": 2,
            "HPR_N_EVAP": 1,
            "HPR_TYPE": "Parallel Carnot cycles",
        },
        "options": {"maximum_evaluations": 1000, "maximum_iterations": 50},
        "direct_service": None,
        "indirect_service": "indirect_heat_pump_service",
    },
    "carnot_refrigeration": {
        "surface": "carnot_refrigeration",
        "target_id": "Direct Refrigeration",
        "configuration": {
            "HPR_LOAD_DUTY": 120.0,
            "HPR_LOAD_MODE": "duty",
            "HPR_N_COND": 1,
            "HPR_N_EVAP": 2,
            "HPR_TYPE": "Cascade Carnot cycles",
        },
        "options": {},
        "direct_service": "direct_refrigeration_service",
        "indirect_service": None,
    },
    "vapour_compression_heat_pump": {
        "surface": "vapour_compression_heat_pump",
        "target_id": "Direct Heat Pump",
        "configuration": {
            "HPR_DT_CONT": 4.0,
            "HPR_ETA_COMP": 0.75,
            "HPR_INITIALISE_SIMULATED_CYCLE": False,
            "HPR_N_COND": 2,
            "HPR_N_EVAP": 1,
            "HPR_REFRIGERANTS": ["Ammonia", "Water"],
            "HPR_REFRIGERANT_SORT_ENABLED": True,
            "HPR_TYPE": "Cascade vapour compression cycles",
        },
        "options": {"simulation_backend": "coolprop"},
        "direct_service": "direct_heat_pump_service",
        "indirect_service": None,
    },
    "vapour_compression_refrigeration": {
        "surface": "vapour_compression_refrigeration",
        "target_id": "Indirect Refrigeration",
        "configuration": {
            "HPR_LOAD_FRACTION": 0.8,
            "HPR_LOAD_MODE": "fraction",
            "HPR_REFRIGERANTS": ["Propane"],
            "HPR_TYPE": "Parallel vapour compression cycles",
        },
        "options": {
            "simulation_backend": "coolprop",
            # The call gives no level counts, so its search may use fewer.
            "_free_level_counts": ("condensers", "evaporators"),
        },
        "direct_service": None,
        "indirect_service": "indirect_refrigeration_service",
    },
    "mvr_heat_pump": {
        "surface": "mvr_heat_pump",
        "target_id": "Direct Heat Pump",
        "configuration": {
            "HPR_MVR_COUNT": 2,
            "HPR_MVR_ETA_COMP": 0.7,
            "HPR_MVR_ETA_MOTOR": 0.95,
            "HPR_MVR_FLUIDS": ["Water"],
            "HPR_N_COND": 1,
            "HPR_N_EVAP": 1,
            "HPR_REFRIGERANTS": ["Ammonia"],
            "HPR_TYPE": "Vapour compression with MVR cascade",
        },
        "options": {"maximum_evaluations": 1000000, "maximum_iterations": 20},
        "direct_service": "direct_heat_pump_service",
        "indirect_service": None,
    },
}


def _captured(monkeypatch, call):
    """The targeting call ``call(problem)`` makes, stopped before it runs."""

    seen = {}

    class Stop(Exception):
        pass

    def record(self, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(target_module.TargetAccessor, "_execute", record)
    with pytest.raises(Stop):
        call(PinchProblem("basic_pinch.json"))

    def name(service):
        return None if service is None else service.__name__

    return {
        "surface": seen["surface"],
        "target_id": seen["target_id"],
        "configuration": dict(seen["configuration"]),
        "options": dict(seen["options"]),
        "direct_service": name(seen["direct_service"]),
        "indirect_service": name(seen["indirect_service"]),
    }


@pytest.mark.parametrize("method", list(LEGACY_CALLS))
def test_each_named_method_makes_its_golden_targeting_call(monkeypatch, method):
    call = _captured(
        monkeypatch,
        lambda problem: getattr(problem.target, method)(**LEGACY_CALLS[method]),
    )

    assert call == GOLDEN[method]


GATEWAY_CALLS = {
    "carnot_heat_pump": dict(
        cycle="carnot",
        duty="heat_pump",
        topology="parallel",
        placement="utility",
        load=HprLoad(fraction=0.5),
        levels=HprLevels(condensers=2, evaporators=1, minimum_approach_temperature=3.0),
        cycle_options=CarnotCycleOptions(second_law_efficiency=0.7),
        search=HprSearchLimits(restarts=4, iterations=50, evaluations=1000),
    ),
    "carnot_refrigeration": dict(
        cycle="carnot",
        duty="refrigeration",
        load=HprLoad(duty=120.0),
        levels=HprLevels(condensers=1, evaporators=2),
    ),
    "vapour_compression_heat_pump": dict(
        cycle="vapour_compression",
        levels={"condensers": 2, "evaporators": 1, "minimum_approach_temperature": 4.0},
        cycle_options={
            "refrigerants": ["Ammonia", "Water"],
            "initialize_from_carnot": False,
            "sort_refrigerants": True,
            "compressor_efficiency": 0.75,
        },
    ),
    "vapour_compression_refrigeration": dict(
        cycle="vapour_compression",
        duty="refrigeration",
        topology="parallel",
        placement="utility",
        load={"fraction": 0.8},
        cycle_options=VapourCompressionCycleOptions(refrigerants=["Propane"]),
    ),
    "mvr_heat_pump": dict(
        cycle="mvr",
        levels=HprLevels(condensers=1, evaporators=1),
        cycle_options=MvrCycleOptions(
            refrigerants=["Ammonia"],
            mvr_fluids=["Water"],
            mvr_compressor_efficiency=0.7,
            mvr_stages=2,
            motor_efficiency=0.95,
        ),
        search={"iterations": 20},
    ),
}


@pytest.mark.parametrize("method", list(GATEWAY_CALLS))
def test_the_gateway_makes_the_named_methods_targeting_call(monkeypatch, method):
    call = _captured(
        monkeypatch,
        lambda problem: problem.target.heat_pump_and_refrigeration(
            **GATEWAY_CALLS[method]
        ),
    )

    assert call == GOLDEN[method]


@pytest.mark.parametrize("method", list(GATEWAY_CALLS))
def test_a_request_makes_the_same_call_as_its_arguments(monkeypatch, method):
    request = HprTargetRequest.model_validate(
        {
            key: value.model_dump() if hasattr(value, "model_dump") else value
            for key, value in GATEWAY_CALLS[method].items()
        }
    )

    call = _captured(
        monkeypatch,
        lambda problem: problem.target.heat_pump_and_refrigeration(request=request),
    )

    assert call == GOLDEN[method]


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"cycle": "stirling"}, ValueError, "unknown cycle 'stirling'"),
        ({"cycle": "mvr", "duty": "refrigeration"}, ValueError, "heat_pump"),
        ({"cycle": "carnot", "topology": "single"}, ValueError, "cascade, parallel"),
        ({"cycle": "brayton"}, NotImplementedError, "not available"),
        ({"load": {"fraction": 0.5, "duty": 10.0}}, ValueError, "one of"),
        (
            {"cycle_options": {"second_law_efficiency": 1.5}},
            ValueError,
            "second_law_efficiency",
        ),
        (
            {"cycle": "carnot", "cycle_options": {"refrigerants": ["Water"]}},
            ValueError,
            "refrigerants",
        ),
    ],
)
def test_the_gateway_rejects_what_the_cycle_does_not_support(arguments, error, message):
    with pytest.raises(error, match=message):
        PinchProblem("basic_pinch.json").target.heat_pump_and_refrigeration(**arguments)


def test_a_carnot_target_is_the_same_through_the_gateway():
    levels = dict(condensers=1, evaporators=1)
    named = PinchProblem("basic_pinch.json").target.carnot_heat_pump(
        load_fraction=0.25, maximum_restarts=0, maximum_evaluations=50, **levels
    )
    gateway = PinchProblem("basic_pinch.json").target.heat_pump_and_refrigeration(
        "carnot",
        load=HprLoad(fraction=0.25),
        levels=HprLevels(**levels),
        search=HprSearchLimits(restarts=0, evaluations=50),
    )

    assert gateway.hpr_success and named.hpr_success
    for field in ("utility_tot", "w_net", "w_hpr", "heat_recovery"):
        assert getattr(gateway.hpr_details, field) == pytest.approx(
            getattr(named.hpr_details, field), rel=1e-12
        ), field


@pytest.mark.parametrize(
    ("arguments", "key", "value"),
    [
        ({"maximum_restarts": 0}, "HPR_MAX_MULTISTART", 0),
        ({"minimum_approach_temperature": 0.0}, "HPR_DT_CONT", 0.0),
    ],
)
def test_the_named_methods_still_accept_their_zero_values(
    monkeypatch, arguments, key, value
):
    # No restarts beyond the first run, and no approach, are valid.
    call = _captured(
        monkeypatch, lambda problem: problem.target.carnot_heat_pump(**arguments)
    )

    assert call["configuration"][key] == value


_TYPED = {
    "load": {
        "load_fraction": "fraction",
        "load_duty": "duty",
        "period_loads": "period_loads",
    },
    "levels": {
        "condensers": "condensers",
        "evaporators": "evaporators",
        "minimum_approach_temperature": "minimum_approach_temperature",
    },
    "search": {
        "maximum_restarts": "restarts",
        "maximum_iterations": "iterations",
        "maximum_evaluations": "evaluations",
    },
}


def _typed(arguments: dict) -> dict:
    """A named method's flat load, level and search arguments as mappings."""
    typed = {
        key: value
        for key, value in arguments.items()
        if not any(key in flat for flat in _TYPED.values())
    }
    for name, flat in _TYPED.items():
        fields = {flat[key]: arguments[key] for key in flat if key in arguments}
        if fields:
            typed[name] = fields
    return typed


@pytest.mark.parametrize("method", list(LEGACY_CALLS))
def test_each_named_method_takes_load_levels_and_search_typed(monkeypatch, method):
    call = _captured(
        monkeypatch,
        lambda problem: getattr(problem.target, method)(**_typed(LEGACY_CALLS[method])),
    )

    assert call == GOLDEN[method]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"load": {"fraction": 0.5}, "load_duty": 10.0}, "load, or load_duty"),
        (
            {"levels": HprLevels(condensers=1), "evaporators": 1},
            "levels, or evaporators",
        ),
        (
            {"search": HprSearchLimits.screening(), "maximum_restarts": 0},
            "search, or maximum_restarts",
        ),
    ],
)
def test_a_typed_argument_with_its_flat_ones_is_refused(
    monkeypatch, arguments, message
):
    with pytest.raises(ValueError, match=message):
        _captured(
            monkeypatch,
            lambda problem: problem.target.carnot_heat_pump(**arguments),
        )


def test_a_kink_searched_target_warns_of_the_cases_restart_settings(monkeypatch):
    # The case may set them for its Carnot targets, so they are not refused
    # as they are in a call (user 2026-12-25).
    def call(problem):
        problem.update_options({"HPR_SEARCH_SEED": 3, "HPR_LOAD_FRACTION": 0.5})
        problem.target.vapour_compression_heat_pump()

    with pytest.warns(UserWarning, match="HPR_SEARCH_SEED .* no effect") as caught:
        _captured(monkeypatch, call)

    assert "HPR_LOAD_FRACTION" not in str(caught[0].message)


@pytest.mark.parametrize("workers", [1, 3])
def test_a_call_over_every_period_warns_once_of_the_cases_restart_settings(
    monkeypatch, workers
):
    monkeypatch.setattr(
        target_module.TargetAccessor,
        "_execute",
        lambda self, **_: SimpleNamespace(hpr_details=None),
    )
    problem = PinchProblem("crude_preheat_train_multiperiod.json")
    problem.update_options({"HPR_SEARCH_SEED": 3})

    # Two calls: one warning each, however many periods they run.
    for _ in range(2):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            problem.target.all_periods.vapour_compression_heat_pump(workers=workers)

        messages = [str(warning.message) for warning in caught]
        assert sum("HPR_SEARCH_SEED" in message for message in messages) == 1


@pytest.mark.parametrize(
    ("method", "arguments", "named"),
    [
        ("vapour_compression_heat_pump", {"maximum_restarts": 2}, "maximum_restarts"),
        (
            "vapour_compression_heat_pump",
            {"search": {"restarts": 2}},
            "maximum_restarts",
        ),
        (
            "vapour_compression_refrigeration",
            {"options": {"HPR_SEARCH_SEED": 1}},
            "HPR_SEARCH_SEED",
        ),
        (
            "mvr_heat_pump",
            {"options": {"HPR_BB_MINIMISER": "cmaes"}},
            "HPR_BB_MINIMISER",
        ),
    ],
)
def test_a_kink_searched_target_refuses_the_restart_searchs_settings(
    monkeypatch, method, arguments, named
):
    with pytest.raises(ValueError, match=f"{named} .* no restarts"):
        _captured(
            monkeypatch,
            lambda problem: getattr(problem.target, method)(**arguments),
        )


def test_a_carnot_cycle_takes_the_second_law_efficiency(monkeypatch):
    call = _captured(
        monkeypatch,
        lambda problem: problem.target.heat_pump_and_refrigeration(
            "carnot", cycle_options={"second_law_efficiency": 0.7}
        ),
    )

    assert call["configuration"]["HPR_ETA_II_CARNOT"] == 0.7


def test_the_named_carnot_methods_take_the_second_law_efficiency(monkeypatch):
    calls = [
        _captured(
            monkeypatch,
            lambda problem, method=method: getattr(problem.target, method)(
                second_law_efficiency=0.7
            ),
        )
        for method in ("carnot_heat_pump", "carnot_refrigeration")
    ]

    assert [call["configuration"]["HPR_ETA_II_CARNOT"] for call in calls] == [0.7, 0.7]


@pytest.mark.parametrize(
    ("options_model", "name", "instead"),
    [
        (CarnotCycleOptions, "compressor_efficiency", "second_law_efficiency"),
        (CarnotCycleOptions, "expander_efficiency", "second_law_efficiency"),
        (VapourCompressionCycleOptions, "expander_efficiency", "compressor_efficiency"),
    ],
)
def test_an_option_the_cycle_never_reads_is_refused(options_model, name, instead):
    # Review V-53: a Carnot COP was 8.06 at a compressor efficiency of 0.2,
    # 0.7 and 1.0, without a word.
    with pytest.raises(ValueError, match=f"{name} has no effect.*{instead}"):
        options_model(**{name: 0.5})


def test_vapour_compression_takes_no_integrated_expander():
    # Its cycles expand through a valve: the switch changed nothing.
    with pytest.raises(ValueError, match="allow_integrated_expander has no effect"):
        VapourCompressionCycleOptions(allow_integrated_expander=True)


@pytest.mark.parametrize("name", ["compressor_efficiency", "expander_efficiency"])
@pytest.mark.parametrize("method", ["carnot_heat_pump", "carnot_refrigeration"])
def test_the_named_carnot_methods_name_the_option_to_give_instead(method, name):
    target = PinchProblem("basic_pinch.json").target

    with pytest.raises((TypeError, ValueError)) as refused:
        getattr(target, method)(**{name: 0.7})

    assert f"{name} has no effect on this cycle; give second_law_efficiency" in str(
        refused.value
    )


@pytest.mark.parametrize(
    "method", ["vapour_compression_heat_pump", "vapour_compression_refrigeration"]
)
def test_a_vapour_compression_method_offers_no_option_it_refuses(method):
    offered = set(
        inspect.signature(getattr(target_module.TargetAccessor, method)).parameters
    )

    assert offered & set(VapourCompressionCycleOptions.unused_options) == set()


@pytest.mark.parametrize("name", ["expander_efficiency", "allow_integrated_expander"])
@pytest.mark.parametrize(
    "method", ["vapour_compression_heat_pump", "vapour_compression_refrigeration"]
)
def test_the_named_vapour_compression_methods_say_why_too(method, name):
    target = PinchProblem("basic_pinch.json").target

    with pytest.raises((TypeError, ValueError)) as refused:
        getattr(target, method)(**{name: 1.0})

    assert f"{name} has no effect on this cycle; it expands through a valve" in str(
        refused.value
    )


@pytest.mark.parametrize(
    "options_model", [CarnotCycleOptions, VapourCompressionCycleOptions]
)
def test_a_saved_request_that_left_a_refused_option_unset_still_loads(options_model):
    # A request saved before they were refused holds each of them as null.
    saved = {**options_model().model_dump(), "expander_efficiency": None}

    assert options_model.model_validate(saved) == options_model()


@pytest.mark.parametrize(
    ("method", "name"),
    [
        ("carnot_heat_pump", "compressor_efficiency"),
        ("carnot_refrigeration", "expander_efficiency"),
        ("vapour_compression_heat_pump", "allow_integrated_expander"),
    ],
)
def test_a_named_method_takes_a_refused_option_left_unset(monkeypatch, method, name):
    # A caller that forwards its own unset defaults, as cycle_options allows.
    call = _captured(
        monkeypatch, lambda problem: getattr(problem.target, method)(**{name: None})
    )

    assert call["surface"] == method
