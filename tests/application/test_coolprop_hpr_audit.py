"""Real public CoolProp proof, without replacing thermodynamics or search."""

import json
from copy import deepcopy
from time import monotonic

import pytest

from OpenPinch import PinchProblem
from OpenPinch.contracts.hpr import HPRTargetingError

# Heat pump mechanics with a small search: heat at the electricity price,
# the default before it was drawn from the case (tests/conftest.py).
pytestmark = pytest.mark.heat_at_electricity_price


@pytest.mark.parametrize(
    "mode,utility,cascade",
    [
        (mode, utility, cascade)
        for mode in ("heat_pump", "refrigeration", "mvr")
        for utility in (False, True)
        for cascade in ((True,) if mode == "mvr" else (False, True))
    ],
)
def test_real_public_coolprop_target_and_budget(mode, utility, cascade, monkeypatch):
    import OpenPinch.analysis.heat_pumps.optimisation_adapter as adapter

    counts = []
    ranked = adapter._ranked_search_candidates

    def counted(*args, **kwargs):
        candidates = ranked(*args, **kwargs)
        counts.append(candidates.diagnostics.evaluated_count)
        return candidates

    # Every search, from kinks or restarts, ends by ranking its candidates.
    monkeypatch.setattr(adapter, "_ranked_search_candidates", counted)
    started = monotonic()
    problem = PinchProblem("basic_pinch.json")
    kwargs = dict(
        load_fraction=0.25,
        condensers=1,
        evaporators=1,
        maximum_iterations=2,
        maximum_evaluations=20,
    )
    kwargs[
        "is_utility_refrigeration"
        if mode == "refrigeration"
        else "is_utility_heat_pump"
    ] = utility
    # A utility heat pump here lifts from about 5 C to the 260 C hot-utility
    # level, where its capital does not pay back and no single water compressor
    # meets the pressure ratio limit; water evaporating near 5 C is also far
    # below the suction pressure floor. Leave capital recovery and both limits
    # out so the search still has a beneficial design to return.
    options = {
        "COSTING_HPR_CAPITAL_RECOVERY_ENABLED": False,
        "HPR_MAX_PRESSURE_RATIO": 1e6,
        "HPR_SCREEN_MIN_SUCTION_PRESSURE": 0.0,
    }
    if mode == "mvr":
        kwargs["options"] = {**options, "HPR_REFRIGERANTS": ["Water"]}
        method = problem.target.mvr_heat_pump
    else:
        kwargs.update(refrigerants=["Water"], is_cascade_cycle=cascade, options=options)
        method = getattr(problem.target, "vapour_compression_" + mode)
    target = method(**kwargs)
    assert target is not None
    record = target.hpr_details.target_simulation_record
    assert record is not None and record.nominal_useful_duty > 0.0
    copied = deepcopy(target)
    assert copied.hpr_details.model is None
    assert copied.hpr_details.target_simulation_record == record
    assert json.loads(problem.results.model_dump_json())
    assert json.loads(record.model_dump_json())["simulation_backend"] == "coolprop"
    assert counts and all(0 < count <= 20 for count in counts)
    assert monotonic() - started < 120.0  # generous smoke gate, not a runtime SLA


def test_real_invalid_mvr_cascade_fluid_is_atomic_and_fails_before_search(monkeypatch):
    import OpenPinch.analysis.heat_pumps.optimisation_adapter as adapter

    def forbidden(**kwargs):
        pytest.fail("invalid MVR cascade fluid entered optimization")

    monkeypatch.setattr(adapter, "run_hpr_candidate_search", forbidden)
    problem = PinchProblem("basic_pinch.json")
    problem.target.direct_heat_integration()
    before = problem.results.model_dump_json()
    with pytest.raises(HPRTargetingError) as caught:
        problem.target.mvr_heat_pump(
            mvr_fluids=["not-a-fluid"],
            load_fraction=0.25,
            maximum_iterations=1,
            maximum_evaluations=1,
        )
    assert caught.value.diagnostics.evaluated_count == 0
    assert problem.results.model_dump_json() == before


def test_a_misspelt_mvr_fluid_is_refused_with_a_near_name():
    # The refusal said "CoolProp rejected vc stage 0 fluid identity" alone.
    problem = PinchProblem("basic_pinch.json")

    with pytest.raises(HPRTargetingError, match="'PROPAN'.*n-Propane"):
        problem.target.mvr_heat_pump(mvr_fluids=["propan"], maximum_evaluations=1)


@pytest.mark.parametrize("topology", ["cascade", "parallel", "mvr"])
def test_real_public_multistage_records(topology):
    problem = PinchProblem("basic_pinch.json")
    kwargs = dict(
        load_fraction=0.25,
        condensers=2,
        evaporators=1,
        maximum_iterations=2,
        maximum_evaluations=30,
    )
    if topology == "mvr":
        kwargs.update(maximum_evaluations=150)
        target = problem.target.mvr_heat_pump(
            **kwargs, options={"HPR_REFRIGERANTS": ["Water"]}
        )
    else:
        target = problem.target.vapour_compression_heat_pump(
            **kwargs, refrigerants=["Water"], is_cascade_cycle=topology == "cascade"
        )
    assert target is not None
    record = target.hpr_details.target_simulation_record
    assert len(record.loops) == (3 if topology == "mvr" else 2)
    assert record.nominal_useful_duty > 0.0
    assert record.nominal_useful_duty == pytest.approx(
        sum(loop.nominal_duty for loop in record.loops)
    )


def test_a_refrigerant_whose_upper_cased_name_coolprop_rejects_is_a_target():
    problem = PinchProblem("basic_pinch.json")
    # R1233zd(E) is the only CoolProp fluid whose upper-cased name CoolProp
    # rejects. At 25% the target is the top of the sink, about 173 C, where a
    # small search finds no unpenalised R1233zd(E) design. At 50% the paying
    # designs are few: 20 evaluations find one on macOS but not on Linux,
    # where round-off sends the search elsewhere; 40 find one at every seed
    # tried on both.
    target = problem.target.vapour_compression_heat_pump(
        load_fraction=0.5,
        condensers=1,
        evaporators=1,
        maximum_restarts=2,
        maximum_iterations=3,
        maximum_evaluations=40,
        refrigerants=["R1233zd(E)"],
        is_cascade_cycle=False,
        options={
            "COSTING_HPR_CAPITAL_RECOVERY_ENABLED": False,
            "HPR_MAX_PRESSURE_RATIO": 1e6,
            "HPR_SCREEN_MIN_SUCTION_PRESSURE": 0.0,
        },
    )

    record = target.hpr_details.target_simulation_record
    assert record.nominal_useful_duty > 0.0
    assert record.refrigerant_spec.casefold() == "r1233zd(e)"
