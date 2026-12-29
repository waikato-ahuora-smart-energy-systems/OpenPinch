"""Fixed-structure HEN duty optimisation: request, mapping, model and solver tests."""

from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import OpenPinch.analysis.heat_transfer as hx
from OpenPinch.analysis.heat_exchanger_networks import (
    duty_optimisation as duty_module,
)
from OpenPinch.analysis.heat_exchanger_networks.duty_optimisation import (
    DEFAULT_FEASIBILITY_APPROACH,
    FixedStructureDutyExecutor,
    build_duty_optimisation_request,
    duty_optimisation_task,
    fixed_network_structure,
    heat_exchanger_network_duty_optimisation_service,
)
from OpenPinch.analysis.heat_exchanger_networks.errors import WorkflowContractError
from OpenPinch.analysis.heat_exchanger_networks.execution.fake_executor import (
    FakeSynthesisExecutor,
)
from OpenPinch.analysis.heat_exchanger_networks.models import (
    fixed_structure as fixed_model,
)
from OpenPinch.analysis.heat_exchanger_networks.models._fixed_structure import (
    areas as fs_areas,
)
from OpenPinch.analysis.heat_exchanger_networks.models._fixed_structure import (
    preprocessing as fs_preprocessing,
)
from OpenPinch.analysis.heat_exchanger_networks.models.fixed_structure import (
    COOLER,
    HEATER,
    RecoveryMatch,
    UtilityMatch,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.dependencies import (
    MissingSynthesisDependencyError,
    MissingSynthesisSolverError,
    require_solver_binary,
    require_synthesis_dependency,
)
from OpenPinch.application.problem import PinchProblem
from OpenPinch.domain.enums import HeatExchangerKind, StreamID
from OpenPinch.domain.heat_exchanger import HeatExchanger
from OpenPinch.domain.heat_exchanger_network import HeatExchangerNetwork
from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState
from tests.support.paths import FIXTURES_ROOT
from tests.support.scipy_nlp import scipy_fixed_structure_model

FOUR_STREAM_FIXTURE = (
    FIXTURES_ROOT / "openhens" / "Four-stream-Yee-and-Grossmann-1990-1.json"
)

AXIS_MAPS = {
    "hot_process_streams": {"Process A.Raw Milk": 0, "Process A.HT Flash": 1},
    "cold_process_streams": {
        "Process A.Milk Concentrate": 0,
        "Process A.CIP Water": 1,
    },
    "hot_utilities": {"Hot Utility.HPS": 0},
    "cold_utilities": {"Cold Utility.CW": 0},
}


def _four_stream_structure(**overrides) -> HeatExchangerNetwork:
    arguments = {
        "recovery": (
            ("Raw Milk", "Milk Concentrate", 1),
            ("HT Flash", "Milk Concentrate", 1),
            ("Raw Milk", "CIP Water", 2),
            ("HT Flash", "CIP Water", 2),
        ),
        "heaters": ("Milk Concentrate",),
        "coolers": ("Raw Milk", "HT Flash"),
        "hot_utility": "HPS",
        "cold_utility": "CW",
    }
    arguments.update(overrides)
    return HeatExchangerNetwork.from_structure(**arguments)


def _request(network=None, **kwargs):
    kwargs.setdefault("objective", "utility")
    return build_duty_optimisation_request(
        network or _four_stream_structure(), **kwargs
    )


# --- structure builder -------------------------------------------------------


def test_from_structure_builds_zero_duty_exchangers_with_result_ids() -> None:
    network = _four_stream_structure(stage_count=3)

    assert network.stage_count == 3
    assert [exchanger.exchanger_id for exchanger in network.exchangers] == [
        "recovery:Raw Milk->Milk Concentrate:S1",
        "recovery:HT Flash->Milk Concentrate:S1",
        "recovery:Raw Milk->CIP Water:S2",
        "recovery:HT Flash->CIP Water:S2",
        "hot-utility:HPS->Milk Concentrate",
        "cold-utility:Raw Milk->CW",
        "cold-utility:HT Flash->CW",
    ]
    heater = network.exchangers[4]
    assert heater.kind is HeatExchangerKind.HOT_UTILITY
    assert heater.source_stream_role is StreamID.Utility
    assert all(
        state.duty == 0.0 and not state.active
        for exchanger in network.exchangers
        for state in exchanger.period_states
    )


def test_from_structure_requires_utility_names_for_utility_exchangers() -> None:
    with pytest.raises(ValueError, match="hot_utility is required"):
        HeatExchangerNetwork.from_structure(recovery=(("H", "C", 1),), heaters=("C",))
    with pytest.raises(ValueError, match="cold_utility is required"):
        HeatExchangerNetwork.from_structure(recovery=(("H", "C", 1),), coolers=("H",))


# --- request validation ------------------------------------------------------


def test_request_rejects_unknown_objective_and_non_network() -> None:
    with pytest.raises(ValueError, match="objective must be one of"):
        _request(objective="tac")
    not_a_network: Any = object()
    with pytest.raises(TypeError, match="HeatExchangerNetwork"):
        build_duty_optimisation_request(not_a_network, objective="utility")


def test_area_objective_requires_a_utility_cap() -> None:
    with pytest.raises(ValueError, match="needs max_hot_utility"):
        _request(objective="area")

    request = _request(objective="area", max_cold_utility=2000)

    assert request.minimisation_goal == "total area"
    assert request.max_cold_utility == 2000.0
    assert request.max_hot_utility is None


@pytest.mark.parametrize("objective", ["utility", "cost"])
def test_utility_caps_only_apply_to_area_objective(objective: str) -> None:
    with pytest.raises(ValueError, match="'area' objective only"):
        _request(objective=objective, max_hot_utility=100.0)


def test_cost_objective_defaults_to_feasibility_approach() -> None:
    request = _request(objective="cost")

    assert request.minimisation_goal == "total cost"
    # The one 0.1 K guard (decided 2026-12-01, review finding 43).
    assert request.min_approach_temperature == DEFAULT_FEASIBILITY_APPROACH == 0.1
    assert (
        _request(objective="cost", min_approach_temperature=3).min_approach_temperature
        == 3.0
    )


def test_utility_objective_keeps_contributions_when_no_approach_given() -> None:
    request = _request()

    assert request.minimisation_goal == "total utility"
    assert request.min_approach_temperature is None


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"min_approach_temperature": 0.0}, ValueError, "must be positive"),
        ({"min_approach_temperature": float("nan")}, ValueError, "finite"),
        ({"min_approach_temperature": True}, TypeError, "must be a number"),
        (
            {"objective": "area", "max_hot_utility": -1.0},
            ValueError,
            "non-negative",
        ),
        (
            {"exchanger_approach_temperatures": {"missing": 5.0}},
            ValueError,
            "unknown exchangers: missing",
        ),
        (
            {"exchanger_approach_temperatures": [("x", 1.0)]},
            TypeError,
            "must map exchanger_id",
        ),
    ],
)
def test_request_rejects_invalid_numbers(kwargs, error, match) -> None:
    with pytest.raises(error, match=match):
        _request(**kwargs)


def test_request_records_json_safe_task_settings() -> None:
    request = _request(
        min_approach_temperature=10,
        exchanger_approach_temperatures={"recovery:Raw Milk->CIP Water:S2": 20},
    )

    settings = request.task_settings()

    assert json.loads(json.dumps(settings)) == settings
    assert settings["duty_objective"] == "utility"
    assert settings["exchanger_approach_temperatures"] == {
        "recovery:Raw Milk->CIP Water:S2": 20.0
    }


def test_request_needs_an_allowed_exchanger() -> None:
    network = _four_stream_structure()
    blocked = network.model_copy(
        update={
            "exchangers": tuple(
                exchanger.model_copy(update={"match_allowed": False})
                for exchanger in network.exchangers
            )
        }
    )

    with pytest.raises(ValueError, match="at least one allowed exchanger"):
        _request(blocked)


# --- structure mapping -------------------------------------------------------


def test_structure_maps_bare_stream_names_to_solver_indices() -> None:
    request = _request(
        exchanger_approach_temperatures={
            "recovery:HT Flash->CIP Water:S2": 15.0,
            "hot-utility:HPS->Milk Concentrate": 25.0,
            "cold-utility:HT Flash->CW": 30.0,
        }
    )

    structure = fixed_network_structure(request, AXIS_MAPS)
    spec = structure.spec

    assert spec.stage_count == 2
    assert spec.recovery == (
        RecoveryMatch(0, 0, 0),
        RecoveryMatch(1, 0, 0),
        RecoveryMatch(0, 1, 1),
        RecoveryMatch(1, 1, 1),
    )
    # Heaters default to the cold stream end (after stage 1), coolers to the
    # hot stream end (after the last stage).
    assert spec.utilities == (
        UtilityMatch(HEATER, 0, 0, 0),
        UtilityMatch(COOLER, 0, 0, 1),
        UtilityMatch(COOLER, 1, 0, 1),
    )
    assert spec.recovery_approach == {3: 15.0}
    assert spec.utility_approach == {0: 25.0, 2: 30.0}
    assert structure.positions == tuple(range(7))
    assert structure.slots == (
        ("recovery", 0),
        ("recovery", 1),
        ("recovery", 2),
        ("recovery", 3),
        ("utility", 0),
        ("utility", 1),
        ("utility", 2),
    )


def _utility_exchanger(
    kind: HeatExchangerKind,
    source: str,
    sink: str,
    stage: int | None = None,
    exchanger_id: str | None = None,
) -> HeatExchanger:
    heater = kind is HeatExchangerKind.HOT_UTILITY
    return HeatExchanger(
        exchanger_id=exchanger_id,
        kind=kind,
        source_stream=source,
        sink_stream=sink,
        source_stream_role=StreamID.Utility if heater else StreamID.Process,
        sink_stream_role=StreamID.Process if heater else StreamID.Utility,
        stage=stage,
        period_states=(
            HeatExchangerPeriodState(
                period_id="0", period_idx=0, duty=0.0, active=False
            ),
        ),
    )


def _with(network: HeatExchangerNetwork, *extra: HeatExchanger) -> HeatExchangerNetwork:
    return network.model_copy(update={"exchangers": network.exchangers + extra})


TWO_UTILITY_AXIS_MAPS = {
    **AXIS_MAPS,
    "hot_utilities": {"Hot Utility.LPS": 0, "Hot Utility.HPS": 1},
    "cold_utilities": {"Cold Utility.CW": 0, "Cold Utility.Refrigerant": 1},
}


def test_structure_places_several_utilities_and_mid_network_exchangers() -> None:
    network = _with(
        _four_stream_structure(),
        _utility_exchanger(
            HeatExchangerKind.HOT_UTILITY, "LPS", "Milk Concentrate", stage=2
        ),
        _utility_exchanger(HeatExchangerKind.HOT_UTILITY, "LPS", "Milk Concentrate"),
        _utility_exchanger(HeatExchangerKind.COLD_UTILITY, "Raw Milk", "CW", stage=1),
        _utility_exchanger(HeatExchangerKind.COLD_UTILITY, "Raw Milk", "Refrigerant"),
    )

    spec = fixed_network_structure(_request(network), TWO_UTILITY_AXIS_MAPS).spec

    assert spec.utilities == (
        UtilityMatch(HEATER, 0, 1, 0),  # HPS heater at the stream end
        UtilityMatch(COOLER, 0, 0, 1),
        UtilityMatch(COOLER, 1, 0, 1),
        UtilityMatch(HEATER, 0, 0, 1),  # LPS heater after stage 2
        UtilityMatch(HEATER, 0, 0, 0),  # LPS heater at the stream end
        UtilityMatch(COOLER, 0, 0, 0),  # CW cooler after stage 1
        UtilityMatch(COOLER, 0, 1, 1),  # refrigerant cooler at the stream end
    )


def test_structure_excludes_removed_positions_and_uses_warm_duties() -> None:
    structure = fixed_network_structure(
        _request(),
        AXIS_MAPS,
        excluded=frozenset({2, 5}),
        warm_duties={0: 1200.0, 4: 300.0},
    )

    assert structure.positions == (0, 1, 3, 4, 6)
    assert structure.spec.recovery == (
        RecoveryMatch(0, 0, 0),
        RecoveryMatch(1, 0, 0),
        RecoveryMatch(1, 1, 1),
    )
    assert structure.spec.utilities == (
        UtilityMatch(HEATER, 0, 0, 0),
        UtilityMatch(COOLER, 1, 0, 1),
    )
    assert structure.spec.initial_recovery_duties == {0: 1200.0}
    assert structure.spec.initial_utility_duties == {0: 300.0}


def test_structure_uses_existing_duties_as_warm_start() -> None:
    network = _four_stream_structure()
    first = network.exchangers[0]
    warm = first.model_copy(
        update={
            "period_states": (
                HeatExchangerPeriodState(period_id="0", period_idx=0, duty=1200.0),
            )
        }
    )
    network = network.model_copy(update={"exchangers": (warm, *network.exchangers[1:])})

    structure = fixed_network_structure(_request(network), AXIS_MAPS)

    assert structure.spec.initial_recovery_duties == {0: 1200.0}


def test_structure_can_hold_the_periods_an_exchanger_idles_in() -> None:
    # The first match runs in "warm" only; the others carry no period
    # states of their own, so nothing is known of when they idle.
    network = _four_stream_structure()
    first = network.exchangers[0]
    part_time = first.model_copy(
        update={
            "period_states": (
                HeatExchangerPeriodState(period_id="warm", period_idx=0, duty=900.0),
                HeatExchangerPeriodState(
                    period_id="cool", period_idx=1, duty=0.0, active=False
                ),
            )
        }
    )
    network = network.model_copy(
        update={"exchangers": (part_time, *network.exchangers[1:])}
    )
    axis_maps = {**AXIS_MAPS, "periods": {"warm": 0, "cool": 1}}

    held = fixed_network_structure(_request(network), axis_maps, hold_idle=True)
    free = fixed_network_structure(_request(network), axis_maps)

    assert held.spec.recovery_idle == {0: frozenset({1})}
    assert free.spec.recovery_idle == {}


def test_structure_accepts_qualified_stream_names() -> None:
    network = _four_stream_structure(
        recovery=(
            ("Process A.Raw Milk", "Process A.Milk Concentrate", 1),
            ("HT Flash", "CIP Water", 1),
        ),
        hot_utility="Hot Utility.HPS",
    )

    structure = fixed_network_structure(_request(network), AXIS_MAPS)

    assert structure.spec.recovery == (RecoveryMatch(0, 0, 0), RecoveryMatch(1, 1, 0))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {"recovery": (("Raw Milk", "Steam", 1),)},
            "'Steam' is not a cold process stream",
        ),
        ({"hot_utility": "LPS"}, "'LPS' is not a hot utility stream"),
        (
            {"recovery": (("CIP Water", "Raw Milk", 1),)},
            "'CIP Water' is not a hot process stream",
        ),
        (
            {
                "recovery": (
                    ("Raw Milk", "Milk Concentrate", 1),
                    ("Raw Milk", "Milk Concentrate", 1),
                    ("HT Flash", "CIP Water", 1),
                )
            },
            "duplicates another recovery exchanger",
        ),
        (
            {"heaters": ("Milk Concentrate", "Milk Concentrate")},
            "duplicates another exchanger with the same utility",
        ),
        (
            {"coolers": ("Raw Milk", "Raw Milk", "HT Flash")},
            "duplicates another exchanger with the same utility",
        ),
        (
            {"recovery": (("Raw Milk", "Milk Concentrate", 1),), "coolers": ()},
            "no exchanger serves: Process A.HT Flash, Process A.CIP Water",
        ),
        ({"stage_count": 1}, "stage_count is 1 but an exchanger is placed in stage 2"),
    ],
)
def test_structure_rejects_invalid_layouts(overrides, match) -> None:
    with pytest.raises(ValueError, match=match):
        fixed_network_structure(
            _request(_four_stream_structure(**overrides)), AXIS_MAPS
        )


def test_utility_stage_counts_towards_the_stage_count() -> None:
    network = _with(
        _four_stream_structure(stage_count=2),
        _utility_exchanger(HeatExchangerKind.COLD_UTILITY, "Raw Milk", "CW", stage=3),
    )

    with pytest.raises(ValueError, match="placed in stage 3"):
        fixed_network_structure(_request(network), AXIS_MAPS)


def test_structure_rejects_ambiguous_bare_names() -> None:
    axis_maps = deepcopy(AXIS_MAPS)
    axis_maps["hot_process_streams"]["Process B.Raw Milk"] = 2

    with pytest.raises(ValueError, match="'Raw Milk' is ambiguous"):
        fixed_network_structure(_request(), axis_maps)


def test_task_records_structure_and_request() -> None:
    request = _request(min_approach_temperature=8.0)
    settings = SimpleNamespace(
        run_id="run",
        dt_cont_multipliers=(1.0,),
        problem_id=None,
        workspace_variant=None,
        period_id=None,
    )

    task = duty_optimisation_task(request, settings)

    # The requested approach is recorded in the task settings; contributions
    # use the first configured multiplier.
    assert task.dt_cont_multiplier == 1.0
    assert task.settings["min_approach_temperature"] == 8.0
    assert task.stage_count == 2
    assert task.settings["fixed_structure"] is True
    assert task.seed_network == request.network
    assert len(task.topology_restrictions) == 4
    assert duty_optimisation_task(_request(), settings).dt_cont_multiplier == 1.0


# --- model helpers -----------------------------------------------------------


def test_utility_series_order() -> None:
    owner = SimpleNamespace(
        spec=fixed_model.FixedStructureSpec(
            stage_count=2,
            recovery=(),
            utilities=(
                UtilityMatch(HEATER, 0, 1, 0),  # HPS (600 K)
                UtilityMatch(HEATER, 0, 0, 0),  # LPS (450 K) runs first
                UtilityMatch(HEATER, 0, 0, 1),  # LPS between stages 2 and 1
                UtilityMatch(COOLER, 0, 0, 1),  # CW (300 K)
                UtilityMatch(COOLER, 0, 1, 1),  # refrigerant (250 K) runs last
            ),
        ),
        T_hu_in_period=np.array([[450.0, 600.0]]),
        T_cu_in_period=np.array([[300.0, 250.0]]),
    )

    assert fixed_model.utility_chains(owner) == {
        (HEATER, 0, 0): [1, 0],
        (HEATER, 0, 1): [2],
        (COOLER, 0, 1): [3, 4],
    }


def test_a_match_held_idle_in_a_period_idles_there_whatever_its_supplies() -> None:
    from OpenPinch.analysis.heat_exchanger_networks.models.thermal_profiles import (
        ThermalProfile,
    )

    hot = ThermalProfile.single("hot", "H", 500.0, 300.0, 10.0, 1.0)
    cold = ThermalProfile.single("cold", "C", 350.0, 450.0, 5.0, 1.0)
    owner = SimpleNamespace(
        spec=fixed_model.FixedStructureSpec(
            stage_count=1,
            recovery=(RecoveryMatch(0, 0, 0),),
            utilities=(),
            recovery_idle={0: frozenset({1})},
        ),
        N_periods=2,
        hot_profiles=[[hot], [hot]],
        cold_profiles=[[cold], [cold]],
        recovery_dt=[[10.0], [10.0]],
    )

    assert fs_preprocessing._idle_recovery_periods(owner) == [[False], [True]]


def test_exact_lmtd_and_chen_agree_closely() -> None:
    assert hx.log_mean_temperature_difference(20.0, 20.0) == 20.0
    assert hx.log_mean_temperature_difference(30.0, 10.0) == pytest.approx(
        20.0 / np.log(3.0)
    )
    assert hx.log_mean_temperature_difference(0.0, 10.0) == 0.0
    assert hx.chen_lmtd(30.0, 10.0) == pytest.approx(
        hx.log_mean_temperature_difference(30.0, 10.0), rel=0.02
    )


def test_fixed_structure_model_rejects_other_goals_before_building() -> None:
    with pytest.raises(ValueError, match="supports minimisation goals"):
        fixed_model.FixedStructureModel(
            name="x",
            solver="ipopt-pyomo",
            solver_arrays=None,
            spec=fixed_model.FixedStructureSpec(1, (), ()),
            minimisation_goal="hot utility",
        )


# --- solved with the SciPy test backend (no solver binary) -------------------


def _small_payload(*, hot_cp=10.0, extra_hot_utility=None) -> dict:
    payload = {
        "streams": [
            _stream("H1", hot_cp, 500.0, 300.0),
            _stream("C1", 5.0, 450.0, 650.0),
        ],
        "utilities": [
            _utility("HPS", "Hot", 700.0, 700.0, 80.0, 5.0),
            _utility("CW", "Cold", 290.0, 310.0, 15.0, 1.0),
        ],
        "options": {
            "COSTING_HX_AREA_COEFF": 150.0,
            "COSTING_HX_AREA_EXP": 1.0,
            "COSTING_HX_UNIT_COST": 5500.0,
            "HENS_DT_CONT_MULTIPLIERS": [1.0],
            "HENS_SOLVER_EVM": "ipopt-pyomo",
            "HENS_SOLVE_TOLERANCE": 0.001,
        },
    }
    if extra_hot_utility is not None:
        payload["utilities"].insert(1, extra_hot_utility)
    return payload


def _stream(name, cp, supply, target) -> dict:
    return {
        "name": name,
        "zone": "Site/Process A",
        "heat_capacity_flowrate": {"unit": "kW/delta_degC", "value": cp},
        "heat_flow": {"unit": "kW", "value": abs(cp * (target - supply))},
        "htc": {"unit": "kW/m^2/K", "value": 1.0},
        "t_supply": {"unit": "K", "value": supply},
        "t_target": {"unit": "K", "value": target},
    }


def _utility(name, kind, supply, target, price, htc) -> dict:
    return {
        "name": name,
        "type": kind,
        "heat_flow": None,
        "htc": {"unit": "kW/m^2/K", "value": htc},
        "price": {"unit": "$/MWh", "value": price},
        "t_supply": {"unit": "K", "value": supply},
        "t_target": {"unit": "K", "value": target},
    }


SMALL_STRUCTURE = {
    "recovery": [("H1", "C1", 1)],
    "heaters": ["C1"],
    "coolers": ["H1"],
    "hot_utility": "HPS",
}


@pytest.fixture
def scipy_backend(monkeypatch):
    import OpenPinch.analysis.heat_exchanger_networks.duty_optimisation as module

    factory = scipy_fixed_structure_model()
    original = module.FixedStructureDutyExecutor
    monkeypatch.setattr(
        module,
        "FixedStructureDutyExecutor",
        lambda request: original(request, model_factory=factory),
    )
    return factory


def _min_approach(network: HeatExchangerNetwork, kind=None) -> float:
    return min(
        approach
        for exchanger in network.exchangers
        if kind is None or exchanger.kind is kind
        for state in exchanger.period_states
        if state.active
        for approach in state.approach_temperatures
    )


def test_small_case_objectives_are_feasible_and_consistent(scipy_backend) -> None:
    problem = PinchProblem(_small_payload())

    utility = problem.design.optimise_duties(
        SMALL_STRUCTURE, objective="utility", min_approach_temperature=10.0
    )
    cost = problem.design.optimise_duties(SMALL_STRUCTURE, objective="cost")
    area = problem.design.optimise_duties(
        SMALL_STRUCTURE,
        objective="area",
        min_approach_temperature=10.0,
        max_hot_utility=900.0,
    )

    # H1 at 500 K can heat C1 (450 K, CP 5) to 490 K with 10 K approach.
    assert utility.total_heat_recovery == pytest.approx(200.0, abs=0.5)
    assert utility.total_hot_utility == pytest.approx(800.0, abs=0.5)
    assert _min_approach(utility.selected_network) >= 10.0 - 1e-3
    # The 0.1 K guard lets recovery rise and must not cost more.
    assert _min_approach(cost.selected_network) >= DEFAULT_FEASIBILITY_APPROACH - 1e-3
    assert cost.selected_network.total_annual_cost <= (
        utility.selected_network.total_annual_cost + 1.0
    )
    assert area.total_hot_utility <= 900.0 + 1e-3
    assert area.selected_network.summary_metrics["total_area"] <= (
        utility.selected_network.summary_metrics["total_area"] + 1e-3
    )
    for view in (utility, cost, area):
        network = view.selected_network
        assert network.total_annual_cost == pytest.approx(
            network.utility_cost + network.capital_cost
        )
        assert network.summary_metrics["removed_exchangers"] == ""


def test_two_hot_utilities_run_in_series_on_one_stream(scipy_backend) -> None:
    lps = _utility("LPS", "Hot", 600.0, 600.0, 40.0, 5.0)
    problem = PinchProblem(_small_payload(extra_hot_utility=lps))
    network = _with(
        HeatExchangerNetwork.from_structure(
            recovery=[("H1", "C1", 1)],
            heaters=["C1"],
            coolers=["H1"],
            hot_utility="HPS",
            cold_utility="CW",
        ),
        _utility_exchanger(
            HeatExchangerKind.HOT_UTILITY, "LPS", "C1", exchanger_id="lps"
        ),
    )

    view = problem.design.optimise_duties(
        network, objective="utility", min_approach_temperature=10.0
    )

    exchangers = {e.exchanger_id: e for e in view.selected_network.exchangers}
    lps_state = exchangers["lps"].period_states[0]
    hps_state = exchangers["hot-utility:HPS->C1"].period_states[0]
    assert lps_state.active and hps_state.active
    # LPS (colder) heats first; HPS finishes from where LPS stops.
    assert lps_state.sink_outlet_temperature == pytest.approx(
        hps_state.sink_inlet_temperature
    )
    assert lps_state.sink_outlet_temperature <= 600.0 - 10.0 + 1e-3
    assert hps_state.sink_outlet_temperature == pytest.approx(650.0)
    assert view.total_hot_utility == pytest.approx(800.0, abs=0.5)


def test_multi_period_area_uses_one_common_area(scipy_backend) -> None:
    payload = _small_payload()
    hot = payload["streams"][0]
    hot["heat_capacity_flowrate"] = {"unit": "kW/delta_degC", "values": [10.0, 8.0]}
    hot["heat_flow"] = {"unit": "kW", "values": [2000.0, 1600.0]}
    for record in payload["streams"][1:]:
        for key in ("heat_capacity_flowrate", "heat_flow"):
            record[key] = {
                "unit": record[key]["unit"],
                "values": [record[key]["value"]] * 2,
            }
    payload["options"].update(
        {"PROBLEM_PERIOD_IDS": ["high", "low"], "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5]}
    )
    problem = PinchProblem(payload)
    problem.target.all_periods.direct_heat_integration()

    view = problem.design.optimise_duties(
        {**SMALL_STRUCTURE, "hot_utility": "HPS"},
        objective="area",
        min_approach_temperature=10.0,
        max_hot_utility=900.0,
    )

    network = view.selected_network
    assert network.period_ids == ("high", "low")
    cooler = next(
        e for e in network.exchangers if e.kind is HeatExchangerKind.COLD_UTILITY
    )
    required = []
    for state in cooler.period_states:
        theta_1, theta_2 = state.approach_temperatures
        lmtd = hx.log_mean_temperature_difference(theta_1, theta_2)
        required.append(state.duty / (0.5 * lmtd))
    # One area serves both periods: the larger requirement; the other period
    # runs with a bypass.
    assert cooler.area == pytest.approx(max(required), rel=1e-6)
    assert min(required) < cooler.area
    for state in network.exchangers[1].period_states:
        assert state.duty <= 900.0 + 1e-3


def _installed_small_network(recovery_area: float, factor: float = 1.0):
    """The small structure with installed areas: the recovery match at
    ``recovery_area`` (m2) with an ``factor`` enhancement, the utility
    exchangers ample."""
    network = HeatExchangerNetwork.from_structure(**SMALL_STRUCTURE, cold_utility="CW")
    return network.model_copy(
        update={
            "exchangers": tuple(
                e.model_copy(
                    update={"area": recovery_area, "enhancement_factor": factor}
                )
                if e.kind is HeatExchangerKind.RECOVERY
                else e.model_copy(update={"area": 1000.0})
                for e in network.exchangers
            )
        }
    )


def test_a_rating_raises_an_enhanced_units_coefficient(scipy_backend) -> None:
    # Review finding 4: inserts recorded on the exchanger raise its heat
    # transfer coefficient in a later rating, as in the retrofit that chose
    # them: 2 m2 at a factor of 1.3 carries what 2.6 m2 does.
    problem = PinchProblem(_small_payload())

    enhanced = problem.design.optimise_duties(
        _installed_small_network(2.0, 1.3), objective="rating"
    )
    wider = problem.design.optimise_duties(
        _installed_small_network(2.6), objective="rating"
    )

    assert enhanced.total_heat_recovery == pytest.approx(
        wider.total_heat_recovery, rel=1e-3
    )


@pytest.mark.parametrize(
    "objective, limits, raised",
    [
        ("cost", {}, 2.0),
        ("area", {"min_approach_temperature": 10.0, "max_hot_utility": 900.0}, 2.0),
        ("utility", {"min_approach_temperature": 10.0}, 2.0),
        # The check of the design counts the factor once: counted twice, one
        # under 1 was refused as short of area.
        ("cost", {}, 0.7),
    ],
)
def test_factors_on_every_unit_size_a_network_as_raised_coefficients_do(
    scipy_backend, objective, limits, raised
) -> None:
    # Codex review on #853: only a rating used the factor, so a design by
    # cost or area sized and priced an enhanced unit as one without inserts.
    # Area is dear here, so what it costs moves the duties too.
    def _designed(factor: float, coefficient: float) -> HeatExchangerNetwork:
        payload = _small_payload()
        payload["options"]["COSTING_HX_AREA_COEFF"] = 15000.0
        for record in payload["streams"] + payload["utilities"]:
            record["htc"]["value"] *= coefficient
        network = _installed_small_network(1.0)
        network = network.model_copy(
            update={
                "exchangers": tuple(
                    e.model_copy(update={"enhancement_factor": factor})
                    for e in network.exchangers
                )
            }
        )
        return (
            PinchProblem(payload)
            .design.optimise_duties(network, objective=objective, **limits)
            .selected_network
        )

    enhanced = _designed(raised, 1.0)
    plain = _designed(1.0, raised)

    assert [e.period_states[0].duty for e in enhanced.exchangers] == pytest.approx(
        [e.period_states[0].duty for e in plain.exchangers], abs=0.05
    )
    assert [e.area for e in enhanced.exchangers] == pytest.approx(
        [e.area for e in plain.exchangers], rel=1e-3
    )
    assert enhanced.capital_cost == pytest.approx(plain.capital_cost, rel=1e-3)


def test_a_network_designed_with_inserts_is_rated_at_its_design_duties(
    scipy_backend,
) -> None:
    payload = _small_payload()
    payload["options"]["COSTING_HX_AREA_COEFF"] = 15000.0
    problem = PinchProblem(payload)

    designed = problem.design.optimise_duties(
        _installed_small_network(1.0, 2.0), objective="cost"
    ).selected_network
    rated = problem.design.optimise_duties(
        designed, objective="rating", area_tolerance=0.0
    ).selected_network

    assert [e.period_states[0].duty for e in rated.exchangers] == pytest.approx(
        [e.period_states[0].duty for e in designed.exchangers], abs=0.05
    )


def test_a_rated_network_keeps_its_units_enhancement(scipy_backend) -> None:
    problem = PinchProblem(_small_payload())

    view = problem.design.optimise_duties(
        _installed_small_network(2.0, 1.3), objective="rating"
    )

    factors = {e.kind: e.enhancement_factor for e in view.selected_network.exchangers}
    assert factors[HeatExchangerKind.RECOVERY] == 1.3
    assert factors[HeatExchangerKind.HOT_UTILITY] == 1.0


def test_a_rated_network_records_its_area_tolerance(scipy_backend) -> None:
    # Review finding 27: the rated network records a design rule, so a
    # later rating would default to no widening; it keeps the one it had.
    problem = PinchProblem(_small_payload())

    view = problem.design.optimise_duties(
        _installed_small_network(2.0), objective="rating", area_tolerance=0.02
    )

    assert view.selected_network.summary_metrics.get("area_tolerance") == 0.02


def _two_period_payload(hot_supplies) -> dict:
    """The small case over two periods, H1 arriving at ``hot_supplies``."""
    payload = _small_payload()
    hot = payload["streams"][0]
    hot["t_supply"] = {"unit": "K", "values": list(hot_supplies)}
    hot["heat_capacity_flowrate"] = {"unit": "kW/delta_degC", "values": [10.0, 10.0]}
    hot["heat_flow"] = {
        "unit": "kW",
        "values": [10.0 * (supply - 300.0) for supply in hot_supplies],
    }
    for record in payload["streams"][1:]:
        for key in ("heat_capacity_flowrate", "heat_flow"):
            record[key] = {
                "unit": record[key]["unit"],
                "values": [record[key]["value"]] * 2,
            }
    payload["options"].update(
        {"PROBLEM_PERIOD_IDS": ["warm", "cool"], "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5]}
    )
    return payload


@pytest.mark.parametrize("case", ["segmented", "two periods"])
def test_inserts_size_slices_and_common_areas_as_doubled_coefficients_do(
    scipy_backend, case
) -> None:
    # Slice areas and an area shared by several periods are sized apart from
    # a plain match's (``_common_area``).
    def _designed(factor: float, coefficient: float) -> HeatExchangerNetwork:
        if case == "segmented":
            payload = _small_payload()
            payload["streams"][0]["segments"] = [
                {
                    "t_supply": {"unit": "K", "value": supply},
                    "t_target": {"unit": "K", "value": target},
                    "heat_flow": {"unit": "kW", "value": duty},
                    "htc": {"unit": "kW/m^2/K", "value": coefficient},
                }
                for supply, target, duty in ((500, 490, 150.0), (490, 300, 1850.0))
            ]
            del payload["streams"][0]["heat_capacity_flowrate"]
        else:
            payload = _two_period_payload([500.0, 490.0])
        payload["options"]["COSTING_HX_AREA_COEFF"] = 15000.0
        for record in payload["streams"] + payload["utilities"]:
            record["htc"]["value"] *= coefficient
        network = _installed_small_network(1.0)
        network = network.model_copy(
            update={
                "exchangers": tuple(
                    e.model_copy(update={"enhancement_factor": factor})
                    for e in network.exchangers
                )
            }
        )
        problem = PinchProblem(payload)
        if case == "two periods":
            problem.target.all_periods.direct_heat_integration()
        return problem.design.optimise_duties(
            network, objective="cost"
        ).selected_network

    enhanced = _designed(2.0, 1.0)
    doubled = _designed(1.0, 2.0)

    assert [
        s.duty for e in enhanced.exchangers for s in e.period_states
    ] == pytest.approx(
        [s.duty for e in doubled.exchangers for s in e.period_states], abs=0.05
    )
    assert [e.area for e in enhanced.exchangers] == pytest.approx(
        [e.area for e in doubled.exchangers], rel=1e-3
    )
    assert enhanced.total_annual_cost == pytest.approx(
        doubled.total_annual_cost, rel=1e-6
    )


def test_a_match_idles_in_a_period_where_its_supplies_are_too_close(
    scipy_backend,
) -> None:
    # In "cool" H1 arrives at 455 K, 5 K above C1's supply: the match cannot
    # hold a 10 K approach there at any duty, so it carries none.
    problem = PinchProblem(_two_period_payload([500.0, 455.0]))
    problem.target.all_periods.direct_heat_integration()

    view = problem.design.optimise_duties(
        SMALL_STRUCTURE, objective="utility", min_approach_temperature=10.0
    )

    recovery = next(
        e
        for e in view.selected_network.exchangers
        if e.kind is HeatExchangerKind.RECOVERY
    )
    warm, cool = recovery.period_states
    assert warm.active and warm.duty == pytest.approx(200.0, abs=0.5)
    assert not cool.active and cool.duty == 0.0


def test_an_idle_period_reports_the_difference_its_streams_pass_at(
    scipy_backend,
) -> None:
    problem = PinchProblem(_two_period_payload([500.0, 455.0]))
    problem.target.all_periods.direct_heat_integration()

    view = problem.design.optimise_duties(
        SMALL_STRUCTURE, objective="utility", min_approach_temperature=10.0
    )

    recovery = next(
        e
        for e in view.selected_network.exchangers
        if e.kind is HeatExchangerKind.RECOVERY
    )
    cool = recovery.period_states[1]
    # H1 passes at 455 K and C1 at 450 K: not the 10 K the match would hold.
    assert cool.approach_temperatures == pytest.approx((5.0, 5.0))
    assert cool.source_outlet_temperature == pytest.approx(455.0)
    assert cool.sink_outlet_temperature == pytest.approx(450.0)


class _ScriptedModel:
    """Fake solved model: zero duty for the listed positions on each solve."""

    calls: list = []
    zero_by_call: list[set[int]] = []

    def __init__(self, *, spec, **_kwargs) -> None:
        self.spec = spec
        self.period_weights = [1.0]
        self.recovery_dt = [[1.0]]
        self.name = "scripted"
        self.solver_run = None
        type(self).calls.append(spec)

    def optimise(self, print_output=False) -> None:
        call = len(type(self).calls) - 1
        zero = type(self).zero_by_call[call]
        self.mSuccess = 1

        def result(index):
            duty = 0.0 if index in zero else 100.0
            period = fixed_model.ExchangerPeriodResult(
                duty=duty,
                active=duty > 0.0,
                approach=(10.0, 10.0),
                source_inlet=500.0,
                source_outlet=490.0,
                sink_inlet=400.0,
                sink_outlet=410.0,
                required_area=1.0,
            )
            return fixed_model.ExchangerResult([period], area=1.0, capital_cost=1.0)

        count = len(self.spec.recovery)
        self.recovery_results = [result(r) for r in range(count)]
        self.utility_results = [
            result(count + e) for e in range(len(self.spec.utilities))
        ]
        self.total_area = 1.0
        self.TAC = 2.0
        self.utility_cost_value = 1.0
        self.capital_cost_value = 1.0


def _scripted_task(request):
    return duty_optimisation_task(
        request,
        SimpleNamespace(
            run_id="run",
            dt_cont_multipliers=(1.0,),
            problem_id=None,
            workspace_variant=None,
            period_id=None,
        ),
    )


def test_executor_removes_zero_duty_exchangers_and_resolves(monkeypatch) -> None:
    # The scripted temperatures are not a consistent network; this test is
    # about the removal loop, so accept whatever it reports.
    monkeypatch.setattr(duty_module, "verify_solution", lambda *_args: ())
    problem = _four_stream_problem()
    problem.target.direct_heat_integration()
    request = _request(min_approach_temperature=10.0)
    task = duty_optimisation_task(
        request,
        SimpleNamespace(
            run_id="run",
            dt_cont_multipliers=(1.0,),
            problem_id=None,
            workspace_variant=None,
            period_id=None,
        ),
    )
    _ScriptedModel.calls = []
    # Solve 1: slot 2 (recovery Raw Milk -> CIP Water) idle; solve 2: the
    # first cooler (slot 4 of the reduced spec) idle; solve 3: all carry duty.
    _ScriptedModel.zero_by_call = [{2}, {4}, set()]

    (outcome,) = FixedStructureDutyExecutor(
        request, model_factory=_ScriptedModel
    ).execute((task,), problem=problem, parent_outcomes={}, max_parallel=1)

    assert outcome.status == "success", outcome.error
    assert [
        len(spec.recovery) + len(spec.utilities) for spec in _ScriptedModel.calls
    ] == [7, 6, 5]
    network = outcome.network
    assert [e.exchanger_id for e in network.exchangers] == [
        "recovery:Raw Milk->Milk Concentrate:S1",
        "recovery:HT Flash->Milk Concentrate:S1",
        "recovery:HT Flash->CIP Water:S2",
        "hot-utility:HPS->Milk Concentrate",
        "cold-utility:HT Flash->CW",
    ]
    assert network.summary_metrics["removed_exchangers"] == (
        "recovery:Raw Milk->CIP Water:S2, cold-utility:Raw Milk->CW"
    )
    assert network.summary_metrics["removed_exchanger_count"] == 2
    # The re-solve starts from the previous duties.
    assert _ScriptedModel.calls[1].initial_recovery_duties == {
        0: 100.0,
        1: 100.0,
        2: 100.0,
    }


def test_executor_reports_verification_failure_instead_of_success(
    monkeypatch,
) -> None:
    seen = []

    def reject(structure, model, network):
        seen.append(network)
        return ("E1 approach 0.5 is below its required approach 10",)

    monkeypatch.setattr(duty_module, "verify_solution", reject)
    problem = _four_stream_problem()
    problem.target.direct_heat_integration()
    request = _request(min_approach_temperature=10.0)
    _ScriptedModel.calls = []
    _ScriptedModel.zero_by_call = [set()]
    executor = FixedStructureDutyExecutor(request, model_factory=_ScriptedModel)

    (outcome,) = executor.execute(
        (_scripted_task(request),),
        problem=problem,
        parent_outcomes={},
        max_parallel=1,
    )

    assert len(seen) == 1
    assert outcome.status == "failed"
    assert outcome.network is None
    assert outcome.error == (
        "verification failed: E1 approach 0.5 is below its required approach 10"
    )
    assert executor.models_by_task_id == {}


def test_verify_solution_checks_each_exchanger_against_its_own_approach(
    monkeypatch,
) -> None:
    monkeypatch.setattr(duty_module, "verify_network_feasibility", lambda _n, **_: ())

    def result(approach):
        period = fixed_model.ExchangerPeriodResult(
            duty=100.0,
            active=True,
            approach=approach,
            source_inlet=500.0,
            source_outlet=490.0,
            sink_inlet=400.0,
            sink_outlet=410.0,
            required_area=1.0,
        )
        return fixed_model.ExchangerResult([period], area=1.0, capital_cost=1.0)

    model = SimpleNamespace(
        recovery_results=[result((12.0, 15.0)), result((9.0, 30.0))],
        utility_results=[result((4.0, 20.0))],
        # Per-match limits differ: the second match needs 10 K, the first 5 K.
        recovery_dt=[[5.0, 10.0]],
        utility_dt=[[5.0]],
    )
    structure = SimpleNamespace(
        slots=(("recovery", 0), ("recovery", 1), ("utility", 0)),
        results=lambda m: [*m.recovery_results, *m.utility_results],
    )
    network = SimpleNamespace(
        exchangers=[SimpleNamespace(exchanger_id=f"E{n}") for n in range(3)]
    )

    failures = duty_module.verify_solution(structure, model, network)

    assert failures == (
        "E1 approach 9 is below its required approach 10 in period 0",
        "E2 approach 4 is below its required approach 5 in period 0",
    )


def test_executor_reports_solver_failure_after_removals() -> None:
    class Failing(_ScriptedModel):
        def optimise(self, print_output=False):
            if len(type(self).calls) >= 2:
                self.mSuccess = 0
                self.solver_run = SimpleNamespace(
                    failure_reason="infeasible", status=None
                )
                return
            super().optimise(print_output)

    problem = _four_stream_problem()
    problem.target.direct_heat_integration()
    request = _request()
    task = duty_optimisation_task(
        request,
        SimpleNamespace(
            run_id="run",
            dt_cont_multipliers=(1.0,),
            problem_id=None,
            workspace_variant=None,
            period_id=None,
        ),
    )
    Failing.calls = []
    Failing.zero_by_call = [{0}]

    (outcome,) = FixedStructureDutyExecutor(request, model_factory=Failing).execute(
        (task,), problem=problem, parent_outcomes={}, max_parallel=1
    )

    assert outcome.status == "failed"
    assert outcome.error == (
        "the solver found no solution: infeasible (after removing zero-duty "
        "exchangers: recovery:Raw Milk->Milk Concentrate:S1)"
    )


class _FailsUnlessHeld(_ScriptedModel):
    """Fails to solve until the structure holds an idle period."""

    def optimise(self, print_output=False):
        if not self.spec.recovery_idle:
            self.mSuccess = 0
            self.solver_run = SimpleNamespace(failure_reason="infeasible", status=None)
            return
        super().optimise(print_output)


def _solved_once_held(monkeypatch):
    """The four-stream network, whose first match the structure holds idle
    in the one period when asked to hold: the outcome of its solve."""
    from dataclasses import replace

    monkeypatch.setattr(duty_module, "verify_solution", lambda *_args: ())
    build = duty_module.fixed_network_structure

    def structure(request, axis_maps, *, hold_idle=False, **kwargs):
        built = build(request, axis_maps, **kwargs)
        if not hold_idle:
            return built
        held = replace(built.spec, recovery_idle={0: frozenset({0})})
        return replace(built, spec=held)

    monkeypatch.setattr(duty_module, "fixed_network_structure", structure)
    problem = _four_stream_problem()
    problem.target.direct_heat_integration()
    request = _request()
    _FailsUnlessHeld.calls = []
    _FailsUnlessHeld.zero_by_call = [set(), set()]
    (outcome,) = FixedStructureDutyExecutor(
        request, model_factory=_FailsUnlessHeld
    ).execute(
        (_scripted_task(request),), problem=problem, parent_outcomes={}, max_parallel=1
    )
    return outcome


def test_executor_holds_the_idle_periods_after_a_failed_solve(monkeypatch) -> None:
    # A network that idles an exchanger in a period may be infeasible with
    # the exchanger free to run there: its streams can cross in that period.
    # The solve is tried again with the idle periods held.
    outcome = _solved_once_held(monkeypatch)

    assert outcome.status == "success", outcome.error
    assert [bool(spec.recovery_idle) for spec in _FailsUnlessHeld.calls] == [
        False,
        True,
    ]


def test_holding_idle_periods_starts_again_from_the_whole_network(monkeypatch) -> None:
    # A free solve may leave an exchanger at zero duty by running others in
    # periods the network idles them in. If the solve without it then fails,
    # the held solve needs that exchanger back: held, the others cannot
    # cover for it.
    from dataclasses import replace

    monkeypatch.setattr(duty_module, "verify_solution", lambda *_args: ())
    build = duty_module.fixed_network_structure

    def structure(request, axis_maps, *, hold_idle=False, **kwargs):
        built = build(request, axis_maps, **kwargs)
        if not hold_idle:
            return built
        held = replace(built.spec, recovery_idle={0: frozenset({0})})
        return replace(built, spec=held)

    monkeypatch.setattr(duty_module, "fixed_network_structure", structure)

    class FailsOnceReduced(_ScriptedModel):
        def optimise(self, print_output=False):
            if len(type(self).calls) == 2:
                self.mSuccess = 0
                self.solver_run = SimpleNamespace(
                    failure_reason="infeasible", status=None
                )
                return
            super().optimise(print_output)

    problem = _four_stream_problem()
    problem.target.direct_heat_integration()
    request = _request()
    FailsOnceReduced.calls = []
    # Solve 1 leaves slot 2 idle; solve 2, without it, fails; solve 3 holds.
    FailsOnceReduced.zero_by_call = [{2}, set(), set()]

    (outcome,) = FixedStructureDutyExecutor(
        request, model_factory=FailsOnceReduced
    ).execute(
        (_scripted_task(request),), problem=problem, parent_outcomes={}, max_parallel=1
    )

    assert outcome.status == "success", outcome.error
    assert [
        len(spec.recovery) + len(spec.utilities) for spec in FailsOnceReduced.calls
    ] == [7, 6, 7]
    assert outcome.network.summary_metrics["removed_exchanger_count"] == 0


def test_a_network_solved_with_idle_periods_held_says_how_many(monkeypatch) -> None:
    outcome = _solved_once_held(monkeypatch)

    assert outcome.network.summary_metrics["idle_periods_held"] == 1


def test_a_network_solved_at_the_contributions_records_them(monkeypatch) -> None:
    # Review finding 3: with no approach given, the model holds every pair's
    # contributions at the task's multiplier, whole, but the network records
    # nothing, so a later rating or retrofit reads the configured share.
    monkeypatch.setattr(duty_module, "verify_solution", lambda *_args: ())
    problem = _four_stream_problem()
    problem.target.direct_heat_integration()
    request = _request(dt_cont_multiplier=1.5)
    _ScriptedModel.calls = []
    _ScriptedModel.zero_by_call = [set()]

    (outcome,) = FixedStructureDutyExecutor(
        request, model_factory=_ScriptedModel
    ).execute(
        (_scripted_task(request),), problem=problem, parent_outcomes={}, max_parallel=1
    )

    assert outcome.status == "success", outcome.error
    metrics = outcome.network.summary_metrics
    assert metrics.get("dt_cont_multiplier") == 1.5
    assert metrics.get("min_exchanger_approach_share") == 1.0


def test_executor_records_a_solve_stopped_at_its_limit(monkeypatch) -> None:
    # A fixed-structure solve that stopped at max_iter or the time limit is
    # recorded as unconverged, as a synthesis task is.
    monkeypatch.setattr(duty_module, "verify_solution", lambda *_args: ())

    class Unconverged(_ScriptedModel):
        def optimise(self, print_output=False):
            super().optimise(print_output)
            self.solver_run = SimpleNamespace(
                converged=False, termination_condition="maxIterations", status="ok"
            )

    problem = _four_stream_problem()
    problem.target.direct_heat_integration()
    request = _request(min_approach_temperature=10.0)
    Unconverged.calls = []
    Unconverged.zero_by_call = [set()]

    (outcome,) = FixedStructureDutyExecutor(request, model_factory=Unconverged).execute(
        (_scripted_task(request),), problem=problem, parent_outcomes={}, max_parallel=1
    )

    assert outcome.status == "success", outcome.error
    assert outcome.diagnostics == {"unconverged_termination": "maxIterations"}


def test_an_unconverged_point_failing_verification_says_to_raise_the_limit(
    monkeypatch,
) -> None:
    # The failure's own error carries the termination and the advice, so a
    # summary that reads only the error still tells the user what to do.
    monkeypatch.setattr(duty_module, "verify_solution", lambda *_args: ("short",))

    class Unconverged(_ScriptedModel):
        def optimise(self, print_output=False):
            super().optimise(print_output)
            self.solver_run = SimpleNamespace(
                converged=False, termination_condition="maxIterations", status="ok"
            )

    problem = _four_stream_problem()
    problem.target.direct_heat_integration()
    request = _request(min_approach_temperature=10.0)
    Unconverged.calls = []
    Unconverged.zero_by_call = [set()]

    (outcome,) = FixedStructureDutyExecutor(request, model_factory=Unconverged).execute(
        (_scripted_task(request),), problem=problem, parent_outcomes={}, max_parallel=1
    )

    assert outcome.status == "failed"
    assert outcome.error.startswith("verification failed: short")
    assert "maxIterations" in outcome.error
    assert "HENS_SOLVER_OPTIONS_EVM" in outcome.error
    assert outcome.diagnostics == {"unconverged_termination": "maxIterations"}


@pytest.mark.parametrize(
    ("termination", "advised"),
    [("maxIterations", True), ("maxTimeLimit", True), ("minStepLength", False)],
)
def test_only_a_limit_termination_is_advised_to_raise_the_limit(
    monkeypatch, termination, advised
) -> None:
    # A solve that stopped for another reason (a step too small, say) is
    # named, but raising max_iter would not help it.
    monkeypatch.setattr(duty_module, "verify_solution", lambda *_args: ("short",))

    class Unconverged(_ScriptedModel):
        def optimise(self, print_output=False):
            super().optimise(print_output)
            self.solver_run = SimpleNamespace(
                converged=False, termination_condition=termination, status="ok"
            )

    problem = _four_stream_problem()
    problem.target.direct_heat_integration()
    request = _request(min_approach_temperature=10.0)
    Unconverged.calls = []
    Unconverged.zero_by_call = [set()]

    (outcome,) = FixedStructureDutyExecutor(request, model_factory=Unconverged).execute(
        (_scripted_task(request),), problem=problem, parent_outcomes={}, max_parallel=1
    )

    assert termination in outcome.error
    assert ("HENS_SOLVER_OPTIONS_EVM" in outcome.error) is advised


def test_four_stream_utility_objective_reaches_a_verified_network(
    scipy_backend,
) -> None:
    view = _four_stream_problem().design.optimise_duties(
        _four_stream_structure(), objective="utility", min_approach_temperature=10.0
    )

    network = view.selected_network
    # Pinch target at 10 K: 450 kW hot utility, 2100 kW cold utility.
    assert view.total_hot_utility >= 450.0 - 1.0
    assert view.total_cold_utility - view.total_hot_utility == pytest.approx(
        1650.0, abs=1.0
    )
    assert _min_approach(network) >= 10.0 - 1e-3
    assert network.summary_metrics["fixed_structure"] is True


# --- service wiring (fake executor) -----------------------------------------


def _four_stream_problem() -> PinchProblem:
    return PinchProblem(json.loads(FOUR_STREAM_FIXTURE.read_text(encoding="utf-8")))


def test_service_validates_before_targeting() -> None:
    problem = _four_stream_problem()

    with pytest.raises(ValueError, match="needs max_hot_utility"):
        heat_exchanger_network_duty_optimisation_service(
            problem, _four_stream_structure(), objective="area"
        )
    assert problem.results is None


def test_service_runs_one_recorded_task_through_executor() -> None:
    problem = _four_stream_problem()
    executor = FakeSynthesisExecutor()

    result = heat_exchanger_network_duty_optimisation_service(
        problem,
        _four_stream_structure(),
        objective="cost",
        executor=executor,
    )

    (task,) = executor.executed_tasks
    assert task.settings["duty_objective"] == "cost"
    assert task.settings["min_approach_temperature"] == DEFAULT_FEASIBILITY_APPROACH
    assert task.stage_count == 2
    assert result.task_id == task.task_id
    assert problem.results.design.task_id == task.task_id


def test_service_keeps_an_unconverged_allocation_and_warns() -> None:
    # The allocation is verified, so it is returned rather than demoted as a
    # synthesis task is, but with its termination and a warning to raise the
    # limit: its objective is not a converged optimum.
    class Unconverged(FakeSynthesisExecutor):
        def execute(self, tasks, **kwargs):
            return tuple(
                outcome.model_copy(
                    update={"diagnostics": {"unconverged_termination": "maxIterations"}}
                )
                for outcome in super().execute(tasks, **kwargs)
            )

    problem = _four_stream_problem()

    with pytest.warns(UserWarning, match=r"maxIterations.*HENS_SOLVER_OPTIONS_EVM"):
        result = heat_exchanger_network_duty_optimisation_service(
            problem,
            _four_stream_structure(),
            objective="cost",
            executor=Unconverged(),
        )

    assert result.ranked_networks[0].status == "success"
    assert result.ranked_networks[0].diagnostics == {
        "unconverged_termination": "maxIterations"
    }


def test_service_warns_a_non_limit_termination_without_limit_advice() -> None:
    class Unconverged(FakeSynthesisExecutor):
        def execute(self, tasks, **kwargs):
            return tuple(
                outcome.model_copy(
                    update={"diagnostics": {"unconverged_termination": "minStepLength"}}
                )
                for outcome in super().execute(tasks, **kwargs)
            )

    with pytest.warns(UserWarning) as caught:
        heat_exchanger_network_duty_optimisation_service(
            _four_stream_problem(),
            _four_stream_structure(),
            objective="cost",
            executor=Unconverged(),
        )

    (message,) = [str(w.message) for w in caught if "minStepLength" in str(w.message)]
    assert "HENS_SOLVER_OPTIONS_EVM" not in message


def test_public_accessor_returns_design_view_with_provenance(monkeypatch) -> None:
    import OpenPinch.analysis.heat_exchanger_networks.duty_optimisation as module

    executor = FakeSynthesisExecutor()
    monkeypatch.setattr(module, "FixedStructureDutyExecutor", lambda request: executor)
    problem = _four_stream_problem()

    view = problem.design.optimise_duties(
        _four_stream_structure(),
        objective="utility",
        min_approach_temperature=10.0,
    )

    assert view.result.provenance.method_id == "design.optimise_duties"
    assert executor.executed_tasks[0].settings["min_approach_temperature"] == 10.0
    assert problem.results.design.task_id == view.result.task_id


def test_executor_reports_structure_errors_as_failed_outcomes() -> None:
    problem = _four_stream_problem()
    problem.target.direct_heat_integration()
    request = _request(_four_stream_structure(hot_utility="LPS"))
    settings = SimpleNamespace(
        run_id="run",
        dt_cont_multipliers=(1.0,),
        problem_id=None,
        workspace_variant=None,
        period_id=None,
    )
    task = duty_optimisation_task(request, settings)

    (outcome,) = FixedStructureDutyExecutor(request).execute(
        (task,), problem=problem, parent_outcomes={}, max_parallel=1
    )

    assert outcome.status == "failed"
    assert "'LPS' is not a hot utility stream" in outcome.error


# --- live solver (Ipopt) ------------------------------------------------------


def _live_solver_available() -> bool:
    try:
        require_synthesis_dependency(
            "pyomo.environ", purpose="fixed-structure duty test"
        )
        require_solver_binary("ipopt", purpose="fixed-structure duty test")
    except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
        return False
    return True


# A string condition is evaluated when the test runs, so collecting this module
# does not import the solver packages.
_needs_live_solver = pytest.mark.skipif(
    "not _live_solver_available()",
    reason="needs the ipopt binary and the pyomo package",
)


def _recovery_approaches(network: HeatExchangerNetwork, exchanger_id=None):
    return [
        approach
        for exchanger in network.exchangers
        if exchanger.kind is HeatExchangerKind.RECOVERY
        and (exchanger_id is None or exchanger.exchanger_id == exchanger_id)
        for state in exchanger.period_states
        if state.active
        for approach in state.approach_temperatures
    ]


@pytest.mark.synthesis
@pytest.mark.solver
@_needs_live_solver
def test_three_duty_objectives_on_four_stream_case() -> None:
    structure = _four_stream_structure()
    problem = _four_stream_problem()

    utility = problem.design.optimise_duties(
        structure, objective="utility", min_approach_temperature=10.0
    )
    utility_network = utility.selected_network

    assert {e.exchanger_id for e in utility_network.exchangers} <= {
        e.exchanger_id for e in structure.exchangers
    }
    # Hot streams carry 7200 kW and cold streams 5550 kW; target 450 kW hot.
    assert utility.total_cold_utility - utility.total_hot_utility == pytest.approx(
        1650.0, abs=1.0
    )
    assert utility.total_hot_utility >= 450.0 - 1.0
    assert min(_recovery_approaches(utility_network)) >= 10.0 - 1e-2

    cap = 1.5 * utility.total_hot_utility + 100.0
    area = problem.design.optimise_duties(
        structure,
        objective="area",
        min_approach_temperature=10.0,
        max_hot_utility=cap,
    )
    assert area.total_hot_utility <= cap + 1.0
    assert area.selected_network.summary_metrics["total_area"] <= (
        utility_network.summary_metrics["total_area"] * 1.01
    )

    cost = problem.design.optimise_duties(structure, objective="cost")
    assert min(_recovery_approaches(cost.selected_network)) >= 1.0 - 1e-2
    assert cost.selected_network.total_annual_cost <= (
        utility_network.total_annual_cost * 1.01
    )


@pytest.mark.synthesis
@pytest.mark.solver
@_needs_live_solver
def test_live_solve_stopped_at_max_iter_returns_diagnostics_and_warns() -> None:
    # Warm-started from a converged allocation, three iterations stay
    # feasible: the allocation is returned, flagged and warned about.
    problem = _four_stream_problem()
    converged = problem.design.optimise_duties(
        _four_stream_structure(), objective="cost"
    )

    with pytest.warns(UserWarning, match="before converging"):
        view = problem.design.optimise_duties(
            converged.selected_network,
            objective="cost",
            options={"HENS_SOLVER_OPTIONS_EVM": {"max_iter": 3}},
        )

    outcome = view.result.ranked_networks[0]
    assert outcome.status == "success"
    assert outcome.diagnostics["unconverged_termination"] == "maxIterations"


@pytest.mark.solver
@_needs_live_solver
def test_live_unconverged_infeasible_allocation_says_to_raise_the_limit() -> None:
    # Three iterations end infeasible from zero duties (cost) and when rating
    # at the installed areas: verification rejects the point and the error
    # names the solver limit.
    problem = _four_stream_problem()
    limited = {"HENS_SOLVER_OPTIONS_EVM": {"max_iter": 3}}
    converged = problem.design.optimise_duties(
        _four_stream_structure(), objective="cost"
    )

    with pytest.raises(WorkflowContractError, match="raise the limit"):
        problem.design.optimise_duties(
            _four_stream_structure(), objective="cost", options=limited
        )
    with pytest.raises(WorkflowContractError, match="raise the limit"):
        problem.design.optimise_duties(
            converged.selected_network, objective="rating", options=limited
        )


@pytest.mark.solver
@_needs_live_solver
def test_per_exchanger_minimum_approach_is_enforced() -> None:
    strict_id = "recovery:HT Flash->CIP Water:S2"
    problem = _four_stream_problem()
    structure = {
        "recovery": [
            ("Raw Milk", "Milk Concentrate", 1),
            ("HT Flash", "Milk Concentrate", 1),
            ("Raw Milk", "CIP Water", 2),
            ("HT Flash", "CIP Water", 2),
        ],
        "heaters": ["Milk Concentrate"],
        "coolers": ["Raw Milk", "HT Flash"],
    }

    uniform = problem.design.optimise_duties(
        structure, objective="utility", min_approach_temperature=10.0
    )
    strict = problem.design.optimise_duties(
        structure,
        objective="utility",
        min_approach_temperature=10.0,
        exchanger_approach_temperatures={strict_id: 40.0},
    )

    assert min(_recovery_approaches(strict.selected_network, strict_id)) >= 40.0 - 1e-2
    assert strict.total_hot_utility >= uniform.total_hot_utility - 1.0


@pytest.mark.synthesis
@pytest.mark.solver
@_needs_live_solver
def test_live_solver_runs_cheaper_utility_first() -> None:
    lps = _utility("LPS", "Hot", 600.0, 600.0, 40.0, 5.0)
    problem = PinchProblem(_small_payload(extra_hot_utility=lps))
    network = _with(
        HeatExchangerNetwork.from_structure(
            recovery=[("H1", "C1", 1)],
            heaters=["C1"],
            coolers=["H1"],
            hot_utility="HPS",
            cold_utility="CW",
        ),
        _utility_exchanger(
            HeatExchangerKind.HOT_UTILITY, "LPS", "C1", exchanger_id="lps"
        ),
    )

    view = problem.design.optimise_duties(network, objective="cost")

    exchangers = {e.exchanger_id: e for e in view.selected_network.exchangers}
    lps_state = exchangers["lps"].period_states[0]
    assert lps_state.active
    assert (
        lps_state.sink_outlet_temperature <= 600.0 - DEFAULT_FEASIBILITY_APPROACH + 1e-2
    )
    assert view.total_hot_utility == pytest.approx(
        1000.0 - view.total_heat_recovery, abs=1.0
    )


@pytest.mark.synthesis
@pytest.mark.solver
@_needs_live_solver
def test_live_solver_enforces_approach_at_segment_boundaries() -> None:

    view = _segmented().design.optimise_duties(
        SEGMENTED_STRUCTURE, objective="utility", min_approach_temperature=30.0
    )

    recovery = view.selected_network.exchangers[0]
    assert view.total_heat_recovery == pytest.approx(140.0, abs=0.5)
    assert min(_slice_approaches(recovery)) >= 30.0 - 0.1


def _capture_request(monkeypatch) -> list:
    import OpenPinch.analysis.heat_exchanger_networks.duty_optimisation as module

    requests: list = []

    def executor(request):
        requests.append(request)
        return FakeSynthesisExecutor()

    monkeypatch.setattr(module, "FixedStructureDutyExecutor", executor)
    return requests


def test_accessor_builds_structure_mapping_with_the_only_utilities(
    monkeypatch,
) -> None:
    requests = _capture_request(monkeypatch)
    problem = _four_stream_problem()

    problem.design.optimise_duties(
        {
            "recovery": [
                ("Raw Milk", "Milk Concentrate", 1),
                ("HT Flash", "CIP Water", 1),
            ],
            "heaters": ["CIP Water"],
            "coolers": ["HT Flash", "Raw Milk"],
        },
        objective="cost",
    )

    (request,) = requests
    assert [exchanger.exchanger_id for exchanger in request.network.exchangers] == [
        "recovery:Raw Milk->Milk Concentrate:S1",
        "recovery:HT Flash->CIP Water:S1",
        "hot-utility:HPS->CIP Water",
        "cold-utility:HT Flash->CW",
        "cold-utility:Raw Milk->CW",
    ]


@pytest.mark.parametrize(
    ("structure", "match"),
    [
        ({"recovery": [], "splits": []}, "got splits"),
        ({"heaters": ["CIP Water"]}, "needs a 'recovery' list"),
    ],
)
def test_accessor_rejects_malformed_structure_mappings(structure, match) -> None:
    with pytest.raises(ValueError, match=match):
        _four_stream_problem().design.optimise_duties(structure)


def test_accessor_needs_explicit_utility_when_ambiguous(monkeypatch) -> None:
    requests = _capture_request(monkeypatch)
    payload = json.loads(FOUR_STREAM_FIXTURE.read_text(encoding="utf-8"))
    second = deepcopy(payload["utilities"][0])
    second["name"] = "LPS"
    payload["utilities"].append(second)
    structure = {
        "recovery": [("Raw Milk", "Milk Concentrate", 1), ("HT Flash", "CIP Water", 1)],
        "heaters": ["CIP Water"],
        "coolers": ["HT Flash", "Raw Milk"],
    }

    with pytest.raises(ValueError, match="pass hot_utility explicitly"):
        PinchProblem(payload).design.optimise_duties(structure)

    PinchProblem(payload).design.optimise_duties({**structure, "hot_utility": "LPS"})
    assert requests[0].network.exchangers[2].source_stream == "LPS"


def test_utility_that_cannot_reach_its_stream_is_reported(scipy_backend) -> None:
    cold_steam = _utility("LPS", "Hot", 455.0, 455.0, 40.0, 5.0)
    problem = PinchProblem(_small_payload(extra_hot_utility=cold_steam))
    network = _with(
        HeatExchangerNetwork.from_structure(
            recovery=[("H1", "C1", 1)],
            heaters=["C1"],
            coolers=["H1"],
            hot_utility="HPS",
            cold_utility="CW",
        ),
        _utility_exchanger(HeatExchangerKind.HOT_UTILITY, "LPS", "C1"),
    )

    with pytest.raises(Exception, match="heater using .*LPS on cold stream C1"):
        problem.design.optimise_duties(
            network, objective="utility", min_approach_temperature=10.0
        )


def test_from_structure_accepts_named_and_staged_utility_entries() -> None:
    network = HeatExchangerNetwork.from_structure(
        recovery=[("H1", "C1", 1), ("H1", "C1", 2)],
        heaters=["C1", ("C1", "LPS", 2)],
        coolers=[("H1", "CW"), ("H1", "Chilled", 2)],
        hot_utility="HPS",
    )

    assert [(e.exchanger_id, e.stage) for e in network.exchangers[2:]] == [
        ("hot-utility:HPS->C1", None),
        ("hot-utility:LPS->C1:S2", 2),
        ("cold-utility:H1->CW", None),
        ("cold-utility:H1->Chilled:S2", 2),
    ]
    with pytest.raises(ValueError, match="cold_utility is required"):
        HeatExchangerNetwork.from_structure(recovery=[], coolers=["H1"])
    with pytest.raises(ValueError, match="entries must be a stream name"):
        HeatExchangerNetwork.from_structure(recovery=[], heaters=[("C1",)])


def test_accessor_structure_with_named_utilities_needs_no_default(
    monkeypatch,
) -> None:
    requests = _capture_request(monkeypatch)
    payload = json.loads(FOUR_STREAM_FIXTURE.read_text(encoding="utf-8"))
    second = deepcopy(payload["utilities"][0])
    second["name"] = "LPS"
    payload["utilities"].append(second)

    PinchProblem(payload).design.optimise_duties(
        {
            "recovery": [
                ("Raw Milk", "Milk Concentrate", 1),
                ("HT Flash", "CIP Water", 1),
            ],
            "heaters": [("CIP Water", "LPS"), ("CIP Water", "HPS")],
            "coolers": ["HT Flash", "Raw Milk"],
        }
    )

    heaters = [
        e.exchanger_id
        for e in requests[0].network.exchangers
        if e.kind is HeatExchangerKind.HOT_UTILITY
    ]
    assert heaters == ["hot-utility:LPS->CIP Water", "hot-utility:HPS->CIP Water"]


# --- segmented streams and utilities ------------------------------------------

SEGMENTED_STRUCTURE = {
    "recovery": [("Hot parent", "Cold parent", 1)],
    "heaters": ["Cold parent"],
    "coolers": ["Hot parent"],
}


def _segmented(**kwargs) -> PinchProblem:
    from tests.analysis.heat_exchanger_networks.test_segmented_streams import (
        _segmented_problem,
    )

    return _segmented_problem(**kwargs)


@pytest.mark.parametrize(
    ("field", "message"),
    [("htc", "HTCs must be positive"), ("duty", "no targeted duty in period 0")],
)
def test_a_segmented_utility_that_cannot_be_read_says_why(field, message) -> None:
    arrays = problem_to_solver_arrays(_segmented(segmented_cold_utility=True), 10.0)
    arrays.arrays[f"cold_utility_segment_{field}_period"][0, 0] = 0.0
    owner = SimpleNamespace(solver_arrays=arrays)

    with pytest.raises(ValueError, match=message):
        fs_preprocessing._utility_profile(owner, "cold", 0, 0)


def _slice_approaches(exchanger: HeatExchanger) -> list[float]:
    return [
        delta
        for item in exchanger.segment_area_contributions
        for delta in (
            item.hot_inlet_temperature - item.cold_outlet_temperature,
            item.hot_outlet_temperature - item.cold_inlet_temperature,
        )
    ]


def test_segmented_streams_respect_the_approach_inside_the_exchanger(
    scipy_backend,
) -> None:
    # Hot 200 -> 150 (CP 1) -> 100 (CP 2); cold 50 -> 100 (CP 1) -> 150 (CP 2).
    # Both ends keep 50 K at full recovery (150 kW), but the segment kinks
    # pinch inside the exchanger: 30 K everywhere allows only 140 kW.
    view = _segmented().design.optimise_duties(
        SEGMENTED_STRUCTURE, objective="utility", min_approach_temperature=30.0
    )

    network = view.selected_network
    recovery = network.exchangers[0]
    assert view.total_heat_recovery == pytest.approx(140.0, abs=0.5)
    assert view.total_hot_utility == pytest.approx(10.0, abs=0.5)
    assert recovery.segment_area_contributions
    assert min(_slice_approaches(recovery)) >= 30.0 - 0.1
    assert recovery.area == pytest.approx(
        sum(s.area for s in recovery.segment_area_contributions)
    )


def test_an_enhanced_segmented_unit_is_rated_at_its_installed_area(
    scipy_backend,
) -> None:
    # Codex review on #810: an enhanced unit's slices were sized at the base
    # coefficient, so the rated unit reported its installed area times the
    # factor, which a later rating would raise by the factor again.
    network = HeatExchangerNetwork.from_structure(
        **SEGMENTED_STRUCTURE, hot_utility="HU", cold_utility="CU"
    )
    network = network.model_copy(
        update={
            "exchangers": tuple(
                e.model_copy(update={"area": 2.0, "enhancement_factor": 1.5})
                if e.kind is HeatExchangerKind.RECOVERY
                else e.model_copy(update={"area": 1000.0})
                for e in network.exchangers
            )
        }
    )

    view = _segmented().design.optimise_duties(
        network, objective="rating", area_tolerance=0.0
    )

    recovery = next(
        e
        for e in view.selected_network.exchangers
        if e.kind is HeatExchangerKind.RECOVERY
    )
    assert recovery.segment_area_contributions
    assert recovery.area == pytest.approx(2.0, rel=1e-3)


def test_an_enhanced_segmented_unit_rated_again_carries_the_same_duty(
    scipy_backend,
) -> None:
    # Codex review on #810: the recorded slices are at the enhanced
    # coefficient, so calibrating the cap on them against base-coefficient
    # slices counted the factor a second time when the network was rated
    # again.
    network = HeatExchangerNetwork.from_structure(
        **SEGMENTED_STRUCTURE, hot_utility="HU", cold_utility="CU"
    )
    network = network.model_copy(
        update={
            "exchangers": tuple(
                e.model_copy(update={"area": 2.0, "enhancement_factor": 1.5})
                if e.kind is HeatExchangerKind.RECOVERY
                else e.model_copy(update={"area": 1000.0})
                for e in network.exchangers
            )
        }
    )
    problem = _segmented()
    first = problem.design.optimise_duties(
        network, objective="rating", area_tolerance=0.0
    )

    again = problem.design.optimise_duties(
        first.selected_network, objective="rating", area_tolerance=0.0
    )

    assert again.total_heat_recovery == pytest.approx(
        first.total_heat_recovery, rel=1e-3
    )


def test_segmented_streams_without_a_binding_kink_recover_fully(scipy_backend) -> None:
    view = _segmented().design.optimise_duties(
        SEGMENTED_STRUCTURE, objective="utility", min_approach_temperature=10.0
    )

    network = view.selected_network
    assert view.total_heat_recovery == pytest.approx(150.0, abs=0.5)
    # Heater and cooler are idle, so both are removed and the case re-solved.
    assert network.summary_metrics["removed_exchanger_count"] == 2
    assert [e.kind for e in network.exchangers] == [HeatExchangerKind.RECOVERY]


def test_segmented_utility_draws_from_its_profile(scipy_backend) -> None:
    # HU: 250 -> 225 C at 20 $/kW/y for 50 kW, then 225 -> 200 C at 80 for
    # 100 kW, so 60 over its whole range; CU costs 100. The larger cold load
    # (50 -> 100 C CP 1, 100 -> 150 C CP 3) needs hot utility.
    view = _segmented(
        segmented_utility=True, cold_second_duty=150.0
    ).design.optimise_duties(
        SEGMENTED_STRUCTURE, objective="utility", min_approach_temperature=30.0
    )

    network = view.selected_network
    heater = next(
        e for e in network.exchangers if e.kind is HeatExchangerKind.HOT_UTILITY
    )
    state = heater.period_states[0]
    assert state.active
    assert state.source_inlet_temperature == pytest.approx(523.15)
    assert state.source_outlet_temperature == pytest.approx(473.15)
    assert state.source_split_fraction is None
    assert view.total_heat_recovery == pytest.approx(140.0, abs=0.5)
    assert state.duty == pytest.approx(60.0, abs=0.5)
    assert network.utility_cost == pytest.approx(60 * 60 + 10 * 100, rel=5e-3)
    assert heater.segment_area_contributions
    assert min(_slice_approaches(heater)) >= 30.0 - 0.1
    assert network.total_annual_cost == pytest.approx(
        network.utility_cost + network.capital_cost
    )


def _off_period_problem() -> PinchProblem:
    payload = _small_payload()
    hot = payload["streams"][0]
    hot["heat_capacity_flowrate"] = {"unit": "kW/delta_degC", "values": [10.0, 0.0]}
    hot["heat_flow"] = {"unit": "kW", "values": [2000.0, 0.0]}
    for record in payload["streams"][1:]:
        for key in ("heat_capacity_flowrate", "heat_flow"):
            record[key] = {
                "unit": record[key]["unit"],
                "values": [record[key]["value"]] * 2,
            }
    payload["options"].update(
        {"PROBLEM_PERIOD_IDS": ["on", "off"], "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5]}
    )
    problem = PinchProblem(payload)
    problem.target.all_periods.direct_heat_integration()
    return problem


def test_stream_off_in_one_period_keeps_a_shared_design(scipy_backend) -> None:
    view = _off_period_problem().design.optimise_duties(
        SMALL_STRUCTURE, objective="utility", min_approach_temperature=10.0
    )

    duties = {
        e.exchanger_id: [state.duty for state in e.period_states]
        for e in view.selected_network.exchangers
    }
    # H1 is off in the second period: no recovery or cooling there, and the
    # heater carries all of C1. Nothing is removed: each exchanger works in
    # some period.
    assert duties["recovery:H1->C1:S1"] == [pytest.approx(200.0, abs=0.5), 0.0]
    assert duties["hot-utility:HPS->C1"][1] == pytest.approx(1000.0, abs=0.5)
    assert duties["cold-utility:H1->CW"][1] == 0.0
    assert view.selected_network.summary_metrics["removed_exchanger_count"] == 0


def test_profile_without_flow_stays_at_supply() -> None:
    from OpenPinch.analysis.heat_exchanger_networks.models.thermal_profiles import (
        ThermalProfile,
    )

    off = ThermalProfile.single("hot", "H1", 500.0, 300.0, 0.0, 1.0)
    on = ThermalProfile.single("cold", "C1", 300.0, 400.0, 2.0, 1.0)

    assert off.total == 0.0
    assert off.temperature_at(0.0) == 500.0
    assert off.temperature_at(50.0) == 500.0
    assert off.heat(400.0, smooth=False) == 0.0
    assert on.temperature_at(100.0) == pytest.approx(350.0)
    assert on.temperature_at(-20.0) == pytest.approx(290.0)


@pytest.mark.synthesis
@pytest.mark.solver
@_needs_live_solver
def test_live_solver_area_with_a_stream_off_in_one_period() -> None:

    view = _off_period_problem().design.optimise_duties(
        SMALL_STRUCTURE,
        objective="area",
        min_approach_temperature=10.0,
        max_hot_utility=1100.0,
    )

    network = view.selected_network
    assert network.period_ids == ("on", "off")
    heater = next(
        e for e in network.exchangers if e.kind is HeatExchangerKind.HOT_UTILITY
    )
    assert heater.period_states[1].duty == pytest.approx(1000.0, abs=1.0)
    assert all(state.duty <= 1100.0 + 1e-3 for state in heater.period_states)


def test_numeric_unwraps_nested_solver_values() -> None:
    from OpenPinch.analysis.heat_exchanger_networks.models._fixed_structure.common import (
        _numeric,
    )

    class _Wrapped:  # .value holds a number, a list or another value
        def __init__(self, value):
            self.value = value

    assert _numeric(_Wrapped(_Wrapped(100.0))) == 100.0
    assert _numeric(_Wrapped([3.0])) == 3.0
    assert _numeric(_Wrapped(_Wrapped([4.0, 5.0]))) == 4.0
    assert _numeric(2.5) == 2.5


def test_executor_drops_ipopt_options_when_it_falls_back(monkeypatch) -> None:
    # A default EVM solver reported missing falls back to MindtPy (stubbed
    # here as installed), which would reject Ipopt options such as max_iter.
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend

    def require(solver_name):
        if solver_name == "ipopt-pyomo":
            raise backend.MissingSynthesisSolverError("ipopt missing")

    monkeypatch.setattr(backend, "require_solver_backend", require)
    monkeypatch.setattr(duty_module, "verify_solution", lambda *_args: ())
    payload = json.loads(FOUR_STREAM_FIXTURE.read_text(encoding="utf-8"))
    payload["options"] = {
        key: value
        for key, value in payload.get("options", {}).items()
        if key != "HENS_SOLVER_EVM"
    } | {"HENS_SOLVER_OPTIONS_EVM": {"max_iter": 50}}
    problem = PinchProblem(payload)
    problem.target.direct_heat_integration()
    request = _request(min_approach_temperature=10.0)
    seen = []

    class _Recording(_ScriptedModel):
        def __init__(self, *, spec, solver, solver_options, **kwargs) -> None:
            seen.append((solver, solver_options))
            super().__init__(spec=spec, **kwargs)

    _ScriptedModel.calls = []
    _ScriptedModel.zero_by_call = [set()]

    with pytest.warns(RuntimeWarning, match="mindtpy"):
        FixedStructureDutyExecutor(request, model_factory=_Recording).execute(
            (_scripted_task(request),),
            problem=problem,
            parent_outcomes={},
            max_parallel=1,
        )

    assert seen == [("mindtpy", {})]


def test_executor_starts_ipopt_warm_under_the_user_options(monkeypatch) -> None:
    # A rating starts at the network's own duties, so Ipopt starts with a
    # small barrier parameter; a mu_init the user gives wins.
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend

    monkeypatch.setattr(backend, "require_solver_backend", lambda _name: None)
    monkeypatch.setattr(duty_module, "verify_solution", lambda *_args: ())
    payload = json.loads(FOUR_STREAM_FIXTURE.read_text(encoding="utf-8"))
    payload["options"] = {
        key: value
        for key, value in payload.get("options", {}).items()
        if key != "HENS_SOLVER_EVM"
    } | {"HENS_SOLVER_OPTIONS_EVM": {"max_iter": 50, "mu_init": 0.1}}
    problem = PinchProblem(payload)
    problem.target.direct_heat_integration()
    structure = _four_stream_structure()
    installed = structure.model_copy(
        update={
            "exchangers": tuple(
                exchanger.model_copy(update={"area": 10.0})
                for exchanger in structure.exchangers
            )
        }
    )
    request = _request(installed, objective="rating", min_approach_temperature=10.0)
    seen = []

    class _Recording(_ScriptedModel):
        def __init__(self, *, spec, solver, solver_options, **kwargs) -> None:
            seen.append((solver, solver_options))
            super().__init__(spec=spec, **kwargs)

    _ScriptedModel.calls = []
    _ScriptedModel.zero_by_call = [set()]

    FixedStructureDutyExecutor(request, model_factory=_Recording).execute(
        (_scripted_task(request),),
        problem=problem,
        parent_outcomes={},
        max_parallel=1,
    )

    assert seen == [("ipopt-pyomo", {"mu_init": 0.1, "max_iter": 50})]


def test_executor_tries_a_failed_ipopt_solve_again_from_two_other_starts(
    monkeypatch,
) -> None:
    # A cost solve can fail on rounding alone (notebook 17's fit failed for 5
    # of 12 nudges of its inputs by 1e-7): tried once more with Ipopt's
    # barrier started small, it solves.
    from OpenPinch.analysis.heat_exchanger_networks.solver import backend

    monkeypatch.setattr(backend, "require_solver_backend", lambda _name: None)
    monkeypatch.setattr(duty_module, "verify_solution", lambda *_args: ())
    payload = json.loads(FOUR_STREAM_FIXTURE.read_text(encoding="utf-8"))
    payload["options"] = {
        key: value
        for key, value in payload.get("options", {}).items()
        if key != "HENS_SOLVER_EVM"
    } | {"HENS_SOLVER_OPTIONS_EVM": {"max_iter": 50}}
    problem = PinchProblem(payload)
    problem.target.direct_heat_integration()
    request = _request(min_approach_temperature=10.0)
    seen = []

    class _FailsCold(_ScriptedModel):
        solving_option = "mu_init"

        def __init__(self, *, spec, solver_options, **kwargs) -> None:
            seen.append(solver_options)
            self.warm = self.solving_option in solver_options
            super().__init__(spec=spec, **kwargs)

        def optimise(self, print_output=False):
            if self.warm:
                super().optimise(print_output)
                return
            self.mSuccess = 0
            self.solver_run = SimpleNamespace(failure_reason="infeasible", status=None)

    def status() -> str:
        seen.clear()
        _FailsCold.calls = []
        _FailsCold.zero_by_call = [set(), set(), set()]
        (outcome,) = FixedStructureDutyExecutor(
            request, model_factory=_FailsCold
        ).execute(
            (_scripted_task(request),),
            problem=problem,
            parent_outcomes={},
            max_parallel=1,
        )
        return outcome.status

    assert status() == "success"
    assert seen == [{"max_iter": 50}, {"mu_init": 1e-4, "max_iter": 50}]

    # On processors with AVX-512 both of notebook 17's tries failed. The
    # adaptive barrier from further inside the bounds solved all 60 nudged
    # copies of it, there and on a Mac; it is the last try.
    _FailsCold.solving_option = "mu_strategy"
    assert status() == "success"
    adaptive = {"mu_strategy": "adaptive", "bound_push": 1e-4, "bound_frac": 1e-4}
    assert seen == [
        {"max_iter": 50},
        {"mu_init": 1e-4, "max_iter": 50},
        adaptive | {"max_iter": 50},
    ]

    _FailsCold.solving_option = "none"
    assert status() == "failed"
    assert len(seen) == 3


def test_rating_design_points_follow_the_solver_periods_and_utility_temperatures():
    # Solver arrays restricted to one period number it 0, whatever its index
    # in the network. A synthesised heater records no approaches, only its
    # inlet and outlet temperatures, from which its end approaches follow.
    from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState

    def states(duties, temperatures=None, approaches=()):
        source_in, source_out, sink_in, sink_out = temperatures or (None,) * 4
        return tuple(
            HeatExchangerPeriodState(
                period_id=period_id,
                period_idx=index,
                duty=duty,
                active=True,
                approach_temperatures=approaches,
                source_inlet_temperature=source_in,
                source_outlet_temperature=source_out,
                sink_inlet_temperature=sink_in,
                sink_outlet_temperature=sink_out,
            )
            for index, (period_id, duty) in enumerate(zip(("base", "peak"), duties))
        )

    network = _four_stream_structure()
    exchangers = []
    for exchanger in network.exchangers:
        if exchanger.kind is HeatExchangerKind.HOT_UTILITY:
            update = {
                "period_states": states((400.0, 500.0), (680.0, 680.0, 590.0, 650.0))
            }
        else:
            update = {"period_states": states((100.0, 120.0), approaches=(20.0, 10.0))}
        exchangers.append(exchanger.model_copy(update=update | {"area": 10.0}))
    network = network.model_copy(update={"exchangers": tuple(exchangers)})

    spec = fixed_network_structure(
        _request(network, objective="rating"),
        AXIS_MAPS | {"periods": {"peak": 0}},
    ).spec

    from OpenPinch.analysis.heat_exchanger_networks.models.fixed_structure import (
        HEATER,
    )

    (heater,) = [e for e, match in enumerate(spec.utilities) if match.side == HEATER]
    assert spec.utility_design_points[heater] == {0: (500.0, 30.0, 90.0, None)}
    assert set(spec.recovery_design_points[0]) == {0}
    assert spec.recovery_design_points[0][0] == (120.0, 20.0, 10.0, None)


def test_a_design_point_with_slices_carries_its_temperatures_and_splits():
    # A rated unit's slice cap is calibrated in the solver's own geometry at
    # its design point, rebuilt from the recorded inlet and outlet
    # temperatures and split fractions (review of #585, decided 2026-12-02:
    # exact calibration). The kinked match: 100 kW from 40 to 15 K and 300 kW
    # from 15 to 40 K, U 0.5; H1 from 473.15 to 373.15 K, C1 from 333.15 to
    # 433.15 K, unsplit.
    from OpenPinch.analysis.heat_transfer import (
        log_mean_temperature_difference as exact_lmtd,
    )
    from OpenPinch.domain.heat_exchanger_area import HeatExchangerAreaSlice
    from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState

    def piece(duty, hot, cold):
        lmtd = exact_lmtd(hot[0] - cold[1], hot[1] - cold[0])
        return HeatExchangerAreaSlice(
            period="peak",
            hot_segment_identity="H",
            cold_segment_identity="C",
            duty=duty,
            hot_inlet_temperature=hot[0],
            hot_outlet_temperature=hot[1],
            cold_inlet_temperature=cold[0],
            cold_outlet_temperature=cold[1],
            hot_htc=1.0,
            cold_htc=1.0,
            overall_htc=0.5,
            lmtd=lmtd,
            area=duty / (0.5 * lmtd),
        )

    slices = (
        piece(100.0, (473.15, 423.15), (408.15, 433.15)),
        piece(300.0, (423.15, 373.15), (333.15, 408.15)),
    )
    exact = sum(s.area for s in slices)
    network = _four_stream_structure()
    exchangers = []
    for index, exchanger in enumerate(network.exchangers):
        update = {
            "period_states": (
                HeatExchangerPeriodState(
                    period_id="peak",
                    period_idx=0,
                    duty=400.0,
                    active=True,
                    approach_temperatures=(40.0, 40.0),
                    source_inlet_temperature=473.15,
                    source_outlet_temperature=373.15,
                    sink_inlet_temperature=333.15,
                    sink_outlet_temperature=433.15,
                ),
            ),
            "area": exact,
        }
        if index == 0:
            update["segment_area_contributions"] = slices
        exchangers.append(exchanger.model_copy(update=update))
    network = network.model_copy(update={"exchangers": tuple(exchangers)})

    spec = fixed_network_structure(
        _request(network, objective="rating"), AXIS_MAPS | {"periods": {"peak": 0}}
    ).spec

    points = [p[0] for p in spec.recovery_design_points.values() if len(p[0]) > 4]
    assert len(points) == 1
    assert points[0][:8] == pytest.approx(
        (400.0, 40.0, 40.0, exact, 473.15, 373.15, 333.15, 433.15)
    )
    films = {"hot": {"H": 1.0}, "cold": {"C": 1.0}}
    assert points[0][8:] == (None, None, (False, False, False, False), films)


def test_a_design_point_takes_its_temperatures_from_its_slices():
    # A record with slices and approaches but no inlet or outlet temperatures
    # gave a four-field point, and its slice cap went uncalibrated (raised by
    # the review of #585). The slices span the exchanger: H1 from 473.15 to
    # 373.15 K, C1 from 333.15 to 433.15 K.
    from OpenPinch.analysis.heat_transfer import (
        log_mean_temperature_difference as exact_lmtd,
    )
    from OpenPinch.domain.heat_exchanger_area import HeatExchangerAreaSlice
    from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState

    def piece(duty, hot, cold):
        lmtd = exact_lmtd(hot[0] - cold[1], hot[1] - cold[0])
        return HeatExchangerAreaSlice(
            period="peak",
            hot_segment_identity="H",
            cold_segment_identity="C",
            duty=duty,
            hot_inlet_temperature=hot[0],
            hot_outlet_temperature=hot[1],
            cold_inlet_temperature=cold[0],
            cold_outlet_temperature=cold[1],
            hot_htc=1.0,
            cold_htc=1.0,
            overall_htc=0.5,
            lmtd=lmtd,
            area=duty / (0.5 * lmtd),
        )

    slices = (
        piece(100.0, (473.15, 423.15), (408.15, 433.15)),
        piece(300.0, (423.15, 373.15), (333.15, 408.15)),
    )
    exact = sum(s.area for s in slices)
    network = _four_stream_structure()
    exchangers = []
    for index, exchanger in enumerate(network.exchangers):
        update = {
            "period_states": (
                HeatExchangerPeriodState(
                    period_id="peak",
                    period_idx=0,
                    duty=400.0,
                    active=True,
                    approach_temperatures=(40.0, 40.0),
                ),
            ),
            "area": exact,
        }
        if index == 0:
            update["segment_area_contributions"] = slices
        exchangers.append(exchanger.model_copy(update=update))
    network = network.model_copy(update={"exchangers": tuple(exchangers)})

    spec = fixed_network_structure(
        _request(network, objective="rating"), AXIS_MAPS | {"periods": {"peak": 0}}
    ).spec

    points = [p[0] for p in spec.recovery_design_points.values() if len(p[0]) > 4]
    assert len(points) == 1
    assert points[0][4:8] == pytest.approx((473.15, 373.15, 333.15, 433.15))


def test_a_design_point_keeps_its_recorded_temperatures_and_flags_the_rest():
    # Only the missing endpoints come from the slices, which are cut on the
    # exact profiles; the point flags those so the model maps them back to
    # its rounded curve (raised by the review of #585). Here the state records
    # its source inlet only.
    from OpenPinch.analysis.heat_transfer import (
        log_mean_temperature_difference as exact_lmtd,
    )
    from OpenPinch.domain.heat_exchanger_area import HeatExchangerAreaSlice
    from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState

    def piece(duty, hot, cold):
        lmtd = exact_lmtd(hot[0] - cold[1], hot[1] - cold[0])
        return HeatExchangerAreaSlice(
            period="peak",
            hot_segment_identity="H",
            cold_segment_identity="C",
            duty=duty,
            hot_inlet_temperature=hot[0],
            hot_outlet_temperature=hot[1],
            cold_inlet_temperature=cold[0],
            cold_outlet_temperature=cold[1],
            hot_htc=1.0,
            cold_htc=1.0,
            overall_htc=0.5,
            lmtd=lmtd,
            area=duty / (0.5 * lmtd),
        )

    slices = (
        piece(100.0, (473.15, 423.15), (408.15, 433.15)),
        piece(300.0, (423.15, 373.15), (333.15, 408.15)),
    )
    network = _four_stream_structure()
    exchangers = []
    for index, exchanger in enumerate(network.exchangers):
        update = {
            "period_states": (
                HeatExchangerPeriodState(
                    period_id="peak",
                    period_idx=0,
                    duty=400.0,
                    active=True,
                    approach_temperatures=(40.0, 40.0),
                    source_inlet_temperature=473.2,
                ),
            ),
            "area": sum(s.area for s in slices),
        }
        if index == 0:
            update["segment_area_contributions"] = slices
        exchangers.append(exchanger.model_copy(update=update))
    network = network.model_copy(update={"exchangers": tuple(exchangers)})

    spec = fixed_network_structure(
        _request(network, objective="rating"), AXIS_MAPS | {"periods": {"peak": 0}}
    ).spec

    points = [p[0] for p in spec.recovery_design_points.values() if len(p[0]) > 4]
    assert len(points) == 1
    assert points[0][4:8] == pytest.approx((473.2, 373.15, 333.15, 433.15))
    assert points[0][10] == (False, True, True, True)


def test_a_design_point_takes_its_approaches_from_its_slices():
    # A record with slices but neither approaches nor temperatures gave no
    # design point at all, so its slice cap went uncalibrated (raised by the
    # review of #585). The slices' ends give both: 473.15 - 433.15 and
    # 373.15 - 333.15 K.
    from OpenPinch.analysis.heat_transfer import (
        log_mean_temperature_difference as exact_lmtd,
    )
    from OpenPinch.domain.heat_exchanger_area import HeatExchangerAreaSlice
    from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState

    def piece(duty, hot, cold):
        lmtd = exact_lmtd(hot[0] - cold[1], hot[1] - cold[0])
        return HeatExchangerAreaSlice(
            period="peak",
            hot_segment_identity="H",
            cold_segment_identity="C",
            duty=duty,
            hot_inlet_temperature=hot[0],
            hot_outlet_temperature=hot[1],
            cold_inlet_temperature=cold[0],
            cold_outlet_temperature=cold[1],
            hot_htc=1.0,
            cold_htc=1.0,
            overall_htc=0.5,
            lmtd=lmtd,
            area=duty / (0.5 * lmtd),
        )

    slices = (
        piece(100.0, (473.15, 423.15), (408.15, 433.15)),
        piece(300.0, (423.15, 373.15), (333.15, 408.15)),
    )
    network = _four_stream_structure()
    exchangers = []
    for index, exchanger in enumerate(network.exchangers):
        state = HeatExchangerPeriodState(
            period_id="peak", period_idx=0, duty=400.0, active=True
        )
        if index != 0:
            state = state.model_copy(update={"approach_temperatures": (40.0, 40.0)})
        update = {"period_states": (state,), "area": sum(s.area for s in slices)}
        if index == 0:
            update["segment_area_contributions"] = slices
        exchangers.append(exchanger.model_copy(update=update))
    network = network.model_copy(update={"exchangers": tuple(exchangers)})

    spec = fixed_network_structure(
        _request(network, objective="rating"), AXIS_MAPS | {"periods": {"peak": 0}}
    ).spec

    points = [
        p[0] for p in spec.recovery_design_points.values() if len(p.get(0, ())) > 4
    ]
    assert len(points) == 1
    assert points[0][1:3] == pytest.approx((40.0, 40.0))
    assert points[0][4:8] == pytest.approx((473.15, 373.15, 333.15, 433.15))


def test_utility_cost_goal_loads_the_cheaper_utility_first() -> None:
    from OpenPinch.analysis.heat_exchanger_networks.context import (
        ensure_target_results,
    )
    from OpenPinch.analysis.heat_exchanger_networks.duty_optimisation import (
        build_duty_optimisation_request,
        fixed_network_structure,
    )
    from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
        problem_to_solver_arrays,
    )

    # LPS (40 $/MWh, 600 K) and HPS (80 $/MWh) both heat C1 in series. Any
    # split costs the same duty, so only a cost objective fixes it: LPS
    # takes C1 from 490 K (after recovery) to 590 K, HPS the rest to 650 K.
    lps = _utility("LPS", "Hot", 600.0, 600.0, 40.0, 5.0)
    problem = PinchProblem(_small_payload(extra_hot_utility=lps))
    ensure_target_results(problem, {}, None)
    network = _with(
        HeatExchangerNetwork.from_structure(
            recovery=[("H1", "C1", 1)],
            heaters=["C1"],
            coolers=["H1"],
            hot_utility="HPS",
            cold_utility="CW",
        ),
        _utility_exchanger(
            HeatExchangerKind.HOT_UTILITY, "LPS", "C1", exchanger_id="lps"
        ),
    )
    arrays = problem_to_solver_arrays(
        problem, 2.0 * problem.master_zone.config.thermal.dt_cont
    )
    request = build_duty_optimisation_request(
        network, objective="cost", min_approach_temperature=10.0
    )
    structure = fixed_network_structure(request, arrays.axis_maps)
    model = scipy_fixed_structure_model()(
        name="ceiling",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=structure.spec,
        minimisation_goal="utility cost",
        default_approach=10.0,
    )

    model.optimise()

    assert model.mSuccess == 1
    hot_utilities = arrays.axis_maps["hot_utilities"]
    lps_index = next(i for n, i in hot_utilities.items() if n.endswith("LPS"))
    duties = {
        "LPS" if match.utility == lps_index else "HPS": result.periods[0].duty
        for match, result in zip(structure.spec.utilities, model.utility_results)
        if match.side == "hot"
    }
    assert duties["LPS"] == pytest.approx(500.0, abs=0.5)
    assert duties["HPS"] == pytest.approx(300.0, abs=0.5)


def test_the_solvers_utility_cost_weights_each_period_by_its_share() -> None:
    """At 640 $/kW a year of steam and 120 of cooling water: 450 and 1,000 kW
    cost 408,000 $/y in a period of 95 %, 900 and 500 kW cost 636,000 in one
    of 5 %. The year costs 419,400 $/y, where periods that count alike give
    522,000."""
    from OpenPinch.analysis.heat_exchanger_networks.models._fixed_structure.objective import (
        operating_cost_expression,
    )

    owner = SimpleNamespace(
        N_periods=2,
        period_weights=[0.95, 0.05],
        spec=fixed_model.FixedStructureSpec(
            1, (), (UtilityMatch(HEATER, 0, 0, 0), UtilityMatch(COOLER, 0, 0, 0))
        ),
        q_u=[[450.0, 1000.0], [900.0, 500.0]],
        hot_utility_profiles=[[None], [None]],
        cold_utility_profiles=[[None], [None]],
        hu_cost_period=[[640.0], [640.0]],
        cu_cost_period=[[120.0], [120.0]],
    )

    assert operating_cost_expression(owner) == pytest.approx(419_400.0, rel=1e-12)


def _retrofit_small_model(
    recovery_area: float, solver_factory=None, enhancement=None, design_points=None
):
    from dataclasses import replace

    from OpenPinch.analysis.heat_exchanger_networks.context import (
        ensure_target_results,
    )
    from OpenPinch.analysis.heat_exchanger_networks.duty_optimisation import (
        build_duty_optimisation_request,
        fixed_network_structure,
    )
    from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
        problem_to_solver_arrays,
    )

    problem = PinchProblem(_small_payload())
    ensure_target_results(problem, {}, None)
    network = HeatExchangerNetwork.from_structure(
        recovery=[("H1", "C1", 1)],
        heaters=["C1"],
        coolers=["H1"],
        hot_utility="HPS",
        cold_utility="CW",
    )
    arrays = problem_to_solver_arrays(
        problem, 2.0 * problem.master_zone.config.thermal.dt_cont
    )
    request = build_duty_optimisation_request(
        network, objective="cost", min_approach_temperature=10.0
    )
    structure = fixed_network_structure(request, arrays.axis_maps)
    # The recovery unit is installed small (its area binds); the utility
    # units are installed far larger than they need.
    spec = replace(
        structure.spec,
        recovery_areas={0: recovery_area},
        utility_areas={e: 1.0e4 for e in range(len(structure.spec.utilities))},
        enhanced_recovery=enhancement or {},
        recovery_design_points=design_points or {},
    )
    factory = solver_factory or fixed_model.FixedStructureModel
    return factory(
        name="retrofit",
        solver="ipopt-pyomo",
        solver_arrays=arrays,
        spec=spec,
        minimisation_goal="retrofit",
        default_approach=10.0,
    )


@pytest.mark.synthesis
@pytest.mark.solver
@_needs_live_solver
def test_retrofit_area_values_match_the_cost_of_more_area() -> None:
    area = 2.0
    model = _retrofit_small_model(area)
    model.optimise(print_output=False)
    larger = _retrofit_small_model(1.01 * area)
    larger.optimise(print_output=False)

    assert model.mSuccess == 1 and larger.mSuccess == 1
    saved = model.utility_cost_value - larger.utility_cost_value
    assert saved > 0.0
    # $/y per m2 of the recovery unit's installed area, from its cap's dual.
    value = model.area_values[("recovery", 0)]
    assert value == pytest.approx(saved / (0.01 * area), rel=0.02)
    # The utility units are far from their caps: more area is worth nothing.
    assert all(
        v == pytest.approx(0.0, abs=1e-6)
        for (side, _index), v in model.area_values.items()
        if side == "utility"
    )


def test_an_enhanced_unit_works_as_one_with_its_area_times_the_factor() -> None:
    # Enhancement raises the unit's heat transfer coefficient by the
    # factor, so 2 m2 enhanced 1.5 times recovers what 3 m2 plain does.
    factory = scipy_fixed_structure_model()
    enhanced = _retrofit_small_model(2.0, factory, enhancement={0: 1.5})
    plain = _retrofit_small_model(3.0, factory)
    small = _retrofit_small_model(2.0, factory)
    for model in (enhanced, plain, small):
        model.optimise()
        assert model.mSuccess == 1

    def recovered(model):
        return model.recovery_results[0].periods[0].duty

    assert recovered(small) < recovered(plain)
    assert recovered(enhanced) == pytest.approx(recovered(plain), rel=1e-4)


def test_the_retrofit_goal_reports_how_far_its_rating_outruns_verification() -> None:
    # The model calibrates an installed unit at its design point and rates
    # other states with the cube-root mean; verification sizes with the exact
    # LMTD (or summed slice areas). Each installed unit reports the most extra
    # area verification needs over the model, at least 1: its period
    # required area times the cap's factor and mean over the duty.
    model = _retrofit_small_model(
        2.0,
        scipy_fixed_structure_model(),
        design_points={0: {0: (100.0, 20.0, 20.0, None)}},
    )
    model.optimise()
    assert model.mSuccess == 1

    period = model.recovery_results[0].periods[0]
    coefficient = 0.5  # h = 1 on both streams
    factor = fs_areas._design_factor((100.0, 20.0, 20.0, None), coefficient)
    expected = (
        period.required_area
        * factor
        * coefficient
        * fs_areas.cube_root_lmtd(*period.approach)
        / period.duty
    )
    assert expected > 1.0
    assert model.rating_allowances[("recovery", 0)] == pytest.approx(expected)
    # A unit with no design point is capped on the cube-root mean, a little
    # over the exact one, so verification allows it that ratio (at least 1).
    for index, result in enumerate(model.utility_results):
        state = result.periods[0]
        if not state.active or state.duty <= 0.0:
            continue
        theta_1, theta_2 = (max(float(t), 1e-6) for t in state.approach)
        ratio = fs_areas.cube_root_lmtd(
            theta_1, theta_2
        ) / hx.log_mean_temperature_difference(theta_1, theta_2)
        assert model.rating_allowances[("utility", index)] == pytest.approx(
            max(1.0, ratio)
        )


def test_a_retrofit_solve_reports_each_units_share_of_its_area_limit() -> None:
    # A fouled unit (factor 0.7) of 2 m2 is at its limit with 1.4 m2 of clean
    # area. The retrofit search compared what it needs with the bare 2 m2 and
    # offered it neither area nor an insert (review finding D-09).
    model = _retrofit_small_model(
        2.0, scipy_fixed_structure_model(), enhancement={0: 0.7}
    )
    model.optimise()
    assert model.mSuccess == 1

    assert model.recovery_results[0].limit_share == pytest.approx(1.0, abs=1e-3)
    # The heater and the cooler are installed far larger than they need.
    assert all(result.limit_share < 0.01 for result in model.utility_results)


def _sliced_payload() -> dict:
    """Two sliding cold utilities and two hot ones: the pinch design slices
    cooling water (285 to 315 K) at the streams it must reach."""
    payload = _small_payload()
    payload["streams"] = [
        _stream("H1", 10.0, 500.0, 300.0),
        _stream("H2", 20.0, 305.0, 298.0),
        _stream("C1", 5.0, 450.0, 650.0),
        _stream("C2", 4.0, 320.0, 420.0),
    ]
    payload["utilities"] = [
        _utility("HPS", "Hot", 700.0, 700.0, 80.0, 5.0),
        _utility("LPS", "Hot", 480.0, 479.0, 40.0, 5.0),
        _utility("CW", "Cold", 285.0, 315.0, 15.0, 1.0),
        _utility("AIR", "Cold", 350.0, 360.0, 5.0, 0.5),
    ]
    return payload


@_needs_live_solver
@pytest.mark.solver
@pytest.mark.parametrize("objective", ["cost", "rating"])
def test_a_sliced_network_keeps_its_utility_slices(objective):
    """A slice of cooling water can cool H2 (305 K in) though the whole
    utility, out at 315 K, cannot; the fixed-structure tools rebuild the
    network's slices from its exchanger ids, and report them under their
    parent utility as synthesis does."""
    problem = PinchProblem(_sliced_payload())
    network = problem.design.heat_exchanger_network(width=0, depth=0).selected_network
    assert any("@" in (e.exchanger_id or "") for e in network.exchangers)

    optimised = problem.design.optimise_duties(
        network, objective=objective
    ).selected_network

    utilities = {
        e.source_stream if e.kind is HeatExchangerKind.HOT_UTILITY else e.sink_stream
        for e in optimised.exchangers
        if e.kind is not HeatExchangerKind.RECOVERY
    }
    assert not any("@" in name for name in utilities)


@_needs_live_solver
@pytest.mark.solver
def test_the_fit_to_every_period_keeps_a_networks_utility_slices():
    """The fit pads stream ends from the network's own exchangers; a sliced
    heater or cooler keeps its slice there, so the fit can solve."""
    problem = PinchProblem(_sliced_payload())
    network = problem.design.heat_exchanger_network(width=0, depth=0).selected_network

    fitted = problem.design._fit_to_all_periods(network).selected_network

    assert fitted.exchangers


@_needs_live_solver
@pytest.mark.solver
def test_a_rating_off_its_design_point_is_verified_with_its_allowance():
    """Rating caps a unit's duty by its installed area, calibrated with
    Chen's LMTD at the design point; off that point the cap can carry duty
    exact sizing needs a little more area for. The rating is verified with
    the same allowance retrofit uses, not rejected, and records it."""
    from OpenPinch.domain.heat_exchanger_period_state import HeatExchangerPeriodState

    problem = PinchProblem(_small_payload())
    structure = HeatExchangerNetwork.from_structure(
        recovery=[("H1", "C1", 1)],
        heaters=["C1"],
        coolers=["H1"],
        hot_utility="HPS",
        cold_utility="CW",
    )
    design_point = HeatExchangerPeriodState(
        period_id="0",
        period_idx=0,
        duty=100.0,
        active=True,
        approach_temperatures=(40.0, 2.0),
    )
    installed = structure.model_copy(
        update={
            "exchangers": tuple(
                e.model_copy(update={"area": 4.0, "period_states": (design_point,)})
                if e.kind is HeatExchangerKind.RECOVERY
                else e.model_copy(update={"area": 1.0e3})
                for e in structure.exchangers
            )
        }
    )

    rated = problem.design.optimise_duties(installed, objective="rating")

    allowance = rated.selected_network.summary_metrics["rating_area_allowance"]
    assert 1.0 < allowance < 1.1


@_needs_live_solver
@pytest.mark.solver
def test_rating_reads_the_share_a_network_was_designed_with():
    """A network designed under a share of 0 (approach below 1 K) records
    the share, so a rating with no option still holds it to its own design
    approach, not to the configuration's quarter."""
    problem = PinchProblem(_small_payload())
    network = problem.design.heat_exchanger_network(
        width=0, depth=1, options={"HENS_MIN_EXCHANGER_APPROACH_SHARE": 0.0}
    ).selected_network
    assert network.source_metadata["min_exchanger_approach_share"] == 0.0

    rated = problem.design.optimise_duties(network, objective="rating")

    assert rated.selected_network.total_annual_cost == pytest.approx(
        network.total_annual_cost, rel=1e-2
    )


@_needs_live_solver
@pytest.mark.solver
def test_rating_a_networks_json_reads_the_share_it_was_designed_with():
    """The share survives the network's JSON (what run_command returns and a
    client sends back), so a rating of the JSON also holds the network to
    its own design approach, not to the configuration's quarter (OpenPinch
    PR 509 review)."""
    problem = PinchProblem(_small_payload())
    network = problem.design.heat_exchanger_network(
        width=0, depth=1, options={"HENS_MIN_EXCHANGER_APPROACH_SHARE": 0.0}
    ).selected_network

    rated = problem.design.optimise_duties(
        network.model_dump(mode="json"), objective="rating"
    )

    assert rated.selected_network.total_annual_cost == pytest.approx(
        network.total_annual_cost, rel=1e-2
    )


@_needs_live_solver
@pytest.mark.solver
def test_rating_a_fitted_networks_json_reads_a_multiplier_below_one():
    """A pinch design at multiplier 0.75, fitted to every period, closes
    its matches to 8.1 K. Its JSON keeps the multiplier, so a rating of the
    JSON holds 7.5 K and rates it; read as multiplier 1, 10 K, the rating
    was infeasible."""
    from tests.analysis.heat_exchanger_networks.test_hen_period_handling import (
        _two_period_problem,
    )

    problem = _two_period_problem()
    network = problem.design.heat_exchanger_network(
        width=0, depth=0, dt_cont_multipliers=[0.75]
    ).selected_network
    assert min(_recovery_approaches(network)) < 10.0

    rated = problem.design.optimise_duties(
        network.model_dump(mode="json"), objective="rating"
    )

    assert rated.selected_network.total_annual_cost == pytest.approx(
        network.total_annual_cost, rel=1e-6
    )


@_needs_live_solver
@pytest.mark.solver
def test_rating_the_default_designs_own_network_keeps_its_design_approach():
    """Evolution closes this network's approach below 1 K; rating it at its
    own areas holds the approach it was designed to, not 1 K, so it rates.

    The share is set to 0 so that evolution may close to the 0.1 K floor:
    at the default quarter it stops at 2.5 K, above the 1 K this test is
    about."""
    problem = PinchProblem(_small_payload())
    network = problem.design.heat_exchanger_network(
        width=0, depth=1, options={"HENS_MIN_EXCHANGER_APPROACH_SHARE": 0.0}
    ).selected_network
    assert min(_recovery_approaches(network)) < 1.0

    # The rating reads the share from the configuration, as the design did,
    # so it is given the same option.
    rated = problem.design.optimise_duties(
        network,
        objective="rating",
        options={"HENS_MIN_EXCHANGER_APPROACH_SHARE": 0.0},
    )

    assert rated.selected_network.total_annual_cost == pytest.approx(
        network.total_annual_cost, rel=1e-2
    )
