"""TESPy integration contracts at the current scalar HPR optimizer boundary."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

import OpenPinch.analysis.heat_pumps.service as hp_service
import OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression as cascade
from OpenPinch.analysis.heat_pumps.common.bundles import (
    HPRBackendResult,
    HPRThermoArtifacts,
)
from OpenPinch.analysis.heat_pumps.common.layout import HPRoptVectorLayout
from OpenPinch.analysis.heat_pumps.performance_maps.targeting import (
    HprTargetEvaluatorCoordinator,
    preflight_tespy_hpr_targeting,
)
from OpenPinch.analysis.heat_pumps.performance_maps.targeting_models import (
    HprTargetEvaluatorError,
)
from OpenPinch.domain.stream_collection import StreamCollection
from tests.analysis.heat_pumps.helpers import _patch_output_model_validate
from tests.analysis.heat_pumps.hpr_targeting_fakes import FakeHprTargetEvaluator
from tests.analysis.heat_pumps.test_hpr_targeting_preflight import _target_args


def _patch_placement(monkeypatch, handler):
    """Make the registry's placement lookup return ``handler`` for any cycle."""
    monkeypatch.setattr(hp_service, "_placement_handler", lambda _hpr_type: handler)


def _candidate(args) -> np.ndarray:
    _starts, bounds = cascade._get_cascade_hp_opt_setup(None, args)
    point = np.array([(lower + upper) / 2.0 for lower, upper in bounds])
    point[-1] = 0.0
    return point


def _subcool_index(args) -> int:
    n_heat, n_cool = cascade._cascade_process_control_counts(
        n_cond=int(args.n_cond),
        n_evap=int(args.n_evap),
        is_heat_pumping=getattr(args, "is_heat_pumping", True),
    )
    layout = HPRoptVectorLayout(
        n_cond=int(args.n_cond),
        n_evap=int(args.n_evap),
        n_subcool=int(args.n_cond),
        n_heat_split=n_heat,
        n_cool_split=n_cool,
        n_ihx=int(args.n_cond) + int(args.n_evap) - 1,
    )
    return layout.subcool_slice.start


def _prepared_args(**overrides):
    args = _target_args(
        initialise_simulated_cycle=False,
        max_multi_start=1,
        **overrides,
    )
    return args, preflight_tespy_hpr_targeting(args)


def _coordinator(fake: FakeHprTargetEvaluator) -> HprTargetEvaluatorCoordinator:
    coordinator = HprTargetEvaluatorCoordinator(fake)
    coordinator.open()
    return coordinator


def test_tespy_objective_uses_evaluator_power_cop_profiles_and_accounting(
    monkeypatch,
) -> None:
    args, prepared = _prepared_args(dt_hp_ihx=3.0)
    fake = FakeHprTargetEvaluator(cop=5.0)
    coordinator = _coordinator(fake)
    monkeypatch.setattr(
        cascade,
        "CascadeVapourCompressionCycle",
        lambda: pytest.fail("CoolProp target cycle must not be constructed"),
    )

    result = cascade._compute_tespy_cascade_hp_system_obj(
        _candidate(args),
        args,
        coordinator=coordinator,
        prepared=prepared,
    )
    coordinator.close()

    request = fake.requests[0]
    assert result.success is True
    assert result.simulation_backend == "tespy"
    assert result.model is None
    assert result.w_net == pytest.approx(request.useful_duty / 5.0)
    assert result.cop_h == pytest.approx(5.0)
    assert result.Q_heat.tolist() == pytest.approx([request.useful_duty])
    assert result.Q_cool.tolist() == pytest.approx([request.useful_duty - result.w_net])
    assert result.hpr_hot_streams.sum_stream_attribute("heat_flow") == pytest.approx(
        result.Q_heat[0]
    )
    assert result.hpr_cold_streams.sum_stream_attribute("heat_flow") == pytest.approx(
        result.Q_cool[0]
    )
    assert result.hpr_total_annualized_cost is not None
    assert result.obj == pytest.approx(
        result.hpr_total_annualized_cost.to("$/y").value + result.feasibility_penalty
    )
    record = result.target_simulation_record
    assert record is not None
    assert record.simulation_backend == "tespy"
    assert record.model_id == request.model_id
    assert record.refrigerant_spec == request.working_fluid.source_spec
    assert record.nominal_useful_duty == pytest.approx(request.useful_duty)
    assert record.engine_version == "fake-1.0"
    assert request.internal_hx_approach_temperature == 3.0
    assert record.internal_hx_approach_temperature == 3.0


def test_a_tespy_candidate_is_held_to_the_practical_cycle_limits() -> None:
    # Review finding 20: the guide's TESPy target was accepted at 0.0063 bar
    # water suction against the 0.5 bar limit, with no penalty. A TESPy
    # candidate is held to the limits a CoolProp stage is: here a pressure
    # ratio over 1.01.
    args, prepared = _prepared_args(max_pressure_ratio=1.01)
    coordinator = _coordinator(FakeHprTargetEvaluator())

    result = cascade._compute_tespy_cascade_hp_system_obj(
        _candidate(args),
        args,
        coordinator=coordinator,
        prepared=prepared,
    )
    coordinator.close()

    assert result.feasibility_penalty > 0.0


def test_a_tespy_candidate_with_no_duty_is_the_machine_off_in_the_search() -> None:
    # Review finding 20: on process_mvr TESPy returned a heat pump at 38,799
    # against 16,600 $/y with none, as a candidate with no duty failed
    # outright and the search never ranked the machine off. In the search it
    # is the machine off at the no-heat-pump cost, as a CoolProp one is.
    from OpenPinch.contracts.hpr import HPREvaluationMode

    args, prepared = _prepared_args()
    point = _candidate(args)
    point[3] = 0.0  # the 1x1 heat pump's heat split: no duty
    coordinator = _coordinator(FakeHprTargetEvaluator())

    result = cascade._compute_tespy_cascade_hp_system_obj(
        point,
        args,
        coordinator=coordinator,
        prepared=prepared,
        artifact_mode=HPREvaluationMode.SEARCH,
    )
    coordinator.close()

    assert result.success


def test_a_tespy_candidate_with_no_duty_is_no_heat_pump_as_a_target() -> None:
    # Ranked best, the machine off is no target: the search's candidates
    # stop there, as a CoolProp candidate with no duty does.
    from OpenPinch.analysis.heat_pumps.common.bundles import ZERO_USEFUL_DUTY_REASON

    args, prepared = _prepared_args()
    point = _candidate(args)
    point[3] = 0.0  # the 1x1 heat pump's heat split: no duty
    coordinator = _coordinator(FakeHprTargetEvaluator())

    result = cascade._compute_tespy_cascade_hp_system_obj(
        point,
        args,
        coordinator=coordinator,
        prepared=prepared,
    )
    coordinator.close()

    assert result.failure_reason == ZERO_USEFUL_DUTY_REASON


@pytest.mark.parametrize("is_heat_pumping", [True, False])
def test_tespy_request_uses_current_mode_and_allocated_primary_duty(
    is_heat_pumping: bool,
) -> None:
    args, prepared = _prepared_args(is_heat_pumping=is_heat_pumping)
    fake = FakeHprTargetEvaluator()
    coordinator = _coordinator(fake)

    result = cascade._compute_tespy_cascade_hp_system_obj(
        _candidate(args),
        args,
        coordinator=coordinator,
        prepared=prepared,
    )
    coordinator.close()

    request = fake.requests[0]
    assert result.success is True
    assert request.mode == ("heat_pump" if is_heat_pumping else "refrigeration")
    expected = result.Q_heat[0] if is_heat_pumping else result.Q_cool[0]
    assert request.useful_duty == pytest.approx(expected)
    assert result.cop_h == pytest.approx(4.0)


def test_optimizer_owns_one_open_cache_and_close_for_complete_call(
    monkeypatch,
) -> None:
    args, prepared = _prepared_args()
    fake = FakeHprTargetEvaluator()
    observed_states: list[str] = []

    def solve(*, f_obj: Callable, x0_ls, bnds, args):
        observed_states.append(fake.state)
        point = _candidate(args)
        first = f_obj(point, args)
        second = f_obj(point.copy(), args)
        assert first.obj == second.obj
        return first

    monkeypatch.setattr(cascade, "get_hpr_target_evaluator", lambda _prepared: fake)
    monkeypatch.setattr(cascade, "solve_hpr_placement", solve)

    result = cascade.optimise_cascade_heat_pump_placement(
        args,
        prepared_tespy=prepared,
    )

    assert result.simulation_backend == "tespy"
    assert observed_states == ["ready"]
    assert fake.open_calls == fake.close_calls == 1
    assert fake.evaluate_calls == 1
    assert fake.state == "closed"


@pytest.mark.parametrize(
    ("refrigerants", "sort", "ceiling"),
    [
        # The sort simulates water, so R134a's ceiling must not apply.
        (["R134a", "water"], True, 200.0),
        (["R134a", "water"], False, 101.06 - 2.0),
    ],
)
def test_tespy_condensing_cap_uses_the_simulated_refrigerant(
    monkeypatch,
    refrigerants: list[str],
    sort: bool,
    ceiling: float,
) -> None:
    args, prepared = _prepared_args(
        refrigerant_ls=refrigerants,
        do_refrigerant_sort=sort,
        T_cold=np.array([200.0, 180.0, 55.0]),
    )
    fake = FakeHprTargetEvaluator()

    def solve(*, f_obj: Callable, x0_ls, bnds, args):
        point = _candidate(args)
        point[0] = 0.0
        return f_obj(point, args)

    monkeypatch.setattr(cascade, "get_hpr_target_evaluator", lambda _prepared: fake)
    monkeypatch.setattr(cascade, "solve_hpr_placement", solve)

    cascade.optimise_cascade_heat_pump_placement(args, prepared_tespy=prepared)

    assert fake.requests[0].condensing_temperature == pytest.approx(ceiling, abs=0.1)


@pytest.mark.parametrize(
    ("initialise", "expected_seed"),
    [(True, "carnot-seed"), (False, None)],
)
def test_tespy_search_honours_the_carnot_seed_option(
    monkeypatch,
    initialise: bool,
    expected_seed: str | None,
) -> None:
    args = _target_args(initialise_simulated_cycle=initialise, max_multi_start=1)
    prepared = preflight_tespy_hpr_targeting(args)
    fake = FakeHprTargetEvaluator()
    seeds: list[str | None] = []

    def setup(init_res, _args):
        seeds.append(init_res)
        return None, []

    monkeypatch.setattr(
        cascade,
        "optimise_cascade_carnot_heat_pump_placement",
        lambda _args: "carnot-seed",
    )
    monkeypatch.setattr(cascade, "_get_cascade_hp_opt_setup", setup)
    monkeypatch.setattr(cascade, "get_hpr_target_evaluator", lambda _prepared: fake)
    monkeypatch.setattr(
        cascade, "solve_hpr_placement", lambda *, f_obj, x0_ls, bnds, args: "solved"
    )

    result = cascade.optimise_cascade_heat_pump_placement(args, prepared_tespy=prepared)

    assert result == "solved"
    assert seeds == [expected_seed]


def test_tespy_objective_values_determine_candidate_ranking_and_final_target(
    monkeypatch,
) -> None:
    args, prepared = _prepared_args()
    fake = FakeHprTargetEvaluator(
        cop=lambda request: 8.0 if request.subcooling > 0.0 else 2.0
    )

    def solve(*, f_obj: Callable, x0_ls, bnds, args):
        subcool = _subcool_index(args)
        low_cop = _candidate(args)
        low_cop[subcool] = 0.0
        high_cop = low_cop.copy()
        high_cop[subcool] = 0.5
        results = [f_obj(point, args) for point in (low_cop, high_cop)]
        assert results[1].w_net < results[0].w_net
        assert results[1].obj < results[0].obj
        return min(results, key=lambda result: result.obj)

    monkeypatch.setattr(cascade, "get_hpr_target_evaluator", lambda _prepared: fake)
    monkeypatch.setattr(cascade, "solve_hpr_placement", solve)
    monkeypatch.setattr(
        cascade,
        "CascadeVapourCompressionCycle",
        lambda: pytest.fail("CoolProp target cycle must not be constructed"),
    )

    result = cascade.optimise_cascade_heat_pump_placement(
        args,
        prepared_tespy=prepared,
    )

    assert result.cop_h == pytest.approx(8.0)
    assert result.w_net == pytest.approx(fake.requests[-1].useful_duty / 8.0)
    assert fake.evaluate_calls == 2
    assert fake.close_calls == 1


@pytest.mark.parametrize(
    ("behavior", "expected_exception"),
    [
        ("local_failure", ValueError),
        ("fatal_failure", HprTargetEvaluatorError),
    ],
)
def test_all_local_failure_or_fatal_session_closes_once(
    monkeypatch,
    behavior: str,
    expected_exception: type[Exception],
) -> None:
    args, prepared = _prepared_args()
    fake = FakeHprTargetEvaluator((behavior,))

    def solve(*, f_obj: Callable, x0_ls, bnds, args):
        result = f_obj(_candidate(args), args)
        if not result.success:
            raise ValueError("all candidates failed")
        return result

    monkeypatch.setattr(cascade, "get_hpr_target_evaluator", lambda _prepared: fake)
    monkeypatch.setattr(cascade, "solve_hpr_placement", solve)

    with pytest.raises(expected_exception):
        cascade.optimise_cascade_heat_pump_placement(
            args,
            prepared_tespy=prepared,
        )

    assert fake.close_calls == 1
    assert fake.state == "closed"


def test_optimizer_error_still_closes_and_cleanup_error_is_not_hidden(
    monkeypatch,
) -> None:
    args, prepared = _prepared_args()
    fake = FakeHprTargetEvaluator(cleanup_failure=True)
    monkeypatch.setattr(cascade, "get_hpr_target_evaluator", lambda _prepared: fake)
    monkeypatch.setattr(
        cascade,
        "solve_hpr_placement",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("optimizer failed")),
    )

    with pytest.raises(HprTargetEvaluatorError) as captured:
        cascade.optimise_cascade_heat_pump_placement(
            args,
            prepared_tespy=prepared,
        )

    assert captured.value.code == "cleanup_failure"
    assert fake.close_calls == 1


def test_service_preflights_once_and_passes_prepared_value_to_optimizer(
    monkeypatch,
) -> None:
    args, prepared = _prepared_args()
    calls: list[object] = []
    result = HPRBackendResult(
        obj=1.0,
        utility_tot=1.0,
        w_net=1.0,
        Q_ext_heat=0.0,
        Q_ext_cold=0.0,
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
        simulation_backend="tespy",
        artifacts=HPRThermoArtifacts(hpr_streams=StreamCollection()),
        amb_streams=StreamCollection(),
        success=True,
    )
    monkeypatch.setattr(hp_service, "construct_HPRTargetInputs", lambda **_kw: args)
    monkeypatch.setattr(
        hp_service,
        "preflight_tespy_hpr_targeting",
        lambda received: calls.append(received) or prepared,
    )
    _patch_placement(
        monkeypatch,
        lambda received, *, prepared_tespy: (
            calls.append((received, prepared_tespy)) or result
        ),
    )
    _patch_output_model_validate(monkeypatch)

    output = hp_service._get_hpr_targets(
        Q_hpr_target=10.0,
        T_vals=np.array([100.0, 50.0]),
        H_hot=np.array([0.0, -10.0]),
        H_cold=np.array([10.0, 0.0]),
        config=object(),
        is_heat_pumping=True,
        simulation_backend="tespy",
    )

    assert output["simulation_backend"] == "tespy"
    assert calls == [args, (args, prepared)]


def test_tespy_objective_divides_the_compressor_power_by_the_motor_efficiency() -> None:
    args, prepared = _prepared_args(eta_motor=0.8)
    fake = FakeHprTargetEvaluator(cop=5.0)
    coordinator = _coordinator(fake)

    result = cascade._compute_tespy_cascade_hp_system_obj(
        _candidate(args),
        args,
        coordinator=coordinator,
        prepared=prepared,
    )
    coordinator.close()

    request = fake.requests[0]
    assert result.success is True
    assert result.w_net == pytest.approx(request.useful_duty / 5.0 / 0.8)
    assert result.cop_h == pytest.approx(5.0 * 0.8)
    assert result.Q_heat.tolist() == pytest.approx([request.useful_duty])


def test_the_tespy_search_varies_the_internal_heat_exchanger() -> None:
    args, _ = _prepared_args()

    _, bounds = cascade._get_cascade_hp_opt_setup(None, args)

    assert bounds[-1] == (0.0, 1.0)


def test_a_tespy_request_caps_the_internal_heat_exchanger_at_its_approach() -> None:
    args, prepared = _prepared_args(dt_hp_ihx=5.0)
    fake = FakeHprTargetEvaluator()
    coordinator = _coordinator(fake)
    point = _candidate(args)
    point[-1] = 1.0

    cascade._compute_tespy_cascade_hp_system_obj(
        point, args, coordinator=coordinator, prepared=prepared
    )
    coordinator.close()

    request = fake.requests[0]
    assert request.internal_hx_gas_temperature_change == pytest.approx(
        request.condensing_temperature
        - request.subcooling
        - request.evaporating_temperature
        - request.superheat
        - 5.0
    )


def test_a_tespy_target_reports_its_effective_topology(monkeypatch) -> None:
    import CoolProp.CoolProp as CP

    args, prepared = _prepared_args()
    fake = FakeHprTargetEvaluator(cop=5.0)
    coordinator = _coordinator(fake)

    result = cascade._compute_tespy_cascade_hp_system_obj(
        _candidate(args),
        args,
        coordinator=coordinator,
        prepared=prepared,
    )
    coordinator.close()

    request = fake.requests[0]
    topology = result.effective_topology
    assert topology is not None
    assert topology.configured_stages == 1
    (stage,) = topology.active_stages
    assert stage.role == "vapour_compression"
    assert stage.fluid == request.working_fluid.source_spec
    assert stage.evaporating_temperature == request.evaporating_temperature
    assert stage.condensing_temperature == request.condensing_temperature
    fluid = request.working_fluid.source_spec
    assert stage.pressure_ratio == pytest.approx(
        CP.PropsSI("P", "T", request.condensing_temperature + 273.15, "Q", 0, fluid)
        / CP.PropsSI("P", "T", request.evaporating_temperature + 273.15, "Q", 1, fluid)
    )
    assert stage.work == pytest.approx(result.w_net)
    assert stage.process_heat == pytest.approx(result.Q_heat[0])
    assert stage.process_cooling == pytest.approx(result.Q_cool[0])
    assert "1 of 1 stages used" in topology.label
