"""Multi-period heat pump and refrigeration optimisation tests."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import OpenPinch.analysis.heat_pumps._multiperiod.aggregation as hp_aggregation
import OpenPinch.analysis.heat_pumps._multiperiod.execution as hp_execution
import OpenPinch.analysis.heat_pumps._multiperiod.preparation as hp_preparation
import OpenPinch.analysis.heat_pumps._multiperiod.setup as hp_setup
import OpenPinch.analysis.heat_pumps.service as hp
import OpenPinch.application.targeting as svc
from OpenPinch.analysis.heat_pumps._multiperiod.state import (
    _PreparedHPRPeriodCase,
)
from OpenPinch.analysis.heat_pumps.common.bundles import (
    INFEASIBLE_HEAT_PUMP_REASON,
    ZERO_USEFUL_DUTY_REASON,
    HeatPumpTargetInputs,
    HeatPumpTargetOutputs,
    HPRBackendResult,
    HPRPeriodCase,
    HPRThermoArtifacts,
    MultiPeriodHPRTargetInputs,
)
from OpenPinch.analysis.heat_pumps.optimisation_adapter import translate_hpr_output
from OpenPinch.application.problem import PinchProblem
from OpenPinch.contracts.hpr import (
    HPREvaluationMode,
    HPRFailureCategory,
    HPRSearchBudget,
    HPRTargetingError,
)
from OpenPinch.domain.configuration import Configuration
from OpenPinch.domain.enums import (
    HeatPumpAndRefrigerationCycle,
    ProblemTableLabel,
    TargetType,
)
from OpenPinch.domain.problem_table import ProblemTable
from OpenPinch.domain.stream_collection import StreamCollection
from OpenPinch.domain.targets import DirectHeatPumpTarget
from OpenPinch.domain.value import Value
from OpenPinch.domain.zone import Zone
from OpenPinch.optimisation.models import OptimisationCandidate
from OpenPinch.resources import read_sample_case

from .helpers import _base_args


def _input_args(**overrides) -> HeatPumpTargetInputs:
    data = vars(_base_args(**overrides)).copy()
    data.setdefault("n_mvr", 1)
    data.setdefault("eta_mvr_comp", 0.7)
    data.setdefault("eta_mvr_motor", 0.95)
    data.setdefault("mvr_fluid_ls", [])
    return HeatPumpTargetInputs.model_validate(data)


def _backend_result(*, obj: float, utility_tot: float, period_idx: int):
    return HPRBackendResult(
        obj=obj,
        utility_tot=utility_tot,
        w_net=utility_tot / 10.0,
        Q_ext_heat=1.0 + period_idx,
        Q_ext_cold=2.0 + period_idx,
        hpr_operating_cost=Value(100.0 + 10.0 * period_idx, "$/y"),
        hpr_capital_cost=Value(1000.0 + 100.0 * period_idx, "$"),
        hpr_annualized_capital_cost=Value(200.0 + 20.0 * period_idx, "$/y"),
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
        cop_h=3.0 + period_idx,
        amb_streams=StreamCollection(),
        artifacts=HPRThermoArtifacts(hpr_streams=StreamCollection()),
    )


def _hpr_output(**updates) -> HeatPumpTargetOutputs:
    payload = {
        "utility_tot": 1.0,
        "w_net": 1.0,
        "Q_ext": 0.0,
        "Q_amb_hot": 0.0,
        "Q_amb_cold": 0.0,
        "cop_h": 3.0,
        "eta_he": 0.0,
        "obj": 0.0,
        "success": True,
        "hpr_hot_streams": StreamCollection(),
        "hpr_cold_streams": StreamCollection(),
        "amb_streams": StreamCollection(),
    }
    payload.update(updates)
    return HeatPumpTargetOutputs.model_validate(payload)


def _pt(T, H_cold, H_hot):
    return ProblemTable(
        {
            ProblemTableLabel.T: T,
            ProblemTableLabel.H_NET: np.asarray(H_cold) + np.asarray(H_hot),
            ProblemTableLabel.H_NET_COLD: H_cold,
            ProblemTableLabel.H_NET_HOT: H_hot,
            ProblemTableLabel.H_NET_A: np.asarray(H_cold) + np.asarray(H_hot),
        }
    )


def _base_target(pt):
    return SimpleNamespace(
        pt=pt,
        config=Configuration(),
        hot_utilities=StreamCollection(),
        cold_utilities=StreamCollection(),
        hot_utility_target=0.0,
        cold_utility_target=0.0,
        heat_recovery_target=0.0,
        heat_recovery_limit=100.0,
    )


def _residual_summary():
    return {
        "hot_utilities": StreamCollection(),
        "cold_utilities": StreamCollection(),
        "hot_utility_target": 0.0,
        "cold_utility_target": 0.0,
        "cooling_need": 0.0,
        "heat_recovery_target": 0.0,
        "heat_recovery_limit": 100.0,
        "degree_of_int": 0.0,
        "utility_cost": 0.0,
        "hot_pinch": None,
        "cold_pinch": None,
    }


def test_solve_hpr_multiperiod_placement_scores_weighted_shared_vector(
    monkeypatch,
):
    monkeypatch.setattr(
        hp_execution,
        "run_hpr_candidate_search",
        lambda **_kwargs: (
            OptimisationCandidate(objective=427.5, point=(3.0,)),
            OptimisationCandidate(objective=627.5, point=(1.0,)),
        ),
    )
    cases = [
        HPRPeriodCase(
            period_id="p0",
            period_idx=0,
            weight=1.0,
            args=_input_args(period_idx=0),
        ),
        HPRPeriodCase(
            period_id="p1",
            period_idx=1,
            weight=3.0,
            args=_input_args(period_idx=1),
        ),
    ]
    mp_args = MultiPeriodHPRTargetInputs(
        period_cases=cases,
        selected_period_id="p0",
        selected_period_idx=0,
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        max_multi_start=2,
        bb_minimiser="rbf_surrogate",
    )

    def objective(x, args, debug=False):
        target = 1.0 if args.period_idx == 0 else 3.0
        obj = float((x[0] - target) ** 2)
        result = _backend_result(
            obj=obj,
            utility_tot=float(x[0] + 10.0 * args.period_idx),
            period_idx=args.period_idx,
        )
        return result.with_updates(
            hpr_operating_cost=Value(
                float(result.hpr_operating_cost.value) + 100.0 * obj,
                "$/y",
            )
        )

    result = hp_execution.solve_hpr_multiperiod_placement(
        f_obj=objective,
        x0_ls=None,
        bnds=[(0.0, 4.0)],
        args=mp_args,
    )

    assert result.obj == pytest.approx(427.5)
    assert result.utility_tot == pytest.approx(3.0)
    np.testing.assert_allclose(result.design_vector, np.array([3.0]))
    assert result.period_ids == ["p0", "p1"]
    assert result.period_weights == [1.0, 3.0]
    assert set(result.period_outputs) == {"p0", "p1"}
    assert result.weighted_output.utility_tot == pytest.approx(10.5)
    assert result.weighted_output.hpr_operating_cost.value == pytest.approx(207.5)
    assert result.weighted_output.hpr_capital_cost.value == pytest.approx(1100.0)
    assert result.weighted_output.hpr_total_annualized_cost.value == pytest.approx(
        427.5
    )


def test_shared_hpr_candidate_score_uses_weighted_operation_and_peak_capital(
    monkeypatch,
):
    monkeypatch.setattr(
        hp_execution,
        "run_hpr_candidate_search",
        lambda **_kwargs: (
            OptimisationCandidate(objective=385.0, point=(2.0,)),
            OptimisationCandidate(objective=750.0, point=(1.0,)),
        ),
    )
    cases = [
        HPRPeriodCase(
            period_id="p0",
            period_idx=0,
            weight=1.0,
            args=_input_args(period_idx=0),
        ),
        HPRPeriodCase(
            period_id="p1",
            period_idx=1,
            weight=3.0,
            args=_input_args(period_idx=1),
        ),
    ]
    mp_args = MultiPeriodHPRTargetInputs(
        period_cases=cases,
        selected_period_id="p0",
        selected_period_idx=0,
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        max_multi_start=2,
        bb_minimiser="rbf_surrogate",
    )

    def objective(x, args, debug=False):
        candidate = int(x[0])
        period_idx = int(args.period_idx)
        operating = {
            (1, 0): 100.0,
            (1, 1): 300.0,
            (2, 0): 400.0,
            (2, 1): 100.0,
        }[candidate, period_idx]
        annualized_capital = {
            (1, 0): 500.0,
            (1, 1): 50.0,
            (2, 0): 100.0,
            (2, 1): 200.0,
        }[candidate, period_idx]
        penalty = 40.0 if candidate == 2 and period_idx == 0 else 0.0
        return _backend_result(
            obj=1.0 if candidate == 1 else 100.0,
            utility_tot=float(candidate),
            period_idx=period_idx,
        ).with_updates(
            hpr_operating_cost=Value(operating, "$/y"),
            hpr_annualized_capital_cost=Value(annualized_capital, "$/y"),
            feasibility_penalty=penalty,
        )

    result = hp_execution.solve_hpr_multiperiod_placement(
        f_obj=objective,
        x0_ls=None,
        bnds=[(0.0, 3.0)],
        args=mp_args,
    )

    np.testing.assert_allclose(result.design_vector, np.array([2.0]))
    assert result.obj == pytest.approx(385.0)
    assert result.weighted_output.hpr_operating_cost.value == pytest.approx(175.0)
    assert result.weighted_output.feasibility_penalty == pytest.approx(10.0)
    assert result.weighted_output.hpr_annualized_capital_cost.value == pytest.approx(
        200.0
    )
    assert result.weighted_output.hpr_total_annualized_cost.value == pytest.approx(
        375.0
    )


def test_shared_hpr_candidate_score_falls_back_when_cost_breakdown_absent():
    cases = [
        HPRPeriodCase(
            period_id="p0",
            period_idx=0,
            weight=1.0,
            args=_input_args(period_idx=0),
        ),
        HPRPeriodCase(
            period_id="p1",
            period_idx=1,
            weight=3.0,
            args=_input_args(period_idx=1),
        ),
    ]
    mp_args = MultiPeriodHPRTargetInputs(
        period_cases=cases,
        selected_period_id="p0",
        selected_period_idx=0,
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        max_multi_start=1,
        bb_minimiser="rbf_surrogate",
    )

    def objective(x, args, debug=False):
        return HPRBackendResult(
            obj=10.0 + 10.0 * args.period_idx,
            utility_tot=1.0,
            w_net=1.0,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
        )

    result = hp_aggregation.evaluate_multiperiod_candidate(
        np.array([1.0]),
        mp_args,
        period_objective=objective,
    )

    assert result.obj == pytest.approx(17.5)


def test_solve_hpr_multiperiod_placement_fails_when_any_period_fails(monkeypatch):
    monkeypatch.setattr(
        hp_execution,
        "run_hpr_candidate_search",
        lambda **_kwargs: (OptimisationCandidate(objective=1e30, point=(1.0,)),),
    )
    cases = [
        HPRPeriodCase(
            period_id="p0",
            period_idx=0,
            weight=1.0,
            args=_input_args(period_idx=0),
        ),
        HPRPeriodCase(
            period_id="p1",
            period_idx=1,
            weight=1.0,
            args=_input_args(period_idx=1),
        ),
    ]
    mp_args = MultiPeriodHPRTargetInputs(
        period_cases=cases,
        selected_period_id="p0",
        selected_period_idx=0,
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        max_multi_start=1,
        bb_minimiser="rbf_surrogate",
    )

    def objective(x, args, debug=False):
        if args.period_idx == 1:
            return HPRBackendResult.failure(reason="period solve failed")
        return _backend_result(obj=0.0, utility_tot=1.0, period_idx=args.period_idx)

    with pytest.raises(ValueError, match="failed to return an optimal result"):
        hp_execution.solve_hpr_multiperiod_placement(
            f_obj=objective,
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=mp_args,
        )


def test_build_multiperiod_cases_aligns_period_temperature_grids(monkeypatch):
    zone = Zone(
        config=Configuration(
            options={
                "PROBLEM_PERIOD_IDS": ["p0", "p1"],
                "PROBLEM_PERIOD_WEIGHTS": [1.0, 3.0],
            }
        )
    )
    base_by_period = {
        "p0": _base_target(_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0])),
        "p1": _base_target(
            _pt([140.0, 90.0, 60.0], [130.0, 40.0, 0.0], [0.0, -20.0, -80.0])
        ),
    }
    monkeypatch.setattr(
        hp_preparation,
        "_compute_hpr_base_target_for_period",
        lambda *, zone, period_args, is_direct: base_by_period[
            period_args["period_id"]
        ],
    )

    cases = hp_preparation.build_multiperiod_hpr_cases(
        zone=zone,
        is_heat_pumping=True,
        is_direct=True,
    )

    assert [case.period_id for case in cases] == ["p0", "p1"]
    assert [case.weight for case in cases] == [1.0, 3.0]
    np.testing.assert_allclose(
        cases[0].optimizer_pt[ProblemTableLabel.T],
        cases[1].optimizer_pt[ProblemTableLabel.T],
    )
    np.testing.assert_allclose(
        cases[0].optimizer_pt[ProblemTableLabel.T],
        np.array([140.0, 120.0, 90.0, 60.0]),
    )


def test_indirect_period_base_target_does_not_replace_zone_direct_profiles(
    monkeypatch,
):
    zone = Zone(name="Site", config=Configuration())
    total_process = SimpleNamespace(type=TargetType.SA.value)
    expected_target = SimpleNamespace(type=TargetType.II.value)

    monkeypatch.setattr(
        hp_preparation,
        "_refresh_direct_targets_for_subtree",
        lambda target_zone, period_args: None,
    )
    monkeypatch.setattr(
        hp_preparation,
        "compute_subzone_aggregate_target",
        lambda target_zone, period_args: total_process,
    )
    monkeypatch.setattr(
        hp_preparation,
        "compute_indirect_integration_targets",
        lambda target_zone, period_args: expected_target,
    )
    monkeypatch.setattr(
        zone,
        "import_hot_and_cold_streams_from_sub_zones",
        lambda **_kwargs: pytest.fail(
            "multi-period preparation must not overwrite direct profiles"
        ),
    )

    result = hp_preparation._compute_hpr_base_target_for_period(
        zone=zone,
        period_args={"period_id": "0", "period_idx": 0},
        is_direct=False,
    )

    assert result is expected_target


@pytest.mark.parametrize(
    "cycle",
    [
        HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        HeatPumpAndRefrigerationCycle.ParallelCarnot.value,
        HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
        HeatPumpAndRefrigerationCycle.ParallelVapourComp.value,
        HeatPumpAndRefrigerationCycle.VapourCompMVR.value,
    ],
)
def test_supported_hpr_cycles_prepare_shared_target_inputs(
    monkeypatch,
    cycle,
):
    cases = [
        _PreparedHPRPeriodCase(
            period_id="p0",
            period_idx=0,
            weight=1.0,
            solver_case=HPRPeriodCase(
                period_id="p0",
                period_idx=0,
                weight=1.0,
                args=_input_args(
                    hpr_type=cycle,
                    initialise_simulated_cycle=False,
                    n_cond=2,
                    n_evap=2,
                ),
            ),
            base_target=_base_target(_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0])),
            optimizer_pt=_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0]),
        ),
        _PreparedHPRPeriodCase(
            period_id="p1",
            period_idx=1,
            weight=1.0,
            solver_case=HPRPeriodCase(
                period_id="p1",
                period_idx=1,
                weight=1.0,
                args=_input_args(
                    hpr_type=cycle,
                    initialise_simulated_cycle=False,
                    n_cond=2,
                    n_evap=2,
                    period_idx=1,
                ),
            ),
            base_target=_base_target(_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0])),
            optimizer_pt=_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0]),
        ),
    ]
    captured = {}
    monkeypatch.setattr(
        hp_setup,
        "preflight_coolprop_hpr_targeting",
        lambda **_kwargs: None,
    )

    def fake_solve(
        *, f_obj, x0_ls, bnds, args, idle_point=None, period_starts=None, designer=None
    ):
        captured["period_ids"] = [case.period_id for case in args.period_cases]
        captured["hpr_type"] = args.hpr_type
        captured["has_bounds"] = bool(bnds)
        captured["has_initial_candidate"] = x0_ls is not None
        return _backend_result(obj=1.0, utility_tot=2.0, period_idx=0)

    # Every cycle is designed and operated (Carnot since row 10.5; it searched
    # the shared vector), Carnot level by level (``designer``).
    monkeypatch.setattr(hp_execution, "solve_hpr_multiperiod_placement", fake_solve)
    monkeypatch.setattr(hp_execution, "solve_design_and_operate", fake_solve)

    result = hp_execution.get_multiperiod_hpr_targets(
        period_cases=cases,
        selected_period_id="p0",
        selected_period_idx=0,
    )

    assert result.success is True
    assert result.utility_tot == pytest.approx(2.0)
    assert captured["period_ids"] == ["p0", "p1"]
    assert captured["hpr_type"] == cycle
    assert captured["has_bounds"] is True
    if cycle in {
        HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        HeatPumpAndRefrigerationCycle.ParallelCarnot.value,
    }:
        assert captured["has_initial_candidate"] is True


def test_shared_vector_tespy_rejects_before_optimizer_setup(monkeypatch) -> None:
    case = _PreparedHPRPeriodCase(
        period_id="p0",
        period_idx=0,
        weight=1.0,
        solver_case=HPRPeriodCase(
            period_id="p0",
            period_idx=0,
            weight=1.0,
            args=_input_args(
                hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
                simulation_backend="tespy",
                n_cond=1,
                n_evap=1,
                allow_integrated_expander=False,
                dt_hp_ihx=0.0,
            ),
        ),
        base_target=_base_target(_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0])),
        optimizer_pt=_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0]),
    )
    monkeypatch.setattr(
        hp_execution,
        "get_multiperiod_hpr_optimisation_setup",
        lambda *_args, **_kwargs: pytest.fail("optimizer setup must not start"),
    )

    with pytest.raises(ValueError, match="shared-vector multi-period"):
        hp_execution.get_multiperiod_hpr_targets(
            period_cases=[case],
            selected_period_id="p0",
            selected_period_idx=0,
        )


@pytest.mark.parametrize("objective", ["operating_cost", "least_work"])
def test_a_shared_vapour_design_takes_a_per_kw_objective(monkeypatch, objective):
    # Row 5 of the 2026-12-14 plan: a shared vapour compression design is
    # designed and operated on a per-kW objective, as a Carnot one is.
    case = _PreparedHPRPeriodCase(
        period_id="p0",
        period_idx=0,
        weight=1.0,
        solver_case=HPRPeriodCase(
            period_id="p0",
            period_idx=0,
            weight=1.0,
            args=_input_args(
                hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
                objective=objective,
            ),
        ),
        base_target=_base_target(_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0])),
        optimizer_pt=_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0]),
    )
    monkeypatch.setattr(
        hp_execution,
        "_setup_over_periods",
        lambda _cases: (None, [(0.0, 1.0)], None, True, {}),
    )
    monkeypatch.setattr(
        hp_execution,
        "solve_design_and_operate",
        lambda **_kwargs: _backend_result(obj=0.5, utility_tot=1.0, period_idx=0),
    )

    output = hp_execution.get_multiperiod_hpr_targets(
        period_cases=[case], selected_period_id="p0", selected_period_idx=0
    )

    assert (output.objective, output.objective_unit) == (objective, "kW/kW")


def test_a_shared_design_names_the_objective_that_ranked_it(monkeypatch) -> None:
    case = _PreparedHPRPeriodCase(
        period_id="p0",
        period_idx=0,
        weight=1.0,
        solver_case=HPRPeriodCase(
            period_id="p0",
            period_idx=0,
            weight=1.0,
            args=_input_args(
                hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
                objective="auto",
            ),
        ),
        base_target=_base_target(_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0])),
        optimizer_pt=_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0]),
    )
    monkeypatch.setattr(
        hp_execution,
        "_setup_over_periods",
        lambda _cases: (None, [(0.0, 1.0)], None, True, {}),
    )
    monkeypatch.setattr(
        hp_execution,
        "solve_design_and_operate",
        lambda **_kwargs: _backend_result(obj=0.5, utility_tot=1.0, period_idx=0),
    )

    output = hp_execution.get_multiperiod_hpr_targets(
        period_cases=[case], selected_period_id="p0", selected_period_idx=0
    )

    assert (output.objective, output.objective_unit) == ("operating_cost", "kW/kW")


@pytest.mark.parametrize(
    "priced",
    [
        {"objective": "payback"},
        {"objective": "total_annualised_cost"},
        {"capital_budget": 1e5},
    ],
)
def test_a_shared_carnot_design_prices_its_capital(monkeypatch, priced) -> None:
    # Decided 2026-12-15 (decision 6): a shared Carnot design prices its
    # installed machine, so payback, total annualised cost and a budget are
    # designed, not refused, and the whole design no longer aborts.
    from OpenPinch.analysis.heat_pumps._multiperiod.carnot import (
        design_and_operate_carnot,
    )

    case = _PreparedHPRPeriodCase(
        period_id="p0",
        period_idx=0,
        weight=1.0,
        solver_case=HPRPeriodCase(
            period_id="p0",
            period_idx=0,
            weight=1.0,
            args=_input_args(
                hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value, **priced
            ),
        ),
        base_target=_base_target(_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0])),
        optimizer_pt=_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0]),
    )
    monkeypatch.setattr(
        hp_execution,
        "_setup_over_periods",
        lambda _cases: (None, [(0.0, 1.0)], None, True, {}),
    )
    designers = []

    def designed(**kwargs):
        designers.append(kwargs["designer"])
        return _backend_result(obj=0.5, utility_tot=1.0, period_idx=0)

    monkeypatch.setattr(hp_execution, "solve_design_and_operate", designed)

    hp_execution.get_multiperiod_hpr_targets(
        period_cases=[case], selected_period_id="p0", selected_period_idx=0
    )

    assert designers == [design_and_operate_carnot]


def test_hpr_multiperiod_flag_false_uses_selected_period_path(monkeypatch):
    zone = Zone(
        config=Configuration(
            options={
                "PROBLEM_PERIOD_IDS": ["p0", "p1"],
                "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": False,
            }
        )
    )
    zone.targets[TargetType.DI.value] = _base_target(
        _pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0])
    )
    calls = {"selected": 0}

    monkeypatch.setattr(
        hp,
        "_compute_multiperiod_heat_pump_or_refrigeration_target",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("unexpected")),
    )

    def fake_get_hpr_targets(**kwargs):
        calls["selected"] += 1
        assert kwargs["period_idx"] == 1
        return _hpr_output(utility_tot=11.0, w_net=2.0)

    monkeypatch.setattr(hp, "_get_hpr_targets", fake_get_hpr_targets)
    monkeypatch.setattr(hp, "_calc_hpr_cascade", lambda **kwargs: kwargs["pt"])
    monkeypatch.setattr(hp, "_hpr_numerical_records", lambda **kwargs: {})
    monkeypatch.setattr(
        hp,
        "_get_hpr_residual_utility_summary",
        lambda **kwargs: {**_residual_summary(), "residual_profile": None},
    )

    target = hp.compute_direct_heat_pump_or_refrigeration_target(
        zone,
        is_heat_pumping=True,
        args={"period_id": "p1", "period_idx": 1},
    )

    assert calls["selected"] == 1
    assert target.period_id == "p1"
    assert target.hpr_utility_total == pytest.approx(11.0)


def test_hpr_multiperiod_flag_true_returns_selected_period_from_shared_design(
    monkeypatch,
):
    zone = Zone(
        config=Configuration(
            options={
                "PROBLEM_PERIOD_IDS": ["p0", "p1"],
                "PROBLEM_PERIOD_WEIGHTS": [1.0, 3.0],
                "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
            }
        )
    )
    base_by_period = {
        "p0": _base_target(_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0])),
        "p1": _base_target(
            _pt([140.0, 90.0, 60.0], [130.0, 40.0, 0.0], [0.0, -20.0, -80.0])
        ),
    }
    captured = {}

    monkeypatch.setattr(
        hp_preparation,
        "_compute_hpr_base_target_for_period",
        lambda *, zone, period_args, is_direct: base_by_period[
            period_args["period_id"]
        ],
    )

    def fake_multiperiod_targets(**kwargs):
        cases = kwargs["period_cases"]
        captured["period_ids"] = [case.period_id for case in cases]
        captured["weights"] = [case.weight for case in cases]
        captured["row_counts"] = [
            len(case.optimizer_pt[ProblemTableLabel.T]) for case in cases
        ]
        return _hpr_output(
            utility_tot=42.0,
            w_net=4.2,
            period_ids=[case.period_id for case in cases],
            period_weights=[case.weight for case in cases],
            period_outputs={"p0": "period0", "p1": "period1"},
            weighted_output="weighted",
        )

    monkeypatch.setattr(hp, "get_multiperiod_hpr_targets", fake_multiperiod_targets)
    monkeypatch.setattr(hp, "_calc_hpr_cascade", lambda **kwargs: kwargs["pt"])
    monkeypatch.setattr(hp, "_hpr_numerical_records", lambda **kwargs: {})
    monkeypatch.setattr(
        hp,
        "_get_hpr_residual_utility_summary",
        lambda **kwargs: {**_residual_summary(), "residual_profile": None},
    )

    target = hp.compute_direct_heat_pump_or_refrigeration_target(
        zone,
        is_heat_pumping=True,
        args={"period_id": "p1", "period_idx": 1},
    )

    assert captured["period_ids"] == ["p0", "p1"]
    assert captured["weights"] == [1.0, 3.0]
    assert len(set(captured["row_counts"])) == 1
    assert target.period_id == "p1"
    assert target.hpr_utility_total == pytest.approx(42.0)
    assert target.hpr_details.period_outputs == {"p0": "period0", "p1": "period1"}


def test_weighted_hpr_summary_uses_shared_design_period_evaluations(monkeypatch):
    payload = {
        "streams": [
            {
                "zone": "Site/AreaA",
                "name": "HotA",
                "t_supply": {"values": [200.0, 220.0], "unit": "degC"},
                "t_target": {"values": [100.0, 120.0], "unit": "degC"},
                "heat_flow": {"values": [100.0, 200.0], "unit": "kW"},
                "dt_cont": 10.0,
                "htc": 1.0,
            },
            {
                "zone": "Site/AreaA",
                "name": "ColdA",
                "t_supply": {"values": [50.0, 60.0], "unit": "degC"},
                "t_target": {"values": [150.0, 170.0], "unit": "degC"},
                "heat_flow": {"values": [80.0, 120.0], "unit": "kW"},
                "dt_cont": 10.0,
                "htc": 1.0,
            },
        ],
        "zone_tree": {
            "name": "Site",
            "type": "Site",
            "children": [{"name": "AreaA", "type": "Process Zone"}],
        },
        "options": {
            "PROBLEM_PERIOD_IDS": ["p0", "p1"],
            "PROBLEM_PERIOD_WEIGHTS": [1.0, 3.0],
            "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
        },
    }

    def fake_direct_hpr(target_zone, is_heat_pumping, args=None):
        idx = args["period_idx"]
        hpr_utility_total = [10.0, 30.0][idx]
        return DirectHeatPumpTarget(
            zone_name=target_zone.name,
            period_id=args.get("period_id"),
            period_idx=idx,
            type=TargetType.DHP.value,
            parent_zone=target_zone.parent_zone,
            config=target_zone.config,
            pt=ProblemTable({ProblemTableLabel.T: [120.0, 60.0]}),
            hpr_cycle="shared",
            hpr_utility_total=hpr_utility_total,
            hpr_work=1.0 + idx,
            hpr_external_utility=2.0 + idx,
            hpr_ambient_hot=0.0,
            hpr_ambient_cold=0.0,
            hpr_cop=3.0 + idx,
            hpr_eta_he=0.0,
            hpr_success=True,
            hpr_hot_streams=StreamCollection(),
            hpr_cold_streams=StreamCollection(),
            hpr_details={
                "shared_design": True,
                "period_outputs": ["p0", "p1"],
            },
        )

    monkeypatch.setattr(
        svc,
        "compute_direct_heat_pump_or_refrigeration_target",
        fake_direct_hpr,
    )

    problem = PinchProblem(source=payload, project_name="Site")
    problem.target.all_periods.carnot_heat_pump(zone="AreaA")

    frame = problem.summary_frame(detailed=True, include_weighted_average=True)
    hpr_rows = frame[frame["HPR Utility Total (value)"].notna()]

    assert len(hpr_rows) == 1
    assert hpr_rows.iloc[0]["Period ID"] == "weighted_average"
    assert hpr_rows.iloc[0]["HPR Utility Total (value)"] == pytest.approx(25.0)


def _two_period_args() -> MultiPeriodHPRTargetInputs:
    return MultiPeriodHPRTargetInputs(
        period_cases=[
            HPRPeriodCase(
                period_id=f"p{idx}",
                period_idx=idx,
                weight=1.0,
                args=_input_args(period_idx=idx),
            )
            for idx in (0, 1)
        ],
        selected_period_id="p0",
        selected_period_idx=0,
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        max_multi_start=1,
        bb_minimiser="rbf_surrogate",
    )


def test_shared_zero_duty_design_raises_no_beneficial_heat_pump(monkeypatch):
    # The zero-duty design ranks first; a worse heat pump ranks second.
    monkeypatch.setattr(
        hp_execution,
        "run_hpr_candidate_search",
        lambda **_kwargs: (
            OptimisationCandidate(objective=1.0, point=(0.0,)),
            OptimisationCandidate(objective=2.0, point=(1.0,)),
        ),
    )

    def objective(x, args, debug=False):
        if float(x[0]) == 0.0:
            return HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON)
        return _backend_result(obj=2.0, utility_tot=1.0, period_idx=args.period_idx)

    with pytest.raises(HPRTargetingError, match="no heat pump design") as caught:
        hp_execution.solve_hpr_multiperiod_placement(
            f_obj=objective,
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=_two_period_args(),
        )

    assert (
        HPRFailureCategory.NO_BENEFICIAL_HEAT_PUMP
        in caught.value.diagnostics.category_counts
    )


def test_shared_design_idle_in_one_period_is_off_there_not_rejected():
    modes = []

    def objective(x, args, debug=False, artifact_mode=HPREvaluationMode.FINAL):
        modes.append((args.period_idx, artifact_mode))
        if args.period_idx == 1 and artifact_mode is HPREvaluationMode.FINAL:
            return HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON)
        return _backend_result(obj=2.0, utility_tot=1.0, period_idx=args.period_idx)

    result = hp_aggregation.evaluate_multiperiod_candidate(
        np.array([1.0]),
        _two_period_args(),
        period_objective=objective,
    )

    # The installed heat pump is off in p1: that period is priced with the
    # machine idle (search-mode accounting) and the shared design stands.
    assert result.success
    assert list(result.period_outputs) == ["p0", "p1"]
    assert (1, HPREvaluationMode.SEARCH) in modes


def test_an_idle_selected_period_still_has_its_stream_collections():
    def objective(x, args, debug=False, artifact_mode=HPREvaluationMode.FINAL):
        if args.period_idx == 0 and artifact_mode is HPREvaluationMode.FINAL:
            return HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON)
        result = _backend_result(obj=2.0, utility_tot=1.0, period_idx=args.period_idx)
        if artifact_mode is HPREvaluationMode.SEARCH:
            return result.with_updates(amb_streams=None)
        return result

    # p0 is the selected period and the machine is off there.
    result = hp_aggregation.evaluate_multiperiod_candidate(
        np.array([1.0]),
        _two_period_args(),
        period_objective=objective,
    )

    assert result.success
    assert result.hpr_hot_streams is not None
    assert len(result.hpr_hot_streams) == 0
    assert len(result.hpr_cold_streams) == 0
    assert result.amb_streams is not None
    # The public contract requires both stream collections.
    translate_hpr_output(result)


def test_shared_design_fails_when_an_idle_period_cannot_be_priced():
    def objective(x, args, debug=False):
        if args.period_idx == 1:
            return HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON)
        return _backend_result(obj=2.0, utility_tot=1.0, period_idx=args.period_idx)

    result = hp_aggregation.evaluate_multiperiod_candidate(
        np.array([1.0]),
        _two_period_args(),
        period_objective=objective,
    )

    assert not result.success
    assert result.failure_reason != ZERO_USEFUL_DUTY_REASON
    assert "'p1'" in result.failure_reason


def _zonal_site_problem(zone_names: set[str], *, shared: bool) -> PinchProblem:
    payload = json.loads(read_sample_case("zonal_site_multiperiod.json"))
    payload["streams"] = [
        stream
        for stream in payload["streams"]
        if stream["zone"].split("[")[0] in zone_names
    ]
    payload["options"]["HPR_MULTIPERIOD_OPTIMIZATION_ENABLED"] = shared
    return PinchProblem(source=payload, project_name="Zonal")


def _utility_heat_pump_rows(problem: PinchProblem) -> list[tuple]:
    problem.target.carnot_heat_pump(
        is_utility_heat_pump=True,
        include_subzones=True,
        period_id="summer",
        # The rows compared are the targets', not the search's: these few
        # evaluations find a heat pump in the shared design, and it need not
        # be the best one.
        maximum_restarts=0,
        maximum_evaluations=20,
        options={"HPR_SIZE_SEARCH_EVALUATIONS": 0},
    )
    return sorted(
        (target.scope, target.target_method, target.integration_type)
        for target in problem.results.targets
    )


def test_shared_utility_heat_pump_keeps_every_subzone_target():
    zones = {"Chemical Plant"}

    shared = _utility_heat_pump_rows(_zonal_site_problem(zones, shared=True))
    single = _utility_heat_pump_rows(_zonal_site_problem(zones, shared=False))

    assert shared == single


def test_shared_utility_heat_pump_answers_for_a_zone_without_load():
    # Food Plant has no utility heat pump load in summer.
    zones = {"Chemical Plant", "Food Plant"}

    shared = _utility_heat_pump_rows(_zonal_site_problem(zones, shared=True))
    single = _utility_heat_pump_rows(_zonal_site_problem(zones, shared=False))

    assert shared == single
    assert ("Zonal/Food Plant[S]", "Heat Pump", "Utility") in shared


def _weighted_cost_args(*, idle_period_weight: float) -> MultiPeriodHPRTargetInputs:
    return MultiPeriodHPRTargetInputs(
        period_cases=[
            HPRPeriodCase(
                period_id=f"p{idx}",
                period_idx=idx,
                weight=weight,
                args=_input_args(period_idx=idx),
            )
            for idx, weight in ((0, 1.0), (1, 3.0))
        ],
        selected_period_id="p0",
        selected_period_idx=0,
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        max_multi_start=1,
        bb_minimiser="rbf_surrogate",
        idle_period_weight=idle_period_weight,
    )


def test_an_idle_periods_weight_counts_in_the_weighted_operation():
    # Two loaded periods (weights 1 and 3) and idle periods weighing 4 more:
    # the idle share runs no machine, so it adds no operating cost here but
    # still dilutes the loaded periods' share of the schedule. Its utilities
    # are the zone's bill, added to the year once the machine is chosen
    # (V-16, test_shared_design_idle_period_utilities.py). Capital is the peak.
    def objective(x, args, debug=False):
        operating = {0: 100.0, 1: 300.0}[args.period_idx]
        capital = {0: 500.0, 1: 50.0}[args.period_idx]
        return _backend_result(
            obj=1.0, utility_tot=10.0, period_idx=args.period_idx
        ).with_updates(
            hpr_operating_cost=Value(operating, "$/y"),
            hpr_annualized_capital_cost=Value(capital, "$/y"),
            feasibility_penalty=0.0,
        )

    loaded_only = hp_aggregation.evaluate_multiperiod_candidate(
        np.array([1.0]),
        _weighted_cost_args(idle_period_weight=0.0),
        period_objective=objective,
    )
    with_idle = hp_aggregation.evaluate_multiperiod_candidate(
        np.array([1.0]),
        _weighted_cost_args(idle_period_weight=4.0),
        period_objective=objective,
    )

    assert loaded_only.weighted_output.hpr_operating_cost.value == pytest.approx(250.0)
    assert with_idle.weighted_output.hpr_operating_cost.value == pytest.approx(125.0)
    assert with_idle.weighted_output.utility_tot == pytest.approx(5.0)
    assert with_idle.weighted_output.hpr_annualized_capital_cost.value == (
        pytest.approx(500.0)
    )
    assert with_idle.obj == pytest.approx(625.0)


def test_a_shared_vectors_per_kw_year_is_its_cost_over_its_targeted_duty():
    # Decided 2026-12-14: the year is its cost (each period's per-kW ratio
    # times its duty) over its targeted duty. Idle periods target nothing, so
    # they add to neither. (0.2 x 100 + 0.8 x 10) / (100 + 10).
    def objective(x, args, debug=False):
        return HPRBackendResult(
            obj={0: 0.2, 1: 0.8}[args.period_idx],
            utility_tot=1.0,
            w_net=1.0,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
        )

    args = MultiPeriodHPRTargetInputs(
        period_cases=[
            HPRPeriodCase(
                period_id=f"p{idx}",
                period_idx=idx,
                weight=1.0,
                args=_input_args(period_idx=idx, Q_hpr_target=duty),
            )
            for idx, duty in ((0, 100.0), (1, 10.0))
        ],
        selected_period_id="p0",
        selected_period_idx=0,
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        max_multi_start=1,
        bb_minimiser="rbf_surrogate",
        idle_period_weight=2.0,
    )

    result = hp_aggregation.evaluate_multiperiod_candidate(
        np.array([1.0]), args, period_objective=objective
    )

    assert result.obj == pytest.approx(28.0 / 110.0)


def test_an_idle_periods_weight_leaves_a_per_kw_year_unchanged():
    # A per-kW year is its cost over its targeted duty (decided 2026-12-14).
    # Idle periods target nothing, so they no longer dilute it; it was
    # (1 x 10 + 3 x 20) / (1 + 3 + 4) = 8.75, counting idle kilowatts that
    # are not there.
    def objective(x, args, debug=False):
        return HPRBackendResult(
            obj=10.0 + 10.0 * args.period_idx,
            utility_tot=1.0,
            w_net=1.0,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
        )

    result = hp_aggregation.evaluate_multiperiod_candidate(
        np.array([1.0]),
        _weighted_cost_args(idle_period_weight=4.0),
        period_objective=objective,
    )

    # Both periods target the same duty: (1 x 10 + 3 x 20) / (1 + 3).
    assert result.obj == pytest.approx(17.5)


def test_shared_design_is_given_the_weight_of_periods_without_load(monkeypatch):
    zone = Zone(
        config=Configuration(
            options={
                "PROBLEM_PERIOD_IDS": ["p0", "p1", "p2"],
                "PROBLEM_PERIOD_WEIGHTS": [1.0, 3.0, 4.0],
                "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
            }
        )
    )
    loaded = [
        _PreparedHPRPeriodCase(
            period_id=period_id,
            period_idx=idx,
            weight=weight,
            solver_case=HPRPeriodCase(
                period_id=period_id,
                period_idx=idx,
                weight=weight,
                args=_input_args(period_idx=idx),
            ),
            base_target=None,
            optimizer_pt=None,
        )
        for period_id, idx, weight in (("p0", 0, 1.0), ("p1", 1, 3.0))
    ]
    monkeypatch.setattr(hp, "build_multiperiod_hpr_cases", lambda **_kwargs: loaded)
    seen = {}

    class Stop(Exception):
        pass

    def fake_targets(**kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(hp, "get_multiperiod_hpr_targets", fake_targets)

    with pytest.raises(Stop):
        hp.compute_direct_heat_pump_or_refrigeration_target(
            zone,
            is_heat_pumping=True,
            args={"period_id": "p0", "period_idx": 0},
        )

    # p2 has no HPR load, so it has no case, but its weight still counts.
    assert seen["idle_period_weight"] == pytest.approx(4.0)


def _vc_mvr_period_cases(**overrides) -> list[HPRPeriodCase]:
    return [
        HPRPeriodCase(
            period_id=f"p{idx}",
            period_idx=idx,
            weight=1.0,
            args=_input_args(
                hpr_type=HeatPumpAndRefrigerationCycle.VapourCompMVR.value,
                n_cond=2,
                n_evap=2,
                period_idx=idx,
                # The setup is tested, not how good its Carnot seed is.
                search_budget=HPRSearchBudget(maximum_evaluations=1),
                **overrides,
            ),
        )
        for idx in range(2)
    ]


def test_multiperiod_vc_mvr_preflights_the_mvr_fluids_not_the_unused_refrigerants(
    monkeypatch,
):
    cases = _vc_mvr_period_cases(
        refrigerant_ls=["not-a-fluid"], mvr_fluid_ls=["AMMONIA"]
    )
    monkeypatch.setattr(
        hp_setup, "preflight_coolprop_hpr_targeting", lambda **_kwargs: None
    )

    hp_setup.get_multiperiod_hpr_optimisation_setup(cases, selected_case=cases[0])

    assert [case.args.refrigerant_ls for case in cases] == [["AMMONIA"] * 2] * 2


def test_a_shared_cascades_periods_choose_fluids_for_their_own_designs(monkeypatch):
    # Each period's own design may run any listed fluid its temperatures suit;
    # the installed machine then keeps the fluids chosen, one per stage
    # (``machine_fluids``), rather than those its stages get by position.
    from OpenPinch.analysis.heat_pumps.common.shared import stage_refrigerants

    cases = [
        HPRPeriodCase(
            period_id=f"p{idx}",
            period_idx=idx,
            weight=1.0,
            args=_input_args(
                hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value,
                n_cond=2,
                n_evap=1,
                period_idx=idx,
                refrigerant_ls=["WATER", "AMMONIA"],
                do_refrigerant_sort=True,
                # The setup is tested, not how good its Carnot seed is.
                search_budget=HPRSearchBudget(maximum_evaluations=1),
            ),
        )
        for idx in range(2)
    ]
    monkeypatch.setattr(
        hp_setup, "preflight_coolprop_hpr_targeting", lambda **_kwargs: None
    )

    hp_setup.get_multiperiod_hpr_optimisation_setup(cases, selected_case=cases[0])

    for case in cases:
        assert stage_refrigerants([150.0, 137.5], [170.0, 157.1], case.args) == [
            "WATER",
            "WATER",
        ]


def test_a_shared_vc_mvr_machines_periods_choose_fluids_for_their_own_designs(
    monkeypatch,
):
    # VC+MVR stages choose their fluids by temperature (review finding 18), in
    # each period's own design of a shared machine too, as a cascade's do.
    from OpenPinch.analysis.heat_pumps.common.shared import stage_refrigerants

    cases = _vc_mvr_period_cases(
        refrigerant_ls=["WATER", "AMMONIA"], do_refrigerant_sort=True
    )
    monkeypatch.setattr(
        hp_setup, "preflight_coolprop_hpr_targeting", lambda **_kwargs: None
    )

    hp_setup.get_multiperiod_hpr_optimisation_setup(cases, selected_case=cases[0])

    for case in cases:
        assert stage_refrigerants([150.0, 137.5], [170.0, 157.1], case.args) == [
            "WATER",
            "WATER",
        ]


def test_multiperiod_vc_mvr_rejects_an_invalid_mvr_fluid_before_the_seed(
    monkeypatch,
):
    cases = _vc_mvr_period_cases(mvr_fluid_ls=["not-a-fluid"])

    def forbidden(*_args, **_kwargs):
        pytest.fail("the Carnot seed ran before the fluid preflight")

    monkeypatch.setattr(hp_setup, "initialise_hpr_seed", forbidden)

    with pytest.raises(HPRTargetingError):
        hp_setup.get_multiperiod_hpr_optimisation_setup(cases, selected_case=cases[0])


def test_a_shared_design_still_carrying_a_penalty_is_not_a_target(monkeypatch):
    monkeypatch.setattr(
        hp_execution,
        "run_hpr_candidate_search",
        lambda **_kwargs: (OptimisationCandidate(objective=100.0, point=(1.0,)),),
    )
    vapour = HeatPumpAndRefrigerationCycle.CascadeVapourComp.value
    cases = [
        HPRPeriodCase(
            period_id=f"p{idx}",
            period_idx=idx,
            weight=1.0,
            args=_input_args(period_idx=idx, hpr_type=vapour),
        )
        for idx in (0, 1)
    ]
    mp_args = MultiPeriodHPRTargetInputs(
        period_cases=cases,
        selected_period_id="p0",
        selected_period_idx=0,
        hpr_type=vapour,
        max_multi_start=1,
        bb_minimiser="rbf_surrogate",
    )

    def objective(x, args, debug=False):
        return _backend_result(
            obj=100.0, utility_tot=1.0, period_idx=args.period_idx
        ).with_updates(feasibility_penalty=1.0)

    with pytest.raises(HPRTargetingError) as raised:
        hp_execution.solve_hpr_multiperiod_placement(
            f_obj=objective,
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=mp_args,
        )

    assert any(
        failure.summary == INFEASIBLE_HEAT_PUMP_REASON
        for failure in raised.value.diagnostics.representative_failures
    )


def test_a_vapour_compression_setup_is_designed_and_operated(monkeypatch):
    # One installed machine operated per period (review finding 19).
    cases = _vc_mvr_period_cases(mvr_fluid_ls=["AMMONIA"])
    monkeypatch.setattr(
        hp_setup, "preflight_coolprop_hpr_targeting", lambda **_kwargs: None
    )

    *_, operated = hp_setup.get_multiperiod_hpr_optimisation_setup(
        cases, selected_case=cases[0]
    )

    assert operated is True


def test_a_registered_setup_without_a_preflight_flag_still_runs(monkeypatch):
    # A cycle registered with the two-argument ``multiperiod_setup`` protocol
    # failed on the ``preflight`` keyword (raised by the review of #592); it
    # runs, preflighting as it always did.
    case = SimpleNamespace(
        args=SimpleNamespace(hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value)
    )

    def two_argument_setup(period_cases, selected_case):
        return None, [(0.0, 1.0)], None, False

    monkeypatch.setattr(hp_setup, "resolve_handler", lambda _path: two_argument_setup)

    assert hp_setup.get_multiperiod_hpr_optimisation_setup(
        [case], selected_case=case, preflight=False
    ) == (None, [(0.0, 1.0)], None, False)


def test_a_carnot_setup_is_designed_and_operated():
    # A Carnot setup searched one shared vector across the periods; it is now
    # one installed machine, each level's peak duty and the peak work, run in
    # each period (review finding 34, row 10.5).
    cases = [
        HPRPeriodCase(
            period_id="p0",
            period_idx=0,
            weight=1.0,
            args=_input_args(
                hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value
            ),
        )
    ]

    *_, operated = hp_setup.get_multiperiod_hpr_optimisation_setup(
        cases, selected_case=cases[0]
    )

    assert operated is True


def test_a_vapour_compression_shared_target_is_designed_and_operated(monkeypatch):
    # A setup that designs and operates (vapour compression) runs one
    # installed machine per period (review finding 19), not the shared vector.
    case = _PreparedHPRPeriodCase(
        period_id="p0",
        period_idx=0,
        weight=1.0,
        solver_case=HPRPeriodCase(
            period_id="p0",
            period_idx=0,
            weight=1.0,
            args=_input_args(
                hpr_type=HeatPumpAndRefrigerationCycle.CascadeVapourComp.value
            ),
        ),
        base_target=_base_target(_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0])),
        optimizer_pt=_pt([120.0, 60.0], [100.0, 0.0], [0.0, -50.0]),
    )
    monkeypatch.setattr(
        hp_execution,
        "get_multiperiod_hpr_optimisation_setup",
        lambda *_args, **_kwargs: (None, [(0.0, 1.0)], lambda *a, **k: None, True),
    )
    seen = {}

    def solve(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(hp_execution, "solve_design_and_operate", solve)
    monkeypatch.setattr(
        hp_execution,
        "solve_hpr_multiperiod_placement",
        lambda **_kwargs: pytest.fail("vapour compression searched the shared vector"),
    )

    with pytest.raises(RuntimeError, match="stop"):
        hp_execution.get_multiperiod_hpr_targets(
            period_cases=[case], selected_period_id="p0", selected_period_idx=0
        )

    assert seen["bnds"] == [(0.0, 1.0)]


def _vapour_period_args(*, weights, selected="p0", **overrides):
    vapour = HeatPumpAndRefrigerationCycle.CascadeVapourComp.value
    cases = [
        HPRPeriodCase(
            period_id=f"p{idx}",
            period_idx=idx,
            weight=weight,
            args=_input_args(period_idx=idx, hpr_type=vapour, **overrides),
        )
        for idx, weight in enumerate(weights)
    ]
    return MultiPeriodHPRTargetInputs(
        period_cases=cases,
        selected_period_id=selected,
        selected_period_idx=int(selected[1:]),
        hpr_type=vapour,
        max_multi_start=1,
        bb_minimiser="rbf_surrogate",
    )


def test_a_penalty_in_a_lightly_weighted_period_still_rejects_the_design(
    monkeypatch,
):
    # The weighted penalty, 1 in 1001, is diluted below the tolerance; the
    # design is still infeasible in p1.
    monkeypatch.setattr(
        hp_execution,
        "run_hpr_candidate_search",
        lambda **_kwargs: (OptimisationCandidate(objective=100.0, point=(1.0,)),),
    )

    def objective(x, args, debug=False):
        return _backend_result(
            obj=100.0, utility_tot=1.0, period_idx=args.period_idx
        ).with_updates(feasibility_penalty=0.05 if args.period_idx == 1 else 0.0)

    with pytest.raises(HPRTargetingError) as raised:
        hp_execution.solve_hpr_multiperiod_placement(
            f_obj=objective,
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=_vapour_period_args(weights=(1000.0, 1.0)),
        )

    assert any(
        failure.summary.startswith(INFEASIBLE_HEAT_PUMP_REASON)
        for failure in raised.value.diagnostics.representative_failures
    )


def test_an_unserved_heating_duty_is_reported_for_its_own_period(monkeypatch):
    # p0 (selected) serves its 100 kW; p1 serves 50 of its 200 kW.
    monkeypatch.setattr(
        hp_execution,
        "run_hpr_candidate_search",
        lambda **_kwargs: (OptimisationCandidate(objective=100.0, point=(1.0,)),),
    )
    mp_args = _vapour_period_args(weights=(1.0, 1.0), enforce_heating_duty=True)
    mp_args.period_cases[0].args.Q_hpr_target = 100.0
    mp_args.period_cases[1].args.Q_hpr_target = 200.0

    def objective(x, args, debug=False):
        # The duty a period does not serve is left to hot utility.
        unserved = 0.0 if args.period_idx == 0 else 150.0
        return _backend_result(
            obj=100.0, utility_tot=1.0, period_idx=args.period_idx
        ).with_updates(
            Q_ext_heat=unserved,
            feasibility_penalty=0.0 if args.period_idx == 0 else 10.0,
        )

    with pytest.raises(HPRTargetingError) as raised:
        hp_execution.solve_hpr_multiperiod_placement(
            f_obj=objective, x0_ls=None, bnds=[(0.0, 1.0)], args=mp_args
        )

    summaries = [
        failure.summary for failure in raised.value.diagnostics.representative_failures
    ]
    assert any("serves 50 of the 200 kW" in summary for summary in summaries)


def test_a_shared_design_does_not_summarise_a_period_shortfall_on_another():
    # A rejection may come from any period, but the message's inputs are the
    # first period's (Codex review on #758): p1's 50 of 200 kW was summed up
    # as "the most served is 0 of 100 kW". Each rejection says its own.
    import OpenPinch.analysis.heat_pumps.optimisation_adapter as adapter

    mp_args = _vapour_period_args(weights=(1.0, 1.0), enforce_heating_duty=True)
    mp_args.period_cases[0].args.Q_hpr_target = 100.0
    mp_args.period_cases[1].args.Q_hpr_target = 200.0
    rejected = HPRBackendResult.failure(
        reason=INFEASIBLE_HEAT_PUMP_REASON
        + " It serves 50 of the 200 kW heating duty it must meet."
    ).with_updates(Q_ext_heat=150.0)

    message = adapter.no_design_message(mp_args, [(0, rejected)], multiperiod=True)

    assert "the most served" not in message


def test_a_shared_search_stopped_by_its_budget_that_finds_nothing_says_so():
    # One period's target names the budget it stopped at; a shared one said
    # only that no heat pump improves on the baseline (C-07).
    from OpenPinch.analysis.heat_pumps.common.bundles import ZERO_USEFUL_DUTY_REASON

    stopped = HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON).with_updates(
        search_budget_exhausted=True
    )
    mp_args = _vapour_period_args(weights=(1.0, 1.0))

    with pytest.raises(HPRTargetingError) as raised:
        hp_execution.solve_design_and_operate(
            f_obj=None,
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=mp_args,
            designer=lambda **_kwargs: stopped,
        )

    budget = mp_args.search_budget.maximum_evaluations
    assert f"stopped at its {budget} evaluation budget" in str(raised.value)


def test_a_shared_vector_search_stopped_by_its_budget_says_so(monkeypatch):
    # The second raise of a shared target, for a cycle searched as one shared
    # vector, left the budget out as well (C-07).
    from types import SimpleNamespace

    import OpenPinch.analysis.heat_pumps.optimisation_adapter as adapter
    from OpenPinch.contracts.hpr import HPRFailureCategory

    spent = SimpleNamespace(category_counts={HPRFailureCategory.BUDGET_EXHAUSTION: 1})
    monkeypatch.setattr(
        hp_execution,
        "run_hpr_candidate_search",
        lambda **_kwargs: adapter._HPRSearchCandidates(
            (OptimisationCandidate(objective=100.0, point=(1.0,)),), spent
        ),
    )
    # The error's own diagnostics are another matter: only its text is read.
    raised_with = {}

    def raise_error(**kwargs):
        raised_with.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(hp_execution, "raise_hpr_targeting_error", raise_error)
    mp_args = _vapour_period_args(weights=(1.0, 1.0))

    with pytest.raises(RuntimeError, match="stop"):
        hp_execution.solve_hpr_multiperiod_placement(
            f_obj=lambda _x, _args, **_kwargs: HPRBackendResult.failure(
                reason="no design"
            ),
            x0_ls=None,
            bnds=[(0.0, 1.0)],
            args=mp_args,
        )

    budget = mp_args.search_budget.maximum_evaluations
    assert f"stopped at its {budget} evaluation budget" in raised_with["message"]


def test_a_shared_design_reports_its_alternatives(monkeypatch):
    from functools import partial

    import OpenPinch.analysis.heat_pumps.optimisation_adapter as adapter

    from .test_hpr_alternatives import _objective, _optimiser

    monkeypatch.setattr(
        hp_execution,
        "run_hpr_candidate_search",
        partial(adapter.run_hpr_candidate_search, optimiser=_optimiser),
    )

    result = hp_execution.solve_hpr_multiperiod_placement(
        f_obj=_objective,
        x0_ls=None,
        bnds=[(0.0, 1.0)],
        args=_vapour_period_args(weights=(1.0, 1.0)),
    )

    assert result.obj == pytest.approx(100.0)
    assert [a.objective for a in result.alternatives] == pytest.approx([102.0, 103.0])
