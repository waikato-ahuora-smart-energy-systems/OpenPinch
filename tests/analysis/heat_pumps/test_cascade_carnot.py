from types import SimpleNamespace

import numpy as np
import pytest

import OpenPinch.analysis.heat_pumps.common._shared.plotting as hp_plotting
import OpenPinch.analysis.heat_pumps.cycles.carnot_cycles as hp_carnot_cycles
import OpenPinch.analysis.heat_pumps.optimisation_adapter as hp_adapter
import OpenPinch.analysis.heat_pumps.targeting.cascade_carnot as hp_cascade_carnot
from OpenPinch.analysis.heat_pumps.common.bundles import HPRBackendResult
from OpenPinch.analysis.heat_pumps.common.encoding import (
    DutyAllocationRequest,
    StageDutyRequest,
    decode_available_fractions,
)
from OpenPinch.analysis.heat_pumps.common.shared import (
    compute_entropic_mean_temperature,
)
from OpenPinch.analysis.heat_pumps.cycles.carnot_cycles import CascadeCarnotCycle
from OpenPinch.analysis.heat_pumps.targeting.cascade_carnot import (
    _parse_cascade_carnot_cycle_state_variables,
)
from OpenPinch.domain.stream_collection import StreamCollection
from OpenPinch.optimisation.models import OptimisationCandidate

from .helpers import (
    _base_args,
    _build_cascade_carnot_profiles,
)


def _solve_cascade_carnot_cycle(
    T_cond: np.ndarray,
    Q_cond: np.ndarray,
    T_evap: np.ndarray,
    Q_evap: np.ndarray,
    args: SimpleNamespace,
) -> CascadeCarnotCycle:
    Q_heat_base = float(Q_cond.sum())
    cycle = CascadeCarnotCycle()
    cycle.solve(
        T_cond=T_cond,
        T_evap=T_evap,
        duty_allocation=DutyAllocationRequest(
            heat=StageDutyRequest(
                Q_base=Q_heat_base,
                x_split=np.ones_like(Q_cond),
                Q_available=Q_cond,
            ),
            cool=StageDutyRequest(Q_available=Q_evap),
        ),
        eta_ii_hpr_carnot=args.eta_ii_hpr_carnot,
        eta_ii_he_carnot=args.eta_ii_he_carnot,
        args=args,
    )
    return cycle


def test_cascade_carnot_unsolved_properties_and_empty_stream_collection():
    cycle = CascadeCarnotCycle()

    assert cycle.solved is False
    assert cycle.T_cond.size == 0
    assert cycle.T_evap.size == 0
    assert cycle.Q_heat.size == 0
    assert cycle.Q_cool.size == 0
    assert cycle.Q_cond.size == 0
    assert cycle.Q_evap.size == 0
    assert cycle.Q_cond_he.size == 0
    assert cycle.Q_evap_he.size == 0
    assert cycle.w_hpr == 0.0
    assert cycle.w_he == 0.0
    assert cycle.heat_recovery.size == 0
    assert cycle.work == 0.0
    assert cycle.work_arr.tolist() == [0.0]
    assert cycle.penalty.size == 0
    assert cycle.COP_h == 1.0
    assert len(cycle.build_stream_collection()) == 0


def test_cascade_carnot_solved_properties_expose_arrays_and_work_balance():
    T_cond = np.array([80.0])
    Q_cond = np.array([200.0])
    T_evap = np.array([20.0])
    Q_evap = np.array([90.0])
    args, _, _ = _build_cascade_carnot_profiles(
        T_cond,
        Q_cond,
        T_evap,
        Q_evap,
        eta_hp=0.5,
        eta_he=0.0,
    )

    cycle = _solve_cascade_carnot_cycle(T_cond, Q_cond, T_evap, Q_evap, args)

    assert cycle.solved is True
    np.testing.assert_allclose(cycle.T_cond, T_cond)
    np.testing.assert_allclose(cycle.T_evap, T_evap)
    np.testing.assert_allclose(cycle.Q_heat, cycle.Q_cond)
    np.testing.assert_allclose(cycle.Q_cool, cycle.Q_evap)
    assert cycle.Q_cond_he.shape == cycle.Q_cond.shape
    assert cycle.Q_evap_he.shape == cycle.Q_evap.shape
    assert cycle.work_arr.tolist() == [pytest.approx(cycle.work)]
    assert cycle.penalty.shape == cycle.Q_cond.shape
    assert len(cycle.build_stream_collection()) > 0


def test_cascade_carnot_rejects_inconsistent_pool_sizes():
    args, _, _ = _build_cascade_carnot_profiles(
        T_cond=np.array([80.0]),
        Q_cond=np.array([100.0]),
        T_evap=np.array([20.0]),
        Q_evap=np.array([90.0, 80.0]),
        eta_hp=0.5,
        eta_he=0.0,
    )
    cycle = CascadeCarnotCycle()

    with pytest.raises(ValueError, match="pool sizes"):
        cycle.solve(
            T_cond=np.array([80.0]),
            T_evap=np.array([20.0]),
            duty_allocation=DutyAllocationRequest(
                heat=StageDutyRequest(
                    Q_base=100.0, x_split=np.array([1.0]), Q_available=np.array([100.0])
                ),
                cool=StageDutyRequest(Q_available=np.array([90.0, 80.0])),
            ),
            eta_ii_hpr_carnot=args.eta_ii_hpr_carnot,
            eta_ii_he_carnot=args.eta_ii_he_carnot,
            args=args,
        )


def test_cascade_carnot_cycle_returns_entropic_mean_cop():
    T_cond = np.array([150.0, 120.0])
    Q_cond = np.array([60.0, 40.0])
    T_evap = np.array([60.0, 30.0])
    Q_evap = np.array([80.0, 40.0])
    args, H_hot, H_cold = _build_cascade_carnot_profiles(
        T_cond, Q_cond, T_evap, Q_evap, eta_hp=0.5, eta_he=0.0
    )

    cycle = _solve_cascade_carnot_cycle(T_cond, Q_cond, T_evap, Q_evap, args)

    expected = (
        compute_entropic_mean_temperature(T_evap, Q_evap)
        / (
            compute_entropic_mean_temperature(T_cond, Q_cond)
            - compute_entropic_mean_temperature(T_evap, Q_evap)
        )
        * args.eta_ii_hpr_carnot
        + 1.0
    )

    assert H_hot is not None
    assert H_cold is not None
    np.testing.assert_allclose(cycle.COP_h, expected)
    assert cycle.Q_cond.sum() == pytest.approx(cycle.w_hpr * expected)
    assert cycle.Q_evap.sum() == pytest.approx(cycle.Q_cond.sum() - cycle.w_hpr)


def test_cascade_carnot_heat_engine_split_uses_bounded_scalar_minimiser(
    monkeypatch,
):
    calls = {}

    def fake_minimize_scalar(*, fun, bounds, method):
        calls["bounds"] = bounds
        calls["method"] = method
        return SimpleNamespace(x=0.5)

    monkeypatch.setattr(hp_carnot_cycles, "minimize_scalar", fake_minimize_scalar)
    args, _, _ = _build_cascade_carnot_profiles(
        T_cond=np.array([80.0]),
        Q_cond=np.array([60.0]),
        T_evap=np.array([120.0]),
        Q_evap=np.array([80.0]),
        eta_hp=0.5,
        eta_he=0.5,
    )

    _solve_cascade_carnot_cycle(
        T_cond=np.array([80.0]),
        Q_cond=np.array([60.0]),
        T_evap=np.array([120.0]),
        Q_evap=np.array([80.0]),
        args=args,
    )

    assert calls == {"bounds": (0, 1), "method": "bounded"}


def test_cascade_carnot_cycle_positive_lift_scales_evaporator_side():
    T_cond = np.array([80.0])
    Q_cond = np.array([200.0])
    T_evap = np.array([20.0])
    Q_evap = np.array([90.0])
    args, _, _ = _build_cascade_carnot_profiles(
        T_cond, Q_cond, T_evap, Q_evap, eta_hp=0.5, eta_he=0.0
    )

    cycle = _solve_cascade_carnot_cycle(T_cond, Q_cond, T_evap, Q_evap, args)

    expected_cop = (T_evap[0] + 273.15) / (
        T_cond[0] - T_evap[0]
    ) * args.eta_ii_hpr_carnot + 1
    expected_work_use = Q_evap[0] / (expected_cop - 1.0)
    expected_Q_cond = Q_evap[0] + expected_work_use

    assert cycle.w_he == pytest.approx(0.0)
    assert cycle.heat_recovery.sum() == pytest.approx(0.0)
    assert cycle.COP_h == pytest.approx(expected_cop)
    assert cycle.w_hpr == pytest.approx(expected_work_use)
    np.testing.assert_allclose(cycle.Q_cond, np.array([expected_Q_cond]))
    np.testing.assert_allclose(cycle.Q_evap, Q_evap)


def test_cascade_carnot_cycle_zero_lift_returns_no_useful_work():
    T_cond = np.array([50.0])
    Q_cond = np.array([100.0])
    T_evap = np.array([50.0])
    Q_evap = np.array([100.0])
    args, _, _ = _build_cascade_carnot_profiles(
        T_cond, Q_cond, T_evap, Q_evap, eta_hp=0.5, eta_he=0.0
    )

    cycle = _solve_cascade_carnot_cycle(T_cond, Q_cond, T_evap, Q_evap, args)

    assert cycle.w_hpr == pytest.approx(0.0, abs=0.01)
    assert cycle.w_he == pytest.approx(0.0, abs=0.01)
    assert cycle.heat_recovery.sum() == pytest.approx(100.0, abs=0.1)
    assert cycle.COP_h == pytest.approx(1.0, abs=0.01)
    np.testing.assert_allclose(cycle.Q_cond, Q_cond, atol=0.01)
    np.testing.assert_allclose(cycle.Q_evap, Q_evap, atol=0.01)


@pytest.mark.parametrize("eta_he", [0.5, 1.0])
def test_cascade_carnot_cycle_negative_lift_generates_work(eta_he):
    T_cond = np.array([30.0])
    Q_cond = np.array([100.0])
    T_evap = np.array([60.0])
    Q_evap = np.array([120.0])
    args, _, _ = _build_cascade_carnot_profiles(
        T_cond, Q_cond, T_evap, Q_evap, eta_hp=0.5, eta_he=eta_he
    )

    cycle = _solve_cascade_carnot_cycle(T_cond, Q_cond, T_evap, Q_evap, args)

    expected_eta_he = args.eta_ii_he_carnot * (
        1
        - compute_entropic_mean_temperature(T_cond, Q_cond)
        / compute_entropic_mean_temperature(T_evap, Q_evap)
    )
    expected_Q_evap = min(Q_evap.sum(), Q_cond.sum() / (1.0 - expected_eta_he))
    expected_work_gen = expected_Q_evap * expected_eta_he
    expected_Q_cond = expected_Q_evap - expected_work_gen

    assert cycle.w_hpr == pytest.approx(0.0, abs=0.01)
    assert cycle.w_he == pytest.approx(expected_work_gen, abs=0.01)
    assert cycle.heat_recovery.sum() == pytest.approx(expected_Q_cond, abs=0.01)
    assert cycle.COP_h == pytest.approx(1.0, abs=0.01)
    np.testing.assert_allclose(cycle.Q_cond, np.array([expected_Q_cond]), atol=0.01)
    np.testing.assert_allclose(cycle.Q_evap, np.array([expected_Q_evap]), atol=0.01)


def test_cascade_carnot_cycle_negative_pool_counts_each_evaporator_once():
    T_cond = np.array([50.0, 30.0])
    Q_cond = np.array([10.0, 20.0])
    T_evap = np.array([60.0])
    Q_evap = np.array([100.0])
    args, _, _ = _build_cascade_carnot_profiles(
        T_cond, Q_cond, T_evap, Q_evap, eta_hp=0.5, eta_he=0.5
    )

    cycle = _solve_cascade_carnot_cycle(T_cond, Q_cond, T_evap, Q_evap, args)

    # Each condenser-evaporator pair runs its own heat engine between its own
    # temperatures (the pooled entropic means are no longer used).
    T_e = T_evap[0] + 273.15
    eta_pairs = args.eta_ii_he_carnot * (1 - (T_cond + 273.15) / T_e)
    expected_Q_evap_pairs = Q_cond / (1.0 - eta_pairs)
    expected_work_gen = float((expected_Q_evap_pairs - Q_cond).sum())

    assert cycle.w_hpr == pytest.approx(0.0, abs=0.01)
    assert cycle.w_he == pytest.approx(expected_work_gen, abs=0.01)
    assert cycle.heat_recovery.sum() == pytest.approx(Q_cond.sum(), abs=0.01)
    assert cycle.COP_h == pytest.approx(1.0, abs=0.01)
    assert cycle.Q_cond.sum() == pytest.approx(Q_cond.sum(), abs=0.01)
    assert cycle.Q_evap.sum() == pytest.approx(expected_Q_evap_pairs.sum(), abs=0.01)


def _entropy_generation(cycle: CascadeCarnotCycle) -> float:
    """Return sum(Q/T) delivered minus sum(Q/T) absorbed, in kW/K."""
    return float(
        (cycle.Q_cond / (cycle.T_cond + 273.15)).sum()
        - (cycle.Q_evap / (cycle.T_evap + 273.15)).sum()
    )


@pytest.mark.parametrize("eta_he", [0.0, 0.5])
def test_cascade_carnot_cycle_never_moves_heat_uphill_without_work(eta_he):
    # Audit C2: the 220 C evaporator is "on" only for the 200 C condenser, and
    # the 120 C evaporator only for the 20 C one. Pooling the pairs let the
    # 120 C heat reach the 200 C condenser with no work (S_gen -0.17 kW/K).
    T_cond = np.array([200.0, 20.0])
    Q_cond = np.array([400.0, 0.001])
    T_evap = np.array([220.0, 120.0])
    Q_evap = np.array([0.001, 400.0])
    args, _, _ = _build_cascade_carnot_profiles(
        T_cond, Q_cond, T_evap, Q_evap, eta_hp=0.5, eta_he=eta_he
    )

    cycle = _solve_cascade_carnot_cycle(T_cond, Q_cond, T_evap, Q_evap, args)

    assert cycle.solved is True
    assert _entropy_generation(cycle) >= -1e-9
    # The 200 C condenser gets at most the 0.001 kW the 220 C evaporator has
    # by recovery; the rest needs a heat pump with real work.
    assert cycle.Q_cond_he[0] <= 0.001 + 1e-9
    reversible_work = cycle.Q_cond[0] * (1 - (120.0 + 273.15) / (200.0 + 273.15))
    assert cycle.work >= reversible_work - 1e-6


def test_cascade_carnot_cycle_recovery_serves_hottest_condenser_first():
    # Pairwise recovery: the 100 C evaporator is the only source hot enough for
    # the 90 C condenser, so it goes there; the 60 C evaporator serves 50 C.
    T_cond = np.array([90.0, 50.0])
    Q_cond = np.array([30.0, 40.0])
    T_evap = np.array([100.0, 60.0])
    Q_evap = np.array([30.0, 50.0])
    args, _, _ = _build_cascade_carnot_profiles(
        T_cond, Q_cond, T_evap, Q_evap, eta_hp=0.5, eta_he=0.0
    )

    cycle = _solve_cascade_carnot_cycle(T_cond, Q_cond, T_evap, Q_evap, args)

    assert cycle.solved is True
    np.testing.assert_allclose(cycle.Q_cond_he, [30.0, 40.0], atol=1e-3)
    np.testing.assert_allclose(cycle.Q_evap_he, [30.0, 40.0], atol=1e-3)
    assert cycle.w_he == pytest.approx(0.0, abs=1e-9)
    assert _entropy_generation(cycle) >= -1e-9


def test_cascade_carnot_cycle_is_unsolved_when_entropy_generation_is_negative(
    monkeypatch,
):
    # An allocation that moves 100 kW from 30 C to 80 C with no work balances
    # energy but breaks the second law, so the cycle must not report solved.
    def uphill(self, *, is_on, Qc_pool, Qe_pool, eta_ii_he_carnot):
        return np.array([100.0]), np.array([100.0])

    monkeypatch.setattr(
        CascadeCarnotCycle, "_get_heat_engine_and_recovery_duty", uphill
    )
    T_cond = np.array([80.0])
    Q_cond = np.array([100.0])
    T_evap = np.array([30.0])
    Q_evap = np.array([100.0])
    args, _, _ = _build_cascade_carnot_profiles(
        T_cond, Q_cond, T_evap, Q_evap, eta_hp=0.5, eta_he=0.0
    )

    cycle = _solve_cascade_carnot_cycle(T_cond, Q_cond, T_evap, Q_evap, args)

    assert cycle.solved is False


def test_cascade_carnot_cycle_negative_lift_without_engine_becomes_heat_exchange():
    T_cond = np.array([30.0])
    Q_cond = np.array([100.0])
    T_evap = np.array([60.0])
    Q_evap = np.array([120.0])
    args, _, _ = _build_cascade_carnot_profiles(
        T_cond, Q_cond, T_evap, Q_evap, eta_hp=0.5, eta_he=0.0
    )

    cycle = _solve_cascade_carnot_cycle(T_cond, Q_cond, T_evap, Q_evap, args)

    assert cycle.w_hpr == pytest.approx(0.0, abs=0.01)
    assert cycle.w_he == pytest.approx(0.0, abs=0.01)
    assert cycle.heat_recovery.sum() == pytest.approx(100.0, abs=0.01)
    assert cycle.COP_h == pytest.approx(1.0, abs=0.01)
    np.testing.assert_allclose(cycle.Q_cond, Q_cond, atol=0.01)
    np.testing.assert_allclose(cycle.Q_evap, np.array([100.0]), atol=0.01)


def test_cascade_carnot_cycle_zero_hp_efficiency_returns_no_positive_lift_transfer():
    T_cond = np.array([80.0])
    Q_cond = np.array([120.0])
    T_evap = np.array([20.0])
    Q_evap = np.array([200.0])
    args, _, _ = _build_cascade_carnot_profiles(
        T_cond, Q_cond, T_evap, Q_evap, eta_hp=0.0, eta_he=0.0
    )

    cycle = _solve_cascade_carnot_cycle(T_cond, Q_cond, T_evap, Q_evap, args)

    assert cycle.w_hpr == pytest.approx(0.0, abs=0.01)
    assert cycle.w_he == pytest.approx(0.0, abs=0.01)
    assert cycle.heat_recovery.sum() == pytest.approx(0.0, abs=0.01)
    assert cycle.COP_h == pytest.approx(1.0, abs=0.01)
    np.testing.assert_allclose(cycle.Q_cond, np.array([0.0]), atol=0.01)
    np.testing.assert_allclose(cycle.Q_evap, np.array([0.0]), atol=0.01)


def test_parse_cascade_carnot_cycle_state_variables_returns_expected_profiles():
    args = SimpleNamespace(
        n_cond=2,
        n_evap=2,
        Q_hpr_target=300.0,
        is_heat_pumping=False,
        Q_heat_max=300.0,
        Q_cool_max=280.0,
        T_cold=np.array([120.0, 80.0, 40.0]),
        H_cold=np.array([300.0, 120.0, 0.0]),
        T_hot=np.array([150.0, 90.0, 30.0]),
        H_hot=np.array([0.0, -100.0, -280.0]),
        z_amb_hot=np.zeros(3),
        z_amb_cold=np.zeros(3),
    )

    vars = _parse_cascade_carnot_cycle_state_variables(
        np.array([0.5, 0.5, 0.25, 0.5, 0.5, 1.0]), args
    )

    np.testing.assert_allclose(vars.T_cond, np.array([80.0, 60.0]), atol=0.01)
    np.testing.assert_allclose(vars.T_evap, np.array([105.0, 60.0]), atol=0.01)
    # Air is placed by the cascade at evaluation, not decided by the vector.
    assert vars.Q_amb_hot == 0.0
    assert vars.Q_amb_cold == 0.0
    assert vars.Q_heat_base == pytest.approx(
        decode_available_fractions(vars.x_heat_split, vars.Q_heat_available).sum()
    )
    np.testing.assert_allclose(vars.x_heat_split, np.array([0.5, 1.0]))


def test_parse_cascade_carnot_cycle_state_variables_respects_cond_evap_split_sizes():
    args = SimpleNamespace(
        n_cond=1,
        n_evap=3,
        Q_hpr_target=300.0,
        is_heat_pumping=False,
        Q_heat_max=300.0,
        Q_cool_max=280.0,
        T_cold=np.array([120.0, 80.0, 40.0]),
        H_cold=np.array([300.0, 120.0, 0.0]),
        T_hot=np.array([150.0, 90.0, 30.0]),
        H_hot=np.array([0.0, -100.0, -280.0]),
        z_amb_hot=np.zeros(3),
        z_amb_cold=np.zeros(3),
    )

    vars = _parse_cascade_carnot_cycle_state_variables(
        np.array([0.2, 0.5, 0.8, 0.4, 1.0]), args
    )

    assert vars.T_cond.shape == (1,)
    assert vars.T_evap.shape == (3,)
    assert np.all(np.diff(vars.T_evap) <= 0.0)


def test_cascade_carnot_optimiser_success_and_failure(monkeypatch):
    args = _base_args(n_cond=1, n_evap=1)
    monkeypatch.setattr(
        hp_adapter,
        "run_hpr_candidate_search",
        lambda **_kwargs: (
            OptimisationCandidate(
                objective=0.1,
                point=(0.2, 0.6, 0.0, 1.0, 1.0),
            ),
        ),
    )
    monkeypatch.setattr(
        hp_cascade_carnot,
        "_compute_cascade_carnot_cycle_obj",
        lambda x, args, debug=False: HPRBackendResult(
            obj=0.1,
            utility_tot=1.0,
            w_net=0.5,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            cop_h=3.0,
            T_cond=np.array([100.0]),
            Q_cond=np.array([50.0]),
            T_evap=np.array([60.0]),
            Q_evap=np.array([40.0]),
        ),
    )

    out = hp_cascade_carnot.optimise_cascade_carnot_heat_pump_placement(args)
    assert out.success is True
    assert isinstance(out.amb_streams, StreamCollection)

    monkeypatch.setattr(
        hp_cascade_carnot,
        "_compute_cascade_carnot_cycle_obj",
        lambda x, args, debug=False: HPRBackendResult.failure(),
    )
    with pytest.raises(ValueError, match="failed to return an optimal result"):
        hp_cascade_carnot.optimise_cascade_carnot_heat_pump_placement(args)


def test_cascade_carnot_objective_debug_branch(monkeypatch):
    args = _base_args(n_cond=1, n_evap=1, period_idx=0)
    called = {"plot": 0}
    monkeypatch.setattr(
        hp_plotting,
        "plot_multi_hp_profiles_from_results",
        lambda *args, **kwargs: called.__setitem__("plot", called["plot"] + 1),
    )

    out = hp_cascade_carnot._compute_cascade_carnot_cycle_obj(
        np.array([0.7, 0.0, 1.0]), args, debug=True
    )

    assert out.success is True
    assert called["plot"] == 1


def test_cascade_carnot_objective_rejects_an_unsolved_cycle(monkeypatch):
    # A cycle that fails its energy or entropy check is an infeasible
    # candidate, not a result to evaluate.
    class UnsolvedCycle(CascadeCarnotCycle):
        @property
        def solved(self) -> bool:
            return False

    monkeypatch.setattr(hp_cascade_carnot, "CascadeCarnotCycle", UnsolvedCycle)
    args = _base_args(n_cond=1, n_evap=1, period_idx=0)

    out = hp_cascade_carnot._compute_cascade_carnot_cycle_obj(
        np.array([0.7, 0.0, 1.0]), args
    )

    assert out.success is False
    assert "Carnot cycle" in out.failure_reason


def test_cascade_carnot_cycle_matches_parallel_at_ideal_efficiency():
    # eta_ii = 1 is a valid (ideal) setting and must not switch the cycle off.
    request = DutyAllocationRequest(
        heat=StageDutyRequest(
            Q_base=1.0, x_split=np.array([1.0]), Q_available=np.array([1000.0])
        ),
        cool=StageDutyRequest(
            Q_base=1.0, x_split=np.array([1.0]), Q_available=np.array([5000.0])
        ),
    )
    solve_kwargs = dict(
        T_cond=np.array([80.0]),
        T_evap=np.array([20.0]),
        duty_allocation=request,
        eta_ii_hpr_carnot=1.0,
        eta_ii_he_carnot=0.0,
        args=None,
    )

    cascade = CascadeCarnotCycle()
    cascade_work = cascade.solve(**solve_kwargs)
    parallel_work = hp_carnot_cycles.ParallelCarnotCycles().solve(**solve_kwargs)

    assert cascade_work > 0.0
    assert cascade_work == pytest.approx(parallel_work)
    np.testing.assert_allclose(cascade.Q_cond, [1000.0])
