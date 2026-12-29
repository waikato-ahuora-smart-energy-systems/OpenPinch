from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.common.encoding import (
    DutyAllocationRequest,
    StageDutyRequest,
)
from OpenPinch.analysis.heat_pumps.common.streams import (
    get_carnot_hpr_cycle_streams,
)
from OpenPinch.analysis.heat_pumps.cycles.carnot_cycles import CascadeCarnotCycle
from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
    place_idle_cascade_levels,
)
from OpenPinch.analysis.heat_pumps.targeting.cascade_carnot import (
    _compute_cascade_carnot_cycle_obj,
)

from .helpers import _base_args


def _ratio_levels(T_hot: float, T_cold: float, k: int) -> list[float]:
    hot, cold = T_hot + 273.15, T_cold + 273.15
    return [hot * (cold / hot) ** (j / (k + 1)) - 273.15 for j in range(1, k + 1)]


def test_idle_levels_sit_at_equal_temperature_ratios_between_active_levels():
    # Two idle condensers between the active hot condenser and the active
    # warm evaporator; layout order is condensers then evaporators.
    T_cond, T_evap = place_idle_cascade_levels(
        T_cond=np.array([200.0, 85.0, 70.0]),
        Q_cond=np.array([100.0, 0.5, 0.0]),
        T_evap=np.array([80.0, 60.0]),
        Q_evap=np.array([50.0, 30.0]),
    )

    np.testing.assert_allclose(
        T_cond, [200.0, *_ratio_levels(200.0, 80.0, 2)], atol=1e-9
    )
    np.testing.assert_allclose(T_evap, [80.0, 60.0], atol=1e-9)


def test_idle_end_levels_sit_one_minimum_lift_apart_beyond_the_end_active_level():
    # Nothing lies beyond the hottest or coldest active level, so an idle end
    # level takes the smallest lift the stage may have.
    T_cond, T_evap = place_idle_cascade_levels(
        T_cond=np.array([150.0, 140.0, 120.0]),
        Q_cond=np.array([0.0, 0.2, 100.0]),
        T_evap=np.array([80.0, 30.0, 10.0]),
        Q_evap=np.array([40.0, 0.0, 0.0]),
        min_lift=5.0,
    )

    np.testing.assert_allclose(T_cond, [130.0, 125.0, 120.0], atol=1e-9)
    np.testing.assert_allclose(T_evap, [80.0, 75.0, 70.0], atol=1e-9)


def test_cascade_carnot_result_reports_the_placed_idle_levels():
    # Condensers at 120 and 111 C; the heat split leaves the hot one idle.
    args = _base_args(n_cond=2, n_evap=2, min_stage_lift=5.0)

    out = _compute_cascade_carnot_cycle_obj(
        np.array([0.1, 0.1, 0.3, 0.2, 0.0, 1.0]), args
    )

    assert out.success is True
    np.testing.assert_allclose(out.T_cond, [116.0, 111.0], atol=1e-9)
    np.testing.assert_allclose(out.T_evap, [84.0, 70.0], atol=1e-9)


def test_an_idle_level_is_revived_at_its_placed_level_with_duty():
    # The heat split gives the hot condenser nothing, so it is idle at
    # 116 C. Revived, it stays there and may take all the duty it can: a
    # search stuck with an idle level cannot bring it back, since no single
    # coordinate both moves it and gives it duty.
    from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
        _carnot_layout,
        parse_carnot_state_variables,
        revive_idle_cascade_levels,
    )

    args = _base_args(n_cond=2, n_evap=2, min_stage_lift=5.0)
    x = np.array([0.1, 0.1, 0.3, 0.2, 0.0, 1.0])

    revived = revive_idle_cascade_levels(x, args, _compute_cascade_carnot_cycle_obj)

    state = parse_carnot_state_variables(np.asarray(revived), args)
    np.testing.assert_allclose(state.T_cond, [116.0, 111.0], atol=1e-9)
    np.testing.assert_allclose(state.T_evap, [84.0, 70.0], atol=1e-9)
    np.testing.assert_array_equal(
        _carnot_layout(args).unpack(np.asarray(revived))["x_heat_split"], [1.0, 1.0]
    )


def test_an_idle_level_is_revived_at_each_corner_of_its_profile():
    # An idle level placed in a flat stretch of its profile gets no heat
    # there: four pulp_mill seeds stopped with an evaporator idle between
    # 99.7 and 83.5 C. It is also offered at each corner of the background
    # profile and midway between corners, the other levels kept and every
    # condenser given all its available duty.
    from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
        _carnot_layout,
        parse_carnot_state_variables,
        revive_at_profile_corners,
    )

    args = _base_args(n_cond=2, n_evap=2, min_stage_lift=5.0)
    x = np.array([0.1, 0.1, 0.3, 0.2, 0.0, 1.0])

    starts = revive_at_profile_corners(x, args, _compute_cascade_carnot_cycle_obj)

    states = [parse_carnot_state_variables(np.asarray(s), args) for s in starts]
    np.testing.assert_allclose(
        sorted(tuple(state.T_cond) for state in states),
        [(111.0, 30.0), (111.0, 55.0), (111.0, 80.0), (111.0, 105.0), (130.0, 111.0)],
        atol=1e-9,
    )
    for state in states:
        np.testing.assert_allclose(state.T_evap, [84.0, 70.0], atol=1e-9)
    for start in starts:
        np.testing.assert_array_equal(
            _carnot_layout(args).unpack(np.asarray(start))["x_heat_split"], [1.0, 1.0]
        )


def test_corner_revivals_of_a_long_profile_are_thinned_to_a_bounded_count():
    # Every set of corners for two idle condensers on a profile of 100
    # temperatures is about 20,000 sets per evaporator corner, millions with
    # more idle levels: built before any is ranked, they can exhaust memory.
    # The sample cases need at most 1,653 (pulp_mill).
    from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
        _carnot_layout,
        revive_at_profile_corners,
    )

    T_cold = np.linspace(130.0, 30.0, 100)
    args = _base_args(
        n_cond=3, n_evap=2, T_cold=T_cold, H_cold=np.linspace(200.0, 0.0, 100)
    )
    design = SimpleNamespace(
        success=True,
        T_cond=[120.0, 110.0, 100.0],
        Q_cond=[100.0, 0.0, 0.0],
        Q_cond_he=None,
        T_evap=[80.0, 70.0],
        Q_evap=[50.0, 0.0],
        Q_evap_he=None,
    )

    starts = revive_at_profile_corners(
        np.zeros(_carnot_layout(args).size), args, lambda *_a, **_k: design
    )

    assert 0 < len(starts) <= 2_000


def test_a_design_with_no_duty_is_revived_at_the_corners_of_its_profiles():
    # A one-run search on basic_pinch fell from its warm start onto the
    # machine off, where no level carries duty, and stopped there: each
    # level carried no less than 1 % of nothing, so none was idle and no
    # revival restarted it (review finding 1). With no duty every level is
    # idle.
    from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
        _carnot_layout,
        revive_at_profile_corners,
    )

    args = _base_args(n_cond=1, n_evap=1)
    off = SimpleNamespace(
        success=True,
        T_cond=[120.0],
        Q_cond=[0.0],
        Q_cond_he=None,
        T_evap=[80.0],
        Q_evap=[0.0],
        Q_evap_he=None,
    )

    starts = revive_at_profile_corners(
        np.zeros(_carnot_layout(args).size), args, lambda *_a, **_k: off
    )

    assert len(starts) > 0


def test_a_carnot_heat_pump_also_starts_where_its_source_holds_its_duty():
    # The warm start puts the condensers at their most duty and the
    # evaporators at the bottom of the source: the largest lift. From there
    # a one-run search on basic_pinch fell onto the machine off. A second
    # start keeps the condensers and lifts the evaporators to where the
    # source above them holds the condensers' duty: here 80 kW, which the
    # source holds above 90 C (review finding 1).
    from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
        carnot_opt_setup,
        parse_carnot_state_variables,
    )

    # A one-run search: a search of several runs keeps its one start (below).
    args = _base_args(n_cond=1, n_evap=1, Q_heat_max=80.0, max_multi_start=1)

    starts, _bounds = carnot_opt_setup(args)

    states = [parse_carnot_state_variables(x, args) for x in np.atleast_2d(starts)]
    T_evap = [float(T) for state in states for T in state.T_evap]
    assert T_evap == pytest.approx([40.0, 90.0])


def test_a_carnot_heat_pump_search_of_several_runs_keeps_its_one_warm_start():
    # The second start is for a one-run search, which runs from one start
    # only. With several runs the restarts explore anyway, and the extra
    # start moved a budget-limited search: a two-period retrofit's Carnot
    # design went from 0.383 to 0.631 and its net benefit from 31,176 to
    # 23,956 $/y.
    from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
        carnot_opt_setup,
    )

    starts, _bounds = carnot_opt_setup(
        _base_args(n_cond=1, n_evap=1, Q_heat_max=80.0, max_multi_start=5)
    )

    assert np.atleast_2d(starts).shape[0] == 1


def test_a_carnot_search_also_starts_from_the_best_machine_with_fewer_levels():
    # basic_pinch refrigeration: three condensers stopped at 25.77 $/h where
    # two had reached 25.69; started from those two they reach 25.11.
    from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
        carnot_opt_setup,
    )
    from OpenPinch.analysis.heat_pumps.targeting.cascade_carnot import (
        _compute_cascade_carnot_cycle_obj as design_at,
    )

    fewer = design_at(
        np.array([0.3, 0.4, 0.6]), _base_args(n_cond=1, n_evap=1, max_multi_start=5)
    )
    args = _base_args(n_cond=3, n_evap=2, max_multi_start=5, fewer_levels=fewer)

    starts, _bounds = carnot_opt_setup(args)

    assert len(starts) == 2
    assert design_at(starts[-1], args).obj == pytest.approx(fewer.obj, rel=1e-9)


def test_the_cascade_carnot_search_revives_its_idle_levels(monkeypatch):
    # With seed 1 the default search on Four-stream-Yee-and-Grossmann-1990-1
    # stopped on one condenser of three and missed the best design by 13 %.
    # Revived where they were placed, then at their profiles' corners: four
    # pulp_mill seeds stopped up to 0.4 % short with an evaporator idle in a
    # flat stretch of the source profile.
    import OpenPinch.analysis.heat_pumps.optimisation_adapter as adapter
    from OpenPinch.analysis.heat_pumps.targeting import cascade_carnot
    from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
        revive_at_profile_corners,
        revive_idle_cascade_levels,
    )

    hooks = []

    def recording(**kwargs):
        hooks.append(kwargs.get("revive"))
        raise RuntimeError("stop")

    monkeypatch.setattr(adapter, "run_hpr_candidate_search", recording)

    with pytest.raises(RuntimeError, match="stop"):
        cascade_carnot.optimise_cascade_carnot_heat_pump_placement(
            _base_args(n_cond=2, n_evap=2)
        )

    assert hooks == [(revive_idle_cascade_levels, revive_at_profile_corners)]


def test_the_cascade_carnot_search_refines_with_sink_first_splits(monkeypatch):
    # A refrigerator's condenser at the ambient step reaches its sink duty
    # only near a split of 0: crude_preheat_train refrigeration stopped
    # about 5 % short of its best design at every seed.
    import OpenPinch.analysis.heat_pumps.optimisation_adapter as adapter
    from OpenPinch.analysis.heat_pumps.targeting import cascade_carnot
    from OpenPinch.analysis.heat_pumps.targeting._carnot_common import (
        refine_with_sink_first_splits,
    )

    hooks = []

    def recording(**kwargs):
        hooks.append(kwargs.get("refine"))
        raise RuntimeError("stop")

    monkeypatch.setattr(adapter, "run_hpr_candidate_search", recording)

    with pytest.raises(RuntimeError, match="stop"):
        cascade_carnot.optimise_cascade_carnot_heat_pump_placement(
            _base_args(n_cond=2, n_evap=2)
        )

    assert hooks == [refine_with_sink_first_splits]


def _solve_cycle(T_cond, Q_cond, T_evap, Q_evap, min_stage_lift):
    cycle = CascadeCarnotCycle()
    cycle.solve(
        T_cond=np.asarray(T_cond, dtype=float),
        T_evap=np.asarray(T_evap, dtype=float),
        duty_allocation=DutyAllocationRequest(
            heat=StageDutyRequest(
                Q_base=float(np.sum(Q_cond)),
                x_split=np.ones(len(Q_cond)),
                Q_available=np.asarray(Q_cond, dtype=float),
            ),
            cool=StageDutyRequest(Q_available=np.asarray(Q_evap, dtype=float)),
        ),
        eta_ii_hpr_carnot=0.6,
        eta_ii_he_carnot=0.0,
        args=SimpleNamespace(min_stage_lift=min_stage_lift),
    )
    return cycle


def test_cascade_carnot_cycle_penalises_a_stage_lifting_less_than_the_minimum():
    # The 100 to 97 C stage lifts 3 K of the 5 K minimum. It carries the
    # 60 kW the hot condenser delivers (the evaporator supplies more), so
    # its violation is 60 kW x (1 - 3/5), as a vapour compression stage's is.
    cycle = _solve_cycle([100.0, 97.0], [60.0, 40.0], [40.0], [1000.0], 5.0)

    assert cycle.solved
    assert cycle.Q_evap.sum() > 60.0
    np.testing.assert_allclose(cycle.penalty, [24.0, 0.0], atol=1e-9)


def test_idle_levels_in_a_narrow_gap_are_placed_and_penalised():
    # Two idle condensers between the active 100 C condenser and the 90 C
    # evaporator sit at equal ratios, about 3.3 K apart: under the 5 K
    # minimum, so the design is penalised and the search widens the gap.
    x = np.array([0.3, 0.05, 0.05, 0.5, 1.0, 0.0, 0.0])

    out = _compute_cascade_carnot_cycle_obj(
        x, _base_args(n_cond=3, n_evap=1, min_stage_lift=5.0)
    )
    unconstrained = _compute_cascade_carnot_cycle_obj(
        x, _base_args(n_cond=3, n_evap=1, min_stage_lift=0.0)
    )

    np.testing.assert_allclose(
        out.T_cond, [100.0, *_ratio_levels(100.0, 90.0, 2)], atol=1e-9
    )
    assert np.all(np.diff(np.r_[out.T_cond, out.T_evap]) > -5.0)
    assert out.feasibility_penalty > 0.0
    assert unconstrained.feasibility_penalty == 0.0


def test_cascade_carnot_cycle_penalises_a_condenser_below_the_next_evaporator():
    # A cascade stage lifts from one level to the next in layout order; a
    # 60 C condenser above a 70 C evaporator is a stage lifting -10 K.
    cycle = _solve_cycle([60.0], [100.0], [70.0], [1000.0], 5.0)

    assert cycle.solved
    # The recovered duty is 100 kW to the bounded scalar search tolerance.
    np.testing.assert_allclose(cycle.penalty, [100.0 * (1.0 + 10.0 / 5.0)], rtol=1e-4)


def test_a_carnot_level_without_duty_has_no_stream():
    # Placed idle levels no longer merge into an active level's stream.
    streams = get_carnot_hpr_cycle_streams(
        np.array([130.0, 125.0, 120.0]),
        np.array([0.0, 0.0, 100.0]),
        np.array([80.0, 75.0]),
        np.array([60.0, 0.0]),
        SimpleNamespace(dt_phase_change=1.0),
    )

    assert sorted(name for name, _ in streams.items()) == ["HP_C1", "HP_H1"]
    assert float(streams["HP_H1"].supply_temperature.value) == 120.0
