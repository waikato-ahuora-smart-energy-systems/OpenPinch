"""A Carnot heat pump lifts no more than ``HPR_MAX_CARNOT_LIFT`` (140 K).

A Carnot cycle has a COP at any lift, which no machine has. With nothing to
bound it, the guide's refrigeration example condensed at 271.7 degC from
-0.7 degC (COP 0.50) and its retrofit case chose a 178 K lift. The 140 K
limit the retired retrofit move had comes back on every Carnot target
(review finding 28, answer 2).
"""

from __future__ import annotations

from OpenPinch.domain.configuration_fields import USER_CONFIG_FIELD_SPECS


def test_the_maximum_carnot_lift_is_a_configuration_key_of_140_k():
    spec = USER_CONFIG_FIELD_SPECS["HPR_MAX_CARNOT_LIFT"]

    assert spec.default == 140.0
    assert spec.config_path == ("hpr", "max_carnot_lift")


def _cascade(T_cond, Q_cond, T_evap, Q_evap, max_lift):
    from types import SimpleNamespace

    import numpy as np

    from OpenPinch.analysis.heat_pumps.common.encoding import (
        DutyAllocationRequest,
        StageDutyRequest,
    )
    from OpenPinch.analysis.heat_pumps.cycles.carnot_cycles import CascadeCarnotCycle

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
        args=SimpleNamespace(min_stage_lift=0.0, max_carnot_lift=max_lift),
    )
    return cycle


def test_a_cascade_stage_lifting_more_than_the_maximum_is_penalised():
    # 200 C from 40 C is a 160 K stage against 140 K. It carries the smaller
    # of the condenser's 100 kW and the evaporator's duty (100 kW less the
    # work), so its violation is that duty x (160/140 - 1).
    import numpy as np

    lifted = _cascade([200.0], [100.0], [40.0], [1000.0], 140.0)
    within = _cascade([140.0], [100.0], [40.0], [1000.0], 140.0)

    carried = min(100.0, float(lifted.Q_evap.sum()))
    np.testing.assert_allclose(lifted.penalty, [carried * (160.0 / 140.0 - 1.0)])
    np.testing.assert_allclose(within.penalty, [0.0])


def test_a_parallel_heat_pump_lifting_more_than_the_maximum_is_penalised():
    from types import SimpleNamespace

    import numpy as np

    from OpenPinch.analysis.heat_pumps.common.encoding import (
        DutyAllocationRequest,
        StageDutyRequest,
    )
    from OpenPinch.analysis.heat_pumps.cycles.carnot_cycles import (
        ParallelCarnotCycles,
    )

    cycle = ParallelCarnotCycles()
    cycle.solve(
        T_cond=np.array([200.0, 120.0]),
        T_evap=np.array([40.0, 40.0]),
        duty_allocation=DutyAllocationRequest(
            heat=StageDutyRequest(
                Q_base=200.0,
                x_split=np.ones(2),
                Q_available=np.array([100.0, 100.0]),
            ),
            cool=StageDutyRequest(Q_available=np.array([1000.0, 1000.0])),
        ),
        eta_ii_hpr_carnot=0.6,
        eta_ii_he_carnot=0.0,
        args=SimpleNamespace(min_stage_lift=0.0, max_carnot_lift=140.0),
    )

    # The 160 K heat pump carries its evaporator's duty (less than its
    # condenser's) past the limit; the 80 K one is within it.
    assert cycle.penalty[0] > 0.0
    assert cycle.penalty[1] == 0.0


def test_a_targets_inputs_carry_the_configured_maximum_lift():
    import numpy as np

    from OpenPinch.analysis.heat_pumps.common.preprocessing import (
        construct_HPRTargetInputs,
    )
    from OpenPinch.domain.configuration import Configuration

    args = construct_HPRTargetInputs(
        Q_hpr_target=100.0,
        T_vals=np.array([150.0, 100.0, 50.0]),
        H_hot=np.array([0.0, -50.0, -200.0]),
        H_cold=np.array([200.0, 50.0, 0.0]),
        config=Configuration(),
    )

    assert args.max_carnot_lift == 140.0


def _hot_sink_cold_source(options):
    from OpenPinch import PinchProblem

    def quantity(value, unit):
        return {"value": value, "unit": unit}

    def stream(name, supply, target, heat_flow):
        return {
            "zone": "Plant",
            "name": name,
            "t_supply": quantity(supply, "degC"),
            "t_target": quantity(target, "degC"),
            "heat_flow": quantity(heat_flow, "kW"),
            "dt_cont": quantity(5.0, "delta_degC"),
            "htc": quantity(1.0, "kW/m^2/delta_degC"),
        }

    def utility(name, kind, supply, target, price):
        return {
            "name": name,
            "type": kind,
            "t_supply": quantity(supply, "degC"),
            "t_target": quantity(target, "degC"),
            "dt_cont": quantity(2.5, "delta_degC"),
            "price": quantity(price, "$/MWh"),
            "htc": quantity(1.0, "kW/m^2/delta_degC"),
            "heat_flow": None,
        }

    return PinchProblem(
        source={
            "streams": [
                stream("C1", 280.0, 300.0, 100.0),
                stream("H1", 30.0, 20.0, 1000.0),
            ],
            "utilities": [
                utility("HPS", "Hot", 400.0, 399.9, 30.0),
                utility("CW", "Cold", 5.0, 10.0, 5.0),
            ],
            "options": options,
        }
    )


def test_a_carnot_target_that_must_lift_more_than_the_maximum_is_refused():
    # Heat is wanted at 280 to 300 C and the only source is at 20 to 30 C:
    # one stage lifts over 250 K. Heat at three times the electricity price
    # pays for that lift, so only the limit refuses it.
    import pytest

    options = {"COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE": 3.0}
    unlimited = _hot_sink_cold_source(options | {"HPR_MAX_CARNOT_LIFT": None})
    limited = _hot_sink_cold_source(options)

    unlimited.target.carnot_heat_pump(
        condensers=1, evaporators=1, maximum_restarts=0, maximum_evaluations=50
    )
    with pytest.warns(UserWarning, match="have no machine"):
        refused = limited.target.carnot_heat_pump(
            condensers=1, evaporators=1, maximum_restarts=0, maximum_evaluations=50
        )
    assert "found no heat pump design" in refused.no_machine_reason


def test_a_vapour_compression_seed_is_searched_without_the_carnot_limit():
    # The Carnot seed of a vapour compression search is a starting point, not
    # a Carnot target: refused for its lift, it left the search unseeded.
    import numpy as np

    from OpenPinch.analysis.heat_pumps.common.preprocessing import (
        construct_HPRTargetInputs,
    )
    from OpenPinch.analysis.heat_pumps.optimisation_adapter import (
        initialise_hpr_seed,
    )
    from OpenPinch.domain.configuration import Configuration

    args = construct_HPRTargetInputs(
        Q_hpr_target=100.0,
        T_vals=np.array([150.0, 100.0, 50.0]),
        H_hot=np.array([0.0, -50.0, -200.0]),
        H_cold=np.array([200.0, 50.0, 0.0]),
        config=Configuration(),
    ).model_copy(update={"initialise_simulated_cycle": True})
    seen = []

    initialise_hpr_seed(lambda seed_args: seen.append(seed_args.max_carnot_lift), args)

    assert seen == [None]
    assert args.max_carnot_lift == 140.0


def test_a_final_carnot_design_lifting_more_than_the_maximum_is_refused():
    # The penalty steers the search, but a Carnot design keeps its penalty,
    # so a final design still over the limit was accepted (raised by the
    # review of #604).
    import numpy as np

    from OpenPinch.analysis.heat_pumps.common.bundles import HPRBackendResult
    from OpenPinch.analysis.heat_pumps.optimisation_adapter import (
        reject_penalised_design,
    )
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    from .helpers import _base_args

    args = _base_args(
        hpr_type=HeatPumpAndRefrigerationCycle.CascadeCarnot.value,
        Q_hpr_target=100.0,
    )
    design = HPRBackendResult(
        obj=0.5,
        utility_tot=0.5,
        w_net=0.5,
        Q_ext_heat=0.0,
        Q_ext_cold=0.0,
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
        Q_cond=np.array([100.0]),
        Q_evap=np.array([50.0]),
    ).with_updates(carnot_lift_excess=10.0)

    rejected = reject_penalised_design(design, args)

    assert not rejected.success
    assert "HPR_MAX_CARNOT_LIFT" in rejected.failure_reason


def test_a_cascade_carnot_result_carries_its_excess_over_the_maximum_lift():
    # The final check reads the excess from the result, not the penalty: a
    # Carnot design keeps its penalty (raised by the review of #604).
    import numpy as np

    from OpenPinch.analysis.heat_pumps.targeting.cascade_carnot import (
        _compute_cascade_carnot_cycle_obj,
    )

    from .helpers import _base_args

    def excess(max_lift):
        args = _base_args(n_cond=1, n_evap=1, period_idx=0, max_carnot_lift=max_lift)
        out = _compute_cascade_carnot_cycle_obj(np.array([0.7, 0.0, 1.0]), args)
        assert out.success
        return out.carnot_lift_excess

    assert excess(5.0) > 0.0
    assert excess(None) == 0.0


def test_a_zero_maximum_lift_is_refused_not_taken_as_no_limit():
    # None is the no-limit value; a limit of 0 switched the limit off
    # (raised by the review of #604).
    import pytest

    from OpenPinch.domain.configuration import Configuration

    with pytest.raises(ValueError, match="HPR_MAX_CARNOT_LIFT"):
        Configuration(options={"HPR_MAX_CARNOT_LIFT": 0.0})


def test_a_reused_cycle_solved_without_a_limit_reports_no_excess():
    # The excess was set only under a limit, so a cycle solved again with
    # None kept the earlier solve's (raised by the review of #604).
    from types import SimpleNamespace

    import numpy as np

    from OpenPinch.analysis.heat_pumps.common.encoding import (
        DutyAllocationRequest,
        StageDutyRequest,
    )
    from OpenPinch.analysis.heat_pumps.cycles.carnot_cycles import (
        CascadeCarnotCycle,
        ParallelCarnotCycles,
    )

    for cycle in (CascadeCarnotCycle(), ParallelCarnotCycles()):
        for max_lift in (140.0, None):
            cycle.solve(
                T_cond=np.array([200.0]),
                T_evap=np.array([40.0]),
                duty_allocation=DutyAllocationRequest(
                    heat=StageDutyRequest(
                        Q_base=100.0,
                        x_split=np.ones(1),
                        Q_available=np.array([100.0]),
                    ),
                    cool=StageDutyRequest(Q_available=np.array([1000.0])),
                ),
                eta_ii_hpr_carnot=0.6,
                eta_ii_he_carnot=0.0,
                args=SimpleNamespace(min_stage_lift=0.0, max_carnot_lift=max_lift),
            )
            if max_lift is not None:
                assert cycle.lift_excess > 0.0
        assert cycle.lift_excess == 0.0, type(cycle).__name__
