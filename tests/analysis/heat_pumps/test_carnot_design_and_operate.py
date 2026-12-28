"""A shared multiperiod Carnot target is one machine, designed and operated.

A shared Carnot design tied every period to one vector of numbers: on the
crude preheat train 289.3 against 275.8 kW of weighted work with periods
solved alone (1x1), 243.9 against 216.0 (2x2) (review finding 34). Decided
2026-12-08 (row 10.5): as vapour compression, install each level's peak
duty and the peak work, and run each period within that machine, between
``HPR_TURNDOWN_DUTY`` and its size, or idle.
"""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps._multiperiod.carnot import (
    CarnotMachine,
    carnot_shortfall,
    installed_carnot_machine,
)
from OpenPinch.analysis.heat_pumps.common.bundles import HPRBackendResult


def _period(q_cond, q_evap, work, *, success=True) -> HPRBackendResult:
    return HPRBackendResult(
        obj=1.0,
        utility_tot=0.0,
        w_net=work,
        Q_ext_heat=0.0,
        Q_ext_cold=0.0,
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
        Q_cond=np.asarray(q_cond, dtype=float),
        Q_evap=np.asarray(q_evap, dtype=float),
        success=success,
    )


def test_a_carnot_machine_is_installed_at_each_levels_peak_and_the_peak_work():
    periods = [
        _period([100.0, 20.0], [60.0], 60.0),
        _period([80.0, 50.0], [90.0], 40.0),
        _period([500.0, 500.0], [500.0], 500.0, success=False),
    ]

    machine = installed_carnot_machine(periods)

    # A period whose own design failed sizes nothing.
    assert machine == CarnotMachine(
        condenser_duties=(100.0, 50.0), evaporator_duties=(90.0,), work=60.0
    )
    assert machine.work == pytest.approx(60.0)


@pytest.mark.parametrize(
    ("q_cond", "q_evap", "work", "expected"),
    [
        # Fits: every level within its size, the second idle.
        ([100.0, 0.0], [90.0], 60.0, 0.0),
        # The first condenser level 10 % over its size; the second idle.
        ([110.0, 0.0], [90.0], 60.0, 0.1),
        # The second level runs at 10 % of its size, 0.1 inside a 0.25
        # turndown (the nearer of off and the turndown), and the work is 10 %
        # over.
        ([100.0, 5.0], [90.0], 66.0, 0.2),
    ],
)
def test_a_carnot_operation_is_measured_against_the_installed_machine(
    q_cond, q_evap, work, expected
):
    machine = CarnotMachine(
        condenser_duties=(100.0, 50.0), evaporator_duties=(90.0,), work=60.0
    )

    gap = carnot_shortfall(_period(q_cond, q_evap, work), machine, turndown=0.25)

    assert gap == pytest.approx(expected, abs=1e-12)


def _stub_carnot(x, args, **_kwargs) -> HPRBackendResult:
    """A one-level Carnot period whose duty is 200 x[0] kW, cheaper the more
    it serves."""
    duty = 200.0 * float(x[0])
    result = _period([duty], [0.75 * duty], 0.25 * duty)
    return result.with_updates(obj=1.0 - duty / 400.0)


def test_a_period_runs_the_installed_carnot_machine_within_its_sizes():
    from OpenPinch.analysis.heat_pumps._multiperiod.carnot import (
        operate_installed_carnot,
    )
    from OpenPinch.contracts.hpr import HPRSearchBudget

    from .test_hpr_component_capital import _target_inputs

    args = _target_inputs({"HPR_TURNDOWN_DUTY": 0.25})
    args.max_multi_start = 1
    args.search_budget = HPRSearchBudget(maximum_evaluations=6)
    machine = CarnotMachine(
        condenser_duties=(100.0,), evaporator_duties=(75.0,), work=25.0
    )

    # Its own design (200 kW) needs twice the machine; 80 kW fits.
    result = operate_installed_carnot(
        machine,
        objective=_stub_carnot,
        initial_points=np.array([[1.0], [0.4]]),
        bounds=[(0.0, 1.0)],
        args=args,
    )

    assert result.success
    assert carnot_shortfall(result, machine, turndown=0.25) <= 1e-6
    assert float(result.Q_cond[0]) == pytest.approx(80.0, abs=20.0 + 1e-6)


def test_a_priced_period_ranks_its_operations_on_their_operating_cost(monkeypatch):
    # Under total annualised cost each candidate's objective carries the
    # capital its own sizes would need; the installed machine's capital is
    # sunk, so its operations are ranked on what they cost to run.
    import OpenPinch.analysis.heat_pumps._multiperiod.carnot as carnot

    from .test_hpr_component_capital import _target_inputs

    asked = {}
    monkeypatch.setattr(carnot, "operate_within", lambda **kwargs: asked.update(kwargs))
    carnot.operate_installed_carnot(
        CarnotMachine(condenser_duties=(100.0,), evaporator_duties=(75.0,), work=25.0),
        objective=None,
        initial_points=None,
        bounds=[(0.0, 1.0)],
        args=_target_inputs({"HPR_OBJECTIVE": "total_annualised_cost"}),
    )

    running = _costed(100.0, operating=1000.0, components=True)
    assert asked["cost"](running) == pytest.approx(1000.0)


def test_a_payback_period_operates_on_its_costs_with_its_load_fixed(monkeypatch):
    # Its own payback fails a period that saves nothing alone; as for vapour
    # compression the year is judged on its summed saving, and each period
    # runs on its costs (Codex review of #765).
    import OpenPinch.analysis.heat_pumps._multiperiod.carnot as carnot

    from .test_hpr_component_capital import _target_inputs

    asked = {}
    monkeypatch.setattr(carnot, "operate_within", lambda **kwargs: asked.update(kwargs))
    carnot.operate_installed_carnot(
        CarnotMachine(condenser_duties=(100.0,), evaporator_duties=(75.0,), work=25.0),
        objective=None,
        initial_points=None,
        bounds=[(0.0, 1.0)],
        args=_target_inputs({"HPR_OBJECTIVE": "payback"}),
    )

    assert asked["args"].objective == "total_annualised_cost"
    assert asked["args"].enforce_heating_duty


def test_a_priced_operation_needing_more_area_than_installed_does_not_fit(
    monkeypatch,
):
    # At another period's temperatures an operation within the installed
    # duties and work can need more area: 12 m2 of condenser against 7.5
    # installed is 60 % over, and the capital priced is the installed area's
    # (Codex review of #781).
    import OpenPinch.analysis.heat_pumps._multiperiod.carnot as carnot
    from OpenPinch.analysis.heat_pumps.common.capital import (
        CompressorDuty,
        MachineComponents,
    )

    from .test_hpr_component_capital import _target_inputs

    asked = {}
    monkeypatch.setattr(carnot, "operate_within", lambda **kwargs: asked.update(kwargs))
    carnot.operate_installed_carnot(
        CarnotMachine(
            condenser_duties=(100.0,),
            evaporator_duties=(75.0,),
            work=25.0,
            components=MachineComponents(
                compressors=(CompressorDuty("R134a", 0.0, 25.0),),
                exchanger_areas=(7.5, 5.0, 0.0, 0.0),
            ),
        ),
        objective=None,
        initial_points=None,
        bounds=[(0.0, 1.0)],
        args=_target_inputs({"HPR_OBJECTIVE": "total_annualised_cost"}),
    )

    operation = _priced([100.0], [75.0], 25.0, (12.0, 5.0, 0.0, 0.0))
    assert asked["shortfall"](operation) == pytest.approx(0.6)


@pytest.mark.parametrize("cycle", ["CascadeCarnot", "ParallelCarnot"])
def test_a_periods_own_carnot_design_is_searched_as_a_one_period_target(
    monkeypatch, cycle
):
    # The one-period target revives idle levels and shares duty out from the
    # sink's end; a period of a shared machine was searched without either,
    # and two equal periods cost 6.8 % more than one (C-12). Three parallel
    # units, never revived, cost 3 % more than they need.
    import OpenPinch.analysis.heat_pumps.optimisation_adapter as adapter
    from OpenPinch.analysis.heat_pumps._multiperiod import setup
    from OpenPinch.analysis.heat_pumps.targeting import cascade_carnot, parallel_carnot
    from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

    from .helpers import _base_args

    one_period_target = {
        "CascadeCarnot": cascade_carnot.optimise_cascade_carnot_heat_pump_placement,
        "ParallelCarnot": parallel_carnot.optimise_parallel_carnot_heat_pump_placement,
    }[cycle]
    passed = []

    def recording(**kwargs):
        passed.append({step: kwargs.get(step) for step in ("revive", "refine")})
        raise RuntimeError("stop")

    monkeypatch.setattr(adapter, "run_hpr_candidate_search", recording)
    monkeypatch.setattr(setup, "run_hpr_candidate_search", recording)
    args = _base_args(n_cond=2, n_evap=2)

    with pytest.raises(RuntimeError, match="stop"):
        one_period_target(args)
    with pytest.raises(RuntimeError, match="stop"):
        setup.period_design_search(HeatPumpAndRefrigerationCycle[cycle].value)(
            objective=None, initial_points=None, bounds=[], args=args
        )

    one_period, shared = passed
    assert one_period["revive"] is not None
    assert shared == one_period


def test_a_shared_carnot_target_is_one_installed_machine_run_in_each_period():
    # Invariants, not numbers: a small search lands differently by platform.
    from OpenPinch import PinchProblem

    problem = PinchProblem(
        "OpenPinch/tutorials/sample_cases/crude_preheat_train_multiperiod.json",
        project_name="Crude HPR",
    )
    target = problem.target.carnot_heat_pump(
        period_id="base",
        load_fraction=0.25,
        condensers=1,
        evaporators=1,
        maximum_restarts=1,
        maximum_iterations=20,
        maximum_evaluations=50,
        options={
            "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
            "COSTING_HPR_PRICE_RATIO_HEAT_TO_ELE": 1.0,
        },
    )

    details = target.hpr_details
    # The design is the installed machine: each level's duty, then the work.
    machine = CarnotMachine(
        condenser_duties=tuple(details.design_vector[:1]),
        evaporator_duties=tuple(details.design_vector[1:2]),
        work=float(details.design_vector[2]),
    )
    assert len(details.design_vector) == 3
    for output in details.period_outputs.values():
        ran = _period(output["Q_cond"], output["Q_evap"], output["w_net"])
        assert carnot_shortfall(ran, machine, turndown=0.25) <= 1e-6


def test_a_period_runs_a_machine_when_it_serves_duty_whatever_its_work():
    # A parallel Carnot cycle recovers heat at zero net work, and a Carnot
    # cycle at a negative lift gives work: both run a machine. Sizing kept
    # only positive work and called such designs no heat pump (Codex review
    # of #710).
    from OpenPinch.analysis.heat_pumps._multiperiod.carnot import runs_a_machine

    recovers = _period([40.0], [40.0], 0.0)
    gives_work = _period([30.0], [35.0], -5.0)
    idle = _period([0.0], [0.0], 0.0)

    assert runs_a_machine(recovers)
    assert runs_a_machine(gives_work)
    assert not runs_a_machine(idle)
    assert installed_carnot_machine([recovers, gives_work]) == CarnotMachine(
        condenser_duties=(40.0,), evaporator_duties=(40.0,), work=0.0
    )


def test_a_cascade_levels_duty_includes_its_recovery_and_engine_duty():
    # A cascade Carnot target's Q_cond and Q_evap are its heat pumping only;
    # its recovery and heat engine duties are Q_cond_he and Q_evap_he, and
    # the level carries both (Codex review of #710).
    period = _period([30.0], [25.0], 5.0).with_updates(
        Q_cond_he=np.array([20.0]), Q_evap_he=np.array([20.0])
    )

    machine = installed_carnot_machine([period])
    smaller = CarnotMachine(
        condenser_duties=(40.0,), evaporator_duties=(45.0,), work=5.0
    )

    assert machine == CarnotMachine(
        condenser_duties=(50.0,), evaporator_duties=(45.0,), work=5.0
    )
    # 50 kW on a 40 kW condenser level: 25 % over.
    assert carnot_shortfall(period, smaller, turndown=0.25) == pytest.approx(0.25)


def test_a_smaller_carnot_design_still_starts_at_the_other_periods_duties(
    monkeypatch,
):
    # As for vapour compression: a Carnot design holds its condenser duty as
    # a fraction of its period's available duty, so the base's 50 kW design
    # read in the 80 kW peak serves 80 kW, over the installed 50 kW level.
    # The peak's operation also starts from the base's design at its 50 kW.
    import OpenPinch.analysis.heat_pumps._multiperiod.carnot as carnot
    import OpenPinch.analysis.heat_pumps._multiperiod.design_and_operate as dao
    from OpenPinch.analysis.heat_pumps._multiperiod.setup import (
        multiperiod_same_duty_point,
    )
    from OpenPinch.analysis.heat_pumps.targeting.cascade_carnot import (
        _compute_cascade_carnot_cycle_obj,
    )

    from .test_design_and_operate import _inputs

    args = _inputs(evaluations=1, HPR_SIZE_SEARCH_EVALUATIONS=0)
    base, peak = (case.args for case in args.period_cases)
    f_obj = _compute_cascade_carnot_cycle_obj
    designs = {
        id(base): np.array([0.1, 0.3, 1.0]),
        id(peak): np.array([0.1, 0.3, 0.3]),
    }
    starts = {}

    def own_design(_f_obj, _x0, _bnds, period_args):
        point = designs[id(period_args)]
        return point, f_obj(point, period_args)

    def record_starts(_machine, **kwargs):
        starts[id(kwargs["args"])] = kwargs["initial_points"]
        return HPRBackendResult.failure(reason="stubbed operation")

    monkeypatch.setattr(dao, "_solve_alone", own_design)
    monkeypatch.setattr(carnot, "operate_installed_carnot", record_starts)

    carnot.design_and_operate_carnot(
        f_obj=f_obj,
        x0_ls=None,
        bnds=[(0.0, 1.0)] * 3,
        args=args,
        same_duty_point=multiperiod_same_duty_point(args.hpr_type),
    )

    duties = [float(f_obj(point, peak).Q_cond[0]) for point in starts[id(peak)]]
    assert any(duty == pytest.approx(50.0, rel=1e-6) for duty in duties)


@pytest.mark.parametrize(
    ("operated_obj", "operated_ok", "runs"),
    [(0.3, True, True), (0.8, True, False), (0.3, False, False)],
)
def test_a_period_runs_the_machine_only_where_it_costs_less_than_idling(
    operated_obj, operated_ok, runs
):
    # An operation that fits but costs more than leaving the machine off was
    # kept because it succeeded, and only the whole year was compared with
    # every period idle (Codex review of #710).
    from OpenPinch.analysis.heat_pumps._multiperiod.carnot import cheaper_of

    operated = _period([50.0], [40.0], 10.0, success=operated_ok).with_updates(
        obj=operated_obj
    )
    idle = _period([0.0], [0.0], 0.0).with_updates(obj=0.5)

    chosen = cheaper_of(operated, idle)

    assert (chosen is operated) is runs
    assert (chosen is idle) is not runs


def test_a_shared_carnot_year_is_its_cost_over_its_targeted_duty(monkeypatch):
    # Decided 2026-12-14: the year sums each period's cost (its per-kW ratio
    # times its duty); an average of the ratios let the 10 kW period's
    # kilowatts count ten times the 100 kW period's.
    result = _two_period_carnot_year(
        monkeypatch, operated={100.0: 0.2, 10.0: 0.8}, idle={100.0: 1.0, 10.0: 1.0}
    )

    assert float(result.obj) == pytest.approx((0.2 * 100.0 + 0.8 * 10.0) / 110.0)


def _two_period_carnot_year(monkeypatch, operated, idle):
    """A shared Carnot design over a 100 kW and a 10 kW period, each period's
    operation and idle objective given by its duty, with no size search."""
    import OpenPinch.analysis.heat_pumps._multiperiod.carnot as carnot
    import OpenPinch.analysis.heat_pumps._multiperiod.design_and_operate as dao
    from OpenPinch.analysis.heat_pumps.common import preprocessing as hp_pre
    from OpenPinch.analysis.heat_pumps.common.bundles import (
        HPRPeriodCase,
        MultiPeriodHPRTargetInputs,
    )
    from OpenPinch.domain.configuration import Configuration

    def args_for(duty):
        return hp_pre.construct_HPRTargetInputs(
            Q_hpr_target=duty,
            T_vals=np.array([120.0, 80.0, 40.0]),
            H_hot=np.array([0.0, -50.0, -100.0]),
            H_cold=np.array([100.0, 50.0, 0.0]),
            config=Configuration(
                options={
                    "HPR_N_COND": 1,
                    "HPR_N_EVAP": 1,
                    "HPR_SIZE_SEARCH_EVALUATIONS": 0,
                }
            ),
        )

    def running(duty, obj):
        return _period([duty], [0.75 * duty], 0.25 * duty).with_updates(obj=obj)

    monkeypatch.setattr(
        dao,
        "_solve_alone",
        lambda _f, _x0, _b, args: (np.array([1.0]), running(args.Q_hpr_target, 0.5)),
    )
    monkeypatch.setattr(
        dao, "_idle", lambda _f, _off, args: running(0.0, idle[args.Q_hpr_target])
    )
    monkeypatch.setattr(
        carnot,
        "operate_installed_carnot",
        lambda _machine, **kwargs: running(
            kwargs["args"].Q_hpr_target, operated[kwargs["args"].Q_hpr_target]
        ),
    )
    cases = [
        HPRPeriodCase(period_id=name, period_idx=idx, weight=0.5, args=args_for(duty))
        for idx, (name, duty) in enumerate([("big", 100.0), ("small", 10.0)])
    ]
    args = MultiPeriodHPRTargetInputs(
        search_budget=cases[0].args.search_budget,
        period_cases=cases,
        selected_period_id="big",
        selected_period_idx=0,
        hpr_type=cases[0].args.hpr_type,
        max_multi_start=1,
        bb_minimiser=cases[0].args.bb_minimiser,
    )
    return carnot.design_and_operate_carnot(
        f_obj=None, x0_ls=None, bnds=[(0.0, 1.0)], args=args
    )


def test_a_shared_carnot_year_with_every_period_idle_is_no_heat_pump(monkeypatch):
    # Running costs more than idling in both periods, so every period idles.
    # The year without a machine was an average of the idle ratios (0.6),
    # dearer than the same idle year summed over its duty (39 / 110).
    from OpenPinch.analysis.heat_pumps.common.bundles import ZERO_USEFUL_DUTY_REASON

    result = _two_period_carnot_year(
        monkeypatch, operated={100.0: 0.5, 10.0: 1.0}, idle={100.0: 0.3, 10.0: 0.9}
    )

    assert not result.success
    assert result.failure_reason == ZERO_USEFUL_DUTY_REASON


def _priced(q_cond, q_evap, work, areas) -> HPRBackendResult:
    """A period whose Carnot design is priced: its motor at its work and its
    condenser, evaporator, air cooler and air heater areas (m2)."""
    from OpenPinch.analysis.heat_pumps.common.capital import (
        CompressorDuty,
        MachineComponents,
    )

    return _period(q_cond, q_evap, work).with_updates(
        hpr_machine_components=(
            MachineComponents(
                compressors=(CompressorDuty("R134a", 0.0, work),),
                exchanger_areas=areas,
            ),
        )
    )


def test_a_priced_carnot_machine_installs_its_peak_motor_and_areas():
    # Decided 2026-12-15 (decision 6): a shared Carnot design prices its
    # machine as vapour compression's is, its motor at the peak work and
    # each exchanger at the largest area any period's own design needs.
    from OpenPinch.analysis.heat_pumps.common.capital import (
        CompressorDuty,
        MachineComponents,
    )

    machine = installed_carnot_machine(
        [
            _priced([100.0], [60.0], 60.0, (10.0, 5.0, 0.0, 1.0)),
            _priced([80.0], [90.0], 40.0, (8.0, 7.0, 2.0, 0.0)),
        ]
    )

    assert machine.components == MachineComponents(
        compressors=(CompressorDuty("R134a", 0.0, 60.0),),
        exchanger_areas=(10.0, 7.0, 2.0, 1.0),
    )


def test_a_resized_carnot_machine_scales_its_motor_and_areas_with_its_duties():
    # The size search resizes each level and the work. Its motor follows the
    # work, and each side's exchangers follow that side's installed duty:
    # condenser levels 100 + 50 kW resized to 50 + 50 are 2/3 of the duty.
    from OpenPinch.analysis.heat_pumps._multiperiod.carnot import _scaled
    from OpenPinch.analysis.heat_pumps.common.capital import (
        CompressorDuty,
        MachineComponents,
    )

    machine = CarnotMachine(
        condenser_duties=(100.0, 50.0),
        evaporator_duties=(90.0,),
        work=60.0,
        components=MachineComponents(
            compressors=(CompressorDuty("R134a", 0.0, 60.0),),
            exchanger_areas=(10.0, 9.0, 2.0, 3.0),
        ),
    )

    resized = _scaled(machine, (0.5, 1.0, 0.5, 0.5)).components

    assert resized.compressors[0].shaft_power == pytest.approx(30.0)
    assert resized.exchanger_areas == pytest.approx((20.0 / 3.0, 4.5, 4.0 / 3.0, 1.5))


# Each period's design: its duty (kW), work (kW), areas (m2), the operating
# cost of running the installed machine and of leaving it off ($/y).
_PRICED_PERIODS = {
    100.0: (25.0, (10.0, 5.0, 0.0, 0.0), 1000.0, 50_000.0),
    # Off costs less than running plus this period's own capital (about
    # 2,800 $/y), more than running alone.
    10.0: (2.5, (1.0, 0.5, 0.0, 0.0), 100.0, 1_000.0),
}
# Annualised over installed capital.
_ANNUALISING = 0.1


def _costed(duty, *, operating, components=None):
    """A Carnot period priced under its capital: its operating cost and, when
    it has components, their capital."""
    from OpenPinch.analysis.heat_pumps.common.capital import installed_capital
    from OpenPinch.domain.value import Value

    work, areas, _, _ = _PRICED_PERIODS.get(duty, (0.0, (0.0,) * 4, 0.0, 0.0))
    result = _priced([duty], [0.75 * duty], work if components else 0.0, areas)
    capital = installed_capital(result.hpr_machine_components[0]) if components else 0
    return result.with_updates(
        obj=operating + _ANNUALISING * capital,
        feasibility_penalty=0.0,
        hpr_operating_cost=Value(operating, "$/y"),
        hpr_capital_cost=Value(capital, "$"),
        hpr_annualized_capital_cost=Value(_ANNUALISING * capital, "$/y"),
        hpr_machine_capital_costs=(capital,),
        hpr_machine_annualized_capital_costs=(_ANNUALISING * capital,),
        hpr_total_annualized_cost=Value(operating + _ANNUALISING * capital, "$/y"),
    )


def _priced_args(duty, options):
    from OpenPinch.analysis.heat_pumps.common import preprocessing as hp_pre
    from OpenPinch.domain.configuration import Configuration

    return hp_pre.construct_HPRTargetInputs(
        Q_hpr_target=duty,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=np.array([0.0, -50.0, -100.0]),
        H_cold=np.array([100.0, 50.0, 0.0]),
        config=Configuration(
            options={
                "HPR_N_COND": 1,
                "HPR_N_EVAP": 1,
                "HPR_SIZE_SEARCH_EVALUATIONS": 0,
                **options,
            }
        ),
    )


def _two_period_priced_year(monkeypatch, options, per_kw=None, penalties=None):
    """A shared Carnot design over a 100 kW and a 10 kW period, equally
    weighted, each period's own design and operation priced
    (``_PRICED_PERIODS``), with no size search. ``per_kw`` gives, by duty,
    a per-kW objective's (operated, idle) values; ``penalties``, by duty, the
    $/y penalty a period's operation carries (none by default)."""
    import OpenPinch.analysis.heat_pumps._multiperiod.carnot as carnot
    import OpenPinch.analysis.heat_pumps._multiperiod.design_and_operate as dao
    from OpenPinch.analysis.heat_pumps.common.bundles import (
        HPRPeriodCase,
        MultiPeriodHPRTargetInputs,
    )

    def args_for(duty):
        return _priced_args(duty, options)

    def own(duty):
        result = _costed(
            duty, operating=_PRICED_PERIODS[duty][2], components=True
        ).with_updates(feasibility_penalty=(penalties or {}).get(duty, 0.0))
        return result if per_kw is None else result.with_updates(obj=per_kw[duty][0])

    def off(duty):
        result = _costed(0.0, operating=_PRICED_PERIODS[duty][3])
        return result if per_kw is None else result.with_updates(obj=per_kw[duty][1])

    monkeypatch.setattr(
        dao,
        "_solve_alone",
        lambda _f, _x0, _b, args: (np.array([1.0]), own(args.Q_hpr_target)),
    )
    monkeypatch.setattr(dao, "_idle", lambda _f, _off, args: off(args.Q_hpr_target))
    monkeypatch.setattr(
        carnot,
        "operate_installed_carnot",
        lambda _machine, **kwargs: own(kwargs["args"].Q_hpr_target),
    )
    cases = [
        HPRPeriodCase(period_id=name, period_idx=idx, weight=0.5, args=args_for(duty))
        for idx, (name, duty) in enumerate([("big", 100.0), ("small", 10.0)])
    ]
    args = MultiPeriodHPRTargetInputs(
        search_budget=cases[0].args.search_budget,
        period_cases=cases,
        selected_period_id="big",
        selected_period_idx=0,
        hpr_type=cases[0].args.hpr_type,
        max_multi_start=1,
        bb_minimiser=cases[0].args.bb_minimiser,
    )
    return carnot.design_and_operate_carnot(
        f_obj=None, x0_ls=None, bnds=[(0.0, 1.0)], args=args
    )


def _installed_capital() -> float:
    """The capital of the machine both periods' designs fit: the 100 kW
    period's motor and areas."""
    from OpenPinch.analysis.heat_pumps.common.capital import installed_capital

    return installed_capital(
        _costed(100.0, operating=0.0, components=True).hpr_machine_components[0]
    )


def test_a_shared_carnot_year_under_total_annualised_cost_pays_its_installed_capital(
    monkeypatch,
):
    # The year's operation at the period weights plus the installed
    # machine's annualised capital; it refused this objective before. The
    # capital is sunk once installed, so the small period runs (100 against
    # 1,000 $/y off), not idles for its own design's capital.
    result = _two_period_priced_year(
        monkeypatch, {"HPR_OBJECTIVE": "total_annualised_cost"}
    )

    capital = _installed_capital()
    assert float(result.obj) == pytest.approx(
        0.5 * 1000.0 + 0.5 * 100.0 + _ANNUALISING * capital
    )
    assert float(result.weighted_output.hpr_capital_cost.to("$").value) == (
        pytest.approx(capital)
    )


def test_a_shared_carnot_payback_is_its_installed_capital_over_the_years_saving(
    monkeypatch,
):
    # As for vapour compression: each period's saving on its operating cost
    # with no heat pump, at its weight; it refused payback before.
    from OpenPinch.analysis.heat_pumps.common.shared import (
        no_heat_pump_operating_cost,
    )

    options = {"HPR_OBJECTIVE": "payback"}
    result = _two_period_priced_year(monkeypatch, options)

    saving = sum(
        0.5
        * (
            float(no_heat_pump_operating_cost(_priced_args(duty, options)).value)
            - operating
        )
        for duty, operating in ((100.0, 1000.0), (10.0, 100.0))
    )
    assert float(result.obj) == pytest.approx(_installed_capital() / saving)


def test_a_shared_carnot_payback_pays_for_the_load_it_leaves_unserved(monkeypatch):
    # An operation short of its cooling load costs less to run, which counted
    # as a saving: on the dairy a refrigerator serving 1157 of the peak's 2272
    # kW paid back in 10.5 years against 12.9 for one serving it all. Its $/y
    # penalty now comes off the saving, as total annualised cost adds it.
    options = {"HPR_OBJECTIVE": "payback"}
    capital = _installed_capital()
    served = _two_period_priced_year(monkeypatch, options)

    short = _two_period_priced_year(monkeypatch, options, penalties={100.0: 500.0})

    assert capital / float(short.obj) == pytest.approx(
        capital / float(served.obj) - 0.5 * 500.0
    )


def test_a_shared_carnot_machine_is_scaled_down_within_its_capital_budget(
    monkeypatch,
):
    # As vapour compression's: every size scaled alike until the installed
    # capital is within HPR_CAPITAL_BUDGET; it refused a budget before.
    budget = 0.5 * _installed_capital()

    result = _two_period_priced_year(
        monkeypatch,
        {"HPR_OBJECTIVE": "total_annualised_cost", "HPR_CAPITAL_BUDGET": budget},
    )

    capital = float(result.weighted_output.hpr_capital_cost.to("$").value)
    assert capital <= budget
    assert capital == pytest.approx(budget, rel=1e-6)


def test_the_selected_period_reports_the_installed_carnot_machines_capital(
    monkeypatch,
):
    # The period's operation stays its own; its capital is the machine's
    # installed for every period, here scaled within the budget (review
    # finding 19, as for vapour compression).
    budget = 0.5 * _installed_capital()

    result = _two_period_priced_year(
        monkeypatch,
        {"HPR_OBJECTIVE": "total_annualised_cost", "HPR_CAPITAL_BUDGET": budget},
    )

    assert float(result.hpr_capital_cost.to("$").value) == pytest.approx(
        budget, rel=1e-6
    )


def test_every_period_row_reports_the_installed_carnot_machines_capital(
    monkeypatch,
):
    # The small period's own design is a smaller machine, but the year has
    # one machine installed, so its row carries that capital (answer 5 of
    # 2026-12-17, review finding 21).
    result = _two_period_priced_year(
        monkeypatch, {"HPR_OBJECTIVE": "total_annualised_cost"}
    )

    assert {
        period: float(output.hpr_capital_cost.to("$").value)
        for period, output in result.period_outputs.items()
    } == {
        period: pytest.approx(_installed_capital(), rel=1e-12)
        for period in ("big", "small")
    }


def test_a_budget_on_a_per_kw_carnot_year_keeps_the_year_per_kw(monkeypatch):
    # Under "auto" (operating cost) a budget prices the machine only to hold
    # it; each period then carries a cost breakdown too, but the year is still
    # its cost over its targeted duty, not its $/y.
    result = _two_period_priced_year(
        monkeypatch,
        {"HPR_CAPITAL_BUDGET": 2.0 * _installed_capital()},
        per_kw={100.0: (0.2, 1.0), 10.0: (0.8, 1.0)},
    )

    assert float(result.obj) == pytest.approx((0.2 * 100.0 + 0.8 * 10.0) / 110.0)


def test_a_budgeted_per_kw_carnot_year_dearer_than_idle_is_no_heat_pump(
    monkeypatch,
):
    # Running costs more than idling in both periods, so every period idles:
    # the year with every period idle is compared per kW too, not in $/y.
    from OpenPinch.analysis.heat_pumps.common.bundles import ZERO_USEFUL_DUTY_REASON

    result = _two_period_priced_year(
        monkeypatch,
        {"HPR_CAPITAL_BUDGET": 2.0 * _installed_capital()},
        per_kw={100.0: (1.5, 1.0), 10.0: (1.5, 1.0)},
    )

    assert result.failure_reason == ZERO_USEFUL_DUTY_REASON
