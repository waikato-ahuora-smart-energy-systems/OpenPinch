"""A shared multiperiod heat pump designed once and operated in each period.

Design-and-operate (review finding 19, decided 2026-11-28): an outer search
sizes the installed machine and each period runs it at its cheapest
operation within those sizes. It starts from each period solved alone with
the machine each component's peak, so it is never dearer than that.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

import OpenPinch.analysis.heat_pumps._multiperiod.design_and_operate as dao
import OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression as hp_cascade
import OpenPinch.analysis.heat_pumps.targeting.parallel_vapour_compression as hp_parallel
import OpenPinch.analysis.heat_pumps.targeting.vapour_compression_mvr as hp_vc_mvr
from OpenPinch.analysis.heat_pumps._multiperiod.design_and_operate import (
    design_and_operate,
)
from OpenPinch.analysis.heat_pumps._multiperiod.execution import (
    solve_design_and_operate,
)
from OpenPinch.analysis.heat_pumps._multiperiod.setup import (
    multiperiod_same_duty_point,
)
from OpenPinch.analysis.heat_pumps.common import preprocessing as hp_pre
from OpenPinch.analysis.heat_pumps.common.bundles import (
    ZERO_USEFUL_DUTY_REASON,
    HPRBackendResult,
    HPRPeriodCase,
    MultiPeriodHPRTargetInputs,
)
from OpenPinch.analysis.heat_pumps.common.capital import (
    installed_capital,
    installed_machine,
)
from OpenPinch.analysis.heat_pumps.optimisation_adapter import (
    evaluate_hpr_candidate,
    run_hpr_candidate_search,
)
from OpenPinch.contracts.hpr import (
    HPREvaluationMode,
    HPRSearchBudget,
    HPRTargetingError,
)
from OpenPinch.domain.configuration import Configuration
from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle
from OpenPinch.optimisation.models import OptimisationCandidate

_SCALES = {"base": 1.0, "peak": 1.6}


def _period(scale: float, evaluations: int, **options):
    args = hp_pre.construct_HPRTargetInputs(
        Q_hpr_target=50.0 * scale,
        T_vals=np.array([120.0, 80.0, 40.0]),
        H_hot=scale * np.array([0.0, -50.0, -100.0]),
        H_cold=scale * np.array([100.0, 50.0, 0.0]),
        config=Configuration(options={"HPR_N_COND": 1, "HPR_N_EVAP": 1, **options}),
    )
    args.refrigerant_ls = ["Ammonia"]
    args.max_multi_start = 1
    # One evaluation takes about half a second under Pyodide, so each test
    # searches no more than it needs.
    args.search_budget = HPRSearchBudget(maximum_evaluations=evaluations)
    return args


def _inputs(
    evaluations: int,
    scales: dict[str, float] = _SCALES,
    weights: dict[str, float] | None = None,
    **options,
) -> MultiPeriodHPRTargetInputs:
    cases = [
        HPRPeriodCase(
            period_id=name,
            period_idx=idx,
            weight=0.5 if weights is None else weights[name],
            args=_period(scale, evaluations, **options),
        )
        for idx, (name, scale) in enumerate(scales.items())
    ]
    selected = cases[0].args
    return MultiPeriodHPRTargetInputs(
        search_budget=selected.search_budget,
        period_cases=cases,
        selected_period_id="base",
        selected_period_idx=0,
        hpr_type=selected.hpr_type,
        max_multi_start=1,
        bb_minimiser=selected.bb_minimiser,
    )


def _periods_alone_total(args: MultiPeriodHPRTargetInputs, x0, bounds) -> float:
    """Each period solved alone, with the machine each component's peak."""
    results = []
    for case in args.period_cases:
        best = min(
            run_hpr_candidate_search(
                objective=hp_cascade._compute_cascade_hp_system_obj,
                initial_points=x0,
                bounds=bounds,
                args=case.args,
            ),
            key=lambda candidate: candidate.objective,
        )
        results.append(
            evaluate_hpr_candidate(
                objective=hp_cascade._compute_cascade_hp_system_obj,
                point=best.point,
                args=case.args,
            )
        )
    operating = sum(
        case.weight * float(result.hpr_operating_cost.value)
        for case, result in zip(args.period_cases, results, strict=True)
    )
    (machine,) = (
        installed_machine(periods)
        for periods in zip(*(result.hpr_machine_components for result in results))
    )
    ratio = (
        results[0].hpr_machine_annualized_capital_costs[0]
        / results[0].hpr_machine_capital_costs[0]
    )
    return operating + ratio * installed_capital(machine)


def test_a_designed_and_operated_machine_is_never_dearer_than_periods_alone():
    args = _inputs(evaluations=6)
    x0, bounds = hp_cascade._get_cascade_hp_opt_setup(None, args.period_cases[0].args)

    result = design_and_operate(
        f_obj=hp_cascade._compute_cascade_hp_system_obj,
        x0_ls=x0,
        bnds=bounds,
        args=args,
    )

    weighted = result.weighted_output
    bound = _periods_alone_total(args, x0, bounds)
    assert float(weighted.hpr_total_annualized_cost.value) <= bound * (1.0 + 1e-6)


@pytest.mark.parametrize(
    ("hpr_type", "module", "name"),
    [
        ("CascadeVapourComp", hp_cascade, "CASCADE_KINK_SEARCH"),
        ("VapourCompMVR", hp_vc_mvr, "VC_MVR_KINK_SEARCH"),
    ],
)
def test_a_periods_own_design_is_searched_from_kink_to_kink(
    monkeypatch, hpr_type, module, name
):
    args = _period(1.0, evaluations=1)
    args.hpr_type = HeatPumpAndRefrigerationCycle[hpr_type].value
    result = HPRBackendResult.failure(reason="stubbed")

    def kink_search(**kwargs):
        assert kwargs["args"] is args
        return (OptimisationCandidate(objective=1.0, point=(0.25,)),)

    monkeypatch.setattr(module, name, kink_search)

    point, _ = dao._solve_alone(lambda *_a, **_k: result, None, [(0.0, 1.0)], args)

    assert point.tolist() == [0.25]


def test_a_period_whose_search_finds_no_candidate_is_a_failed_result(monkeypatch):
    # The minimum of no candidates raised ValueError.
    args = _period(1.0, evaluations=1)
    monkeypatch.setattr(dao, "period_design_search", lambda _type: lambda **_kwargs: ())
    lower = [0.1, 0.2]

    point, result = dao._solve_alone(None, None, [(low, 1.0) for low in lower], args)

    assert not result.success
    assert "no candidate" in result.failure_reason
    assert point.tolist() == lower


@pytest.mark.parametrize(
    "designer", ["design_and_operate", "design_and_operate_carnot"]
)
def test_no_shared_machine_says_that_a_periods_search_ran_out(monkeypatch, designer):
    # The failure dropped the flag, so a target cut short by its budget read
    # as one that no heat pump pays for (C-07).
    from OpenPinch.analysis.heat_pumps._multiperiod import execution

    nothing_yet = HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON).with_updates(
        search_budget_exhausted=True
    )
    monkeypatch.setattr(
        dao, "_solve_alone", lambda *_args, **_kwargs: (np.zeros(1), nothing_yet)
    )

    result = getattr(execution, designer)(
        f_obj=None, x0_ls=None, bnds=[(0.0, 1.0)], args=_inputs(evaluations=1)
    )

    assert not result.success
    assert result.search_budget_exhausted


def test_each_period_runs_the_installed_machine(monkeypatch):
    # Each period is run on the one machine installed, each component at its
    # peak over the periods' own designs, rather than on its own design. (A
    # search deep enough to show the saving this gives the base period, 60
    # evaluations, took over 8 minutes under Pyodide.) The outer size search
    # (row 10.6) runs the periods on resized machines after this one; it is
    # off here, where the subject is the peak machine.
    args = _inputs(evaluations=6, HPR_SIZE_SEARCH_EVALUATIONS=0)
    _, bounds = hp_cascade._get_cascade_hp_opt_setup(None, args.period_cases[0].args)
    alone, operated = [], []
    solve_alone, operate = dao._solve_alone, dao.operate_installed_machine

    def record_alone(*solve_args):
        own = solve_alone(*solve_args)
        alone.append(own[1].hpr_machine_components)
        return own

    def record_operation(machines, **kwargs):
        operated.append((machines, kwargs["args"]))
        return operate(machines, **kwargs)

    monkeypatch.setattr(dao, "_solve_alone", record_alone)
    monkeypatch.setattr(dao, "operate_installed_machine", record_operation)

    design_and_operate(
        f_obj=hp_cascade._compute_cascade_hp_system_obj,
        x0_ls=None,
        bnds=bounds,
        args=args,
    )

    installed = tuple(installed_machine(periods) for periods in zip(*alone))
    assert [period_args for _, period_args in operated] == [
        case.args for case in args.period_cases
    ]
    assert all(machines == installed for machines, _ in operated)


def test_a_smaller_own_design_still_starts_at_the_other_periods_duties(monkeypatch):
    # The peak's own design serves 24 kW and the base's 50 kW, so the base's
    # compressor is installed. A design stores its duties as fractions of its
    # period's available duty: the base's point read in the peak serves 80 kW,
    # over the installed compressor, so the peak never ran the machine near
    # its capacity (the two-period VC retrofit served 734 of its 1500 kW
    # peak). The peak's operation also starts from the base's design at the
    # base's own duties, which runs the installed compressor. Fixed designs
    # and a stubbed operation: no search decides the result.
    args = _inputs(evaluations=1, HPR_SIZE_SEARCH_EVALUATIONS=0)
    base, peak = (case.args for case in args.period_cases)
    _, bounds = hp_cascade._get_cascade_hp_opt_setup(None, base)
    f_obj = hp_cascade._compute_cascade_hp_system_obj
    designs = {
        id(base): np.array([0.1, 0.3, 0.0, 1.0, 0.0]),
        id(peak): np.array([0.1, 0.3, 0.0, 0.3, 0.0]),
    }
    starts = {}

    def own_design(_f_obj, _x0, _bnds, period_args):
        point = designs[id(period_args)]
        return point, f_obj(point, period_args)

    def record_starts(machines, **kwargs):
        starts[id(kwargs["args"])] = kwargs["initial_points"]
        return HPRBackendResult.failure(reason="stubbed operation")

    monkeypatch.setattr(dao, "_solve_alone", own_design)
    monkeypatch.setattr(dao, "operate_installed_machine", record_starts)

    design_and_operate(
        f_obj=f_obj,
        x0_ls=None,
        bnds=bounds,
        args=args,
        same_duty_point=multiperiod_same_duty_point(
            HeatPumpAndRefrigerationCycle.CascadeVapourComp.value
        ),
    )

    (installed,) = f_obj(designs[id(base)], base).hpr_machine_components[0].compressors
    needed = [
        f_obj(point, peak).hpr_machine_components[0].compressors[0]
        for point in starts[id(peak)]
    ]
    assert any(
        compressor.volume_flow == pytest.approx(installed.volume_flow, rel=1e-6)
        and compressor.shaft_power == pytest.approx(installed.shaft_power, rel=1e-6)
        for compressor in needed
    )


def test_the_designer_is_given_the_cycles_designs_at_their_own_duties():
    # The shared design hands its designer the cycle's way to carry a design
    # into another period at the duties it serves in its own.
    cycle = HeatPumpAndRefrigerationCycle.CascadeVapourComp.value
    args = _inputs(evaluations=1).model_copy(update={"hpr_type": cycle})
    base, peak = (case.args for case in args.period_cases)
    _, bounds = hp_cascade._get_cascade_hp_opt_setup(None, base)
    f_obj = hp_cascade._compute_cascade_hp_system_obj
    given = {}

    def designer(**kwargs):
        given.update(kwargs)
        return HPRBackendResult.failure(reason="stubbed designer")

    with pytest.raises(HPRTargetingError):
        solve_design_and_operate(
            f_obj=f_obj, x0_ls=None, bnds=bounds, args=args, designer=designer
        )

    design = np.array([0.1, 0.3, 0.0, 1.0, 0.0])
    carried = given["same_duty_point"](design, base, peak)
    assert (
        f_obj(carried, peak).hpr_machine_components[0].compressors
        == f_obj(design, base).hpr_machine_components[0].compressors
    )


@pytest.mark.parametrize(
    ("cycle", "objective", "design"),
    [
        (
            HeatPumpAndRefrigerationCycle.ParallelVapourComp.value,
            hp_parallel._compute_parallel_hp_system_obj,
            [0.1, 0.3, 0.0, 1.0, 0.0],
        ),
        (
            HeatPumpAndRefrigerationCycle.VapourCompMVR.value,
            hp_vc_mvr._compute_vc_mvr_system_obj,
            [0.3, 0.3, 0.0, 0.0, 1.0, 0.0, 0.5, 0.3],
        ),
    ],
)
def test_a_design_carried_into_another_period_runs_its_own_compressors(
    cycle, objective, design
):
    # Parallel and VC+MVR designs hold their duties as fractions of their
    # period's available duty too: carried into the 1.6 times larger peak,
    # the base's design serves its own duties there, on its compressors.
    base, peak = _period(1.0, 1), _period(1.6, 1)

    carried = multiperiod_same_duty_point(cycle)(np.array(design), base, peak)

    there = objective(np.array(design), base).hpr_machine_components[0].compressors
    here = objective(carried, peak).hpr_machine_components[0].compressors

    def sizes(compressors):
        return [size for c in compressors for size in (c.volume_flow, c.shaft_power)]

    assert sizes(here) == pytest.approx(sizes(there), rel=1e-6)


def test_a_period_the_installed_machine_cannot_serve_runs_without_it():
    # A light period (5 % of the base load) cannot run the base's machine at
    # 0.9 of its volume flow (HPR_TURNDOWN_DUTY), so the machine is off
    # there and the period is priced on its utilities. It raised for want of
    # a cost breakdown, as the reviewer's three-period case did.
    args = _inputs(
        evaluations=6, scales={"base": 1.0, "light": 0.05}, HPR_TURNDOWN_DUTY=0.9
    )
    _, bounds = hp_cascade._get_cascade_hp_opt_setup(None, args.period_cases[0].args)

    result = design_and_operate(
        f_obj=hp_cascade._compute_cascade_hp_system_obj,
        x0_ls=None,
        bnds=bounds,
        args=args,
    )

    light = result.period_outputs["light"]
    assert light.w_net == 0.0
    assert light.hpr_operating_cost.value > 0.0


def _no_heat_pump_at_peak(
    x, args, debug=False, artifact_mode=HPREvaluationMode.FINAL
) -> HPRBackendResult:
    """The cycle objective, but the peak period's final evaluations deliver
    no useful duty, as when its own best design is no heat pump."""
    if args.Q_hpr_target > 60.0 and artifact_mode is HPREvaluationMode.FINAL:
        return HPRBackendResult.failure(reason=ZERO_USEFUL_DUTY_REASON)
    return hp_cascade._compute_cascade_hp_system_obj(
        x, args, debug=debug, artifact_mode=artifact_mode
    )


def test_a_period_whose_own_best_is_no_heat_pump_does_not_size_the_machine():
    # It raised sizing the machine from a result with no components (Codex
    # review on #568); the machine is sized from the periods that run one.
    args = _inputs(evaluations=6)
    _, bounds = hp_cascade._get_cascade_hp_opt_setup(None, args.period_cases[0].args)

    result = design_and_operate(
        f_obj=_no_heat_pump_at_peak, x0_ls=None, bnds=bounds, args=args
    )

    assert result.success
    assert result.period_outputs["peak"].w_net == 0.0


def test_the_year_pays_for_the_machine_installed(monkeypatch):
    # Every period using half of each component: the year still pays for the
    # whole machine installed, not for the components the periods used
    # (69,423 against 113,132 $; Codex review on #568). With no size search
    # the machine operated is the one installed.
    args = _inputs(evaluations=6, HPR_SIZE_SEARCH_EVALUATIONS=0)
    _, bounds = hp_cascade._get_cascade_hp_opt_setup(None, args.period_cases[0].args)
    seen = {}
    operate = dao.operate_installed_machine

    def half_used(machines, **kwargs):
        seen["machines"] = machines
        result = operate(machines, **kwargs)
        return result.with_updates(
            hpr_machine_components=tuple(_halved(m) for m in machines)
        )

    monkeypatch.setattr(dao, "operate_installed_machine", half_used)

    result = dao.design_and_operate(
        f_obj=hp_cascade._compute_cascade_hp_system_obj,
        x0_ls=None,
        bnds=bounds,
        args=args,
    )

    installed = sum(installed_capital(machine) for machine in seen["machines"])
    assert result.weighted_output.hpr_capital_cost.value == pytest.approx(installed)


def test_every_period_row_reports_the_installed_machines_capital():
    # One machine is installed for the year (answer 5 of 2026-12-17), so each
    # period's row carries its capital, not that period's own design's
    # (review 2026-12-16 finding 21: base 378,949 against 623,108 $).
    args = _inputs(evaluations=6)
    _, bounds = hp_cascade._get_cascade_hp_opt_setup(None, args.period_cases[0].args)

    result = design_and_operate(
        f_obj=hp_cascade._compute_cascade_hp_system_obj,
        x0_ls=None,
        bnds=bounds,
        args=args,
    )

    installed = float(result.weighted_output.hpr_capital_cost.value)
    assert {
        period: float(output.hpr_capital_cost.value)
        for period, output in result.period_outputs.items()
    } == {period: pytest.approx(installed, rel=1e-12) for period in _SCALES}


def test_every_period_row_carries_the_installed_machines_internal_capital():
    # A network prices the machine without its process exchangers from
    # hpr_machine_internal_capital_costs; the largest period's is less than
    # the installed machine's when its peak volume flow and peak power fall
    # in different periods (Codex review of #804, review finding 21).
    args = _inputs(evaluations=6)
    _, bounds = hp_cascade._get_cascade_hp_opt_setup(None, args.period_cases[0].args)

    result = design_and_operate(
        f_obj=hp_cascade._compute_cascade_hp_system_obj,
        x0_ls=None,
        bnds=bounds,
        args=args,
    )

    (machine,) = result.weighted_output.hpr_machine_components
    # The last four areas are the condenser, air cooler, evaporator and air
    # heater, which the network prices.
    internal = installed_capital(
        dataclasses.replace(machine, exchanger_areas=machine.exchanger_areas[:-4])
    )
    assert {
        period: output.hpr_machine_internal_capital_costs
        for period, output in result.period_outputs.items()
    } == {period: (pytest.approx(internal, rel=1e-12),) for period in _SCALES}


def test_a_machine_that_costs_the_year_more_than_none_is_no_heat_pump():
    # The base period, 2 % of the year, pays for the machine on its own; the
    # light period cannot run it (HPR_TURNDOWN_DUTY 0.9). The year costs
    # about 10,000 $/y with it and about 3,000 without, and the machine was
    # returned (Codex review on #568). The size search is off: started from
    # the light period's own machine, it finds one that pays.
    args = _inputs(
        evaluations=6,
        scales={"base": 1.0, "light": 0.05},
        weights={"base": 0.02, "light": 0.98},
        HPR_TURNDOWN_DUTY=0.9,
        HPR_SIZE_SEARCH_EVALUATIONS=0,
    )
    _, bounds = hp_cascade._get_cascade_hp_opt_setup(None, args.period_cases[0].args)

    result = design_and_operate(
        f_obj=hp_cascade._compute_cascade_hp_system_obj,
        x0_ls=None,
        bnds=bounds,
        args=args,
    )

    assert result.failure_reason == ZERO_USEFUL_DUTY_REASON


def test_the_design_vector_is_the_installed_sizes():
    # A shared target reports its design vector (notebook 10 checks it); a
    # designed and operated machine's design is its installed sizes, per
    # compressor its volume flow and shaft power, then its exchanger areas.
    args = _inputs(evaluations=6)
    _, bounds = hp_cascade._get_cascade_hp_opt_setup(None, args.period_cases[0].args)

    result = design_and_operate(
        f_obj=hp_cascade._compute_cascade_hp_system_obj,
        x0_ls=None,
        bnds=bounds,
        args=args,
    )

    (machine,) = result.weighted_output.hpr_machine_components
    (compressor,) = machine.compressors
    np.testing.assert_allclose(
        result.design_vector,
        [compressor.volume_flow, compressor.shaft_power, *machine.exchanger_areas],
    )


def test_a_shared_machine_is_installed_within_its_capital_budget(monkeypatch):
    # HPR_CAPITAL_BUDGET holds the installed machine: a peak machine over it
    # is scaled down to fit before the periods run it.
    from OpenPinch.analysis.heat_pumps.common.capital import (
        CompressorDuty,
        MachineComponents,
    )

    machine = MachineComponents(
        compressors=(CompressorDuty("Ammonia", 10.0, 5.0),), exchanger_areas=(1.0,)
    )
    peak = installed_capital(machine)
    args = _inputs(
        evaluations=1,
        scales={"big": 2.0, "small": 0.2},
        HPR_CAPITAL_BUDGET=peak / 2,
    )

    def period(duty, obj):
        return HPRBackendResult(
            obj=obj,
            utility_tot=0.0,
            w_net=0.25 * duty,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            hpr_machine_components=(machine,),
            hpr_machine_capital_costs=(peak,),
            hpr_machine_annualized_capital_costs=(peak / 10,),
        )

    operated = []

    def operate(machines, **kwargs):
        operated.append(sum(installed_capital(m) for m in machines))
        return period(kwargs["args"].Q_hpr_target, 0.1)

    monkeypatch.setattr(
        dao,
        "_solve_alone",
        lambda _f, _x0, _b, case_args: (
            np.array([1.0]),
            period(case_args.Q_hpr_target, 1.0),
        ),
    )
    monkeypatch.setattr(dao, "operate_installed_machine", operate)
    monkeypatch.setattr(dao, "_idle", lambda _f, _off, _args: period(0.0, 1e9))

    dao.design_and_operate(f_obj=None, x0_ls=None, bnds=[(0.0, 1.0)], args=args)

    assert max(operated) <= peak / 2 * (1.0 + 1e-6)


def test_a_resized_machine_over_its_capital_budget_is_not_kept(monkeypatch):
    # The size search may grow sizes to 1.5 times the peak machine; a trial
    # over HPR_CAPITAL_BUDGET was kept when it made a cheaper year (Codex
    # review of #764).
    from OpenPinch.analysis.heat_pumps.common.capital import (
        CompressorDuty,
        MachineComponents,
    )

    machine = MachineComponents(
        compressors=(CompressorDuty("Ammonia", 10.0, 5.0),), exchanger_areas=(1.0,)
    )
    peak = installed_capital(machine)
    args = _inputs(
        evaluations=1,
        scales={"big": 2.0, "small": 0.2},
        HPR_CAPITAL_BUDGET=peak / 2,
    )

    def period(duty, obj):
        return HPRBackendResult(
            obj=obj,
            utility_tot=0.0,
            w_net=0.25 * duty,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            hpr_machine_components=(machine,),
            hpr_machine_capital_costs=(peak,),
            hpr_machine_annualized_capital_costs=(peak / 10,),
        )

    def grow(year, count, *, start_cost, budget):
        multipliers = (1.5,) * count
        year(multipliers)
        return multipliers, 0.0

    monkeypatch.setattr(
        dao,
        "_solve_alone",
        lambda _f, _x0, _b, case_args: (
            np.array([1.0]),
            period(case_args.Q_hpr_target, 1.0),
        ),
    )
    monkeypatch.setattr(
        dao,
        "operate_installed_machine",
        lambda _machines, **kwargs: period(kwargs["args"].Q_hpr_target, 0.1),
    )
    monkeypatch.setattr(dao, "_idle", lambda _f, _off, _args: period(0.0, 1e9))
    monkeypatch.setattr(dao, "search_sizes", grow)

    result = dao.design_and_operate(
        f_obj=None, x0_ls=None, bnds=[(0.0, 1.0)], args=args
    )

    installed = float(result.weighted_output.hpr_capital_cost.to("$").value)
    assert installed <= peak / 2 * (1.0 + 1e-6)


def test_the_size_search_also_starts_from_each_periods_own_machine(monkeypatch):
    # The crude preheat train's shared VC+MVR machine found no heat pump
    # searched from every component's peak, and a year 7 % cheaper than none
    # searched from its base period's own machine.
    from OpenPinch.analysis.heat_pumps.common.capital import (
        CompressorDuty,
        MachineComponents,
    )

    args = _inputs(
        evaluations=1,
        scales={"big": 2.0, "small": 0.2},
        HPR_OBJECTIVE="least_work",
        HPR_SIZE_SEARCH_EVALUATIONS=1,
    )

    def run(volume_flow, obj):
        machine = MachineComponents(
            compressors=(CompressorDuty("Ammonia", volume_flow, 5.0),),
            exchanger_areas=(1.0,),
        )
        return HPRBackendResult(
            obj=obj,
            utility_tot=0.0,
            w_net=1.0,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            hpr_machine_components=(machine,),
            hpr_machine_capital_costs=(1000.0,),
            hpr_machine_annualized_capital_costs=(100.0,),
        )

    def operate(machines, **_):
        # Dearer than idling (1.0) on every machine near the peak one.
        volume_flow = machines[0].compressors[0].volume_flow
        return run(volume_flow, 0.4 if volume_flow <= 10.0 else 2.0)

    monkeypatch.setattr(
        dao,
        "_solve_alone",
        lambda _f, _x0, _b, period: (
            np.array([1.0]),
            run(100.0 if period.Q_hpr_target > 50.0 else 10.0, 0.5),
        ),
    )
    monkeypatch.setattr(dao, "operate_installed_machine", operate)
    monkeypatch.setattr(dao, "_idle", lambda _f, _off, _args: run(1.0, 1.0))

    result = dao.design_and_operate(
        f_obj=None, x0_ls=None, bnds=[(0.0, 1.0)], args=args
    )

    assert result.success
    assert result.obj == pytest.approx(0.4)


def test_a_shared_payback_is_its_installed_capital_over_its_years_saving(
    monkeypatch,
):
    # Under "payback" the year divides the installed machine's capital by the
    # year's saving on the operating cost with no heat pump: the periods'
    # savings, 9000 and 6000 $/y, at their weights.
    from OpenPinch.analysis.heat_pumps.common.capital import (
        CompressorDuty,
        MachineComponents,
    )
    from OpenPinch.domain.value import Value

    machine = MachineComponents(
        compressors=(CompressorDuty("Ammonia", 10.0, 5.0),), exchanger_areas=(1.0,)
    )
    capital = installed_capital(machine)
    args = _inputs(
        evaluations=1,
        scales={"big": 2.0, "small": 0.2},
        HPR_OBJECTIVE="payback",
        HPR_SIZE_SEARCH_EVALUATIONS=0,
    )
    operating = {100.0: 1000.0, 10.0: 4000.0, 0.0: 10000.0}

    def period(duty):
        return HPRBackendResult(
            obj=1.0,
            utility_tot=0.0,
            w_net=0.25 * duty,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            hpr_machine_components=(machine,),
            hpr_operating_cost=Value(operating[duty], "$/y"),
            hpr_annualized_capital_cost=Value(capital / 10, "$/y"),
            hpr_machine_capital_costs=(capital,),
            hpr_machine_annualized_capital_costs=(capital / 10,),
        )

    monkeypatch.setattr(
        dao,
        "no_heat_pump_operating_cost",
        lambda _args: Value(10000.0, "$/y"),
        raising=False,
    )
    monkeypatch.setattr(
        dao,
        "_solve_alone",
        lambda _f, _x0, _b, case_args: (
            np.array([1.0]),
            period(case_args.Q_hpr_target),
        ),
    )
    monkeypatch.setattr(
        dao,
        "operate_installed_machine",
        lambda _machines, **kwargs: period(kwargs["args"].Q_hpr_target),
    )
    monkeypatch.setattr(dao, "_idle", lambda _f, _off, _args: period(0.0))

    result = dao.design_and_operate(
        f_obj=None, x0_ls=None, bnds=[(0.0, 1.0)], args=args
    )

    assert float(result.obj) == pytest.approx(capital / (0.5 * 9000 + 0.5 * 6000))


def test_a_payback_year_with_a_period_that_cannot_run_is_no_heat_pump(monkeypatch):
    # Under payback every period serves its fixed load; a machine one period
    # cannot run leaves that load unserved. Its year was scored on its saving
    # alone, so a resized trial abandoning a period could win (Codex review
    # of #765); it scores infinity instead.
    from OpenPinch.analysis.heat_pumps.common.capital import (
        CompressorDuty,
        MachineComponents,
    )
    from OpenPinch.domain.value import Value

    machine = MachineComponents(
        compressors=(CompressorDuty("Ammonia", 10.0, 5.0),), exchanger_areas=(1.0,)
    )
    capital = installed_capital(machine)
    args = _inputs(
        evaluations=1,
        scales={"big": 2.0, "small": 0.2},
        HPR_OBJECTIVE="payback",
        HPR_SIZE_SEARCH_EVALUATIONS=0,
    )

    def period(duty, operating):
        return HPRBackendResult(
            obj=1.0,
            utility_tot=0.0,
            w_net=0.25 * duty,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            hpr_machine_components=(machine,),
            hpr_operating_cost=Value(operating, "$/y"),
            hpr_annualized_capital_cost=Value(capital / 10, "$/y"),
            hpr_machine_capital_costs=(capital,),
            hpr_machine_annualized_capital_costs=(capital / 10,),
        )

    def operate(_machines, **kwargs):
        if kwargs["args"].Q_hpr_target == 100.0:
            return period(100.0, 1000.0)
        return HPRBackendResult.failure(reason="does not fit")

    monkeypatch.setattr(
        dao, "no_heat_pump_operating_cost", lambda _args: Value(10000.0, "$/y")
    )
    monkeypatch.setattr(
        dao,
        "_solve_alone",
        lambda _f, _x0, _b, case_args: (
            np.array([1.0]),
            period(case_args.Q_hpr_target, 1000.0),
        ),
    )
    monkeypatch.setattr(dao, "operate_installed_machine", operate)
    monkeypatch.setattr(dao, "_idle", lambda _f, _off, _args: period(0.0, 10000.0))

    result = dao.design_and_operate(
        f_obj=None, x0_ls=None, bnds=[(0.0, 1.0)], args=args
    )

    assert result.failure_reason == ZERO_USEFUL_DUTY_REASON


def test_an_idle_payback_period_is_priced_on_its_costs_with_its_load_fixed():
    # A machine off saves nothing, which payback scores as no target: an idle
    # period is priced on its costs instead, its load still fixed, so the
    # year can be summed (the crude preheat train's shared design failed
    # for want of a cost breakdown).
    from OpenPinch.domain.value import Value

    args = _inputs(evaluations=1, HPR_OBJECTIVE="payback").period_cases[0].args
    seen = []

    def objective(_x, case_args, **_kwargs):
        seen.append((case_args.objective, case_args.enforce_heating_duty))
        if case_args.objective == "payback":
            return HPRBackendResult.failure(reason="no saving")
        return HPRBackendResult(
            obj=1.0,
            utility_tot=0.0,
            w_net=0.0,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            hpr_operating_cost=Value(5.0, "$/y"),
            hpr_annualized_capital_cost=Value(0.0, "$/y"),
        )

    idle = dao._idle(objective, np.zeros(1), args)

    assert idle.hpr_operating_cost.to("$/y").value == pytest.approx(5.0)
    assert seen[-1] == ("total_annualised_cost", True)


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("vapour_compression_heat_pump", (900.0, 0.0)),
        ("carnot_heat_pump", (900.0, 0.0)),
        ("vapour_compression_refrigeration", (0.0, 500.0)),
        ("carnot_refrigeration", (0.0, 500.0)),
    ],
)
def test_a_shared_machine_off_in_the_reported_period_reports_without_a_warning(
    monkeypatch, method, expected
):
    # A machine that is off has no streams, and summing their duties warned
    # "Attempted to sum attribute 'heat_flow' on an empty stream collection".
    # The machine is stubbed off: no search decides the result.
    import OpenPinch.analysis.heat_pumps._multiperiod.execution as execution
    from OpenPinch import PinchProblem

    def off(*, f_obj, bnds, args, idle_point, **_kwargs):
        period = args.period_cases[args.selected_period_idx].args
        lowest = np.asarray(bnds, dtype=float)[:, 0]
        return dao._idle(
            f_obj, dao._off_point(lowest, bnds, period, idle_point), period
        )

    monkeypatch.setattr(execution, "design_and_operate", off)
    monkeypatch.setattr(execution, "design_and_operate_carnot", off)

    def stream(name, supply, target, duties):
        return {
            "zone": "Plant",
            "name": name,
            "t_supply": {"value": supply, "unit": "degC"},
            "t_target": {"value": target, "unit": "degC"},
            "heat_flow": {"values": duties, "unit": "kW"},
            "dt_cont": {"value": 5.0, "unit": "degC"},
            "htc": {"value": 1.0, "unit": "kW/m^2/degC"},
        }

    streams = (
        [stream("Cold room", -4.0, -5.0, [1000.0, 500.0])]
        if "refrigeration" in method
        else [
            stream("Waste heat", 80.0, 70.0, [1000.0, 0.0]),
            stream("Heating", 90.0, 95.0, [900.0, 900.0]),
        ]
    )
    problem = PinchProblem(
        {
            "streams": streams,
            "utilities": [],
            "options": {
                "HPR_MULTIPERIOD_OPTIMIZATION_ENABLED": True,
                "HPR_AMBIENT_AIR_ENABLED": False,
                "HPR_INITIALISE_SIMULATED_CYCLE": False,
                "HPR_REFRIGERANTS": ["Ammonia"],
                "PROBLEM_PERIOD_IDS": ["runs", "stops"],
                "PROBLEM_PERIOD_WEIGHTS": [0.5, 0.5],
            },
        },
        project_name="Plant",
    )

    with warnings.catch_warnings():
        # A Carnot refrigerator also says, rightly, that it serves nothing.
        warnings.filterwarnings("error", message="Attempted to sum attribute")
        target = getattr(problem.target, method)(
            period_id="stops",
            condensers=1,
            evaporators=1,
            maximum_evaluations=1,
        )

    assert (
        float(target.hot_utility_target),
        float(target.cold_utility_target),
        float(target.hpr_work),
    ) == pytest.approx((*expected, 0.0), abs=1e-6)


def test_a_shared_machine_that_pays_back_is_kept_whatever_the_idle_year_costs(
    monkeypatch,
):
    # A payback, in years, is not compared with the idle year's cost in $/y:
    # a machine that saves money pays back, however cheap the idle year.
    from OpenPinch.analysis.heat_pumps.common.capital import (
        CompressorDuty,
        MachineComponents,
    )
    from OpenPinch.domain.value import Value

    machine = MachineComponents(
        compressors=(CompressorDuty("Ammonia", 10.0, 5.0),), exchanger_areas=(1.0,)
    )
    capital = installed_capital(machine)
    args = _inputs(
        evaluations=1,
        scales={"big": 2.0, "small": 0.2},
        HPR_OBJECTIVE="payback",
        HPR_SIZE_SEARCH_EVALUATIONS=0,
    )

    def period(duty, operating, annualised):
        return HPRBackendResult(
            obj=1.0,
            utility_tot=0.0,
            w_net=0.25 * duty,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            hpr_machine_components=(machine,),
            hpr_operating_cost=Value(operating, "$/y"),
            hpr_annualized_capital_cost=Value(annualised, "$/y"),
            hpr_machine_capital_costs=(capital,),
            hpr_machine_annualized_capital_costs=(capital / 10,),
        )

    monkeypatch.setattr(
        dao, "no_heat_pump_operating_cost", lambda _args: Value(10000.0, "$/y")
    )
    monkeypatch.setattr(
        dao,
        "_solve_alone",
        lambda _f, _x0, _b, case_args: (
            np.array([1.0]),
            period(case_args.Q_hpr_target, 1000.0, capital / 10),
        ),
    )
    monkeypatch.setattr(
        dao,
        "operate_installed_machine",
        lambda _machines, **kwargs: period(
            kwargs["args"].Q_hpr_target, 1000.0, capital / 10
        ),
    )
    idle = HPRBackendResult(
        obj=1.0,
        utility_tot=0.0,
        w_net=0.0,
        Q_ext_heat=0.0,
        Q_ext_cold=0.0,
        Q_amb_hot=0.0,
        Q_amb_cold=0.0,
        hpr_operating_cost=Value(1.0, "$/y"),
        hpr_annualized_capital_cost=Value(0.0, "$/y"),
    )
    monkeypatch.setattr(dao, "_idle", lambda _f, _off, _args: idle)

    result = dao.design_and_operate(
        f_obj=None, x0_ls=None, bnds=[(0.0, 1.0)], args=args
    )

    assert result.success


def test_a_shared_machine_idles_where_running_costs_more_than_standing_still(
    monkeypatch,
):
    # The machine ran in every period it fitted, so a period in which running
    # loses money was paid for (V-15). The small period runs for 10 $/y and
    # idles for 5.
    from OpenPinch.analysis.heat_pumps.common.capital import (
        CompressorDuty,
        MachineComponents,
    )
    from OpenPinch.domain.value import Value

    machine = MachineComponents(
        compressors=(CompressorDuty("Ammonia", 10.0, 5.0),), exchanger_areas=(1.0,)
    )
    capital = installed_capital(machine)
    args = _inputs(
        evaluations=1,
        scales={"big": 2.0, "small": 0.2},
        HPR_SIZE_SEARCH_EVALUATIONS=0,
    )

    def period(duty, operating):
        return HPRBackendResult(
            obj=operating,
            utility_tot=0.0,
            w_net=0.25 * duty,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            hpr_machine_components=(machine,),
            hpr_operating_cost=Value(operating, "$/y"),
            hpr_annualized_capital_cost=Value(0.0, "$/y"),
            hpr_total_annualized_cost=Value(operating, "$/y"),
            hpr_machine_capital_costs=(capital,),
            hpr_machine_annualized_capital_costs=(1.0,),
        )

    running = {100.0: 1000.0, 10.0: 10.0}
    idle = {100.0: 9000.0, 10.0: 5.0}

    def run(case_args):
        return period(case_args.Q_hpr_target, running[case_args.Q_hpr_target])

    monkeypatch.setattr(
        dao,
        "_solve_alone",
        lambda _f, _x0, _b, case_args: (np.array([1.0]), run(case_args)),
    )
    monkeypatch.setattr(
        dao,
        "operate_installed_machine",
        lambda _machines, **kwargs: run(kwargs["args"]),
    )
    monkeypatch.setattr(
        dao,
        "_idle",
        lambda _f, _off, case_args: period(0.0, idle[case_args.Q_hpr_target]),
    )

    result = dao.design_and_operate(
        f_obj=None, x0_ls=None, bnds=[(0.0, 1.0)], args=args
    )

    assert result.period_outputs["small"].w_net == 0.0
    assert result.period_outputs["big"].w_net == 25.0
    assert float(result.weighted_output.hpr_operating_cost.value) == pytest.approx(
        0.5 * 1000.0 + 0.5 * 5.0
    )


def test_a_per_kw_shared_year_is_its_cost_over_its_duty_without_capital(
    monkeypatch,
):
    # Under "least_work" (or "operating_cost") the year is ranked as a
    # Carnot one is (decided 2026-12-14): each period's objective times its
    # targeted duty, over the year's targeted duty, with no capital.
    result = _per_kw_shared_year(
        monkeypatch, operated={100.0: 0.2, 10.0: 0.8}, idle={100.0: 1.0, 10.0: 1.0}
    )

    assert float(result.obj) == pytest.approx((0.2 * 100.0 + 0.8 * 10.0) / 110.0)


def _per_kw_shared_year(monkeypatch, operated, idle, objective="least_work"):
    """A shared ``objective`` design over a 100 kW and a 10 kW period, each
    period's operation and idle objective given by its duty."""
    from OpenPinch.analysis.heat_pumps.common.capital import (
        CompressorDuty,
        MachineComponents,
    )

    args = _inputs(
        evaluations=1,
        scales={"big": 2.0, "small": 0.2},
        HPR_OBJECTIVE=objective,
    )
    machine = MachineComponents(
        compressors=(CompressorDuty("Ammonia", 10.0, 5.0),), exchanger_areas=(1.0,)
    )

    def period(duty, obj):
        return HPRBackendResult(
            obj=obj,
            utility_tot=0.0,
            w_net=0.25 * duty,
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            hpr_machine_components=(machine,),
            hpr_machine_capital_costs=(1000.0,),
            hpr_machine_annualized_capital_costs=(100.0,),
        )

    monkeypatch.setattr(
        dao,
        "_solve_alone",
        lambda _f, _x0, _b, case_args: (
            np.array([1.0]),
            period(case_args.Q_hpr_target, 0.5),
        ),
    )
    monkeypatch.setattr(
        dao,
        "operate_installed_machine",
        lambda _machines, **kwargs: period(
            kwargs["args"].Q_hpr_target, operated[kwargs["args"].Q_hpr_target]
        ),
    )
    monkeypatch.setattr(
        dao,
        "_idle",
        lambda _f, _off, case_args: period(0.0, idle[case_args.Q_hpr_target]),
    )
    return dao.design_and_operate(f_obj=None, x0_ls=None, bnds=[(0.0, 1.0)], args=args)


def test_a_per_kw_shared_machine_dearer_than_idling_is_no_heat_pump(monkeypatch):
    # Over the year's duty the machine costs (50 + 10) / 110 against
    # (30 + 9) / 110 idle; the average of the idle ratios (0.6) let it pass.
    result = _per_kw_shared_year(
        monkeypatch, operated={100.0: 0.5, 10.0: 1.0}, idle={100.0: 0.3, 10.0: 0.9}
    )

    assert result.failure_reason == ZERO_USEFUL_DUTY_REASON


def test_a_shared_year_with_no_cost_breakdown_sums_over_its_duty(monkeypatch):
    # Under "auto" a period result with no cost breakdown is scored per kW,
    # as the shared-vector path scores it: the year is each period's
    # objective times its targeted duty, over the year's duty (gap 14). The
    # plain average of the periods' objectives gave 0.5.
    result = _per_kw_shared_year(
        monkeypatch,
        operated={100.0: 0.2, 10.0: 0.8},
        idle={100.0: 1.0, 10.0: 1.0},
        objective="auto",
    )

    assert float(result.obj) == pytest.approx((0.2 * 100.0 + 0.8 * 10.0) / 110.0)


def test_a_shared_year_with_no_cost_breakdown_idles_on_its_duty(monkeypatch):
    # Running is dearer in the big period and cheaper in the small one, so
    # the machine runs in the small one alone: (30 + 5) / 110 over the year's
    # duty, against (30 + 9) / 110 idle. It ran in both, at 0.5 per kW, and
    # was no heat pump, before a period was left idle where running costs
    # more (V-15).
    result = _per_kw_shared_year(
        monkeypatch,
        operated={100.0: 0.5, 10.0: 0.5},
        idle={100.0: 0.3, 10.0: 0.9},
        objective="auto",
    )

    assert float(result.obj) == pytest.approx((0.3 * 100.0 + 0.5 * 10.0) / 110.0)


def _halved(machine):
    return dataclasses.replace(
        machine,
        compressors=tuple(
            dataclasses.replace(
                c, volume_flow=c.volume_flow / 2, shaft_power=c.shaft_power / 2
            )
            for c in machine.compressors
        ),
        exchanger_areas=tuple(area / 2 for area in machine.exchanger_areas),
    )
