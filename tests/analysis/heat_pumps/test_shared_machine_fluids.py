"""The fluids of a machine shared by several periods.

One installed machine keeps one fluid per stage in every period. Its fluids
are those the periods' own designs choose, not those the list's order gives.
"""

from __future__ import annotations

from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

import OpenPinch.analysis.heat_pumps._multiperiod.design_and_operate as dao
from OpenPinch.analysis.heat_pumps._multiperiod.stage_fluids import machine_fluids
from OpenPinch.analysis.heat_pumps.common.bundles import HPRBackendResult
from OpenPinch.analysis.heat_pumps.common.capital import (
    CompressorDuty,
    MachineComponents,
)

from .test_design_and_operate import _inputs


def _own_design(*fluids, working=None):
    """A period's own design as the designer holds it: its point and result.
    ``working`` stages do work; a result may not say which do."""
    topology = working and SimpleNamespace(
        active_stages=[
            SimpleNamespace(index=index, role="vapour_compression") for index in working
        ]
    )
    return None, SimpleNamespace(
        success=True, refrigerants=fluids, effective_topology=topology
    )


def test_a_shared_machine_may_run_the_fluids_each_period_chooses_alone():
    own = [
        _own_design("WATER", "WATER"),
        _own_design("WATER", "AMMONIA"),
        _own_design("WATER", "WATER"),
        (None, HPRBackendResult.failure(reason="no heat pump")),
    ]

    assert machine_fluids(own) == [("WATER", "WATER"), ("WATER", "AMMONIA")]


def test_a_stage_idle_in_a_period_takes_the_fluid_of_the_period_that_runs_it():
    # The crude train's turndown runs three stages on water and names ammonia
    # for its fourth, idle one, which the other periods run on water.
    own = [
        _own_design("WATER", "AMMONIA", working=[0]),
        _own_design("AMMONIA", "WATER", working=[1]),
        _own_design("AMMONIA", "AMMONIA", working=[0, 1]),
    ]

    assert machine_fluids(own) == [("WATER", "WATER"), ("AMMONIA", "AMMONIA")]


# What each period costs to run, per kW of its duty, on each fluid.
_RUNNING = {"WATER": 0.6, "AMMONIA": 0.4}


def _shared_design(
    monkeypatch,
    chosen,
    operations,
    *,
    scales=MappingProxyType({"big": 2.0, "small": 0.2}),
):
    """A design shared by a 100 kW and a 10 kW period, each choosing its
    one stage's fluid by ``chosen`` while it is free to; ``operations`` takes
    the fluids of every operation."""
    args = _inputs(
        evaluations=1,
        scales=scales,
        HPR_OBJECTIVE="least_work",
        HPR_SIZE_SEARCH_EVALUATIONS=0,
    )

    def fluid_of(period):
        if period.do_refrigerant_sort:
            return chosen[period.Q_hpr_target]
        return period.refrigerant_ls[0]

    def run(period, obj):
        fluid = fluid_of(period)
        return HPRBackendResult(
            obj=obj,
            utility_tot=0.0,
            w_net=1.0,
            w_hpr=np.array([1.0]),
            Q_ext_heat=0.0,
            Q_ext_cold=0.0,
            Q_amb_hot=0.0,
            Q_amb_cold=0.0,
            refrigerants=(fluid,),
            hpr_machine_components=(
                MachineComponents(
                    compressors=(CompressorDuty(fluid, 10.0, 5.0),),
                    exchanger_areas=(1.0,),
                ),
            ),
            hpr_machine_capital_costs=(1000.0,),
            hpr_machine_annualized_capital_costs=(100.0,),
        )

    def operate(machines, **kwargs):
        period = kwargs["args"]
        fluid = fluid_of(period)
        operations.append((machines[0].compressors[0].fluid, fluid))
        return run(period, _RUNNING[fluid])

    monkeypatch.setattr(
        dao,
        "_solve_alone",
        lambda _f, _x0, _b, period: (np.array([1.0]), run(period, 0.5)),
    )
    monkeypatch.setattr(dao, "operate_installed_machine", operate)
    monkeypatch.setattr(dao, "_idle", lambda _f, _off, period: run(period, 1.0))
    return dao.design_and_operate(f_obj=None, x0_ls=None, bnds=[(0.0, 1.0)], args=args)


def test_an_installed_machine_keeps_the_fluids_its_periods_chose(monkeypatch):
    # The crude preheat train's periods all choose water alone, and its
    # shared machine was held to ammonia on two stages: no heat pump.
    operations = []

    result = _shared_design(monkeypatch, {100.0: "WATER", 10.0: "AMMONIA"}, operations)

    assert result.success
    assert all(installed == run for installed, run in operations)


def test_a_shared_machine_runs_the_periods_fluids_that_cost_the_year_least(
    monkeypatch,
):
    # The larger period chooses water and the smaller ammonia: a machine is
    # designed on each, and the one with the cheaper year is installed.
    result = _shared_design(monkeypatch, {100.0: "WATER", 10.0: "AMMONIA"}, [])

    assert result.refrigerants == ("AMMONIA",)
    assert result.obj == pytest.approx(_RUNNING["AMMONIA"])


def test_the_largest_period_names_the_fluid_of_a_stage_no_period_runs(monkeypatch):
    # The machine is sized at its peak. The crude train's turndown, its
    # smallest and first period, named ammonia for a stage idle in every
    # period and the others water: the year cost 0.5 % more.
    named = []

    def lists(own):
        named.extend(result.refrigerants[0] for _, result in own)
        return machine_fluids(own)

    monkeypatch.setattr(dao, "machine_fluids", lists)

    _shared_design(
        monkeypatch,
        {100.0: "WATER", 10.0: "AMMONIA"},
        [],
        scales={"small": 0.2, "big": 2.0},
    )

    assert named == ["WATER", "AMMONIA"]
