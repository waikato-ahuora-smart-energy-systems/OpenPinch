"""A kink search heats the suction gas of a stage that would discharge wet."""

from __future__ import annotations

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.cycles.dry_discharge import dry_discharge_gas_rise
from OpenPinch.analysis.heat_pumps.kink_search.designs import (
    Design,
    MvrMachine,
    Unit,
)
from OpenPinch.analysis.heat_pumps.kink_search.drying import DrySuction
from OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression import (
    _build_and_solve_cascade_cycle,
    _cascade_stages,
    _parse_cascade_hp_state_variables,
)
from OpenPinch.analysis.heat_pumps.targeting.vapour_compression_mvr import (
    _parse_vc_mvr_state_variables,
    _vc_mvr_layout,
    _vc_mvr_stages,
)

from .helpers import _base_args
from .kink_search_helpers import cascade_machine


def _solved(args, x: np.ndarray):
    state = _parse_cascade_hp_state_variables(x, args)
    return _build_and_solve_cascade_cycle(state, args, args.is_heat_pumping)


def test_a_stage_that_would_discharge_wet_has_its_suction_gas_heated():
    # Pentane needs a rise of about 6 K here; ammonia below it needs none.
    args = _base_args(n_cond=2, n_evap=1, refrigerant_ls=["R601", "Ammonia"])
    machine = cascade_machine(args)
    design = Design(
        units=(Unit(120.0, 110.0, 50.0), Unit(70.0, 65.0, 20.0)),
        evaporators=(40.0,),
        ihx=(0.0, 0.0),
    )
    x = machine.vector(design)

    dried = DrySuction(machine, _cascade_stages).applied(x)

    assert "wet discharge" in _solved(args, x).subcycles[0].limit_breaches
    cycle = _solved(args, dried)
    assert [stage.limit_breaches for stage in cycle.subcycles] == [(), ()]
    assert float(np.sum(np.concatenate([s.penalty for s in cycle.subcycles]))) == 0.0
    assert dried[machine.layout.ihx_slice][1] == 0.0


def test_a_parallel_unit_that_would_discharge_wet_has_its_suction_gas_heated():
    args = _base_args(n_cond=1, n_evap=1, n_mvr=1, refrigerant_ls=["R601"])
    machine = MvrMachine(args, _vc_mvr_layout(args), _parse_vc_mvr_state_variables)
    design = Design(
        units=(Unit(110.0, 105.0, 50.0, 60.0),),
        ihx=(0.0,),
        mvr=(0.0, 0.3),
        mvr_subcool=(0.0,),
    )
    x = machine.vector(design)

    dried = DrySuction(machine, _vc_mvr_stages).applied(x)

    [stage] = _vc_mvr_stages(machine.parsed(dried), args)
    needed = dry_discharge_gas_rise(
        refrigerant=stage[0],
        T_evap=stage[1],
        T_cond=stage[2],
        eta_comp=args.eta_comp,
    )
    assert needed > 1.0
    assert machine.parsed(dried).dT_ihx_gas_side == pytest.approx([needed])
