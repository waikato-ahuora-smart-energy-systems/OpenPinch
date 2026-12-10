"""A cascade machine off is its own design with no process duty.

A shared multiperiod design prices a period its machine cannot serve at the
machine off. For a cascade that was the cycle at its lower bounds, every
level at its hottest: an ammonia stage there is above its critical pressure,
so the period had no price and the crude preheat train's water and ammonia
cascade raised a ValueError (notebook 10, once its search started inside
the stage limits, row 10.1).
"""

from __future__ import annotations

import numpy as np

import OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression as hp_cascade
from OpenPinch.analysis.heat_pumps._multiperiod.setup import multiperiod_idle_point
from OpenPinch.analysis.heat_pumps.optimisation_adapter import evaluate_hpr_candidate
from OpenPinch.contracts.hpr import HPREvaluationMode
from OpenPinch.domain.enums import HeatPumpAndRefrigerationCycle

from .test_cascade_warm_start_limits import (
    _BASIC_PINCH_CARNOT_SEED,
    _basic_pinch_args,
)


def test_a_water_and_ammonia_cascade_machine_off_is_its_design_with_no_duty():
    args = _basic_pinch_args()
    args.hpr_type = HeatPumpAndRefrigerationCycle.CascadeVapourComp.value
    design, _ = hp_cascade._get_cascade_hp_opt_setup(_BASIC_PINCH_CARNOT_SEED, args)

    def search(point):
        return evaluate_hpr_candidate(
            objective=hp_cascade._compute_cascade_hp_system_obj,
            point=point,
            args=args,
            artifact_mode=HPREvaluationMode.SEARCH,
        )

    idle_point = multiperiod_idle_point(args.hpr_type)
    off = search(idle_point(design, args))

    assert not search(np.zeros_like(design)).success
    assert off.success
    assert off.w_net == 0.0
