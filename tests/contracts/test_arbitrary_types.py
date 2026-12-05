"""Contracts allow arbitrary types only where a field holds one."""

import pytest

from OpenPinch.contracts import hpr
from OpenPinch.contracts.hpr_fluid_set_runs import HprFluidSetRun


@pytest.mark.parametrize(
    "model",
    [
        # HPR request models: plain values, numbers and an optional callable
        # typed Any, none of which needs arbitrary_types_allowed.
        hpr.HprLoad,
        hpr.HprLevels,
        hpr.HprSearchLimits,
        hpr.CarnotCycleOptions,
        hpr.BraytonCycleOptions,
        hpr.VapourCompressionCycleOptions,
        hpr.MvrCycleOptions,
        hpr.HprTargetRequest,
        # Its solved target is typed Any and excluded from dumps.
        HprFluidSetRun,
    ],
)
def test_models_without_arbitrary_fields_do_not_allow_arbitrary_types(model):
    assert not model.model_config.get("arbitrary_types_allowed")
