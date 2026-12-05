"""Contracts allow arbitrary types only where a field holds one."""

import importlib
import inspect
import pkgutil

import pytest
from pydantic import BaseModel

import OpenPinch.contracts as contracts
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


def test_no_public_contract_allows_arbitrary_types():
    # Contracts are what crosses the JSON boundary, so every field must have a
    # JSON form. The HPR solver bundles, with their arrays and callables, live
    # in analysis.heat_pumps.common.bundles instead.
    allowing = sorted(
        f"{module.__name__}.{name}"
        for info in pkgutil.walk_packages(contracts.__path__, "OpenPinch.contracts.")
        for module in [importlib.import_module(info.name)]
        for name, member in vars(module).items()
        if inspect.isclass(member)
        and issubclass(member, BaseModel)
        and member.__module__ == module.__name__
        and member.model_config.get("arbitrary_types_allowed")
    )

    assert allowing == []
