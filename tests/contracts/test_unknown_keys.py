"""HPR and turbine records refuse unknown keys instead of dropping them."""

import pytest

from OpenPinch.contracts import hpr
from OpenPinch.contracts.hpr_fluid_set_runs import HprFluidSetRun, HprFluidSetRunsResult
from OpenPinch.contracts.turbine import TurbineStageResult


@pytest.mark.parametrize(
    "model",
    [
        # Records the contracts README says forbid unknown keys.
        hpr.HPRActiveStage,
        hpr.HPREffectiveTopology,
        hpr.HPRAlternativeDesign,
        hpr.SimulatedHPRAnnualizedCostAccounting,
        HprFluidSetRun,
        HprFluidSetRunsResult,
        # TurbineSolveResult, beside it, already forbids them.
        TurbineStageResult,
        # Solver bundles: a misspelt optional keyword was dropped silently.
        hpr.HeatPumpTargetInputs,
        hpr.HPRPeriodCase,
        hpr.MultiPeriodHPRTargetInputs,
        hpr.HPRParsedState,
        hpr.HPRThermoArtifacts,
        hpr.HPRBackendResult,
    ],
)
def test_hpr_and_turbine_records_forbid_unknown_keys(model):
    assert model.model_config.get("extra") == "forbid"
