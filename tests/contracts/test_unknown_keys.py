"""HPR and turbine records and the HPR solver bundles refuse unknown keys."""

import pytest

from OpenPinch.analysis.heat_pumps.common import bundles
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
        bundles.SimulatedHPRAnnualizedCostAccounting,
        HprFluidSetRun,
        HprFluidSetRunsResult,
        # TurbineSolveResult, beside it, already forbids them.
        TurbineStageResult,
        # Solver bundles: a misspelt optional keyword was dropped silently.
        bundles.HeatPumpTargetInputs,
        bundles.HPRPeriodCase,
        bundles.MultiPeriodHPRTargetInputs,
        bundles.HPRParsedState,
        bundles.HPRThermoArtifacts,
        bundles.HPRBackendResult,
    ],
)
def test_hpr_and_turbine_records_forbid_unknown_keys(model):
    assert model.model_config.get("extra") == "forbid"
