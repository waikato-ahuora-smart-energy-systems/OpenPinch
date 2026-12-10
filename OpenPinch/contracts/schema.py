"""JSON Schema for the public contracts, for typed clients such as TypeScript."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from .heat_recovery_dt_min import HeatRecoveryDtMinResult
from .hpr import HprCycleCatalog
from .hpr_fluid_set_runs import HprFluidSetRunsResult
from .hpr_load_kinks import HprLoadKinksResult
from .hpr_performance_map import HprPerformanceMap, HprPerformanceMapRequest
from .hpr_refrigerant_screen import HprRefrigerantScreenResult
from .input import TargetInput
from .output import TargetOutput
from .reporting import ProblemReport, ReportMetric
from .synthesis.basis import HenDesignBasis
from .synthesis.result import HeatExchangerNetworkSynthesisResult
from .synthesis.retrofit import (
    HeatExchangerNetworkRetrofitResult,
    RetrofitHeatPumpTargets,
)
from .synthesis.view import HeatExchangerNetworkGridLayout, HeatExchangerNetworkView
from .utility_placement import UtilityPlacementResult
from .workspace import (
    ConfigurationFieldMetadata,
    PinchWorkspaceBundle,
    ValidationReport,
)

# Public contracts by name. Inputs use the validation schema (what callers may
# send); results use the serialization schema (``model_dump(mode="json")``).
CONTRACTS: dict[str, tuple[type[BaseModel], str]] = {
    "TargetInput": (TargetInput, "validation"),
    "TargetOutput": (TargetOutput, "serialization"),
    "PinchWorkspaceBundle": (PinchWorkspaceBundle, "validation"),
    "ValidationReport": (ValidationReport, "serialization"),
    "ConfigurationFieldMetadata": (ConfigurationFieldMetadata, "serialization"),
    "HprPerformanceMapRequest": (HprPerformanceMapRequest, "validation"),
    "HprPerformanceMap": (HprPerformanceMap, "serialization"),
    "UtilityPlacementResult": (UtilityPlacementResult, "serialization"),
    "HeatRecoveryDtMinResult": (HeatRecoveryDtMinResult, "serialization"),
    "HprRefrigerantScreenResult": (HprRefrigerantScreenResult, "serialization"),
    "HprLoadKinksResult": (HprLoadKinksResult, "serialization"),
    "HeatExchangerNetworkSynthesisResult": (
        HeatExchangerNetworkSynthesisResult,
        "serialization",
    ),
    "HeatExchangerNetworkView": (HeatExchangerNetworkView, "serialization"),
    "HenDesignBasis": (HenDesignBasis, "serialization"),
    "ProblemReport": (ProblemReport, "serialization"),
    "ReportMetric": (ReportMetric, "serialization"),
    "HprCycleCatalog": (HprCycleCatalog, "serialization"),
    "HprFluidSetRunsResult": (HprFluidSetRunsResult, "serialization"),
    "HeatExchangerNetworkRetrofitResult": (
        HeatExchangerNetworkRetrofitResult,
        "serialization",
    ),
    "RetrofitHeatPumpTargets": (RetrofitHeatPumpTargets, "serialization"),
    "HeatExchangerNetworkGridLayout": (
        HeatExchangerNetworkGridLayout,
        "serialization",
    ),
}


def contract_json_schemas() -> dict[str, dict[str, Any]]:
    """Return the JSON Schema of each public contract, by contract name."""
    return {
        name: model.model_json_schema(mode=mode)
        for name, (model, mode) in CONTRACTS.items()
    }


__all__ = ["CONTRACTS", "contract_json_schemas"]
