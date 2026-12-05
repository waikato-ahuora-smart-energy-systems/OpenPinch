"""One strict, frozen Pydantic base for immutable records and results."""

import pytest

from OpenPinch.analysis.utility_placement.allocation import AllocationAdapterResult
from OpenPinch.analysis.utility_placement.context import UtilityPlacementContext
from OpenPinch.contracts.heat_recovery_dt_min import HeatRecoveryDtMinResult
from OpenPinch.contracts.hpr_load_kinks import HprLoadKinksResult
from OpenPinch.contracts.hpr_performance_map import HprPerformanceMap
from OpenPinch.contracts.hpr_refrigerant_screen import HprRefrigerantScreenResult
from OpenPinch.contracts.utility_placement import UtilityPlacementResult
from OpenPinch.domain.frozen_model import StrictFrozenModel
from OpenPinch.domain.hpr import HPRLoadSummary


@pytest.mark.parametrize(
    "model",
    [
        AllocationAdapterResult,
        UtilityPlacementContext,
        HeatRecoveryDtMinResult,
        HprLoadKinksResult,
        HprPerformanceMap,
        HprRefrigerantScreenResult,
        UtilityPlacementResult,
        HPRLoadSummary,
    ],
)
def test_strict_frozen_records_share_one_base(model):
    # Eight modules each defined the same base before.
    assert issubclass(model, StrictFrozenModel)
