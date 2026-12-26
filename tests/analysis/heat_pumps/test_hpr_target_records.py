"""Focused record-construction utility branches."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from OpenPinch.analysis.heat_pumps.common.bundles import HPRParsedState
from OpenPinch.analysis.heat_pumps.performance_maps import target_records
from OpenPinch.contracts.hpr import HPRTopologyIdentifier

from .helpers import _base_args


def test_a_single_stage_record_names_the_fluid_the_stage_ran_on() -> None:
    # The list is sorted by critical temperature, so water came first in the
    # record of an ammonia machine.
    record = target_records.build_coolprop_target_simulation_record(
        args=_base_args(n_cond=1, n_evap=1, refrigerant_ls=["WATER", "AMMONIA"]),
        state=HPRParsedState(
            T_evap=np.array([55.0]),
            T_cond=np.array([95.0]),
            refrigerants=("AMMONIA",),
        ),
        cycle=SimpleNamespace(
            Q_heat_arr=np.array([1000.0]),
            Q_cool_arr=np.array([790.0]),
            work_arr=np.array([210.0]),
        ),
    )

    assert record.refrigerant_spec == "AMMONIA"
    assert record.schema_version == "1.0"
    assert record.loops == ()


@pytest.mark.parametrize(
    ("topology", "fluids"),
    [
        (HPRTopologyIdentifier.CASCADE_VAPOUR_COMPRESSION, "WATER;AMMONIA"),
        (HPRTopologyIdentifier.PARALLEL_VAPOUR_COMPRESSION, "WATER;AMMONIA"),
        (HPRTopologyIdentifier.VAPOUR_COMPRESSION_MVR, "WATER;Water"),
    ],
)
def test_a_record_describes_the_stages_that_run(topology, fluids) -> None:
    # The first stage is idle: it keeps its parking level and does no work.
    # The last gives nothing to the process itself, but it does run.
    record = target_records.build_coolprop_target_simulation_record(
        args=_base_args(
            n_cond=2,
            n_evap=1,
            n_mvr=1,
            refrigerant_ls=["WATER", "AMMONIA"],
            eta_mvr_comp=0.7,
            eta_mvr_motor=0.95,
        ),
        state=HPRParsedState(
            T_evap=np.array([94.4, 131.2, 100.0]),
            T_cond=np.array([196.0, 176.0, 135.0]),
            refrigerants=("AMMONIA", "WATER", "AMMONIA"),
        ),
        cycle=SimpleNamespace(
            Q_heat_arr=np.array([0.0, 300.0, 0.0]),
            Q_cool_arr=np.array([0.0, 160.0, 0.0]),
            work_arr=np.array([0.0, 40.0, 20.0]),
        ),
        topology_id=topology,
    )

    assert record.nominal_condensing_temperature == 176.0
    assert record.nominal_evaporating_temperature == 100.0
    assert record.refrigerant_spec == fluids
    assert len(record.loops) == 3


def test_distribution_version_handles_missing_distribution(monkeypatch) -> None:
    monkeypatch.setattr(
        target_records,
        "version",
        lambda _name: (_ for _ in ()).throw(target_records.PackageNotFoundError),
    )

    assert target_records._distribution_version("missing") == "unknown"


def test_scalar_property_backend_and_pair_thaw_helpers() -> None:
    assert target_records._first_scalar(None, default=2.0) == 2.0
    assert target_records._first_scalar(np.array([]), default=3.0) == 3.0
    assert target_records._first_scalar(np.array([4.0]), default=0.0) == 4.0
    assert target_records._property_backend("R134a") == "HEOS"
    assert target_records._property_backend("HEOS::R134a") == "HEOS"
    assert target_records._thaw_pairs({"value": 1}) == {"value": 1}
    assert target_records._thaw_pairs(object()) == {}
    assert target_records._thaw_pairs((("nested", (("items", (1, 2)),)),)) == {
        "nested": {"items": [1, 2]}
    }
