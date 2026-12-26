"""Fixture and private-array adapter tests for the OpenHENS migration."""

from __future__ import annotations

import importlib.util
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import OpenPinch
from OpenPinch.analysis.heat_exchanger_networks.prepared_problem import (
    PreparedProblem,
)
from OpenPinch.analysis.heat_exchanger_networks.solver.arrays import (
    problem_to_solver_arrays,
)
from OpenPinch.application.problem import PinchProblem
from OpenPinch.contracts.input import TargetInput
from OpenPinch.contracts.synthesis.common import HeatExchangerNetworkSynthesisManifest
from OpenPinch.domain.stream import Stream
from OpenPinch.domain.stream_collection import StreamCollection
from OpenPinch.domain.zone import Zone
from tests.support.paths import FIXTURES_ROOT, REPOSITORY_ROOT

REPO_ROOT = REPOSITORY_ROOT
FIXTURE_ROOT = FIXTURES_ROOT / "openhens"
REGRESSION_ARTIFACT_ROOT = FIXTURE_ROOT / "regression_artifacts"
ADAPTER_ARRAY_SNAPSHOT_ROOT = REGRESSION_ARTIFACT_ROOT / "adapter_array_snapshots"
CASE_DTMIN = {
    "Four-stream-Yee-and-Grossmann-1990-1": 14.0,
    "Nine-stream-Linnhoff-and-Ahmad-1999-1": 18.0,
}
CONVERTED_OPENHENS_CASE_IDS = (
    "Four-stream-Escobar-and-Trierweiler-2013-1",
    "Four-stream-Yee-and-Grossmann-1990-1",
    "Five-stream-Bogataj-and-Kravanja-2012-1",
    "Five-stream-Kim-et-al-2017-1",
    "Six-stream-Spray-Dryer-2025-1",
    "Six-stream-Yee-and-Grossmann-1990-1",
    "Nine-stream-Linnhoff-and-Ahmad-1999-1",
    "Ten-stream-Ahmad-1985-1",
    "Ten-stream-Chakraborty-and-Ghoshb-1999-1",
    "Ten-stream-Escobar-and-Grossmann-2010-1",
    "Eleven-stream-Castillo-et-al-1998-1",
    "Pinch-Problem",
    "Thirteen-stream-Kim-et-al-2017-1",
)
AXIS_ARRAY_NAMES = {
    "cold_process_streams": {
        "T_c_cont",
        "T_c_in",
        "T_c_out",
        "c_cost",
        "cold_names",
        "f_c",
        "htc_c",
    },
    "cold_utilities": {
        "T_cu_cont",
        "T_cu_in",
        "T_cu_out",
        "cu_cost",
        "htc_cu",
    },
    "hot_process_streams": {
        "T_h_cont",
        "T_h_in",
        "T_h_out",
        "f_h",
        "h_cost",
        "hot_names",
        "htc_h",
    },
    "hot_utilities": {
        "T_hu_cont",
        "T_hu_in",
        "T_hu_out",
        "htc_hu",
        "hu_cost",
    },
}
STATE_ARRAY_NAMES = {
    "T_c_cont",
    "T_c_in",
    "T_c_out",
    "T_cu_cont",
    "T_cu_in",
    "T_cu_out",
    "T_h_cont",
    "T_h_in",
    "T_h_out",
    "T_hu_cont",
    "T_hu_in",
    "T_hu_out",
    "c_cost",
    "cu_cost",
    "f_c",
    "f_h",
    "h_cost",
    "htc_c",
    "htc_cu",
    "htc_h",
    "htc_hu",
    "hu_cost",
}


def test_openhens_fixture_inventory_matches_converter_case_ids() -> None:
    converter = _load_converter_module()
    base_fixture_ids = sorted(
        path.stem
        for path in FIXTURE_ROOT.glob("*.json")
        if not path.name.endswith(".reordered.json")
    )
    reordered_fixture_ids = sorted(
        path.name.removesuffix(".reordered.json")
        for path in FIXTURE_ROOT.glob("*.reordered.json")
    )

    assert converter.CASE_IDS == CONVERTED_OPENHENS_CASE_IDS
    assert base_fixture_ids == sorted(CONVERTED_OPENHENS_CASE_IDS)
    assert reordered_fixture_ids == sorted(CONVERTED_OPENHENS_CASE_IDS)


@pytest.mark.parametrize("case_id", CONVERTED_OPENHENS_CASE_IDS)
def test_converted_openhens_problem_fixtures_validate(case_id: str) -> None:
    payload = json.loads((FIXTURE_ROOT / f"{case_id}.json").read_text())
    target_input = TargetInput.model_validate(payload)
    problem = PinchProblem(source=payload)

    assert target_input.options is not None
    assert target_input.options["HENS_RUN_ID"] == case_id
    assert target_input.options["HENS_SOLVER_PDM"] == "couenne"
    assert target_input.options["HENS_SOLVER_TDM"] == "couenne"
    assert target_input.options["HENS_SOLVER_EVM"] == "ipopt-pyomo"
    assert "HENS_PDM_SOLVER" not in target_input.options
    assert "FIXED_COST" not in target_input.options
    assert problem.hot_streams
    assert problem.cold_streams
    assert problem.hot_utilities
    assert problem.cold_utilities


def test_packaged_four_stream_sample_matches_converted_fixture_without_outputs() -> (
    None
):
    converter = _load_converter_module()
    case_id = converter.PACKAGE_SAMPLE_CASE_ID
    sample_path = (
        REPO_ROOT / "OpenPinch" / "tutorials" / "sample_cases" / f"{case_id}.json"
    )
    fixture = json.loads((FIXTURE_ROOT / f"{case_id}.json").read_text())
    expected_sample = deepcopy(fixture)
    expected_sample["options"] = {
        **expected_sample["options"],
        "HENS_OUTPUT_FOLDER": "",
        "HENS_OUTPUT_FORMATS": [],
    }
    for key in converter.PACKAGE_SAMPLE_DEFAULTED_OPTIONS:
        del expected_sample["options"][key]

    assert json.loads(sample_path.read_text()) == expected_sample


@pytest.mark.parametrize(
    ("case_id", "stream_count", "utility_count"),
    [
        ("Four-stream-Yee-and-Grossmann-1990-1", 4, 2),
        ("Nine-stream-Linnhoff-and-Ahmad-1999-1", 9, 2),
    ],
)
def test_converted_openhens_json_loads_through_prepared_problem(
    case_id: str,
    stream_count: int,
    utility_count: int,
) -> None:
    fixture_path = FIXTURE_ROOT / f"{case_id}.json"
    payload = json.loads(fixture_path.read_text())

    target_input = TargetInput.model_validate(payload)
    problem = PinchProblem(source=fixture_path)
    arrays = problem_to_solver_arrays(problem, CASE_DTMIN[case_id])

    assert len(target_input.streams) == stream_count
    assert len(target_input.utilities) == utility_count
    assert all(stream.t_supply.unit == "K" for stream in target_input.streams)
    assert all(stream.t_target.unit == "K" for stream in target_input.streams)
    assert all("price" not in stream for stream in payload["streams"])
    assert all(utility.price.unit == "$/MWh" for utility in target_input.utilities)
    assert isinstance(problem.master_zone, Zone)
    assert isinstance(problem.master_zone.process_streams, StreamCollection)
    assert all(isinstance(stream, Stream) for stream in problem.hot_streams)
    assert all(isinstance(stream, Stream) for stream in problem.cold_streams)
    assert arrays.preparation["prepared_zone_class"] == "Zone"
    assert arrays.configuration["HENS_RUN_ID"] == case_id


def test_four_stream_adapter_snapshot_matches_openhens_source_arrays() -> None:
    case_id = "Four-stream-Yee-and-Grossmann-1990-1"
    fixture_path = FIXTURE_ROOT / f"{case_id}.json"
    snapshot_path = (
        ADAPTER_ARRAY_SNAPSHOT_ROOT / case_id / "dt-cont-multiplier-1.4.json"
    )
    snapshot = json.loads(snapshot_path.read_text())
    payload = problem_to_solver_arrays(PinchProblem(source=fixture_path), 14.0)
    current = payload.to_json_dict()

    assert _legacy_snapshot_shapes(current, snapshot) == snapshot["array_shapes"]
    _assert_axis_identities_match(current, snapshot)

    for name, expected in snapshot["arrays"].items():
        _assert_array_matches_by_identity(name, current, expected, snapshot)

    for name, expected in snapshot["source_openhens_arrays"].items():
        _assert_array_matches_by_identity(name, current, expected, snapshot)

    np.testing.assert_allclose(current["arrays"]["T_hu_cont_period"][0], [7.0])
    np.testing.assert_allclose(current["arrays"]["T_cu_cont_period"][0], [7.0])


def test_nine_stream_adapter_uses_openhens_order_and_real_utilities() -> None:
    case_id = "Nine-stream-Linnhoff-and-Ahmad-1999-1"
    payload = problem_to_solver_arrays(
        PinchProblem(source=FIXTURE_ROOT / f"{case_id}.json"),
        10.0,
    )

    assert payload.stream_identities["cold_process_streams"] == [
        "Process A.Cold 1 N",
        "Process A.Cold 2 N",
        "Process A.Cold 3 N",
        "Process A.Cold 4 N",
        "Process A.Cold 5 N",
    ]
    assert payload.utility_identities["hot_utilities"] == ["Hot Utility.HPS"]
    np.testing.assert_allclose(
        _single_state_array(payload, "T_c_in"),
        [373.15, 308.15, 358.15, 333.15, 413.15],
    )
    np.testing.assert_allclose(
        _single_state_array(payload, "f_c"),
        [100.0, 70.0, 350.0, 60.0, 200.0],
    )
    np.testing.assert_allclose(_single_state_array(payload, "hu_cost"), [60.0])


def test_adapter_uses_input_heat_capacity_flowrate_without_heat_flow() -> None:
    problem = PinchProblem(
        source={
            "streams": [
                {
                    "zone": "Site/Process A",
                    "name": "H1",
                    "t_supply": {"value": 500.0, "unit": "K"},
                    "t_target": {"value": 370.0, "unit": "K"},
                    "heat_capacity_flowrate": {
                        "value": 14.8,
                        "unit": "kW/delta_degC",
                    },
                },
                {
                    "zone": "Site/Process A",
                    "name": "C1",
                    "t_supply": {"value": 310.0, "unit": "K"},
                    "t_target": {"value": 470.0, "unit": "K"},
                    "heat_capacity_flowrate": 6.1,
                },
            ],
            "utilities": [
                {
                    "name": "HPS",
                    "type": "Hot",
                    "t_supply": {"value": 520.0, "unit": "K"},
                    "t_target": {"value": 520.0, "unit": "K"},
                    "heat_flow": None,
                    "htc": {"value": 5.0, "unit": "kW/m^2/K"},
                    "price": {"value": 60.0, "unit": "$/MWh"},
                },
                {
                    "name": "CW",
                    "type": "Cold",
                    "t_supply": {"value": 290.0, "unit": "K"},
                    "t_target": {"value": 310.0, "unit": "K"},
                    "heat_flow": None,
                    "htc": {"value": 1.0, "unit": "kW/m^2/K"},
                    "price": {"value": 10.0, "unit": "$/MWh"},
                },
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "children": [
                    {"name": "Process A", "type": "Process Zone", "children": None}
                ],
            },
        }
    )

    payload = problem_to_solver_arrays(problem, 10.0)

    # Without heat_flow, the heat flow is CP x abs(T_supply - T_target).
    assert float(problem.hot_streams[0].heat_flow) == pytest.approx(14.8 * 130.0)
    assert float(problem.cold_streams[0].heat_flow) == pytest.approx(6.1 * 160.0)
    assert _single_state_array(payload, "f_h").tolist() == [14.8]
    assert _single_state_array(payload, "f_c").tolist() == [6.1]


def _stream_row(name: str, supply: float, target: float, flowrate: float) -> dict:
    """A process stream of zone P, given by its heat capacity flowrate."""
    return {
        "zone": "P",
        "name": name,
        "t_supply": supply,
        "t_target": target,
        "heat_capacity_flowrate": flowrate,
    }


def test_streams_that_share_a_name_keep_their_own_flowrates() -> None:
    # A record is paired with a prepared stream by its name, so of two hot
    # streams called Feed the hotter one took the flowrate of the other.
    problem = PinchProblem(
        source={
            "streams": [
                _stream_row("Feed", 150.0, 50.0, 4.0),
                _stream_row("Feed", 250.0, 190.0, 10.0),
                _stream_row("Cold", 60.0, 240.0, 8.0),
            ],
            "utilities": [],
        }
    )

    arrays = problem_to_solver_arrays(problem, 10.0).arrays

    flowrate_by_supply = dict(
        zip(
            arrays["T_h_in_period"][0].tolist(),
            arrays["f_h_period"][0].tolist(),
            strict=True,
        )
    )
    assert flowrate_by_supply == pytest.approx({523.15: 10.0, 423.15: 4.0})


def test_a_flowrate_given_beside_its_heat_flow_is_kept_as_given() -> None:
    # Input accepts the two within 1e-4 of each other, as a spreadsheet rounds
    # them. The models of such a case keep the number that was given.
    rounded = {**_stream_row("Hot", 150.0, 50.0, 4.0001), "heat_flow": 400.0}
    problem = PinchProblem(
        source={
            "streams": [rounded, _stream_row("Cold", 60.0, 240.0, 8.0)],
            "utilities": [],
        }
    )

    arrays = problem_to_solver_arrays(problem, 10.0).arrays

    assert arrays["f_h_period"][0].tolist() == [4.0001]


def test_adapter_scales_explicit_dt_cont_by_active_multiplier() -> None:
    problem = PinchProblem(
        source={
            "streams": [
                {
                    "zone": "Site/Process A",
                    "name": "H1",
                    "t_supply": {"value": 500.0, "unit": "K"},
                    "t_target": {"value": 370.0, "unit": "K"},
                    "heat_flow": {"value": 999.0, "unit": "kW"},
                    "dt_cont": {"value": 3.0, "unit": "K"},
                },
                {
                    "zone": "Site/Process A",
                    "name": "C1",
                    "t_supply": {"value": 310.0, "unit": "K"},
                    "t_target": {"value": 470.0, "unit": "K"},
                    "heat_flow": {"value": 888.0, "unit": "kW"},
                    "dt_cont": {"value": 4.0, "unit": "K"},
                },
            ],
            "utilities": [
                {
                    "name": "HPS",
                    "type": "Hot",
                    "t_supply": {"value": 520.0, "unit": "K"},
                    "t_target": {"value": 520.0, "unit": "K"},
                    "dt_cont": {"value": 1.0, "unit": "K"},
                    "heat_flow": None,
                    "price": {"value": 60.0, "unit": "$/MWh"},
                },
                {
                    "name": "CW",
                    "type": "Cold",
                    "t_supply": {"value": 290.0, "unit": "K"},
                    "t_target": {"value": 310.0, "unit": "K"},
                    "dt_cont": {"value": 2.0, "unit": "K"},
                    "heat_flow": None,
                    "price": {"value": 10.0, "unit": "$/MWh"},
                },
            ],
            "zone_tree": {
                "name": "Site",
                "type": "Site",
                "dt_cont_multiplier": 2.0,
                "children": [
                    {"name": "Process A", "type": "Process Zone", "children": None}
                ],
            },
        }
    )

    payload = problem_to_solver_arrays(problem, 20.0)

    # Effective contributions (3, 4, 1, 2 times the multiplier 2) are scaled by
    # dTmin / (2 * THERMAL_DT_CONT) = 20 / 10.
    np.testing.assert_allclose(_single_state_array(payload, "T_h_cont"), [12.0])
    np.testing.assert_allclose(_single_state_array(payload, "T_c_cont"), [16.0])
    np.testing.assert_allclose(_single_state_array(payload, "T_hu_cont"), [4.0])
    np.testing.assert_allclose(_single_state_array(payload, "T_cu_cont"), [8.0])


def test_adapter_converts_absolute_temperatures_to_kelvin_for_solver_arrays() -> None:
    case_id = "Four-stream-Yee-and-Grossmann-1990-1"
    fixture_path = FIXTURE_ROOT / f"{case_id}.json"
    kelvin_arrays = problem_to_solver_arrays(PinchProblem(source=fixture_path), 14.0)
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    celsius_payload = deepcopy(payload)
    for record in celsius_payload["streams"] + celsius_payload["utilities"]:
        for field in ("t_supply", "t_target"):
            record[field]["value"] -= 273.15
            record[field]["unit"] = "degC"

    celsius_arrays = problem_to_solver_arrays(
        PinchProblem(source=celsius_payload), 14.0
    )

    assert celsius_arrays.unit_conventions["temperature"] == "K"
    for array_name in (
        "T_c_in",
        "T_c_out",
        "T_cu_in",
        "T_cu_out",
        "T_h_in",
        "T_h_out",
        "T_hu_in",
        "T_hu_out",
    ):
        np.testing.assert_allclose(
            _single_state_array(celsius_arrays, array_name),
            _single_state_array(kelvin_arrays, array_name),
        )


@pytest.mark.parametrize("case_id", CASE_DTMIN)
def test_reordered_fixtures_change_private_solver_axis_order(case_id: str) -> None:
    base = problem_to_solver_arrays(
        PinchProblem(source=FIXTURE_ROOT / f"{case_id}.json"),
        CASE_DTMIN[case_id],
    )
    reordered = problem_to_solver_arrays(
        PinchProblem(source=FIXTURE_ROOT / f"{case_id}.reordered.json"),
        CASE_DTMIN[case_id],
    )

    assert set(reordered.axis_maps) == set(base.axis_maps)
    assert reordered.utility_identities == base.utility_identities
    assert set(reordered.stream_identities) == set(base.stream_identities)
    assert reordered.stream_identities["hot_process_streams"] == list(
        reversed(base.stream_identities["hot_process_streams"])
    )
    assert reordered.stream_identities["cold_process_streams"] == list(
        reversed(base.stream_identities["cold_process_streams"])
    )
    assert reordered.arrays["hot_names"].tolist() == list(
        reversed(base.arrays["hot_names"].tolist())
    )
    assert reordered.arrays["cold_names"].tolist() == list(
        reversed(base.arrays["cold_names"].tolist())
    )


def test_adapter_requires_prepared_problem_and_rejects_bypass_payloads() -> None:
    good_problem = PinchProblem(
        source=FIXTURE_ROOT / "Four-stream-Yee-and-Grossmann-1990-1.json"
    )
    cached_arrays = problem_to_solver_arrays(good_problem, 14.0)
    manifest = HeatExchangerNetworkSynthesisManifest(
        run_id="run-1",
        dt_cont_multipliers=(1.4,),
        derivative_thresholds=(0.5,),
        stage_selection=(1,),
    )
    bypass_values: list[Any] = [
        [{"Designation": "Hot"}],
        TargetInput(streams=[]),
        manifest,
        cached_arrays,
        cached_arrays.to_json_dict(),
    ]

    with pytest.raises(RuntimeError, match="requires PinchProblem.load"):
        problem_to_solver_arrays(PinchProblem(), 14.0)

    for value in bypass_values:
        with pytest.raises(TypeError, match="prepared PinchProblem"):
            problem_to_solver_arrays(value, 14.0)


def test_adapter_rejects_non_positive_dtmin() -> None:
    problem = PinchProblem(
        source=FIXTURE_ROOT / "Four-stream-Yee-and-Grossmann-1990-1.json"
    )

    with pytest.raises(ValueError, match="dTmin"):
        problem_to_solver_arrays(problem, -1.0)


def test_conversion_errors_include_row_and_field_context(tmp_path: Path) -> None:
    converter = _load_converter_module()
    source = tmp_path / "bad-openhens-case.csv"
    source.write_text(
        "\n".join(
            [
                "Number;Subsystem;Description;Designation;Supply Temp;Target Temp;Flow heat capacity;HTC;Stream cost",
                ";;;;T_in;T_out;f;htc;_cost",
                ";;;;K;K;kW/K;kW/m2-K;$/kW-y",
                "1;Process A;Hot A;Hot;650;370;not-a-number;1;0",
                "1;Process A;Cold A;Cold;410;650;15;1;0",
                "1;Utility;HPS;Hot Utility;680;680;;5;80",
                "1;Utility;CW;Cold Utility;300;320;;1;15",
                ";;;;;;;;",
                "Number;Subsystem;Description;Designation;HX unit cost;HX area coefficient;HX area exponent;;",
                ";;;;unit_cost;_coeff;A_exp;;",
                "1;Process A;Process-process HX;Exchange;5500;150;1;;",
                "1;Utility;Process-heater HX;Heating;5500;150;1;;",
                "1;Utility;Process-cooler HX;Cooling;5500;150;1;;",
            ]
        )
    )

    with pytest.raises(
        converter.ConversionError,
        match="process streams row 4: Flow heat capacity must be numeric",
    ):
        converter.parse_openhens_csv(source)


def test_openhens_csv_conversion_is_not_public_runtime_api() -> None:
    assert not hasattr(OpenPinch, "convert_openhens_fixtures")
    assert not hasattr(OpenPinch, "problem_to_solver_arrays")


def _load_converter_module():
    converter_path = REPO_ROOT / "scripts" / "convert_openhens_fixtures.py"
    spec = importlib.util.spec_from_file_location(
        "_openhens_fixture_converter",
        converter_path,
    )
    if spec is None or spec.loader is None:
        raise AssertionError("could not load converter script module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _assert_axis_identities_match(current: dict, snapshot: dict) -> None:
    assert set(current["axis_maps"]) == {
        *snapshot["axis_maps"],
        "periods",
        "hot_segments",
        "cold_segments",
        "hot_utility_segments",
        "cold_utility_segments",
    }
    assert current["axis_maps"]["periods"] == {"0": 0}
    for axis_name, expected_axis in snapshot["axis_maps"].items():
        assert current["axis_maps"][axis_name] == expected_axis

    for identity_group in ("stream_identities", "utility_identities"):
        assert set(snapshot[identity_group]).issubset(current[identity_group])
        for axis_name, identities in snapshot[identity_group].items():
            assert current[identity_group][axis_name] == identities


def _assert_array_matches_by_identity(
    name: str,
    current: dict,
    expected: list,
    snapshot: dict,
) -> None:
    actual = _legacy_snapshot_array(current, name)
    expected = _reordered_expected_array(name, current, expected, snapshot)
    if name.endswith("_names"):
        assert _normalised_names(actual) == _normalised_names(expected)
    else:
        np.testing.assert_allclose(actual, expected)


def _reordered_expected_array(
    name: str,
    current: dict,
    expected: list,
    snapshot: dict,
) -> list:
    for axis_name, array_names in AXIS_ARRAY_NAMES.items():
        if name not in array_names:
            continue
        current_identities = current["stream_identities"].get(
            axis_name,
            current["utility_identities"].get(axis_name, []),
        )
        snapshot_axis = snapshot["axis_maps"][axis_name]
        return [expected[snapshot_axis[identity]] for identity in current_identities]
    return expected


def _normalised_names(values: list) -> list[str]:
    return [str(value).strip() for value in values]


def _legacy_snapshot_shapes(current: dict, snapshot: dict) -> dict[str, list[int]]:
    return {
        name: _legacy_snapshot_shape(current, name) for name in snapshot["array_shapes"]
    }


def _legacy_snapshot_shape(current: dict, name: str) -> list[int]:
    current_name = _current_array_name(name)
    shape = current["array_shapes"][current_name]
    if current_name.endswith("_period"):
        assert shape[0] == 1
        return shape[1:]
    return shape


def _legacy_snapshot_array(current: dict, name: str) -> list:
    current_name = _current_array_name(name)
    values = current["arrays"][current_name]
    if current_name.endswith("_period"):
        assert len(current["arrays"]["period_ids"]) == 1
        return values[0]
    return values


def _current_array_name(name: str) -> str:
    if name in STATE_ARRAY_NAMES:
        return f"{name}_period"
    return name


def _single_state_array(payload, name: str) -> np.ndarray:
    values = payload.arrays[_current_array_name(name)]
    assert values.shape[0] == 1
    return values[0]


def test_pinch_problem_satisfies_prepared_problem_protocol() -> None:
    assert isinstance(PinchProblem(), PreparedProblem)
    # Attributes are looked up statically, so an unloaded instance still matches
    # and the adapters raise their own "not prepared" errors.
    assert isinstance(PinchProblem.__new__(PinchProblem), PreparedProblem)
    for value in (
        {"raw": "payload"},
        [{"Designation": "Hot"}],
        TargetInput(streams=[]),
        object(),
    ):
        assert not isinstance(value, PreparedProblem)


def _process_mvr_problem() -> PinchProblem:
    pytest.importorskip("CoolProp")
    return PinchProblem(
        REPO_ROOT / "OpenPinch" / "tutorials" / "sample_cases" / "process_mvr.json",
        project_name="Site",
    )


def test_adapter_takes_the_replacement_of_a_stream_a_process_mvr_replaced() -> None:
    problem = _process_mvr_problem()
    component = problem.components.add_process_mvr(
        "Evaporator vapour", liquid_injection=False
    )

    arrays = problem_to_solver_arrays(problem, 10.0)

    # Targeting sees the compressed stream in place of the original; so must
    # synthesis, or the vapour's heat is counted twice.
    hot = arrays.stream_identities["hot_process_streams"]
    assert len(hot) == len(component.replacement_streams)
    assert all("direct_MVR" in name for name in hot)
    assert arrays.arrays["f_h_period"].shape[1] == len(component.replacement_streams)


def test_adapter_takes_the_original_stream_of_a_deactivated_process_mvr() -> None:
    problem = _process_mvr_problem()
    component = problem.components.add_process_mvr(
        "Evaporator vapour", liquid_injection=False
    )
    component.deactivate()

    arrays = problem_to_solver_arrays(problem, 10.0)

    assert arrays.stream_identities["hot_process_streams"] == [
        "Evaporation Train.Evaporator vapour"
    ]


@pytest.mark.solver
def test_a_problem_with_a_deactivated_process_mvr_designs() -> None:
    problem = _process_mvr_problem()
    problem.components.add_process_mvr(
        "Evaporator vapour", liquid_injection=False
    ).deactivate()

    design = problem.design.pinch_design(options={"HENS_MAX_PARALLEL": 1})

    # The original vapour stream alone: 100 kW recovered, 20 kW of heating.
    assert design.total_heat_recovery == pytest.approx(100.0, abs=1e-3)
    assert design.total_hot_utility == pytest.approx(20.0, abs=1e-3)


def test_adapter_gives_a_one_segment_stream_its_own_flowrate() -> None:
    problem = _process_mvr_problem()
    (replacement,) = problem.components.add_process_mvr(
        "Evaporator vapour", liquid_injection=False
    ).replacement_streams
    assert replacement.segment_count == 1

    arrays = problem_to_solver_arrays(problem, 10.0).arrays

    # The models read a parent as segmented only above one segment; with one
    # they use the parent's flowrate, so it cannot be the zero placeholder.
    span = float(arrays["T_h_in_period"][0][0] - arrays["T_h_out_period"][0][0])
    assert arrays["f_h_period"][0][0] * span == pytest.approx(
        float(replacement.heat_flow.to("kW")), rel=1e-9
    )


@pytest.mark.solver
def test_a_problem_with_an_active_process_mvr_designs() -> None:
    problem = _process_mvr_problem()
    problem.components.add_process_mvr("Evaporator vapour", liquid_injection=False)
    target = problem.target.direct_heat_integration()

    # 0.75: the case's default utilities sit 5 K from the stream targets and
    # cannot hold a larger scaled approach.
    design = problem.design.pinch_design(
        dt_cont_multipliers=[0.75], options={"HENS_MAX_PARALLEL": 1}
    )

    assert design.total_heat_recovery == pytest.approx(120.0, abs=1e-3)
    assert design.total_hot_utility == pytest.approx(0.0, abs=1e-3)
    assert design.total_cold_utility == pytest.approx(
        float(target.cold_utility_target), abs=1e-3
    )
