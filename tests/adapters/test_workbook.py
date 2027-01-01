"""Regression tests for wkbook to json utility helpers."""

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import OpenPinch.adapters.io.tabular as _tabular
import OpenPinch.adapters.io.workbook as wkbook_to_json
from OpenPinch.adapters.io.records import validate_stream_data, validate_utility_data
from OpenPinch.adapters.io.workbook import (
    get_problem_from_excel,
    get_results_from_excel,
)


def _write_test_workbook(path: Path):
    """
    Create an Excel file with the three sheets expected by the module:
      - 'Stream Data' (header row, units row, data rows)
      - 'Utility Data'
      - 'Summary'     (custom layout used by get_results_from_excel)
    All sheets are written with header=None, matching the reader.
    """
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        # -------------------- Stream Data --------------------
        # Row 0 (names) is ignored by the parser for this sheet; it supplies its own column names.
        # Row 1 (units) is used.
        stream_units = [
            None,  # zone (string)
            None,  # name (string)
            "degC",  # t_supply
            "degC",  # t_target
            "kW",  # heat_flow
            "K",  # dt_cont
            "kW/mK",  # htc  (avoid '2' so the simple replace doesn't mutate it)
            None,  # trailing column the reader ignores
        ]
        stream_data = [["Zone A", "H1", 150.0, 60.0, 100.0, 10.0, 0.5, "note"]]
        df_stream = pd.DataFrame(
            [["names-ignored"] * len(stream_units), stream_units] + stream_data
        )
        df_stream.to_excel(xw, sheet_name="Stream Data", header=None, index=False)

        # -------------------- Utility Data --------------------
        util_units = [
            None,  # name
            None,  # type
            "degC",  # t_supply
            "degC",  # t_target
            "K",  # dt_cont
            "$/MWh",  # price
            "kW/mK",  # htc
            "kW",  # heat_flow
        ]
        util_data = [
            ["HP Steam", "Hot", 250.0, 200.0, 10.0, 50.0, 0.8, 75.0],
            ["Cooling Water", "Cold", 20.0, 30.0, 5.0, 5.0, 0.3, 60.0],
        ]
        df_util = pd.DataFrame([["ignored"] * len(util_units), util_units] + util_data)
        df_util.to_excel(xw, sheet_name="Utility Data", header=None, index=False)

        # -------------------- Summary --------------------
        # The parser expects:
        #   row 0: "section" labels to detect switching from HU to CU ("Cold Utility" or "Heat Receiver Utility")
        #   row 1: utility names ("Default HU"/"Default CU" turn into "HU"/"CU"; else used verbatim)
        #   row 2: units (used to attach to values)
        #   row 4+: data rows
        # Columns 0..5 are fixed: name, pinch_temp, Qh, Qc, Qr, degree_of_integration
        # Then utility columns (index >= 6) until last column, which is utility_cost.
        row0 = [
            "Meta",
            "Meta",
            "Meta",
            "Meta",
            "Meta",
            "Meta",
            "Hot Utility",
            "Hot Utility",
            "Cold Utility",
            "Cold Utility",
            "Meta",
        ]
        row1 = [
            "name",
            "pinch_temp",
            "Qh",
            "Qc",
            "Qr",
            "degree_of_integration",
            "Default HU",
            "MP Steam",
            "Default CU",
            "Chilled Water",
            "utility_cost",
        ]
        row2 = [None, "degC", "kW", "kW", "kW", "%", "kW", "kW", "kW", "kW", "$/h"]

        # Data rows start at row index 4 (row_data=4)
        # Two rows: a "Total Site Targets" row and a zone-level row
        # pinch_temp format: "cold; hot"
        data1 = [
            "Total Site Targets",
            "85; 125",
            100.0,
            80.0,
            20.0,
            0.70,  # degree_of_integration -> multiplied by 100 in parser
            75.0,
            55.0,
            60.0,
            30.0,
            1234.0,
        ]
        data2 = [
            "Zone A",
            "60; 120",
            90.0,
            70.0,
            15.0,
            0.50,
            50.0,
            40.0,
            45.0,
            25.0,
            999.0,
        ]
        # Add one filler row (index 3) so data begins at index 4
        df_summary = pd.DataFrame(
            [row0, row1, row2, ["filler"] * len(row2), data1, data2]
        )
        df_summary.to_excel(xw, sheet_name="Summary", header=None, index=False)


def test_get_problem_from_excel_happy_path(tmp_path: Path):
    xlsx = tmp_path / "problem.xlsx"
    _write_test_workbook(xlsx)

    out = get_problem_from_excel(xlsx)

    # Basic structure
    assert set(out.keys()) == {"streams", "utilities", "options"}
    assert isinstance(out["streams"], list) and isinstance(out["utilities"], list)

    # One stream row
    s = out["streams"][0]
    # String fields are kept raw
    assert s["zone"] == "Zone A"
    assert s["name"] == "H1"
    # Unit-backed fields become dicts {value, units}
    assert s["t_supply"]["value"] == 150.0 and s["t_supply"]["unit"] == "degC"
    assert s["t_target"]["value"] == 60.0 and s["t_target"]["unit"] == "degC"
    assert s["heat_flow"]["value"] == 100.0 and s["heat_flow"]["unit"] == "kW"
    # Columns past htc are not part of the stream contract and are dropped
    assert set(s) == {
        "zone",
        "name",
        "t_supply",
        "t_target",
        "heat_flow",
        "dt_cont",
        "htc",
    }

    # Utilities preserved similarly
    u0 = out["utilities"][0]
    assert u0["name"] == "HP Steam"
    assert u0["type"] == "Hot"
    assert u0["heat_flow"]["value"] == 75.0 and u0["heat_flow"]["unit"] == "kW"

    # # Options present with expected shape (don’t overfit exact values)
    # opts = out["options"]
    # assert (
    #     "turbine" in opts
    #     and isinstance(opts["turbine"], list)
    #     and len(opts["turbine"]) > 0
    # )


def test_get_results_from_excel_parses_summary(tmp_path: Path):
    xlsx = tmp_path / "results.xlsx"
    _write_test_workbook(xlsx)

    out = get_results_from_excel(xlsx, output_json=None, project_name="Proj")

    assert set(out.keys()) == {"targets"}
    targets = out["targets"]
    assert isinstance(targets, list) and len(targets) == 2

    # Row derived from "Total Site Targets"
    ts = next(
        t
        for t in targets
        if t["scope"] == "Proj" and t["integration_type"] == "Utility"
    )
    assert ts["zone_type"] == "Site"
    assert ts["target_method"] == "Heat Exchange"
    # degree_of_integration gets scaled by 100
    assert ts["degree_of_integration"]["value"] == pytest.approx(70.0)
    assert ts["degree_of_integration"]["unit"] == "%"
    # temp pinch split into cold/hot floats with units
    assert ts["pinch_temp"]["cold_temp"]["value"] == pytest.approx(85.0)
    assert ts["pinch_temp"]["cold_temp"]["unit"] == "degC"
    assert ts["pinch_temp"]["hot_temp"]["value"] == pytest.approx(125.0)
    # utility cost becomes a normal numeric field wrapped with units
    assert ts["utility_cost"]["value"] == pytest.approx(1234.0)
    # hot & cold utilities are flattened with names from the header rows
    hu_names = {h["name"] for h in ts["hot_utilities"]}
    cu_names = {c["name"] for c in ts["cold_utilities"]}
    assert "HU" in hu_names  # from "Default HU"
    assert "MP Steam" in hu_names
    assert "CU" in cu_names  # from "Default CU"
    assert "Chilled Water" in cu_names

    # Zone-level row
    z = next(t for t in targets if t["scope"] == "Proj/Zone A")
    assert z["zone_type"] == "Process Zone"
    assert z["integration_type"] == "Process"
    assert z["Qh"]["value"] == pytest.approx(90.0)
    # Utility cost present & wrapped with units
    assert z["utility_cost"]["value"] == pytest.approx(999.0)
    assert z["utility_cost"]["unit"] == "$/h"
    # Work a sample utility value
    hu0 = z["hot_utilities"][0]
    assert (
        hu0["heat_flow"]["value"] in (50.0, 40.0) and hu0["heat_flow"]["unit"] == "kW"
    )


def test_get_results_from_excel_writes_json_when_path_given(tmp_path: Path, capsys):
    xlsx = tmp_path / "results.xlsx"
    _write_test_workbook(xlsx)
    out_json = tmp_path / "out.json"

    out = get_results_from_excel(xlsx, output_json=str(out_json), project_name="Proj")

    # Function returns the dict and writes the JSON file
    assert out_json.exists()
    assert out["targets"]  # non-empty
    assert capsys.readouterr().out == ""


def test_workbook_problem_and_summary_wrappers_report_file_errors(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Workbook file not found"):
        wkbook_to_json.get_problem_from_excel(tmp_path / "missing.xlsx")

    with pytest.raises(FileNotFoundError, match="Workbook file not found"):
        wkbook_to_json.get_results_from_excel(tmp_path / "missing.xlsx", None, "Proj")


def test_workbook_summary_wrapper_reports_value_errors(monkeypatch):
    monkeypatch.setattr(
        wkbook_to_json,
        "_parse_sheet_with_units",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("bad summary")),
    )

    with pytest.raises(ValueError, match="Failed to read workbook summary inputs"):
        wkbook_to_json.get_results_from_excel("dummy.xlsx", None, "Proj")


def test_validate_stream_data_inherits_missing_zone_from_previous_stream():
    streams = [
        {"zone": "Zone A", "name": "H1"},
        {"zone": None, "name": "C1"},
        {"zone": "", "name": "H2"},
        {"zone": "2", "name": "3"},
        {"zone": None, "name": "4"},
    ]

    out = validate_stream_data(streams)

    assert [s["zone"] for s in out] == ["Zone A", "Zone A", "Zone A", "Z2", "Z2"]
    assert [s["name"] for s in out] == ["H1", "C1", "H2", "S3", "S4"]


def test_validate_stream_data_defaults_first_missing_zone_then_inherits():
    streams = [
        {"zone": None, "name": "H1"},
        {"zone": "", "name": "C1"},
        {"zone": "Zone B", "name": "H2"},
        {"zone": None, "name": "C2"},
    ]

    out = validate_stream_data(streams)

    assert [s["zone"] for s in out] == [
        "Process Zone",
        "Process Zone",
        "Zone B",
        "Zone B",
    ]


def test_validate_stream_data_defaults_name_when_zone_and_name_missing():
    streams = [
        {"zone": None, "name": None, "t_supply": {"value": 150.0, "unit": "degC"}},
        {"zone": "", "name": "", "t_supply": {"value": 140.0, "unit": "degC"}},
        {"zone": "Zone C", "name": "H3", "t_supply": {"value": 130.0, "unit": "degC"}},
        {"zone": None, "name": None, "t_supply": {"value": 120.0, "unit": "degC"}},
    ]

    out = validate_stream_data(streams)

    assert [s["zone"] for s in out] == [
        "Process Zone",
        "Process Zone",
        "Zone C",
        "Zone C",
    ]
    assert [s["name"] for s in out] == ["S1", "S2", "H3", "S3"]


# ===== Merged from test_wkbook_to_json_extra.py =====
"""Additional coverage tests for workbook-to-JSON helpers."""


def test_get_problem_from_excel_writes_json(tmp_path: Path, capsys):
    xlsx = tmp_path / "problem.xlsx"
    out_json = tmp_path / "problem.json"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        pd.DataFrame(
            [
                ["ignored"] * 9,
                [None, None, "degC", "degC", "kW", "K", "kW/mK", None, None],
                ["Zone A", "H1", 150.0, 60.0, 100.0, 10.0, 0.5, "IN", 1],
            ]
        ).to_excel(writer, sheet_name="Stream Data", header=None, index=False)
        pd.DataFrame(
            [
                ["ignored"] * 8,
                [None, None, "degC", "degC", "K", "$/MWh", "kW/mK", "kW"],
                ["HP Steam", "Hot", 250.0, 200.0, 10.0, 50.0, 0.8, 75.0],
            ]
        ).to_excel(writer, sheet_name="Utility Data", header=None, index=False)

    out = wkbook_to_json.get_problem_from_excel(xlsx, output_json=str(out_json))
    assert out_json.exists()
    assert out["streams"][0]["name"] == "H1"
    assert capsys.readouterr().out == ""


def test_get_column_names_and_units_pads_units_for_short_stream_sheet():
    df = pd.DataFrame([["ignored"] * 5, [None] * 5])
    names, units = _tabular.get_column_names_and_units(df, "Stream Data")
    assert len(names) == 7
    assert len(units) == 7


def test_parse_sheet_with_units_handles_extra_and_missing_columns(monkeypatch):
    captured = {}

    def _capture(df_data, units_map):
        captured["df"] = df_data
        captured["unit"] = units_map
        return []

    monkeypatch.setattr(wkbook_to_json, "_write_problem_to_dict_and_list", _capture)

    class _FakeExcel:
        def __init__(self, sheet_names):
            self.sheet_names = sheet_names

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    extra_df = pd.DataFrame(
        [
            ["ignored"] * 11,
            [None, None, "degC", "degC", "kW", "K", "kW/mK", None, None, None, None],
            ["Zone A", "H1", 150, 60, 100, 10, 0.5, "IN", 1, "x", "y"],
        ]
    )
    monkeypatch.setattr(
        wkbook_to_json.pd, "ExcelFile", lambda excel_file: _FakeExcel(["Stream Data"])
    )
    monkeypatch.setattr(
        wkbook_to_json.pd, "read_excel", lambda *args, **kwargs: extra_df.copy()
    )
    wkbook_to_json._parse_sheet_with_units("dummy.xlsx", sheet_name="Stream Data")
    assert len(captured["df"].columns) == 7

    missing_df = pd.DataFrame(
        [
            ["ignored"] * 5,
            [None, None, "degC", "degC", "kW"],
            ["Zone A", "H1", 150, 60, 100],
        ]
    )
    monkeypatch.setattr(
        wkbook_to_json.pd, "read_excel", lambda *args, **kwargs: missing_df.copy()
    )
    wkbook_to_json._parse_sheet_with_units("dummy.xlsx", sheet_name="Stream Data")
    # Missing dt_cont/htc columns stay absent rather than being padded with 0.
    assert list(captured["df"].columns) == [
        "zone",
        "name",
        "t_supply",
        "t_target",
        "heat_flow",
    ]


def test_parse_options_sheet_filters_comments_and_numpy_scalars(tmp_path: Path):
    xlsx = tmp_path / "options.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        pd.DataFrame(
            [
                ["### comment", 100],
                ["alpha", np.int64(5)],
                ["beta", np.float64(2.5)],
                ["gamma", None],
            ]
        ).to_excel(writer, sheet_name="Options", header=None, index=False)

    parsed = wkbook_to_json._parse_options_sheet(xlsx)
    assert parsed["alpha"] == 5
    assert parsed["beta"] == 2.5
    assert "gamma" not in parsed


def test_parse_options_sheet_empty_after_filter_returns_empty_dict(tmp_path: Path):
    xlsx = tmp_path / "options_empty.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        pd.DataFrame([["### only comment", 1], ["another", None]]).to_excel(
            writer,
            sheet_name="Options",
            header=None,
            index=False,
        )

    assert wkbook_to_json._parse_options_sheet(xlsx) == {}


def test_parse_options_sheet_blank_sheet_returns_empty_dict(tmp_path: Path):
    xlsx = tmp_path / "options_blank.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        pd.DataFrame().to_excel(writer, sheet_name="Options", index=False)

    assert wkbook_to_json._parse_options_sheet(xlsx) == {}


def test_parse_options_sheet_single_column_raises_value_error(tmp_path: Path):
    xlsx = tmp_path / "options_one_column.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        pd.DataFrame([["THERMAL_DT_CONT"], ["THERMAL_HTC"]]).to_excel(
            writer,
            sheet_name="Options",
            header=None,
            index=False,
        )

    with pytest.raises(ValueError, match="column A .* column B"):
        wkbook_to_json._parse_options_sheet(xlsx)


def test_parse_options_sheet_to_python_none_and_item_exception_paths(monkeypatch):
    class _BadItem:
        def item(self):
            raise RuntimeError("item failed")

    class _FakeExcel:
        sheet_names = ["Options"]

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    df = pd.DataFrame([["alpha", "sentinel"], ["beta", _BadItem()]])
    monkeypatch.setattr(wkbook_to_json.pd, "ExcelFile", lambda excel_file: _FakeExcel())
    monkeypatch.setattr(
        wkbook_to_json.pd,
        "read_excel",
        lambda xls, sheet_name, header=None, dtype=None: df.copy(),
    )
    monkeypatch.setattr(
        wkbook_to_json.pd,
        "isna",
        lambda value: value == "sentinel",
    )

    parsed = wkbook_to_json._parse_options_sheet("dummy.xlsx")
    assert parsed["alpha"] is None
    assert isinstance(parsed["beta"], _BadItem)


def test_write_problem_to_dict_and_list_empty_and_missing_columns():
    assert wkbook_to_json._write_problem_to_dict_and_list(pd.DataFrame(), {}) == []

    df = pd.DataFrame([{"name": "S1", "heat_flow": 10.0}])
    rows = wkbook_to_json._write_problem_to_dict_and_list(
        df_data=df,
        units_map={"heat_flow": "kW", "t_supply": "degC"},
    )
    assert rows[0]["name"] == "S1"
    assert rows[0]["heat_flow"]["value"] == 10.0


def test_write_targets_to_dict_and_list_special_name_and_none_fields():
    df = pd.DataFrame(
        [
            {
                "name": "Total Process Targets",
                "pinch_temp": "70; 100",
                "Qh": 10.0,
                "Qc": 8.0,
                "Qr": 2.0,
                "degree_of_integration": None,
                "HU::HU": 3.0,
                "CU::CU": 1.0,
                "utility_cost": 50.0,
            }
        ]
    )
    units = {
        "pinch_temp": "degC",
        "Qh": "kW",
        "Qc": "kW",
        "Qr": "kW",
        "degree_of_integration": "%",
        "HU::HU": "kW",
        "CU::CU": "kW",
        "utility_cost": "$/h",
    }

    out = wkbook_to_json._write_targets_to_dict_and_list(df, units, project_name="Proj")

    assert out[0]["scope"] == "Proj"
    assert out[0]["zone_type"] == "Site"
    assert out[0]["integration_type"] == "Utility"
    assert out[0]["target_method"] == "Heat Exchange"
    assert out[0]["pinch_temp"]["cold_temp"]["value"] == pytest.approx(70.0)
    assert out[0]["pinch_temp"]["hot_temp"]["value"] == pytest.approx(100.0)
    assert out[0]["degree_of_integration"]["value"] is None


def test_write_targets_to_dict_and_list_empty_paths():
    empty_columns = ["name", "pinch_temp", "Qh", "Qc", "Qr", "degree_of_integration"]
    empty_df = pd.DataFrame(columns=empty_columns)
    assert (
        wkbook_to_json._write_targets_to_dict_and_list(
            empty_df, {}, project_name="Proj"
        )
        == []
    )

    filtered_out_df = pd.DataFrame(
        [
            {"name": "Individual Process Targets", "pinch_temp": "50; 70"},
            {"name": 123, "pinch_temp": "50; 70"},
        ]
    )
    assert (
        wkbook_to_json._write_targets_to_dict_and_list(
            filtered_out_df, {}, project_name="Proj"
        )
        == []
    )


def test_validate_utility_data_accepts_canonical_records():
    out = validate_utility_data(
        [
            {"name": "HP Steam", "type": "Hot"},
            {"name": "Cooling Water", "type": "Cold"},
        ]
    )
    assert out[0]["name"] == "HP Steam"


def test_get_problem_from_excel_reports_missing_sheet(tmp_path: Path):
    xlsx = tmp_path / "missing_sheet.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        pd.DataFrame(
            [
                ["ignored"] * 9,
                [None, None, "degC", "degC", "kW", "K", "kW/mK", None, None],
                ["Zone A", "H1", 150.0, 60.0, 100.0, 10.0, 0.5, "IN", 1],
            ]
        ).to_excel(writer, sheet_name="Stream Data", header=None, index=False)

    with pytest.raises(
        ValueError, match="Workbook is missing required sheet 'Utility Data'"
    ):
        wkbook_to_json.get_problem_from_excel(xlsx)


def test_parse_sheet_with_units_reports_short_sheet(tmp_path: Path):
    xlsx = tmp_path / "short.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        pd.DataFrame([["ignored"] * 9]).to_excel(
            writer, sheet_name="Stream Data", header=None, index=False
        )

    with pytest.raises(ValueError, match="must include at least 3 rows"):
        wkbook_to_json._parse_sheet_with_units(xlsx, sheet_name="Stream Data")


def test_parse_sheet_with_units_rejects_empty_dataframe(monkeypatch):
    class FakeExcel:
        sheet_names = ["Stream Data"]

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(wkbook_to_json.pd, "ExcelFile", lambda _path: FakeExcel())
    monkeypatch.setattr(
        wkbook_to_json.pd,
        "read_excel",
        lambda *args, **kwargs: pd.DataFrame(),
    )

    with pytest.raises(ValueError, match="Worksheet 'Stream Data' is empty"):
        wkbook_to_json._parse_sheet_with_units("dummy.xlsx", sheet_name="Stream Data")


def _write_stream_sheet(path: Path, data_rows: list[list]) -> None:
    rows = [
        ["Zone", "Name", "T_supply", "T_target", "Heat flow", "dT_cont", "HTC"],
        [None, None, "degC", "degC", "kW", "K", "kW/mK"],
        *data_rows,
    ]
    util_rows = [
        ["Name", "Type", "T_supply", "T_target", "dT_cont", "Price", "HTC"],
        [None, None, "degC", "degC", "K", "$/MWh", "kW/mK"],
        ["HU", "Hot", 250.0, 249.0, 10.0, 50.0, 0.8],
        ["CU", "Cold", 20.0, 30.0, 5.0, 5.0, 0.3],
    ]
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(rows).to_excel(
            xw, sheet_name="Stream Data", header=None, index=False
        )
        pd.DataFrame(util_rows).to_excel(
            xw, sheet_name="Utility Data", header=None, index=False
        )


def test_get_problem_from_excel_skips_blank_and_whitespace_rows(tmp_path: Path):
    path = tmp_path / "blank.xlsx"
    _write_stream_sheet(
        path,
        [
            ["Zone A", "H1", 150.0, 60.0, 100.0, 10.0, 0.5],
            [None] * 7,
            ["  ", " ", "   ", None, " ", None, None],
            ["Zone A", "C1", 40.0, 120.0, 90.0, 10.0, 0.5],
        ],
    )

    out = get_problem_from_excel(path)

    assert [s["name"] for s in out["streams"]] == ["H1", "C1"]


def test_get_problem_from_excel_rejects_boolean_numeric_cells(tmp_path: Path):
    path = tmp_path / "bool.xlsx"
    _write_stream_sheet(path, [["Zone A", "H1", 150.0, 60.0, True, 10.0, 0.5]])

    with pytest.raises(ValueError, match="'heat_flow' has a non-numeric value"):
        get_problem_from_excel(path)


def test_get_problem_from_excel_reads_legacy_template_headers(tmp_path: Path):
    path = tmp_path / "legacy.xlsx"
    stream_rows = [
        ["Process Zone", "Stream", "TT", "TS", "ΔH", "ΔTcont", "HTC"],
        [None, None, "°C", "°C", "kW", "°C", "kW/m2/°C"],
        ["Zone A", "H1", 60.0, 150.0, 100.0, 10.0, 0.5],
    ]
    util_rows = [
        ["Utility", "Type", "Ts", "Tt", "ΔTcont", "Price", "HTC"],
        [None, None, "°C", "°C", "°C", "$/MWh", "kW/m2/°C"],
        ["HU", "Hot", 250.0, 249.0, 10.0, 50.0, 0.8],
    ]
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(stream_rows).to_excel(
            xw, sheet_name="Stream Data", header=None, index=False
        )
        pd.DataFrame(util_rows).to_excel(
            xw, sheet_name="Utility Data", header=None, index=False
        )

    out = get_problem_from_excel(path)

    stream = out["streams"][0]
    assert stream["t_supply"]["value"] == 150.0
    assert stream["t_target"]["value"] == 60.0
    assert stream["heat_flow"]["value"] == 100.0
    assert out["utilities"][0]["price"] == {"value": 50.0, "unit": "$/MWh"}


def test_excel_input_template_lists_current_option_names():
    from OpenPinch.domain.configuration_fields import USER_CONFIG_FIELD_SPECS

    template = (
        Path(__file__).resolve().parents[2]
        / "Excel_Version"
        / "Data_input_template.xlsx"
    )
    options = pd.read_excel(template, sheet_name="Options", header=None)
    names = [
        name.strip()
        for name in options.iloc[:, 0]
        if isinstance(name, str) and not name.startswith("###")
    ]

    assert sorted(names) == sorted(USER_CONFIG_FIELD_SPECS)


@pytest.mark.parametrize(
    ("sheet", "left_out"),
    [
        # Each has another column for it, or none that is read.
        ("Stream Data", {"heat_capacity_flowrate"}),
        ("Utility Data", {"heat_flow"}),
    ],
)
def test_excel_input_template_has_a_column_for_every_field(sheet, left_out):
    template = (
        Path(__file__).resolve().parents[2]
        / "Excel_Version"
        / "Data_input_template.xlsx"
    )
    header = pd.read_excel(template, sheet_name=sheet, header=None).iloc[0].tolist()

    columns = _tabular._map_header_row(header, sheet)

    assert set(columns) == set(_tabular._HEADER_ALIASES[sheet]) - left_out


def test_excel_input_template_default_column_matches_the_code_defaults():
    """Review G-APP-5: the Options sheet's Default column showed 0 for
    HENS_MIN_EXCHANGER_APPROACH_SHARE (0.25) and ['Water'] for HPR_MVR_FLUIDS,
    a value the key refuses."""
    import ast
    import math
    from enum import Enum

    from OpenPinch.domain.configuration_fields import USER_CONFIG_FIELD_SPECS

    template = (
        Path(__file__).resolve().parents[2]
        / "Excel_Version"
        / "Data_input_template.xlsx"
    )
    options = pd.read_excel(template, sheet_name="Options", header=None)

    def plain(value):
        if isinstance(value, Enum):
            value = value.value
        if isinstance(value, str):
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return value.strip()
        if isinstance(value, tuple):
            value = list(value)
        if isinstance(value, float) and math.isnan(value):
            return None
        return value

    def same(shown, code):
        if isinstance(shown, bool) or isinstance(code, bool):
            return shown == code
        if isinstance(shown, (int, float)) and isinstance(code, (int, float)):
            return math.isclose(shown, code, rel_tol=1e-9, abs_tol=1e-12)
        if shown in (None, "") and code in (None, "", []):
            return True
        return shown == code

    wrong = []
    for name, _value, shown in options.itertuples(index=False, name=None):
        spec = USER_CONFIG_FIELD_SPECS.get(str(name).strip())
        if spec is not None and not same(plain(shown), plain(spec.default)):
            wrong.append((name, shown, spec.default))
    assert wrong == []


_EXCEL_ENGINES = ("openpyxl", "pyxlsb", "xlrd", "python_calamine")
_XLS_SIGNATURE = bytes.fromhex("D0CF11E0A1B11AE1") + bytes(100)


def _hide_excel_engines(monkeypatch):
    for module_name in _EXCEL_ENGINES:
        monkeypatch.setitem(sys.modules, module_name, None)


def _zip_workbook(path: Path, member: str) -> Path:
    """Write the smallest file pandas identifies as a zipped workbook."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(member, "")
    return path


@pytest.mark.parametrize(
    "read",
    [
        wkbook_to_json.get_problem_from_excel,
        lambda path: wkbook_to_json.get_results_from_excel(path, None, "Proj"),
        wkbook_to_json._parse_options_sheet,
    ],
    ids=["problem", "results", "options"],
)
def test_xlsx_without_openpyxl_names_package_and_extras(tmp_path, monkeypatch, read):
    xlsx = _zip_workbook(tmp_path / "case.xlsx", "xl/workbook.xml")
    _hide_excel_engines(monkeypatch)

    with pytest.raises(ImportError) as exc_info:
        read(xlsx)

    message = str(exc_info.value)
    assert "openpyxl is required" in message
    assert 'python -m pip install "openpinch[dashboard]"' in message
    assert 'python -m pip install "openpinch[notebook]"' in message


def test_xlsb_without_reader_names_package_and_extras(tmp_path, monkeypatch):
    xlsb = _zip_workbook(tmp_path / "case.xlsb", "xl/workbook.bin")
    _hide_excel_engines(monkeypatch)

    with pytest.raises(ImportError) as exc_info:
        get_problem_from_excel(xlsb)

    message = str(exc_info.value)
    assert "pyxlsb is required" in message
    assert 'python -m pip install "openpinch[dashboard]"' in message


def test_legacy_xls_content_without_reader_asks_for_xlsx_save(tmp_path, monkeypatch):
    workbook = tmp_path / "renamed.xlsx"
    workbook.write_bytes(_XLS_SIGNATURE)
    _hide_excel_engines(monkeypatch)

    with pytest.raises(ImportError, match=r"save it as \.xlsx"):
        get_problem_from_excel(workbook)


def test_outdated_excel_engine_error_is_unchanged(monkeypatch):
    outdated = ImportError("Pandas requires version '3.1.5' or newer of 'openpyxl'.")

    def raise_outdated(_excel_file):
        raise outdated

    monkeypatch.setattr(wkbook_to_json.pd, "ExcelFile", raise_outdated)

    with pytest.raises(ImportError) as exc_info:
        get_problem_from_excel("case.xlsx")

    assert exc_info.value is outdated


def test_a_workbook_with_no_units_row_is_refused_not_short_a_stream(tmp_path: Path):
    # With a header row and no units row the first stream was read as the
    # units row and dropped without a word: 290 / 0 / 300 kW in place of
    # 75 / 100 / 515 (review finding 54, G-APP/s15_more_input.py). A units
    # row that holds numbers is data; the load fails, as the CSV route does.
    head = ["zone", "name", "t_supply", "t_target", "heat_flow", "dt_cont", "htc"]
    rows = [
        ["Plant", "H1", 250, 40, 315, 5, 1],
        ["Plant", "H2", 200, 80, 300, 5, 1],
        ["Plant", "C1", 20, 180, 320, 5, 1],
        ["Plant", "C2", 140, 230, 270, 5, 1],
    ]
    path = tmp_path / "no_units.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame([head, *rows]).to_excel(
            xw, sheet_name="Stream Data", header=False, index=False
        )
        pd.DataFrame(
            [
                ["name", "type", "t_supply", "t_target", "dt_cont", "price", "htc"],
                [None, None, "degC", "degC", "delta_degC", "$/MWh", "kW/m^2/K"],
                ["Steam", "Hot", 260, 259, 5, 30, 5],
            ]
        ).to_excel(xw, sheet_name="Utility Data", header=False, index=False)

    with pytest.raises(ValueError, match="units row"):
        get_problem_from_excel(path)


def _options_workbook(path: Path, rows: list[list]) -> Path:
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(rows).to_excel(xw, sheet_name="Options", header=False, index=False)
    return path


def test_an_options_sheet_of_numbers_and_booleans_keeps_each_cells_type(
    tmp_path: Path,
):
    # Read as one column, 2 beside 7.5 became 2.0 ("must be an integer")
    # and False beside 2 became 0 (review finding 58,
    # G-APP/s05_options_sheet.py).
    from OpenPinch.domain.configuration import Configuration

    options = wkbook_to_json._parse_options_sheet(
        _options_workbook(
            tmp_path / "options.xlsx",
            [
                ["HENS_SEARCH_WIDTH", 2],
                ["THERMAL_DT_CONT", 7.5],
                ["DIRECT_BALANCED_CC_ENABLED", False],
            ],
        )
    )

    assert options == {
        "HENS_SEARCH_WIDTH": 2,
        "THERMAL_DT_CONT": 7.5,
        "DIRECT_BALANCED_CC_ENABLED": False,
    }
    assert type(options["HENS_SEARCH_WIDTH"]) is int
    assert type(options["DIRECT_BALANCED_CC_ENABLED"]) is bool
    Configuration(options=options)


def test_an_options_sheet_cell_can_hold_a_list(tmp_path: Path):
    # A multiperiod case could not be configured from a workbook: a list
    # typed into a cell stayed text (review finding 58).
    from OpenPinch.domain.configuration import Configuration

    options = wkbook_to_json._parse_options_sheet(
        _options_workbook(
            tmp_path / "periods.xlsx",
            [
                ["PROBLEM_PERIOD_IDS", "['base', 'peak']"],
                ["PROBLEM_PERIOD_WEIGHTS", "[0.75, 0.25]"],
            ],
        )
    )

    assert options == {
        "PROBLEM_PERIOD_IDS": ["base", "peak"],
        "PROBLEM_PERIOD_WEIGHTS": [0.75, 0.25],
    }
    Configuration(options=options)


def test_an_options_sheet_cell_can_hold_json(tmp_path: Path):
    # A dict option written as JSON ({"presolve": true}) did not parse as a
    # Python literal and stayed text (raised by the review of #613).
    options = wkbook_to_json._parse_options_sheet(
        _options_workbook(
            tmp_path / "json.xlsx",
            [["HENS_SOLVER_OPTIONS_PDM", '{"presolve": true, "time_limit": 30}']],
        )
    )

    assert options == {"HENS_SOLVER_OPTIONS_PDM": {"presolve": True, "time_limit": 30}}


def test_the_utility_sheet_reads_an_emission_factor_column():
    # Each utility's emission factor sits beside its price (decided
    # 2026-12-14).
    fields = _tabular._map_header_row(
        ["Utility", "Type", "Ts", "Tt", "Price", "Emission factor"], "Utility Data"
    )

    assert fields[-1] == "emission_factor"
