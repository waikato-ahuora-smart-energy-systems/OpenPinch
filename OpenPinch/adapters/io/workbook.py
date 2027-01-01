"""Excel workbook ingestion helpers for OpenPinch problem/result data."""

from __future__ import annotations

import ast
import json
import typing
import warnings

import pandas as pd
from pandas.errors import EmptyDataError

from ...domain.configuration_fields import CONFIG_FIELD_SPECS
from ..optional_dependencies import optional_dependency_error
from .json import write_json
from .records import (
    validate_stream_data,
    validate_utility_data,
)
from .tabular import TEXT_COLUMNS, table_with_its_rows
from .tabular import (
    problem_frame_from_sheet as _problem_frame_from_sheet,
)
from .tabular import (
    problem_records_from_frame as _write_problem_to_dict_and_list,
)
from .tabular import (
    summary_frame_from_sheet as _summary_frame_from_sheet,
)
from .tabular import (
    target_records_from_frame as _write_targets_to_dict_and_list,
)

__all__ = ["get_problem_from_excel", "get_results_from_excel"]


_XLS_ADVICE = (
    "A legacy .xls file is not supported: open it in Excel and save it as .xlsx."
)


def _engine_install_message(package: str, workbook_types: str) -> str:
    return optional_dependency_error(
        package=package,
        purpose=f"reading {workbook_types} workbooks",
        extras=("dashboard", "notebook"),
    )


# Keyed by the module pandas failed to import. pandas falls back to
# python_calamine for .xlsb and .xls content when pyxlsb or xlrd is absent.
_MISSING_ENGINE_MESSAGES = {
    "openpyxl": _engine_install_message("openpyxl", ".xlsx and .xlsm"),
    "pyxlsb": _engine_install_message("pyxlsb", ".xlsb"),
    "python_calamine": f"{_engine_install_message('pyxlsb', '.xlsb')} {_XLS_ADVICE}",
    "xlrd": _XLS_ADVICE,
}


def get_problem_from_excel(excel_file, output_json=None):
    """Read workbook stream/utility sheets and return OpenPinch problem JSON."""
    try:
        options_data = _parse_options_sheet(excel_file, sheet_name="Options")
        listed = options_data.get("PROBLEM_PERIOD_IDS")
        period_ids = list(map(str, listed)) if isinstance(listed, list) else []

        streams_data = _parse_sheet_with_units(
            excel_file, sheet_name="Stream Data", period_ids=period_ids
        )
        streams_data = validate_stream_data(streams_data)

        utilities_data = _parse_sheet_with_units(
            excel_file, sheet_name="Utility Data", period_ids=period_ids
        )
        utilities_data = validate_utility_data(utilities_data)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Workbook file not found: {exc.filename}") from exc
    except (ValueError, EmptyDataError) as exc:
        raise ValueError(f"Failed to read workbook problem inputs: {exc}") from exc

    output_dict = {
        "streams": streams_data,
        "utilities": utilities_data,
        "options": options_data,
    }

    if isinstance(output_json, str):
        write_json(output_json, output_dict)

    return output_dict


def get_results_from_excel(excel_file, output_json, project_name):
    """Read workbook summary results and return structured target JSON.

    It reads the legacy workbook's Summary layout (units on row 2, data
    from row 4), not the workbook ``export_excel`` writes.
    """
    try:
        results_data = _parse_sheet_with_units(
            excel_file,
            sheet_name="Summary",
            row_units=2,
            row_data=4,
            project_name=project_name,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Workbook file not found: {exc.filename}") from exc
    except (ValueError, EmptyDataError) as exc:
        raise ValueError(f"Failed to read workbook summary inputs: {exc}") from exc
    except (TypeError, KeyError) as exc:
        # An export_excel workbook raised TypeError (review finding 78).
        raise ValueError(
            "get_results_from_excel reads the legacy workbook's Summary layout "
            "(units on row 2, data from row 4); this Summary sheet is not in it. "
            "A workbook export_excel wrote is a report: read results from "
            "problem.results or its JSON instead."
        ) from exc

    output_dict = {"targets": results_data}

    if isinstance(output_json, str):
        write_json(output_json, output_dict)

    return output_dict


def _open_workbook(excel_file):
    """Open a workbook, explaining how to install a missing pandas Excel engine."""
    try:
        with warnings.catch_warnings():
            # pandas' own advice on its engines, which a user cannot act on.
            warnings.filterwarnings("ignore", message=".*pyxlsb engine is deprecated")
            return pd.ExcelFile(excel_file)
    except ImportError as exc:
        # pandas words this differently across versions, but always raises it
        # while handling the failed import. An engine too old has no such cause.
        message = _MISSING_ENGINE_MESSAGES.get(getattr(exc.__context__, "name", None))
        if message is None:
            raise
        raise ImportError(message) from exc


def _parse_sheet_with_units(
    excel_file,
    sheet_name,
    row_units=1,
    row_data=2,
    project_name=None,
    period_ids=(),
):
    """Read one workbook sheet and convert it to row dictionaries."""
    with _open_workbook(excel_file) as workbook:
        if sheet_name not in workbook.sheet_names:
            available = ", ".join(workbook.sheet_names)
            raise ValueError(
                f"Workbook is missing required sheet '{sheet_name}'. "
                f"Available sheets: {available or '<none>'}."
            )
        df_full = pd.read_excel(workbook, sheet_name=sheet_name, header=None)

    if df_full.empty:
        raise ValueError(f"Worksheet '{sheet_name}' is empty.")
    df_full = table_with_its_rows(
        df_full, sheet_name, row_units, row_data, called=f"Worksheet '{sheet_name}'"
    )

    if sheet_name == "Summary":
        df_data, units_map = _summary_frame_from_sheet(df_full, row_units, row_data)
    else:
        # Columns the table leaves out stay absent so the input contract
        # applies its defaults; padding them with 0 forced dt_cont and htc to
        # zero. Numeric columns keep their unit (price included), as the CSV
        # reader does; text columns carry no unit.
        df_data, units_map = _problem_frame_from_sheet(
            df_full, sheet_name, row_units, row_data, period_ids
        )
        units_map = {
            key: unit
            for key, unit in units_map.items()
            if key not in TEXT_COLUMNS and isinstance(unit, str) and unit.strip()
        }

    if sheet_name == "Summary":
        return _write_targets_to_dict_and_list(df_data, units_map, project_name)
    return _write_problem_to_dict_and_list(df_data, units_map)


def _parse_options_sheet(
    excel_file,
    sheet_name: str = "Options",
):
    """Read key/value option rows from one workbook sheet."""
    with _open_workbook(excel_file) as workbook:
        if sheet_name not in workbook.sheet_names:
            return {}
        # Each cell keeps its own type: read as one column, 2 beside 7.5
        # became 2.0 and False beside 2 became 0 (review finding 58).
        df_full = pd.read_excel(
            workbook, sheet_name=sheet_name, header=None, dtype=object
        )

    if df_full.empty:
        return {}
    if df_full.shape[1] < 2:
        raise ValueError(
            f"The {sheet_name} sheet needs option names in column A and their "
            "values in column B."
        )
    col0 = df_full.iloc[:, 0]
    col1 = df_full.iloc[:, 1]
    df_full = df_full.loc[col1.notna() & ~col0.astype(str).str.startswith("###")]
    if df_full.empty:
        return {}

    keys = df_full.iloc[:, 0].tolist()
    values = df_full.iloc[:, 1].tolist()

    def to_python(value):
        if pd.isna(value):
            return None
        if hasattr(value, "item"):
            try:
                return value.item()
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
        return value

    options = {}
    for key, value in zip(keys, values):
        name = key.strip() if isinstance(key, str) else key
        options[name] = _container_cell(name, to_python(value))
    return options


def _container_cell(key, value):
    """A list or dict option typed into a cell, as that list or dict.

    A cell holds text, so a multiperiod case could not be configured from a
    workbook (review finding 58). Text that does not parse stays text, for
    the configuration's own message.
    """
    spec = CONFIG_FIELD_SPECS.get(key)
    if spec is None or not isinstance(value, str):
        return value
    kinds = {typing.get_origin(spec.annotation)} | {
        typing.get_origin(arg) for arg in typing.get_args(spec.annotation)
    }
    if not kinds & {list, dict}:
        return value
    text = value.strip()
    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError):
        pass
    # JSON's true, false and null are not Python literals (review of #613).
    try:
        return json.loads(text)
    except ValueError:
        return value
