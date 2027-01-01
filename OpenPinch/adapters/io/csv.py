"""CSV ingestion helpers that mirror the workbook-to-JSON conversion flow."""

from __future__ import annotations

from collections.abc import Sequence
from typing import IO, Union

import pandas as pd
from pandas.errors import EmptyDataError, ParserError

from .json import write_json
from .records import (
    validate_stream_data,
    validate_utility_data,
)
from .tabular import TEXT_COLUMNS, periods_in_headers, table_with_its_rows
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

__all__ = ["get_problem_from_csv", "get_results_from_csv"]


def get_problem_from_csv(
    streams_csv: Union[str, IO],
    utilities_csv: Union[str, IO],
    output_json: str | None = None,
    *,
    row_units: int = 1,
    row_data: int = 2,
    encoding: str = "utf-8-sig",
):
    """Read stream and utility CSV files into one OpenPinch input mapping."""
    try:
        tables = {
            kind: _read_csv_table(source, kind, row_units, row_data, encoding)
            for kind, source in (
                ("Stream Data", streams_csv),
                ("Utility Data", utilities_csv),
            )
        }
        # There are no options to list the periods: the headers of both do.
        period_ids = list(
            dict.fromkeys(
                period
                for kind, table in tables.items()
                for period in periods_in_headers(table.iloc[0].tolist(), kind)
            )
        )
        streams_data, utilities_data = (
            _records_with_units(table, kind, row_units, row_data, period_ids=period_ids)
            for kind, table in tables.items()
        )
        streams_data = validate_stream_data(streams_data)
        utilities_data = validate_utility_data(utilities_data)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"CSV input file not found: {exc.filename}") from exc
    except (EmptyDataError, ParserError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Failed to read CSV problem inputs: {exc}") from exc

    output_dict = {
        "streams": streams_data,
        "utilities": utilities_data,
        "options": {"PROBLEM_PERIOD_IDS": period_ids} if period_ids else {},
    }

    if isinstance(output_json, str):
        write_json(output_json, output_dict)

    return output_dict


def get_results_from_csv(
    summary_csv: Union[str, IO],
    output_json: str | None,
    project_name: str,
    *,
    row_units: int = 2,
    row_data: int = 4,
    encoding: str = "utf-8-sig",
):
    """Read one summary CSV file into structured target JSON."""
    try:
        results_data = _parse_csv_with_units(
            summary_csv,
            kind="Summary",
            row_units=row_units,
            row_data=row_data,
            project_name=project_name,
            encoding=encoding,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"CSV summary file not found: {exc.filename}") from exc
    except (EmptyDataError, ParserError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Failed to read CSV summary input: {exc}") from exc

    output_dict = {"targets": results_data}

    if isinstance(output_json, str):
        write_json(output_json, output_dict)

    return output_dict


_DELIMITER_RULE = "Cells are split by commas, not by semicolons or tabs."


def _refuse_other_delimiter(header: list, kind: str) -> None:
    """Refuse a file whose header is one cell split by semicolons or tabs."""
    for delimiter, name in ((";", "semicolons"), ("\t", "tabs")):
        if len(header) == 1 and delimiter in str(header[0]):
            raise ValueError(
                f"{kind}'s header row is split by {name}. {_DELIMITER_RULE}"
            )


def _parse_csv_with_units(
    csv_file: Union[str, IO],
    *,
    kind: str,
    row_units: int = 1,
    row_data: int = 2,
    project_name: str | None = None,
    encoding: str = "utf-8-sig",
):
    """Read one CSV source and convert it using the shared tabular helpers."""
    df_full = _read_csv_table(csv_file, kind, row_units, row_data, encoding)
    return _records_with_units(
        df_full, kind, row_units, row_data, project_name=project_name
    )


def _read_csv_table(
    csv_file: Union[str, IO], kind: str, row_units: int, row_data: int, encoding: str
) -> pd.DataFrame:
    """One CSV source as a table of text with its names, units and data rows."""
    try:
        df_full = pd.read_csv(csv_file, header=None, encoding=encoding, dtype=object)
    except ParserError as exc:
        # Decimal commas in a file split by semicolons, for one.
        raise ValueError(f"{kind}: {str(exc).strip()}. {_DELIMITER_RULE}") from exc
    if df_full.empty:
        raise ValueError(f"{kind} CSV is empty.")
    _refuse_other_delimiter(df_full.iloc[0].dropna().tolist(), kind)
    return table_with_its_rows(df_full, kind, row_units, row_data, called=f"{kind} CSV")


def _records_with_units(
    df_full: pd.DataFrame,
    kind: str,
    row_units: int,
    row_data: int,
    *,
    project_name: str | None = None,
    period_ids: Sequence[str] = (),
) -> list:
    """Convert one table using the shared tabular helpers."""
    if kind == "Summary":
        df_data, units_map = _summary_frame_from_sheet(df_full, row_units, row_data)
    else:
        # Columns the table leaves out stay absent so the input contract
        # applies its defaults; padding them with 0 forced dt_cont and htc to
        # zero.
        df_data, units_map = _problem_frame_from_sheet(
            df_full, kind, row_units, row_data, period_ids
        )

    def to_number_maybe(value):
        if isinstance(value, str):
            stripped = value.strip()
            if stripped == "":
                return None
            try:
                if "." in stripped or "e" in stripped.lower():
                    return float(stripped)
                return int(stripped)
            except ValueError:
                return value
        return value

    # Names stay text, so "007" keeps its leading zeros.
    text_columns = [name for name in TEXT_COLUMNS if name in df_data]
    # Text columns carry no unit, so whatever the units row holds under them
    # ("-" is common) is ignored, as the workbook reader does (review
    # finding 59).
    units_map = {
        key: unit for key, unit in units_map.items() if key not in text_columns
    }
    numeric_columns = [name for name in df_data.columns if name not in text_columns]
    df_data[numeric_columns] = df_data[numeric_columns].map(to_number_maybe)
    if kind == "Summary":
        return _write_targets_to_dict_and_list(df_data, units_map, project_name)
    return _write_problem_to_dict_and_list(df_data, units_map)
