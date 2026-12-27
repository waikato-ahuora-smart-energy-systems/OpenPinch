"""Shared tabular parsing helpers for workbook and CSV ingestion."""

from __future__ import annotations

import math
import re
import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd
from pint.errors import PintError

from ...contracts.units import INPUT_UNIT_RULES, standardise_input_value
from ...domain.enums import IntegrationType, TargetMethod, ZoneType


def get_column_names_and_units(df_full, sheet_name, row_units=1):
    """Derive canonical column names and unit strings for a workbook sheet."""
    if sheet_name == "Stream Data":
        col_names = [
            "zone",
            "name",
            "t_supply",
            "t_target",
            "heat_flow",
            "dt_cont",
            "htc",
        ]
    elif sheet_name == "Utility Data":
        col_names = [
            "name",
            "type",
            "t_supply",
            "t_target",
            "dt_cont",
            "price",
            "htc",
            "heat_flow",
        ]
    elif sheet_name == "Summary":
        col_names = ["name", "pinch_temp", "Qh", "Qc", "Qr", "degree_of_integration"]
        prefix = "HU::"
        for i in range(6, len(df_full.columns) - 1):
            if df_full[i][0] in {"Cold Utility", "Heat Receiver Utility"}:
                prefix = "CU::"
            if df_full[i][1] == "Default HU":
                col_names.append(prefix + "HU")
            elif df_full[i][1] == "Default CU":
                col_names.append(prefix + "CU")
            else:
                col_names.append(prefix + df_full[i][1])
        col_names.append("utility_cost")
    else:
        raise ValueError(f"Unsupported tabular sheet kind: {sheet_name}")

    col_units = df_full.iloc[row_units].tolist()
    for _ in range(len(col_units), len(col_names)):
        col_units.append(None)
    col_units = [
        s.replace("°", "deg") if isinstance(s, str) else None for s in col_units
    ]
    # Exponents such as "m2" are handled by the unit normaliser, which only
    # treats a "2" after a letter as a power; a blind replace broke "kW/m^2/K".
    return col_names, col_units


# Header spellings accepted for each column, compared after lower-casing,
# reading a Greek delta as "d", dropping any bracketed unit and removing
# everything but letters and digits.
_HEADER_ALIASES = {
    "Stream Data": {
        "zone": ("process zone", "zone name", "subsystem"),
        "name": ("stream", "stream name"),
        "t_supply": ("ts", "tsupply", "supply temperature", "tin"),
        "t_target": ("tt", "ttarget", "target temperature", "tout"),
        "heat_flow": ("dh", "heat load", "duty", "q"),
        "heat_capacity_flowrate": ("cp", "mcp", "fcp", "heat capacity flowrate"),
        "dt_cont": ("dtcont", "dt contribution"),
        "htc": ("heat transfer coefficient",),
    },
    "Utility Data": {
        "name": ("utility", "utility name"),
        "type": ("utility type",),
        "t_supply": ("ts", "tsupply", "supply temperature", "tin"),
        "t_target": ("tt", "ttarget", "target temperature", "tout"),
        "dt_cont": ("dtcont", "dt contribution"),
        "price": ("cost", "unit price"),
        "htc": ("heat transfer coefficient",),
        "heat_flow": ("dh", "heat load", "duty", "q"),
        "emission_factor": ("emission factor", "co2 factor", "carbon intensity"),
    },
}


_BRACKETED = re.compile(r"\((?:[^()]|\([^()]*\))*\)|\[.*?\]")


def _split_header(text: str) -> tuple[str, list[str]]:
    """Return a header's name as a key and the texts of its brackets."""
    key = _BRACKETED.sub("", text).lower().replace("δ", "d")
    bracketed = [found[1:-1].strip() for found in _BRACKETED.findall(text)]
    return re.sub(r"[^a-z0-9]", "", key), bracketed


def _header_key(text: str) -> str:
    return _split_header(text)[0]


_DEGREES = re.compile(
    r"(?:deg(?:rees?)?[\s_]*)?(?:([CFK])|(c)elsius|(f)ahrenheit|(k)elvin|(r)ankine)",
    re.I,
)
_SQUARED = re.compile(r"(?<![A-Za-z])(m|ft)(?:2|²|\^2|\*\*2)")
# Spellings that Pint reads otherwise or not at all: "MMBtu" is a million Btu.
_SPELLINGS = (
    (re.compile(r"^in\s+"), ""),
    (re.compile(r"\bkw\b", re.I), "kW"),
    (re.compile(r"(?<=W)[ _]?\(?(?:th|t|el|e)\)?(?![A-Za-z])"), ""),
    (re.compile(r"\bmmbtu\b", re.I), "MBtu"),
    (re.compile(r"\bbtu\b", re.I), "Btu"),
    (re.compile(r"\bUS\$"), "$"),
    (re.compile(r"(?<=[gtb])\s*CO[2₂](?:[\s_-]?eq?)?(?![A-Za-z])"), ""),
)


def _degrees(text: str) -> Optional[str]:
    """Return the unit of a temperature's usual name, or None for another text."""
    found = _DEGREES.fullmatch(text)
    if found is None:
        return None
    letter = found[found.lastindex].upper()
    return "K" if letter == "K" else f"deg{letter}"


def _usual_spelling(text: str) -> str:
    """Return a unit as Pint reads it, where a table's usual spelling differs.

    All that follows the slash is a denominator, as in "W/m²·K", "W/m2K" and
    "Btu/(h ft2 F)", and a degree there is a difference.
    """
    text = text.replace("°", "deg")
    for spelling, unit in _SPELLINGS:
        text = spelling.sub(unit, text)
    above, slash, below = text.partition("/")
    if not slash:
        return _degrees(text) or text
    parts = re.split(r"[\s()/·⋅•∙*.,-]+", _SQUARED.sub(r"\1^2/", below))
    units = [(_degrees(part) or part).replace("degC", "K") for part in parts if part]
    return "/".join([above, *units])


# What makes a bracketed text a unit and no symbol or remark: Pint also reads
# "Tin" as terainch and "pinch" as picoinch. In any case, so that "Mw" is
# refused and not read as kW.
_UNIT_WORD = re.compile(
    r"(?<![A-Za-z])(?:[WJ]|Wh|(?i:[kMG](?:Wh?|J|cal)|M{0,2}Btu|kg|lbs?|deg[CFKR]?"
    r"|kelvin|rankine|USD|EUR|GBP|NZD|AUD|cents?))(?![a-z])|[$€£¢]"
)


# A comma, or a space beside a word, parts a unit from a remark ("Q, kW",
# "kW design"); the space of "kW h" and "kJ/kg K" is part of the unit.
_BESIDE_A_REMARK = re.compile(
    r"\s*[,;]\s*|\s+(?:at|in)\s+|\s+(?=[A-Za-z]{3})|(?<=[A-Za-z]{3})\s+"
)
_PER_TIME = re.compile(r"\b(?:per|hours?|days?|years?)\b", re.I)


def _with_pieces(text: str) -> list[str]:
    """Return a bracketed text and the pieces of it that may be its unit."""
    if _PER_TIME.search(text):
        return [text]
    return [text, *_BESIDE_A_REMARK.split(text)]


def _header_unit(field: str, label: Any) -> Optional[str]:
    """Return the unit a header names in brackets, if any: one the column can
    have, or else one it cannot, for the input checks to refuse by name."""
    if not isinstance(label, str):
        return None
    texts = [
        _usual_spelling(piece)
        for text in _split_header(label)[1]
        for piece in _with_pieces(text)
        if re.search("[A-Za-z]", piece)
    ]
    others = filter(_UNIT_WORD.search, texts)
    return next((text for text in texts if _fits(field, text)), next(others, None))


def _column_unit(
    field: str, given: Optional[str], label: Any, sheet_name: str
) -> Optional[str]:
    """Return a column's unit: the units row's, or where that is blank the
    one its header names. Two that differ are refused; a header text that is
    no unit of the column, as its symbol, leaves the units row's."""
    if field not in INPUT_UNIT_RULES:
        return given
    named = _header_unit(field, label)
    if given is None or given.strip() in ("", "-"):
        return given if named is None else named
    if not _fits(field, given):
        given = _usual_spelling(given)
    if named is None:
        return given
    if not _fits(field, named):
        if named != given:
            warnings.warn(
                f"{sheet_name}'s column {label!r} names {named!r} in its header, "
                "which cannot be read as a unit of that column; its values are "
                f"taken in the units row's {given!r}.",
                UserWarning,
                stacklevel=4,
            )
        return given
    if not _same_unit(field, given, named):
        raise ValueError(
            f"{sheet_name}'s column {label!r} names the unit {named!r} in its "
            f"header and {given!r} in the units row; keep the right one."
        )
    return given


def _canonical(field: str, number: float, unit: str) -> float:
    value = {"value": number, "unit": unit}
    return float(standardise_input_value(value, field_name=field))


def _fits(field: str, unit: str) -> bool:
    """Whether ``unit`` is a unit that ``field`` can have."""
    try:
        _canonical(field, 1.0, unit)
    except (PintError, ValueError):
        return False
    return True


def _same_unit(field: str, first: str, second: str) -> bool:
    """Whether 0 and 1 of ``field`` mean the same in both units."""
    return all(_fits(field, unit) for unit in (first, second)) and all(
        math.isclose(
            _canonical(field, number, first),
            _canonical(field, number, second),
            abs_tol=1e-12,
        )
        for number in (0.0, 1.0)
    )


def _map_header_row(header: list, sheet_name: str) -> Optional[list]:
    """Return the field name for each column, or None when no header is known."""
    aliases = {
        _header_key(alias): field
        for field, names in _HEADER_ALIASES[sheet_name].items()
        for alias in (field, *names)
    }
    labels = [
        cell.strip() if isinstance(cell, str) and cell.strip() else None
        for cell in header
    ]
    fields = [aliases.get(_header_key(label)) if label else None for label in labels]
    if not any(fields):
        return None
    for field in set(filter(None, fields)):
        columns = [label for label, f in zip(labels, fields) if f == field]
        if len(columns) > 1:
            raise ValueError(
                f"{sheet_name} has more than one column for {field!r}: "
                f"{', '.join(repr(column) for column in columns)}."
            )
    unknown = [label for label, f in zip(labels, fields) if label and not f]
    if unknown:
        no_zones = sheet_name == "Stream Data" and "zone" not in fields
        warnings.warn(
            f"{sheet_name} column(s) {', '.join(repr(u) for u in unknown)} "
            "are not recognised and were ignored."
            + (" No column gives the zones: all streams go into one zone." * no_zones),
            UserWarning,
            stacklevel=4,
        )
    return fields


def problem_frame_from_sheet(
    df_full: pd.DataFrame,
    sheet_name: str,
    row_units: int,
    row_data: int,
) -> tuple[pd.DataFrame, dict]:
    """Select a stream or utility table's columns and their units.

    Columns are matched by the header text in the first row. A header with no
    recognised column name falls back to the fixed column order.
    """
    col_names, _ = get_column_names_and_units(df_full, sheet_name, row_units)
    raw_units = [
        unit.replace("°", "deg") if isinstance(unit, str) else None
        for unit in df_full.iloc[row_units].tolist()
    ]
    fields = _map_header_row(df_full.iloc[0].tolist(), sheet_name)
    if fields is None:
        warnings.warn(
            f"{sheet_name} header row has no recognised column names; columns "
            f"are read in the order {', '.join(col_names)}.",
            UserWarning,
            stacklevel=3,
        )
        count = min(len(df_full.columns), len(col_names))
        fields = col_names[:count] + [None] * (len(df_full.columns) - count)
    positions = [index for index, field in enumerate(fields) if field]
    _refuse_data_as_units(df_full.iloc[row_units].tolist(), fields, sheet_name)
    df_data = df_full.iloc[row_data:, positions].copy()
    df_data.columns = [fields[index] for index in positions]
    header = df_full.iloc[0].tolist()
    units_map = {
        fields[index]: _column_unit(
            fields[index], raw_units[index], header[index], sheet_name
        )
        for index in positions
    }
    return df_data, units_map


def _refuse_data_as_units(units_row: list, fields: list, sheet_name: str) -> None:
    """Refuse a units row that holds a number: no unit is a number, so it is
    a data row, and a table with no units row would lose its first stream
    or utility to it (review finding 54)."""
    for cell, field in zip(units_row, fields):
        if not field:
            continue
        if isinstance(cell, bool):
            continue
        try:
            number = float(cell)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            raise ValueError(
                f"{sheet_name}'s units row (the row after the column names) "
                f"holds {cell!r} under {field!r}, a number, not a unit: the "
                "table has no units row. Add one (for example degC under "
                "t_supply, kW under heat_flow) or the first data row is lost."
            )


def summary_frame_from_sheet(
    df_full: pd.DataFrame,
    row_units: int,
    row_data: int,
) -> tuple[pd.DataFrame, dict]:
    """Name a summary table's columns by position and collect their units."""
    col_names, col_units = get_column_names_and_units(df_full, "Summary", row_units)
    df_data = df_full.iloc[row_data:, : len(col_names)].copy()
    df_data.columns = col_names[: len(df_data.columns)]
    return df_data, dict(zip(col_names, col_units))


def problem_records_from_frame(df_data: pd.DataFrame, units_map: dict) -> list:
    """Convert stream/utility tables into JSON-ready row dictionaries with units."""
    if df_data.empty:
        return []

    clean_df = df_data.replace({pd.NA: None}).reset_index(drop=True)
    # Blank separator rows (empty or whitespace-only cells) carry no data; drop
    # them before numeric cells are wrapped as {"value": None, ...} records.
    clean_df = clean_df.loc[~clean_df.map(_is_blank_cell).all(axis=1)]
    if clean_df.empty:
        return []
    records = clean_df.to_dict(orient="records")

    for column_name, unit in units_map.items():
        if column_name not in clean_df.columns:
            continue

        column_values = clean_df[column_name]
        if isinstance(unit, str) and unit.strip():
            numeric_values = pd.to_numeric(column_values, errors="coerce")
            missing = column_values.isna() | column_values.map(
                lambda value: isinstance(value, str) and not value.strip()
            )
            invalid = numeric_values.isna() & ~missing
            invalid |= column_values.map(
                lambda value: isinstance(value, (bool, np.bool_))
            )
            if invalid.any():
                row = invalid[invalid].index[0]
                raise ValueError(
                    f"Column {column_name!r} has a non-numeric value at "
                    f"data row {row + 1}: {column_values.loc[row]!r}."
                )
            value_entries = [
                {"value": (None if pd.isna(val) else float(val)), "unit": unit}
                for val in numeric_values
            ]
            for record, value_entry in zip(records, value_entries):
                record[column_name] = value_entry
        else:
            for record, value in zip(records, column_values):
                record[column_name] = value if not pd.isna(value) else None

    return records


def _is_blank_cell(value: Any) -> bool:
    if isinstance(value, str):
        return not value.strip()
    return value is None or bool(pd.isna(value))


def target_records_from_frame(
    df_data: pd.DataFrame,
    units_map: dict,
    project_name: str,
) -> list:
    """Convert one summary table into structured target records."""
    filtered = _filtered_summary_frame(df_data, project_name=project_name)
    if filtered.empty:
        return []

    hot_cols, cold_cols, other_cols = _partition_summary_columns(filtered.columns)
    clean_df = filtered.replace({pd.NA: None}).where(~filtered.isna(), None)
    base_records = clean_df[other_cols].to_dict(orient="records")

    results = []
    for row_index, record in enumerate(base_records):
        entry = {
            "hot_utilities": _utility_records_from_row(
                clean_df,
                row_index,
                hot_cols,
                units_map=units_map,
            ),
            "cold_utilities": _utility_records_from_row(
                clean_df,
                row_index,
                cold_cols,
                units_map=units_map,
            ),
        }
        for column_name, value in record.items():
            unit = units_map.get(column_name)
            entry[column_name] = _summary_field_data(
                column_name,
                value,
                unit=unit,
            )
        items = list(entry.items())
        results.append(dict(items[2:] + items[:2]))

    return results


def _filtered_summary_frame(
    df_data: pd.DataFrame,
    *,
    project_name: str,
) -> pd.DataFrame:
    if df_data.empty:
        return df_data

    name_series = df_data["name"]
    mask_valid = name_series.map(lambda value: isinstance(value, str))
    has_total_site = name_series.eq("Total Site Targets").any()
    mask_skip = name_series.eq("Individual Process Targets")
    if has_total_site:
        mask_skip |= name_series.eq("Total Process Targets")
    filtered = df_data.loc[mask_valid & ~mask_skip].reset_index(drop=True).copy()
    if filtered.empty:
        return filtered

    original_names = filtered["name"].copy()
    total_names = {
        "Total Site Targets",
        "Total Process Targets",
        "Total Integrated Targets",
    }
    mask_total = original_names.isin(total_names)
    mask_utility = original_names.isin(["Total Site Targets", "Total Process Targets"])
    filtered["scope"] = original_names.astype(str)
    filtered.loc[mask_total, "scope"] = project_name
    filtered.loc[~mask_total, "scope"] = (
        project_name + "/" + original_names[~mask_total].astype(str)
    )
    filtered["zone_type"] = ZoneType.P.value
    filtered.loc[mask_total, "zone_type"] = ZoneType.S.value
    filtered["integration_type"] = IntegrationType.Process.value
    filtered.loc[mask_utility, "integration_type"] = IntegrationType.Utility.value
    filtered["target_method"] = TargetMethod.HeatExchange.value
    filtered = filtered.drop(columns=["name"])
    return filtered


def _partition_summary_columns(columns) -> tuple[list[str], list[str], list[str]]:
    hot_cols = [col for col in columns if str(col).startswith("HU::")]
    cold_cols = [col for col in columns if str(col).startswith("CU::")]
    other_cols = [col for col in columns if col not in hot_cols + cold_cols]
    return hot_cols, cold_cols, other_cols


def _utility_records_from_row(
    frame: pd.DataFrame,
    row_index: int,
    columns: list[str],
    *,
    units_map: dict,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for column_name in columns:
        value = frame.iloc[row_index][column_name]
        numeric_value = None if value is None or pd.isna(value) else float(value)
        records.append(
            {
                "name": str(column_name)[4:],
                "heat_flow": {
                    "value": numeric_value,
                    "unit": units_map.get(column_name),
                },
            }
        )
    return records


def _summary_field_data(
    column_name: str,
    value: Any,
    *,
    unit: Optional[str],
) -> Any:
    if column_name == "pinch_temp":
        return _temp_pinch_data(
            value,
            unit=unit,
            is_total_process_target=False,
        )
    if column_name == "degree_of_integration":
        if value is None or pd.isna(value):
            return {"value": None, "unit": unit}
        return {"value": float(value) * 100, "unit": unit}
    if pd.api.types.is_number(value) and isinstance(unit, str) and unit:
        return {"value": float(value), "unit": unit}
    return value if value is not None else None


def _temp_pinch_data(
    value: Any,
    *,
    unit: Optional[str],
    is_total_process_target: bool,
) -> dict[str, dict[str, Any]]:
    cold_temp, hot_temp = _parse_temp_pinch(value)
    if is_total_process_target:
        cold_temp = None
        hot_temp = None
    return {
        "cold_temp": {"value": cold_temp, "unit": unit},
        "hot_temp": {"value": hot_temp, "unit": unit},
    }


def _parse_temp_pinch(value: Any) -> tuple[Optional[float], Optional[float]]:
    if value in (None, ""):
        return None, None
    parts = [part.strip() for part in str(value).split(";")]
    if len(parts) == 1:
        parts = [parts[0], parts[0]]
    elif len(parts) != 2:
        raise ValueError(f"Invalid pinch_temp value: {value!r}")
    cold_temp = None if parts[0] == "" else float(parts[0])
    hot_temp = None if parts[1] == "" else float(parts[1])
    return cold_temp, hot_temp
