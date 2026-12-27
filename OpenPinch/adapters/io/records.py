"""Input normalisation helpers shared by Excel/CSV/JSON ingestion paths."""

import warnings

import pandas as pd
from pydantic import BaseModel

__all__ = ["validate_stream_data", "validate_utility_data"]


################################################################################
# Public API
################################################################################


def validate_stream_data(sd: pd.DataFrame):
    """Normalise stream records and fill missing names/zones with sensible defaults."""
    default_zone = "Process Zone"
    default_stream_prefix = "S"

    def _normalize_label(value, prefix: str):
        if value is None or pd.isna(value):
            return value
        original = _label_text(value)
        text = original
        if "." in text:
            text = text.replace(".", "-")
        if text.isdigit():
            text = f"{prefix}{text}"
        if text != original:
            warnings.warn(
                f"Name {original!r} was changed to {text!r}: dots become dashes "
                "and numeric names get a prefix.",
                UserWarning,
                stacklevel=4,
            )
        return text

    def _is_missing(value) -> bool:
        # pd.isna answers a list or a dict element by element.
        if isinstance(value, (list, tuple, dict)):
            return False
        return (
            value is None
            or pd.isna(value)
            or (isinstance(value, str) and not value.strip())
        )

    def _has_content(record: dict) -> bool:
        for value in record.values():
            if not _is_missing(value):
                return True
        return False

    def _normalise_records(records: list[dict]) -> list[dict]:
        cleaned = []
        append = cleaned.append
        previous_zone = None
        used_names = set()
        original_names: dict[tuple, str] = {}
        original_zones: dict[str, str] = {}
        next_default_name_idx = 1

        for row, record in enumerate(records, start=1):
            record = _given_fields(record, "streams", row)
            if record is None:
                continue
            record = record.copy()
            if not _has_content(record):
                continue

            zone = record.get("zone")
            if _is_missing(zone):
                record["zone"] = previous_zone if previous_zone else default_zone
            else:
                zone = zone.strip() if isinstance(zone, str) else zone
                record["zone"] = _normalize_label(zone, "Z")
                # Two zones whose names clean to one were merged, halving
                # the site's utility row (review finding 56).
                original = _label_text(zone)
                earlier = original_zones.setdefault(record["zone"], original)
                if earlier != original:
                    raise ValueError(
                        f"Zone names {earlier!r} and {original!r} both become "
                        f"{record['zone']!r}; rename one of them."
                    )
            previous_zone = record["zone"]

            name = record.get("name")
            if _is_missing(name):
                while f"{default_stream_prefix}{next_default_name_idx}" in used_names:
                    next_default_name_idx += 1
                record["name"] = f"{default_stream_prefix}{next_default_name_idx}"
                next_default_name_idx += 1
                warnings.warn(
                    f"A stream in zone {record['zone']!r} has no name; it was "
                    f"named {record['name']!r}.",
                    UserWarning,
                    stacklevel=3,
                )
            else:
                record["name"] = _normalize_label(name, default_stream_prefix)
                key = (record["zone"], record["name"])
                original = _label_text(name)
                earlier = original_names.setdefault(key, original)
                if earlier != original:
                    raise ValueError(
                        f"Stream names {earlier!r} and {original!r} in zone "
                        f"{record['zone']!r} both become {record['name']!r}; "
                        "rename one of them."
                    )

            used_names.add(record["name"])
            append(record)

        return cleaned

    if sd is None:
        return []

    if isinstance(sd, pd.DataFrame):
        if sd.empty:
            return sd
        records = sd.replace({pd.NA: None}).to_dict(orient="records")
        return pd.DataFrame(_normalise_records(records))

    return _normalise_records(sd)


def validate_utility_data(ud: pd.DataFrame):
    """Drop utility rows without a name."""
    if ud is None:
        return []

    if isinstance(ud, pd.DataFrame):
        if ud.empty:
            return ud
        if "name" in ud.columns:
            ud = ud.copy()
            ud["name"] = ud["name"].map(
                lambda value: (
                    value if value is None or pd.isna(value) else _label_text(value)
                )
            )
            name_series = ud["name"]
            valid = ~name_series.isna()
            if valid.any():
                valid &= name_series.astype(str).str.strip() != ""
            records = ud.replace({pd.NA: None}).to_dict(orient="records")
            for row, record in enumerate(records, start=1):
                if not valid.iloc[row - 1]:
                    _warn_unnamed_utility(row, record)
            ud = ud.loc[valid].reset_index(drop=True)
        return ud

    cleaned = []
    append = cleaned.append
    for row, record in enumerate(ud, start=1):
        record = _given_fields(record, "utilities", row)
        if record is None:
            continue
        name = record.get("name")
        if (
            name is None
            or pd.isna(name)
            or (isinstance(name, str) and not name.strip())
        ):
            _warn_unnamed_utility(row, record)
            continue
        record = {**record, "name": _label_text(name)}
        append(record)
    return cleaned


def _given_fields(record, name: str, row: int) -> dict | None:
    """Return one record of the list ``name`` as a dict of what it was given.

    ``None`` is an empty row; anything else that holds no named fields stops
    the load.
    """
    if record is None or isinstance(record, dict):
        return record
    if isinstance(record, BaseModel):
        # Only what was given: a default of the model would count as given
        # and keep THERMAL_HTC and THERMAL_DT_CONT out.
        return record.model_dump(exclude_unset=True)
    raise ValueError(
        f"{name}, row {row}: {record!r} is not a record; give a mapping of "
        "field names to values."
    )


def _warn_unnamed_utility(row: int, record: dict) -> None:
    """Warn when a utility row dropped for having no name carries data."""
    if any(_cell_has_data(value) for key, value in record.items() if key != "name"):
        warnings.warn(
            f"Utility data: utility row {row} has no name and was ignored.",
            UserWarning,
            stacklevel=4,
        )


def _cell_has_data(value) -> bool:
    if isinstance(value, dict):
        value = value.get("value", value.get("values"))
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple)):
        return any(_cell_has_data(item) for item in value)
    return value is not None and not pd.isna(value)


def _label_text(value) -> str:
    """Return a name as text; spreadsheets give numeric names as numbers."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()
