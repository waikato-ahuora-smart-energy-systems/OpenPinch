"""Domain values that contracts carry by their JSON form, as Pydantic types.

``ReportValue`` and ``ReportStreamCollection`` annotate contract fields that
hold a :class:`Value` or a :class:`StreamCollection`. In Python the field holds
the domain object; in JSON it is the object's ``to_dict()``, read back on
validation; and the JSON Schema is one shared definition of that form, so
Pydantic's own schema generator describes the contract.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Annotated, Any

from pydantic import GetPydanticSchema
from pydantic_core import core_schema

from ..domain.stream_collection import StreamCollection
from ..domain.value import Value
from .units import coerce_output_value

# What Value.to_dict() emits: a scalar, or one value per operating period.
VALUE_JSON_SCHEMA: dict[str, Any] = {
    "title": "Value",
    "description": "A value with its unit; period-valued when it has 'values'.",
    "oneOf": [
        {
            "type": "object",
            "properties": {
                "value": {"type": ["number", "null"]},
                "unit": {"type": "string"},
            },
            "required": ["value", "unit"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "values": {"type": "array", "items": {"type": "number"}},
                "unit": {"type": "string"},
                "weights": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["values", "unit"],
            "additionalProperties": False,
        },
    ],
}


def _column(items: dict[str, Any]) -> dict[str, Any]:
    return {"type": "array", "items": items}


_NUMBER_COLUMN = _column({"type": ["number", "null"]})

# What StreamCollection.to_dict() emits: one array per column, one entry per
# stream, in reporting order. NaN magnitudes serialise as null.
_STREAM_COLUMNS: dict[str, Any] = {
    "name": _column({"type": "string"}),
    "category": _column(
        {
            "enum": [
                "hot_stream",
                "cold_stream",
                "hot_utility",
                "cold_utility",
                "other",
            ]
        }
    ),
    "type": _column({"type": "string"}),
    "is_process_stream": _column({"type": "boolean"}),
    "t_supply": _NUMBER_COLUMN,
    "t_target": _NUMBER_COLUMN,
    "heat_flow": _NUMBER_COLUMN,
    "dt_cont": _NUMBER_COLUMN,
    "dt_cont_multiplier": _NUMBER_COLUMN,
    "htc": _NUMBER_COLUMN,
    "active": _column({"type": "boolean"}),
}
STREAM_COLLECTION_JSON_SCHEMA: dict[str, Any] = {
    "title": "StreamCollection",
    "description": "Streams by column, as StreamCollection.to_dict().",
    "type": "object",
    "properties": _STREAM_COLUMNS,
    "required": list(_STREAM_COLUMNS),
    "additionalProperties": False,
}


def report_value(value: Any, *, metric_name: str) -> Value | None:
    """A report metric as a ``Value``, in the metric's default display unit.

    A ``Value``, or a mapping or object with a unit, is kept as given; a plain
    number or a unit-less mapping takes the field's default unit. Configured
    display units are applied by the callers. An infinite value is refused:
    JSON has no infinity, so it would be written as null and reloaded as NaN.
    A missing value (NaN or ``None``) is allowed.
    """
    result = _as_report_value(value, metric_name=metric_name)
    if result is not None and _is_infinite(result):
        raise ValueError(f"{metric_name} must be finite or missing, not infinite")
    return result


def _as_report_value(value: Any, *, metric_name: str) -> Value | None:
    if value is None:
        return None
    if isinstance(value, Value):
        return Value(value)
    if hasattr(value, "model_dump") and not isinstance(value, Mapping):
        value = value.model_dump(mode="python")
    if isinstance(value, Mapping) and value.get("unit") is not None:
        return Value(value)
    if hasattr(value, "unit") and getattr(value, "unit", None) is not None:
        return Value(value)
    return coerce_output_value(value, metric_name=metric_name)


def _is_infinite(value: Value) -> bool:
    data = value.to_dict()
    magnitudes = data["values"] if "values" in data else [data["value"]]
    return any(m is not None and math.isinf(m) for m in magnitudes)


def _report_value(value: Any, info: core_schema.ValidationInfo) -> Any:
    # A report field is coerced as the metric of the same name.
    return report_value(value, metric_name=info.field_name)


def _stream_collection(value: Any, _info: core_schema.ValidationInfo) -> Any:
    # The JSON form is the rows ``StreamCollection.to_dict`` writes.
    if isinstance(value, Mapping):
        return StreamCollection.from_dict(value)
    return value


def _domain_type(
    cls: type,
    coerce: Callable[[Any, core_schema.ValidationInfo], Any],
    json_schema: dict[str, Any],
) -> GetPydanticSchema:
    """Pydantic schema hooks for a domain class carried by its ``to_dict()``."""

    def core(_source: Any, _handler: Any) -> core_schema.CoreSchema:
        return core_schema.with_info_before_validator_function(
            coerce,
            core_schema.is_instance_schema(cls),
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda instance: instance.to_dict(), when_used="json"
            ),
            # One reference, so the JSON Schema defines the type once.
            ref=f"{cls.__module__}.{cls.__qualname__}",
            metadata={"pydantic_js_functions": [lambda _s, _h: deepcopy(json_schema)]},
        )

    return GetPydanticSchema(core)


ReportValue = Annotated[Value, _domain_type(Value, _report_value, VALUE_JSON_SCHEMA)]
ReportStreamCollection = Annotated[
    StreamCollection,
    _domain_type(StreamCollection, _stream_collection, STREAM_COLLECTION_JSON_SCHEMA),
]

__all__ = [
    "ReportStreamCollection",
    "ReportValue",
    "STREAM_COLLECTION_JSON_SCHEMA",
    "VALUE_JSON_SCHEMA",
    "report_value",
]
