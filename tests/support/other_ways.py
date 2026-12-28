"""One case written in other ways that say the same thing.

Every way takes a case of plain numbers in degC, kW and $/MWh, as
``level_case`` writes it, and returns a new one.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy


def rows_reversed(case: dict) -> dict:
    """The streams and the utilities listed from last to first."""
    return case | {
        "streams": case["streams"][::-1],
        "utilities": case["utilities"][::-1],
    }


def streams_renamed(case: dict) -> dict:
    """New names, with signs in them, that sort the other way round."""
    last = len(case["streams"])
    return _streams(
        case, lambda at, row: [row | {"name": f"{last - at:02d} / feed-{at} (50%)"}]
    )


def one_name_twice(case: dict) -> dict:
    """The first two streams of every zone under one name."""
    names: dict[str, list[str]] = {}
    for row in case["streams"]:
        names.setdefault(row["zone"], []).append(row["name"])
    return _streams(
        case,
        lambda _at, row: [
            row | {"name": "Twin"} if row["name"] in names[row["zone"]][:2] else row
        ],
    )


def in_kelvin(case: dict) -> dict:
    return _in_units(case, temperature=lambda t: (t + 273.15, "K"))


def in_fahrenheit(case: dict) -> dict:
    return _in_units(
        case,
        temperature=lambda t: (1.8 * t + 32.0, "degF"),
        approach=lambda dt: (1.8 * dt, "delta_degF"),
    )


def in_megawatts(case: dict) -> dict:
    return _in_units(case, heat=lambda q: (q / 1000.0, "MW"))


def in_thousand_dollars(case: dict) -> dict:
    return _in_units(case, price=lambda p: (p / 1000.0, "k$/MWh"))


def streams_cut_in_two(case: dict) -> dict:
    """Every stream as two, one after the other, 40 % and 60 % of its way."""
    return _streams(case, lambda _at, row: _cut(row, 0.4))


def utilities_cut_in_two(case: dict) -> dict:
    """Every utility as two of the same price, one after the other."""
    return case | {
        "utilities": [half for row in case["utilities"] for half in _cut(row, 0.5)]
    }


def periods_cut_in_two(case: dict) -> dict:
    """Every period as two equal halves of half its weight."""
    options = case["options"]

    def twice(values):
        return [value for value in values for _half in range(2)]

    names = [f"{name}{half}" for name in options["PROBLEM_PERIOD_IDS"] for half in "ab"]
    weights = [0.5 * weight for weight in twice(options["PROBLEM_PERIOD_WEIGHTS"])]
    return _streams(
        case
        | {
            "options": options
            | {"PROBLEM_PERIOD_IDS": names, "PROBLEM_PERIOD_WEIGHTS": weights}
        },
        lambda _at, row: [
            row
            | {
                "heat_flow": row["heat_flow"]
                | {"values": twice(row["heat_flow"]["values"])}
            }
        ],
    )


def one_level_deeper(case: dict) -> dict:
    """The same zones, all of them inside a community."""
    tree = case["zone_tree"]
    deeper = _streams(case, lambda _at, row: [row | {"zone": "Over/" + row["zone"]}])
    return deeper | {
        "zone_tree": {"name": "Over", "type": "Community", "children": [tree]}
    }


def no_zone_tree(case: dict) -> dict:
    """The streams' own addresses say where the zones are."""
    return {key: value for key, value in case.items() if key != "zone_tree"}


def a_tiny_stream_far_away(case: dict) -> dict:
    """A hundredth of a milliwatt, far hotter than all else."""
    first = case["streams"][0]
    tiny = first | {
        "name": "Tiny",
        "t_supply": 400.0,
        "t_target": 390.0,
        "heat_flow": 1e-8,
    }
    return case | {"streams": [*case["streams"], tiny]}


def _streams(case: dict, write: Callable[[int, dict], list[dict]]) -> dict:
    rows = [
        new
        for at, row in enumerate(case["streams"])
        for new in write(at, deepcopy(row))
    ]
    return case | {"streams": rows}


def _cut(row: dict, share: float) -> list[dict]:
    """``row`` up to ``share`` of its temperature change, and the rest of it."""
    middle = row["t_supply"] + share * (row["t_target"] - row["t_supply"])
    first = row | {"name": row["name"] + " first", "t_target": middle}
    rest = row | {"name": row["name"] + " rest", "t_supply": middle}
    if "heat_flow" in row:
        first["heat_flow"] = share * row["heat_flow"]
        rest["heat_flow"] = (1.0 - share) * row["heat_flow"]
    return [first, rest]


def _in_units(case: dict, *, temperature=None, approach=None, heat=None, price=None):
    units = {
        "t_supply": temperature,
        "t_target": temperature,
        "dt_cont": approach,
        "heat_flow": heat,
        "price": price,
    }

    def write(row: dict) -> dict:
        new = dict(row)
        for field, unit in units.items():
            if unit is not None and field in row:
                value, name = unit(row[field])
                new[field] = {"value": value, "unit": name}
        return new

    return case | {
        "streams": [write(row) for row in case["streams"]],
        "utilities": [write(row) for row in case["utilities"]],
    }
