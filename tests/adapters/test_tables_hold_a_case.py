"""A stream and utility table holds what a JSON case does.

Each case is written as a pair of CSV files and as a workbook, and both are
read as a user reads them.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from OpenPinch import PinchProblem

STREAMS = [
    ["Zone", "Name", "Ts", "Tt", "Duty"],
    [None, None, "degC", "degC", "kW"],
    ["Plant", "H", 200.0, 100.0, 1000.0],
    ["Plant", "C", 50.0, 150.0, 1500.0],
]
UTILITIES = [
    ["Name", "Type", "Ts", "Tt", "Price"],
    [None, None, "degC", "degC", "$/MWh"],
    ["Steam", "Hot", 250.0, 249.0, 30.0],
    ["Water", "Cold", 15.0, 25.0, 2.0],
]


def _with(table: list[list], **columns: list) -> list[list]:
    """``table`` with more columns, each a header, a unit and its cells."""
    rows = [list(row) for row in table]
    for cells in columns.values():
        for row, cell in zip(rows, cells, strict=True):
            row.append(cell)
    return rows


def _problem(
    folder: Path, form: str, streams: list, utilities: list, **options
) -> PinchProblem:
    """The case of two tables, read from files of the ``form``."""
    if form == "csv":
        for name, rows in (("streams", streams), ("utilities", utilities)):
            pd.DataFrame(rows).to_csv(folder / f"{name}.csv", header=False, index=False)
        return PinchProblem(folder)
    path = folder / "case.xlsx"
    with pd.ExcelWriter(path) as writer:
        for name, rows in (
            ("Stream Data", streams),
            ("Utility Data", utilities),
            ("Options", list(options.items()) or [["### Option ###", "Value"]]),
        ):
            pd.DataFrame(rows).to_excel(
                writer, sheet_name=name, header=False, index=False
            )
    return PinchProblem(path)


FORMS = pytest.mark.parametrize("form", ["csv", "xlsx"])


@FORMS
def test_a_table_holds_a_condenser(tmp_path, form):
    """Its enthalpies say that it gives heat at one temperature. Their columns
    were ignored, with a warning, and the stream refused."""
    streams = [
        *STREAMS,
        ["Plant", "Condenser", 96.5, 96.5, 3311.0],
    ]
    streams = _with(
        streams,
        supply=["Supply enthalpy", "kJ/kg", None, None, 655.0],
        target=["Target enthalpy", "kJ/kg", None, None, 0.0],
    )

    target = _problem(
        tmp_path, form, streams, UTILITIES
    ).target.direct_heat_integration()

    assert target.hot_utility_target == pytest.approx(0.0, abs=1e-6)
    assert target.cold_utility_target == pytest.approx(2811.0)


@FORMS
def test_a_table_holds_every_field_of_a_record(tmp_path, form):
    """A blank cell is a field that is not given. A column of theirs was
    ignored with a warning: a limit on a utility too, so its bill was short."""
    fields = {
        "Supply pressure": ("p_supply", "bar", 2.0),
        "Target pressure": ("p_target", "bar", 1.0),
        "Supply enthalpy": ("h_supply", "kJ/kg", 655.0),
        "Target enthalpy": ("h_target", "kJ/kg", 0.0),
        "Fluid": ("fluid_name", None, "Water"),
        "Fluid phase": ("fluid_phase", None, "liquid"),
        "Active": ("active", None, False),
        "Maximum heat flow": ("maximum_heat_flow", "MW", 0.3),
    }
    tables = {}
    for kind, table in (("streams", STREAMS), ("utilities", UTILITIES)):
        tables[kind] = _with(
            table,
            **{
                field: [header, unit, value, None]
                for header, (field, unit, value) in fields.items()
                if kind == "utilities" or field != "maximum_heat_flow"
            },
        )

    inputs = _problem(tmp_path, form, **tables).to_problem_json()

    for kind, taken in (("streams", 7), ("utilities", 8)):
        given, blank = inputs[kind]
        for field, unit, value in list(fields.values())[:taken]:
            entry = {"value": value, "unit": unit} if unit else value
            assert given[field] == entry, field
            assert blank.get(field, True) in (None, True, {"value": None, "unit": unit})


@FORMS
@pytest.mark.parametrize(
    ("cell", "heating"),
    [("1.0", 500.0), ("0.0", 1500.0), ("FALSE ", 1500.0), (" yes", 500.0)],
)
def test_a_stream_is_active_by_any_usual_cell(tmp_path, form, cell, heating):
    """Exported columns hold 1.0, and typed ones a space. Both were refused."""
    streams = _with(STREAMS, active=["Active", None, cell, None])

    target = _problem(
        tmp_path, form, streams, UTILITIES
    ).target.direct_heat_integration()

    assert target.hot_utility_target == pytest.approx(heating)


@FORMS
@pytest.mark.parametrize(
    ("kind", "record"),
    [("streams", "Stream 1 'H'"), ("utilities", "Utility 1 'Steam'")],
)
def test_an_unknown_fluid_is_refused_with_its_record(tmp_path, form, kind, record):
    """A fluid is one of CoolProp. The error named no stream or utility."""
    tables = {"streams": STREAMS, "utilities": UTILITIES}
    tables[kind] = _with(tables[kind], fluid=["Fluid", None, "Whey", None])

    with pytest.raises(ValueError, match=f"{record}: field .*fluid_name.*'Whey'"):
        _problem(tmp_path, form, **tables)


@FORMS
def test_a_lone_utility_without_column_names_is_refused(tmp_path, form):
    """It was taken for the column names, and the default utilities for it."""
    with pytest.raises(ValueError, match="must include at least 3 rows"):
        _problem(tmp_path, form, STREAMS, UTILITIES[2:3])


@FORMS
@pytest.mark.parametrize("rows", [1, 2])
def test_a_utility_table_may_have_no_utility(tmp_path, form, rows):
    """A JSON case may give none, and takes the default ones. A table with its
    column names alone, or with their units, was refused."""
    problem = _problem(tmp_path, form, STREAMS, UTILITIES[:rows])

    assert problem.to_problem_json()["utilities"] == []
    assert [utility.name for utility in problem.master_zone.hot_utilities] == ["HU"]


PERIODS = ["normal", "high"]


@FORMS
@pytest.mark.parametrize(("first", "unit"), [(0, "kW"), (1, "kW"), (0, None)])
def test_a_table_holds_a_duty_in_each_period(tmp_path, form, first, unit):
    """The columns ``Duty [normal]`` and ``Duty [high]``, in either order, are one
    duty. They were refused as two columns for it. The names are periods where
    the Options sheet lists them; CSV files have no options, so there the
    columns of one field name them."""
    ids = PERIODS[first:] + PERIODS[:first]
    duty = {"normal": [1000.0, 1500.0], "high": [1000.0, 1800.0]}
    streams = _with(
        [row[:4] for row in STREAMS],
        **{name: [f"Duty [{name}]", unit, *duty[name]] for name in ids},
    )
    options = {"PROBLEM_PERIOD_IDS": str(PERIODS)}

    problem = _problem(tmp_path, form, streams, UTILITIES, **options)

    heating = {
        period: problem.target.direct_heat_integration(period_id=period)
        for period in PERIODS
    }
    assert heating["normal"].hot_utility_target == pytest.approx(500.0)
    assert heating["high"].hot_utility_target == pytest.approx(800.0)


@pytest.mark.parametrize("unit", ["", " (kW)"])
@pytest.mark.parametrize("names", [("hot", "cold"), ("hi", "lo"), ("in", "out")])
def test_a_csv_period_may_have_the_name_of_a_symbol(tmp_path, names, unit):
    """Each was taken for a symbol, as "Ts" is, and the columns were refused for
    a word of a unit that none of them holds."""
    one, other = names
    streams = _with(
        [row[:4] for row in STREAMS],
        one=[f"Duty{unit} [{one}]", "kW", 1000.0, 1500.0],
        other=[f"Duty{unit} [{other}]", "kW", 1000.0, 1800.0],
    )

    problem = _problem(tmp_path, "csv", streams, UTILITIES)

    heating = [
        problem.target.direct_heat_integration(period_id=name).hot_utility_target
        for name in names
    ]
    assert heating == pytest.approx([500.0, 800.0])


def test_a_period_named_by_a_unit_is_refused_with_the_reason(tmp_path):
    """CSV files have no options to list it in, so it is taken for a unit. They
    were refused as two columns for one field, without a word of the name."""
    streams = _with(
        [row[:4] for row in STREAMS],
        c=["Duty [Case C]", "kW", 1000.0, 1500.0],
        f=["Duty [Case F]", "kW", 1000.0, 1800.0],
    )

    with pytest.raises(ValueError, match="name of a period may hold no word of a unit"):
        _problem(tmp_path, "csv", streams, UTILITIES)


def test_a_period_named_by_the_letter_of_a_symbol_is_refused_with_the_reason(tmp_path):
    """It holds no word of a unit, which was the one reason given."""
    streams = _with(
        [row[:4] for row in STREAMS],
        t=["Duty [T]", "kW", 1000.0, 1500.0],
        n=["Duty [N]", "kW", 1000.0, 1800.0],
    )

    with pytest.raises(ValueError, match="nor be the letter of a symbol, such as T"):
        _problem(tmp_path, "csv", streams, UTILITIES)


def test_a_case_gives_one_answer_as_json_csv_and_workbook(tmp_path):
    """Two periods with a condenser and a limit on the steam, each with its value
    in each period."""
    periods = {
        "supply": ["Supply enthalpy", "kJ/kg", None, None, 655.0],
        "target": ["Target enthalpy", "kJ/kg", None, None, 0.0],
        "normal": ["Duty [normal]", "kW", 1000.0, 2500.0, 311.0],
        "high": ["Duty [high]", "kW", 1000.0, 2800.0, 400.0],
    }
    streams = _with(
        [row[:4] for row in [*STREAMS, ["Plant", "Condenser", 96.5, 96.5]]], **periods
    )
    limits = {
        "normal": ["Maximum heat flow (MW) [normal]", None, 0.9, None],
        "high": ["Maximum heat flow (MW) [high]", None, 1.1, None],
    }
    options = {"PROBLEM_PERIOD_IDS": str(PERIODS)}
    case = {
        "streams": [
            {
                "zone": zone,
                "name": name,
                "t_supply": supply,
                "t_target": target,
                "heat_flow": {"values": [normal, high], "unit": "kW"},
            }
            | ({"h_supply": rich, "h_target": lean} if rich else {})
            for zone, name, supply, target, rich, lean, normal, high in streams[2:]
        ],
        "utilities": [
            dict(zip(("name", "type", "t_supply", "t_target", "price"), row))
            for row in UTILITIES[2:]
        ],
        "options": {"PROBLEM_PERIOD_IDS": PERIODS},
    }
    case["utilities"][0]["maximum_heat_flow"] = {"values": [0.9, 1.1], "unit": "MW"}

    read = [PinchProblem(case, project_name="Site")]
    for form in ("csv", "xlsx"):
        folder = tmp_path / form
        folder.mkdir()
        tables = streams, _with(UTILITIES, **limits)
        read.append(_problem(folder, form, *tables, **options))

    for problem in read:
        targets = [
            problem.target.direct_heat_integration(period_id=period)
            for period in PERIODS
        ]
        heating = [target.hot_utility_target for target in targets]
        assert heating == pytest.approx([1189.0, 1400.0])
        # Steam at 30 $/MWh up to its limit, and the default at 100 above it.
        cost = [target.utility_cost for target in targets]
        assert cost == pytest.approx([27.0 + 28.9, 33.0 + 30.0])


@FORMS
def test_a_limit_may_be_blank_in_one_period(tmp_path, form):
    """There is none in that period, as in a JSON case whose limit names the
    other. A duty that is blank in one period is refused."""
    options = {"PROBLEM_PERIOD_IDS": str(PERIODS)}
    duties = {name: [f"Duty [{name}]", "kW", 1000.0, 1500.0] for name in PERIODS}
    streams = _with([row[:4] for row in STREAMS], **duties)
    limits = {
        "normal": ["Maximum heat flow [normal]", "kW", None, None],
        "high": ["Maximum heat flow [high]", "kW", 300.0, None],
    }

    problem = _problem(tmp_path, form, streams, _with(UTILITIES, **limits), **options)

    cost = [
        problem.target.direct_heat_integration(period_id=period).utility_cost
        for period in PERIODS
    ]
    assert cost == pytest.approx([15.0, 9.0 + 20.0])
    streams[3][-1] = None
    with pytest.raises(
        ValueError, match="'heat_flow \\[high\\]' is blank at data row 2"
    ):
        _problem(tmp_path, form, streams, UTILITIES, **options)
