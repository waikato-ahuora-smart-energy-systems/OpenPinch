"""A table is read in the units and zones that its headers name."""

import pytest

from OpenPinch import PinchProblem


def _csv_case(folder, header, units, *rows):
    (folder / "streams.csv").write_text(
        "\n".join([header, units, *rows]) + "\n", encoding="utf-8"
    )
    (folder / "utilities.csv").write_text(
        "name,type,ts,tt,price\n"
        ",,degC,degC,$/MWh\n"
        "HPS,Hot,280,279,40\n"
        "CW,Cold,15,20,2\n",
        encoding="utf-8",
    )
    return str(folder)


def _heating(source):
    target = PinchProblem(source).target.direct_heat_integration()
    return float(target.hot_utility_target)


def test_a_unit_in_the_header_counts_when_the_units_row_is_blank(tmp_path):
    # The hot stream covers 1,000 of the 1,500 kW the cold one needs. The MW
    # were dropped and the duties read as kW: 0.5 kW.
    source = _csv_case(
        tmp_path,
        "zone,name,ts (degC),tt (degC),duty (MW)",
        ",,,,",
        "P,H,200,100,1",
        "P,C,50,150,1.5",
    )
    assert _heating(source) == pytest.approx(500.0, abs=1e-6)


def test_a_header_unit_that_differs_from_the_units_row_is_refused(tmp_path):
    # The header was not read: 1,000 kW under MW gave 500,000 kW of heating.
    source = _csv_case(
        tmp_path,
        "zone,name,ts (K),tt [degC],duty (kW)",
        ",,K,°C,MW",
        "P,H,473.15,100,1000",
        "P,C,323.15,150,1500",
    )
    with pytest.raises(ValueError, match=r"'duty \(kW\)'.*'kW'.*'MW'"):
        PinchProblem(source)


@pytest.mark.parametrize("unit", ["kJ/kg.K", "kJ/kgK", "Mw/K"])
def test_a_header_unit_the_column_cannot_have_is_refused(tmp_path, unit):
    # A specific heat was read as a heat capacity flowrate in kW/K.
    source = _csv_case(
        tmp_path,
        f"zone,name,ts,tt,Cp ({unit})",
        ",,degC,degC,",
        "P,H,200,100,10",
        "P,C,50,150,15",
    )
    with pytest.raises(ValueError, match="heat_capacity_flowrate"):
        PinchProblem(source)


def test_a_header_unit_in_the_wrong_case_is_refused_not_ignored(tmp_path):
    # Ignored, (Mw) gave a plant 1,000 times too small without a word.
    source = _csv_case(
        tmp_path,
        "zone,name,ts,tt,duty (Mw)",
        ",,degC,degC,",
        "P,H,200,100,1",
        "P,C,50,150,1.5",
    )
    with pytest.raises(ValueError, match="'Mw'"):
        PinchProblem(source)


def test_a_subsystem_column_gives_the_zones(tmp_path):
    # The Excel edition's header for the process. It was ignored, and every
    # stream went into one process.
    source = _csv_case(
        tmp_path,
        "Subsystem,name,ts,tt,duty",
        ",,degC,degC,kW",
        "A,H,200,100,1000",
        "B,C,50,150,1500",
    )
    assert sorted(PinchProblem(source).master_zone.subzones) == ["A", "B"]


def test_an_ignored_column_that_may_be_the_zones_says_what_follows(tmp_path):
    source = _csv_case(
        tmp_path,
        "Plant area,name,ts,tt,duty",
        ",,degC,degC,kW",
        "A,H,200,100,1000",
        "B,C,50,150,1500",
    )
    with pytest.warns(UserWarning, match="'Plant area'.*all streams .* one zone"):
        PinchProblem(source)


@pytest.mark.parametrize(
    ("delimiter", "name", "duty"),
    [(";", "semicolon", "1000"), ("\t", "tab", "1000"), (";", "semicolon", "1000,5")],
)
def test_a_file_with_another_delimiter_is_refused_by_its_name(
    tmp_path, delimiter, name, duty
):
    # It gave a field error for every stream, or the parser's own message.
    source = _csv_case(
        tmp_path,
        delimiter.join(["zone", "name", "ts", "tt", "duty"]),
        delimiter.join(["", "", "degC", "degC", "kW"]),
        delimiter.join(["P", "H", "200", "100", duty]),
        delimiter.join(["P", "C", "50", "150", "1500"]),
    )
    with pytest.raises(ValueError, match=f"Stream Data.*{name}"):
        PinchProblem(source)


@pytest.mark.parametrize("remark", ["design", "summer", "min"])
def test_a_remark_in_a_header_is_ignored(tmp_path, remark):
    # "min" for minimum also reads as minutes, which no column can have.
    source = _csv_case(
        tmp_path,
        f"zone,name,ts,tt,duty ({remark})",
        ",,degC,degC,",
        "P,H,200,100,1000",
        "P,C,50,150,1500",
    )
    assert _heating(source) == pytest.approx(500.0, abs=1e-6)
