"""A table is read in the units and zones that its headers name."""

import pytest

from OpenPinch import PinchProblem
from OpenPinch.domain.value import Value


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


@pytest.mark.parametrize(
    "columns",
    [
        "Supply temperature (Ts),Target temperature (Tt),Duty (H),HTC (h)",
        "Ts (in),Tt (out),Duty (dH),HTC (U)",
        "Ts (deg C),Tt (Celsius),Duty (in kW),HTC (kW/m2K)",
        "Ts (T),Tt (C),Duty (KW),HTC (kW/m²·K)",
        "Ts (°C),Tt [degC],Duty (w/o losses),HTC (kW/(m2.K))",
    ],
)
def test_a_right_units_row_stands_beside_a_symbol_or_a_usual_spelling(
    tmp_path, columns
):
    # "Ts" was read as terasecond, and "kW/m2K" as another unit than kW/m^2/K,
    # so that the load stopped (review finding J15).
    source = _csv_case(
        tmp_path,
        f"zone,name,{columns}",
        ",,degC,degC,kW,kW/m^2/K",
        "P,H,200,100,1000,1",
        "P,C,50,150,1500,1",
    )
    assert _heating(source) == pytest.approx(500.0, abs=1e-6)


@pytest.mark.parametrize(
    "unit",
    [
        "W/m2K",
        "W/m²K",
        "W/m²·K",
        "W/m2 K",
        "W/m^2K",
        "W/m2-K",
        "W/(m2.K)",
        "W/(m2 K)",
        "W/m2°C",
        "W/m²C",
    ],
)
def test_a_usual_spelling_of_w_per_m2_k_is_read_as_that_unit(tmp_path, unit):
    # Over a blank units row it stopped the load as a unit htc cannot have.
    source = _csv_case(
        tmp_path,
        f"zone,name,ts,tt,duty,HTC ({unit})",
        ",,degC,degC,kW,",
        "P,H,200,100,1000,500",
        "P,C,50,150,1500,500",
    )
    htc = PinchProblem(source).to_problem_json()["streams"][0]["htc"]
    assert float(Value(htc).to("kW/m^2/K")) == pytest.approx(0.5, abs=1e-9)


@pytest.mark.parametrize(
    ("columns", "hot", "cold"),
    [
        ("Supply temperature (Ts),Target temperature (Tt),Duty (H)", 1000, 1500),
        ("Ts (in),Tt (out),Duty (dH)", 1000, 1500),
        ("Ts (T),Tt (T),Heat capacity flowrate (CP)", 10, 15),
    ],
)
@pytest.mark.parametrize("htc", ["h", "U", "k", "alpha"])
def test_a_symbol_in_a_header_is_no_unit_over_a_blank_units_row(
    tmp_path, columns, hot, cold, htc
):
    # "Ts" was read as terasecond and "H" as henry, and the load stopped.
    source = _csv_case(
        tmp_path,
        f"zone,name,{columns},HTC ({htc})",
        ",,,,,",
        f"P,H,200,100,{hot},1",
        f"P,C,50,150,{cold},1",
    )
    assert _heating(source) == pytest.approx(500.0, abs=1e-6)


@pytest.mark.parametrize(
    ("ts", "tt", "duty"),
    [
        ("Tin", "Tout", "Qh"),
        ("Th", "Tc", "Qc"),
        ("Thi", "Tho", "QH"),
        ("Tci", "Tco", "data"),
        ("in/out", "n/a", "w/o losses"),
        ("pinch", "hot", "average/day"),
    ],
)
@pytest.mark.parametrize("htc", ["hf", "hc", "hin"])
def test_no_symbol_or_word_is_a_unit_over_a_blank_units_row(
    tmp_path, ts, tt, duty, htc
):
    # "Tin" was read as terainch, "Qh" as quettahour and "pinch" as picoinch,
    # and the load stopped where 0.13.0 loaded the table (review finding K13).
    source = _csv_case(
        tmp_path,
        f"zone,name,ts ({ts}),tt ({tt}),duty ({duty}),HTC ({htc})",
        ",,,,,",
        "P,H,200,100,1000,1",
        "P,C,50,150,1500,1",
    )
    assert _heating(source) == pytest.approx(500.0, abs=1e-6)


@pytest.mark.parametrize(
    ("ts", "duty", "hot", "cold"),
    [
        ("T, °C", "Q, kW", 1000, 1500),
        ("°C at inlet", "kW design", 1000, 1500),
        ("inlet, °C", "kW thermal", 1000, 1500),
        ("°C max", "KW", 1000, 1500),
        ("supply °C", "design, MW", 1, 1.5),
        ("°C", "avg MW", 1, 1.5),
    ],
)
def test_a_unit_beside_a_remark_is_read_over_a_blank_units_row(
    tmp_path, ts, duty, hot, cold
):
    source = _csv_case(
        tmp_path,
        f'zone,name,"ts ({ts})",tt,"duty ({duty})"',
        ",,,,",
        f"P,H,200,100,{hot}",
        f"P,C,50,150,{cold}",
    )
    assert _heating(source) == pytest.approx(500.0, abs=1e-6)


@pytest.mark.parametrize("celsius", ["deg C", "Celsius", "degrees C", "in °C"])
def test_a_usual_wording_of_a_unit_is_read_over_a_blank_units_row(tmp_path, celsius):
    # It stopped the load as a unit the column cannot have.
    source = _csv_case(
        tmp_path,
        f"zone,name,ts ({celsius}),tt ({celsius}),duty (in MW)",
        ",,,,",
        "P,H,200,100,1",
        "P,C,50,150,1.5",
    )
    assert _heating(source) == pytest.approx(500.0, abs=1e-6)


@pytest.mark.parametrize("header", ["HTC", "HTC (kW/m2K)", "HTC (kW/m²K)"])
@pytest.mark.parametrize("unit", ["kW/m2K", "kW/m²K", "kW/m²·K"])
def test_a_units_row_may_hold_the_same_usual_spelling(tmp_path, header, unit):
    # "kW/m2K" in the units row stopped the load as a unit htc cannot have.
    source = _csv_case(
        tmp_path,
        f"zone,name,ts,tt,duty,{header}",
        f",,degC,degC,kW,{unit}",
        "P,H,200,100,1000,1",
        "P,C,50,150,1500,1",
    )
    assert _heating(source) == pytest.approx(500.0, abs=1e-6)


@pytest.mark.parametrize("text", ["kW/C", "mcp", "m·cp"])
def test_a_usual_header_of_a_heat_capacity_flowrate_is_read(tmp_path, text):
    # "C" was read as coulomb and "mcp" as a unit, and the load stopped.
    source = _csv_case(
        tmp_path,
        f"zone,name,ts,tt,Cp ({text})",
        ",,degC,degC,",
        "P,H,200,100,10",
        "P,C,50,150,15",
    )
    assert _heating(source) == pytest.approx(500.0, abs=1e-6)


@pytest.mark.parametrize(
    ("ts", "duty", "htc"),
    [
        ("Kelvin", "kW", "kW/m2K"),
        ("Rankine", "kW", "kW/m2K"),
        ("°C", "MMBtu/h", "kW/m2K"),
        ("°C", "mmbtu/hr", "kW/m2K"),
        ("°C", "MWth", "kW/m2K"),
        ("°C", "kW", "Btu/h/ft2/F"),
        ("°C", "kW", "Btu/(h ft2 F)"),
        ("°C", "kW", "BTU/hr-ft2-°F"),
        ("°C", "kW", "Btu/hr·ft²·°F"),
        ("°C", "kW", "kcal/(h m2 K)"),
    ],
)
def test_a_unit_that_differs_from_the_units_row_is_refused_in_any_spelling(
    tmp_path, ts, duty, htc
):
    # Pint does not read "MMBtu/h", "ft2/F" or "Kelvin", and the units row won
    # without a word: 1 MMBtu/h was taken as 1 kW (review finding K11).
    source = _csv_case(
        tmp_path,
        f"zone,name,ts ({ts}),tt,duty ({duty}),HTC ({htc})",
        ",,degC,degC,kW,kW/m^2/K",
        "P,H,200,100,1000,1",
        "P,C,50,150,1500,1",
    )
    with pytest.raises(ValueError, match="names the unit .* in the units row"):
        PinchProblem(source)


@pytest.mark.parametrize("unit", ["MWh", "Mw", "1000 kW", "kJ/kg", "EUR/h"])
def test_a_header_unit_that_cannot_be_compared_gives_a_warning(tmp_path, unit):
    # The units row won without a word (review finding K11).
    source = _csv_case(
        tmp_path,
        f"zone,name,ts,tt,duty ({unit})",
        ",,degC,degC,kW",
        "P,H,200,100,1000",
        "P,C,50,150,1500",
    )
    with pytest.warns(UserWarning, match=rf"'duty \({unit}\)'.*units row's 'kW'"):
        problem = PinchProblem(source)
    target = problem.target.direct_heat_integration()
    assert float(target.hot_utility_target) == pytest.approx(500.0, abs=1e-6)


@pytest.mark.parametrize("co2", ["kg CO2/kWh", "kgCO2e/kWh", "kg CO₂-eq/kWh"])
def test_a_right_price_and_emission_header_gives_no_warning(tmp_path, co2, recwarn):
    # A currency or CO2 that Pint does not know is no contradiction.
    source = _csv_case(
        tmp_path,
        "zone,name,ts (Tin),tt (Tout),duty (Qh)",
        ",,degC,degC,kW",
        "P,H,200,100,1000",
        "P,C,50,150,1500",
    )
    (tmp_path / "utilities.csv").write_text(
        f"name,type,ts,tt,price (US$/MWh),emission factor ({co2})\n"
        ",,degC,degC,$/MWh,kg/kWh\n"
        "HPS,Hot,280,279,40,0.2\n"
        "CW,Cold,15,20,2,0\n",
        encoding="utf-8",
    )
    PinchProblem(source)
    assert not [str(w.message) for w in recwarn if "in its header" in str(w.message)]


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


_BTU_PER_H = 1055.05585262 / 3600 / 1000  # kW


@pytest.mark.parametrize("place", ["header", "units row", "both", "over the default"])
@pytest.mark.parametrize(
    ("column", "unit", "factor"),
    [
        ("CP", "kW/deg C", 1.0),
        ("CP", "kW/° C", 1.0),
        ("CP", "kW/degree C", 1.0),
        ("CP", "kW / degrees Celsius", 1.0),
        ("CP", "kW per deg C", 1.0),
        ("CP", "kW/deg K", 1.0),
        ("CP", "MW/(deg C)", 1000.0),
        ("CP", "Btu/h deg F", _BTU_PER_H * 1.8),
        ("HTC", "kW/m2 deg C", 1.0),
        ("HTC", "kW/(m2 deg C)", 1.0),
        ("HTC", "kW/m^2.deg C", 1.0),
        ("HTC", "kW/m²deg C", 1.0),
        ("HTC", "W/m2 deg C", 0.001),
        ("HTC", "kcal/h m2 deg C", 4.184 / 3600),
        ("HTC", "Btu/h ft2 deg F", _BTU_PER_H * 1.8 / 0.3048**2),
    ],
)
def test_a_degree_in_a_compound_unit_is_a_degree_of_temperature(
    tmp_path, column, unit, factor, place
):
    # "deg C" was read as an angle and a degree: 57.3 times too much, or a
    # units row that seemed to differ (review finding L4).
    default = {"CP": "kW/K", "HTC": "kW/m^2/K"}[column]
    header = column if place == "units row" else f"{column} ({unit})"
    row = {"header": "", "over the default": default}.get(place, unit)
    cells = {"CP": "10,1", "HTC": "1,10"}[column]
    other = {"CP": "HTC", "HTC": "CP"}[column]
    source = _csv_case(
        tmp_path,
        f"zone,name,ts,tt,{header},{other}",
        f",,degC,degC,{row},",
        f"P,H,200,100,{cells}",
        f"P,C,50,150,{cells}",
    )
    if place == "over the default" and factor != 1.0:
        with pytest.raises(ValueError, match="names the unit"):
            PinchProblem(source)
        return
    field = {"CP": "heat_capacity_flowrate", "HTC": "htc"}[column]
    value = Value(PinchProblem(source).to_problem_json()["streams"][0][field])
    given = float(cells.split(",")[0])
    assert float(value.to(default)) == pytest.approx(given * factor, rel=1e-4)


_DROPPED = ["kW*deg/K", "kW deg/K", "kW/K/rad", "kW/K/ppm", "kW/K/turn", "kW/K %"]


@pytest.mark.parametrize("unit", _DROPPED)
def test_a_word_that_pint_drops_is_refused_in_the_units_row(tmp_path, unit):
    # Pint takes "deg" for pi/180 and "ppm" for 1e-6, and the numbers were
    # scaled by it without a word (review finding L4).
    source = _csv_case(
        tmp_path,
        "zone,name,ts,tt,CP",
        f",,degC,degC,{unit}",
        "P,H,200,100,10",
        "P,C,50,150,15",
    )
    with pytest.raises(ValueError, match="'CP'.*angle or a ratio"):
        PinchProblem(source)


@pytest.mark.parametrize("unit", [*_DROPPED, "kW/deg", "kW/°"])
def test_a_word_that_pint_drops_is_never_part_of_a_header_unit(tmp_path, unit):
    # The default unit is taken instead, as in 0.13.0, and a warning says so
    # (review finding L4).
    source = _csv_case(
        tmp_path,
        f"zone,name,ts,tt,CP ({unit})",
        ",,degC,degC,",
        "P,H,200,100,10",
        "P,C,50,150,15",
    )
    with pytest.warns(UserWarning, match=r"'CP \(.*in its header.*default"):
        problem = PinchProblem(source)
    target = problem.target.direct_heat_integration()
    assert float(target.hot_utility_target) == pytest.approx(500.0, abs=1e-6)


@pytest.mark.parametrize("row", [",,,,,", ",,degC,degC,kW/K,kW/m^2/K"])
@pytest.mark.parametrize(
    ("ts", "cp", "htc"),
    [
        ("deg. C", "kW K-1", "kW m-2 K-1"),
        ("deg.C", "kW·K-1", "kW·m-2·K-1"),
        ("ºC", "kW K⁻¹", "kW m⁻² K⁻¹"),
        ("oC", "kW K^-1", "kW m^-2 K^-1"),
        ("˚C", "kW K**-1", "kW.m-2.K-1"),
        ("in deg. C", "kW/deg. C", "kW/(m2 deg. C)"),
        ("Ts, deg. C", "kW °C-1", "kW/sqm K"),
        ("deg. C max", "CP, kW K−1", "h (kW/m2K)"),
    ],
)
def test_a_right_header_unit_loads_in_any_common_spelling(
    tmp_path, ts, cp, htc, row, recwarn
):
    # Over a blank units row the load stopped where 0.13.0 worked, and beside a
    # right one a warning called the unit unreadable (review finding L5).
    source = _csv_case(
        tmp_path,
        f'zone,name,"ts ({ts})","tt ({ts})","CP ({cp})","HTC ({htc})"',
        row,
        "P,H,200,100,10,1",
        "P,C,50,150,15,1",
    )
    assert _heating(source) == pytest.approx(500.0, abs=1e-6)
    assert not [str(w.message) for w in recwarn if "in its header" in str(w.message)]


@pytest.mark.parametrize(
    "duty",
    [
        "(1000 BTU/h)",
        "(10^6 kcal/h)",
        "(10⁶ kcal/h)",
        "(million Btu/h)",
        "(MM Btu/h)",
        "(kW x1000)",
        "(kW) (x 1000)",
        "(thousand kW)",
        "(tons)",
        "(Joules/s)",
    ],
)
def test_how_many_of_a_unit_is_not_dropped_in_silence(tmp_path, duty):
    # The unit was read without its thousand or million, as if the number were
    # a remark beside it (review finding L5, its neighbours).
    source = _csv_case(
        tmp_path,
        f"zone,name,ts,tt,duty {duty}",
        ",,degC,degC,",
        "P,H,200,100,1000",
        "P,C,50,150,1500",
    )
    with pytest.warns(UserWarning, match="in its header.*default unit 'kW'"):
        problem = PinchProblem(source)
    target = problem.target.direct_heat_integration()
    assert float(target.hot_utility_target) == pytest.approx(500.0, abs=1e-6)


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
