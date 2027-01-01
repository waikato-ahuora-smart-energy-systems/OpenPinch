"""A header text is a unit only where known words cover all of it."""

import warnings
from contextlib import suppress

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pint.errors import PintError

from OpenPinch.adapters.io.tabular import problem_frame_from_sheet
from OpenPinch.contracts.units import standardise_input_value


def _unit_read(header, row=None):
    """Return the unit a column is read in, None being its default."""
    utility = header.startswith(("price", "emission"))
    sheet = "Utility Data" if utility else "Stream Data"
    table = pd.DataFrame([["name", header], [None, row], ["A", 1.0]])
    units = problem_frame_from_sheet(table, sheet, 1, 2)[1]
    return next(unit for field, unit in units.items() if field != "name")


@pytest.mark.parametrize(
    "header",
    [
        *("ts (F1)", "ts (K1)", "ts (C2)", "ts (F-1)", "ts (stream F)"),
        *("ts (stream F1)", "ts (deg C max)", "ts (°C at inlet)", "ts (2030_base)"),
        *("duty (W1)", "duty (unit W1)", "duty (C.W.)", "duty (rev 2_b)"),
        *("duty (kW design)", "duty (avg MW)", "duty (kW thermal)", "duty (hp)"),
        *("duty (mm Btu/h)", "duty (10E6 Btu/h)", "duty (millions of Btu/h)"),
        *("duty (mln kJ/h)", "duty (Mio kcal/h)", "duty (thousands kW)"),
        *("duty (mw design)", "HTC (kW/m^2_K)", "HTC (w/m2K)", "CP (kW/K1)"),
        *("price (R$/MWh)", "price (C$/MWh)", "price (EUR/MWh)", "price (m$/MWh)"),
        *("emission factor (long tons/MWh)", "emission factor (mt CO2/MWh)"),
        *("HTC (kW (m² K)⁻¹)", "HTC [kW (m2 K)^-1]", "HTC [kW (clean)/m2 K]"),
        *("HTC (kW/(m2, K))", "CP [kW (K)-1]", "CP (kW, per K)"),
        *("duty (МВт)", "duty (千瓦)", "duty (MW [th)"),
    ],
)
def test_a_header_text_that_is_not_wholly_a_unit_leaves_the_default(header):
    # A tag, a multiplier or a foreign word was split off or read as a part of a
    # unit: 200 "F1" were 93 degC and a "mm Btu/h" one Btu/h (review finding M4).
    # The options of a workbook may name another default.
    with pytest.warns(UserWarning, match="in its header.*default unit.*INPUT_UNIT"):
        assert _unit_read(header) is None


@pytest.mark.parametrize(
    ("header", "row"),
    [
        *(("ts (F1)", "degC"), ("ts (K1)", "degC"), ("duty (W1)", "kW")),
        *(("duty (mln kJ/h)", "GJ/h"), ("duty (mm Btu/h)", "MBtu/h")),
        *(("duty (kW, thousands)", "MW"), ("duty (kW (000s))", "MW")),
        *(("duty (MW, HX-101)", "kW"), ("duty (MW design)", "kW")),
        *(("price (R$/MWh)", "$/MWh"), ("emission factor (mt/MWh)", "kg/kWh")),
        ("HTC (kW/m^2_K)", "kW/m^2/K"),
    ],
)
def test_a_header_text_not_wholly_a_unit_yields_to_the_units_row(header, row):
    # All but the tag "HX-101" stopped the load, as a contradiction or with an error
    # of the tokenizer, where 0.13.0 read the table right (review finding M4).
    with pytest.warns(UserWarning, match="in its header.*units row's"):
        assert _unit_read(header, row) == row


@pytest.mark.parametrize(
    ("header", "unit", "unread"),
    [
        ("duty (MW, HX-101)", "MW", "HX-101"),
        ("duty (kW, thousands)", "kW", "thousands"),
        ("duty (kW) (x 1000)", "kW", "x 1000"),
        ("duty (Btu/h; millions)", "Btu/h", "millions"),
        ("duty (MW, kW)", "MW", "kW"),
        ("ts (max, °C)", "degC", "max"),
    ],
)
def test_a_piece_beside_a_header_unit_is_named_in_a_warning(header, unit, unread):
    # The multiplier of "kW, thousands" was dropped in silence (review finding M4).
    with pytest.warns(UserWarning, match=f"names '.?{unread}.*header's '{unit}'"):
        assert _unit_read(header) == unit


@pytest.mark.parametrize(
    ("header", "row", "unit"),
    [
        ("CP (kBtu/h/F)", None, "kBtu/h/degF"),
        ("CP (kBtu/hr-F)", None, "kBtu/h/degF"),
        ("CP (kW/delta_degC)", None, "kW/K"),
        ("duty (Megawatts)", None, "MW"),
        ("price (USD$/MWh)", None, "$/MWh"),
        ("emission factor (metric tons/MWh)", None, "t/MWh"),
        ("emission factor (metric tons CO2/MWh)", "kg/kWh", "kg/kWh"),
        ("emission factor (metric tonnes/MWh)", "kg/kWh", "kg/kWh"),
        *(("price ($/(kWh_e))", None, "$/kWh"), ("duty ((MWth))", None, "MW")),
        *(("duty (MW", None, "MW"), ("duty (kW (th)", None, "kW")),
        *(("duty (MW))", None, "MW"), ("price ($/kWh)]", None, "$/kWh")),
        ("price (USD/(MWh(th)))", None, "USD/MWh"),
        ("emission factor (kgCO2/(MWh_th))", None, "kg/MWh"),
        *(("ps (bar)", None, "bar"), ("supply pressure [kPa]", None, "kPa")),
        *(("pt (MPa)", None, "MPa"), ("pt (psi)", None, "psi")),
        *(("pt (Pa)", None, "Pa"), ("pt (atm)", None, "atm")),
        *(("ps (bara)", None, "bar"), ("pt (psia)", None, "psi")),
        *(("ps (kPaa)", None, "kPa"), ("ps (bar)", "bara", "bar")),
    ],
)
def test_a_wholly_known_header_unit_is_read_without_a_warning(
    header, row, unit, recwarn
):
    # "kBtu/h/F" was passed over in silence and a metric ton was read as a US
    # short ton (review finding M4).
    assert _unit_read(header, row) == unit
    assert not recwarn.list


_NOISE = ("F1", "1000", "x10", "10^3", "MM", "mm", "metric", "R$", "2_b", "HX-101")
_UNITS = ("kW", "MW", "Btu/h", "°C", "deg F", "$/MWh", "W/m2 K", "kJ/kg", "Mw", "h")


@given(
    field=st.sampled_from(("t_supply", "heat_flow", "htc", "price", "emission_factor")),
    parts=st.lists(st.sampled_from(_UNITS + _NOISE), max_size=3)
    | st.text("FKWCMkhmst$°·/^*_-.,;0123²% ", max_size=10).map(lambda text: [text]),
    joint=st.sampled_from((" ", ", ", "; ")),
    row=st.sampled_from((None, "", "kW", "degC", "$/MWh")),
)
def test_no_header_text_changes_a_table_in_silence_or_breaks_it(
    field, parts, joint, row
):
    # The units row or the default stands, or a unit is read whose rest is named
    # in a warning; the one error is that of two units (review finding M4).
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        try:
            unit = _unit_read(f"{field} ({joint.join(parts)})", row)
        except ValueError as error:
            assert "in the units row; keep the right one" in str(error)
            assert row and not set(parts) & set(_NOISE)
            return
    if row:
        assert unit == row
    elif unit:
        with suppress(PintError):  # Another unit is refused by its name.
            standardise_input_value({"value": 1.0, "unit": unit}, field_name=field)
            assert said or not set(parts) & set(_NOISE)
