"""The shared number converters in ``OpenPinch.analysis.numerics``."""

from __future__ import annotations

import math

from OpenPinch.analysis import numerics


def test_optional_float_reads_a_number_or_gives_none():
    # Package review step 13: one converter for the HEN backend's and the
    # verification's two identical copies.
    assert numerics.optional_float(2) == 2.0
    assert numerics.optional_float("2.5") == 2.5
    assert math.isinf(numerics.optional_float(float("inf")))
    assert numerics.optional_float(None) is None
    assert numerics.optional_float("not a number") is None
    assert numerics.optional_float([1.0]) is None


def test_is_finite_number_says_whether_a_value_reads_as_a_finite_float():
    assert numerics.is_finite_number(3)
    assert numerics.is_finite_number("1e3")
    assert not numerics.is_finite_number(float("nan"))
    assert not numerics.is_finite_number(float("-inf"))
    assert not numerics.is_finite_number(None)
    assert not numerics.is_finite_number("x")
