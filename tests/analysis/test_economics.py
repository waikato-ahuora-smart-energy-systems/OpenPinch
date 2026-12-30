"""Regression tests for costing utility helpers."""

import math

import pytest

from OpenPinch.analysis.economics import (
    compute_annual_capital_cost,
    compute_annual_energy_cost,
    compute_capital_cost,
    compute_capital_recovery_factor,
)
from OpenPinch.domain.value import Value

"""Test cases for the compute_capital_recovery_factor function."""


def test_crf_typical_case():
    """Test with typical values for interest and years."""
    i = 0.08
    n = 10
    result = compute_capital_recovery_factor(i, n)
    expected = i * (1 + i) ** n / ((1 + i) ** n - 1)
    assert math.isclose(result, expected, rel_tol=1e-9)


def test_crf_high_interest():
    """Test with a high interest rate."""
    result = compute_capital_recovery_factor(0.2, 5)
    assert result > 0.2


def test_crf_long_term():
    """Test for long project duration (n=30)."""
    result = compute_capital_recovery_factor(0.05, 30)
    assert result < 0.1


def test_crf_short_term():
    """Test with a short project duration (n=1)."""
    result = compute_capital_recovery_factor(0.1, 1)
    expected = 1.1
    assert math.isclose(result, expected, rel_tol=1e-9)


def test_crf_zero_interest_is_straight_line():
    """A zero rate recovers the capital evenly: 1 / n."""
    assert compute_capital_recovery_factor(0.0, 10) == pytest.approx(0.1)


def test_crf_zero_years_raises():
    """A service life must be positive."""
    with pytest.raises(ValueError, match="service life"):
        compute_capital_recovery_factor(0.08, 0)


def test_crf_negative_interest():
    """Negative interest should compute (though rarely used). Review G-CI-5:
    only the type was checked; the value is i(1+i)^n / ((1+i)^n - 1), below
    1/n when money loses value."""
    result = compute_capital_recovery_factor(-0.01, 10)
    growth = 0.99**10
    assert result == pytest.approx(-0.01 * growth / (growth - 1.0), rel=1e-12)
    assert result < 1.0 / 10


def test_compute_capital_cost_matches_formula():
    area = 120.0
    num_units = 3
    fixed = 1500.0
    variable = 80.0
    exponent = 0.65
    expected = num_units * fixed + num_units * variable * (area / num_units) ** exponent
    result = compute_capital_cost(area, num_units, fixed, variable, exponent)
    assert isinstance(result, Value)
    assert result.unit == "$"
    assert result.value == pytest.approx(expected)


def test_compute_annual_capital_cost_matches_crf_product():
    capital_cost = 50000.0
    discount_rate = 0.08
    service_life = 12
    expected = capital_cost * compute_capital_recovery_factor(
        discount_rate, service_life
    )
    result = compute_annual_capital_cost(capital_cost, discount_rate, service_life)
    assert isinstance(result, Value)
    assert result.unit == "$/y"
    assert result.value == pytest.approx(expected)


def test_compute_annual_capital_cost_rejects_out_of_range_inputs():
    # No silent clamping: configuration requires rate >= 0 and life >= 1.
    with pytest.raises(ValueError, match="service life"):
        compute_annual_capital_cost(Value(50000.0, "$"), 0.07, 0.5)
    with pytest.raises(ValueError, match="discount rate"):
        compute_annual_capital_cost(Value(50000.0, "$"), -0.01, 10.0)


def test_compute_annual_capital_cost_at_zero_rate_is_straight_line():
    result = compute_annual_capital_cost(Value(50000.0, "$"), 0.0, 10.0)

    assert result.value == pytest.approx(5000.0)


@pytest.mark.parametrize(
    "options",
    [{"COSTING_DISCOUNT_RATE": -0.01}, {"COSTING_SERVICE_LIFE": 0.5}],
)
def test_configuration_rejects_out_of_range_annualisation(options):
    from OpenPinch.domain.configuration_fields import validate_configuration_options

    with pytest.raises(ValueError):
        validate_configuration_options(options)


def test_compute_annual_energy_cost_converts_kw_hours_and_mwh_price():
    result = compute_annual_energy_cost(10.0, 100.0, 1000.0)

    assert isinstance(result, Value)
    assert result.unit == "$/y"
    assert result.value == pytest.approx(1000.0)


def test_compute_annual_energy_cost_clamps_negative_inputs():
    result = compute_annual_energy_cost(-10.0, -100.0, -1000.0)

    assert result.unit == "$/y"
    assert result.value == pytest.approx(0.0)


def test_compute_annual_energy_cost_of_a_credit_is_negative():
    # 100 kW cooled into steam sold for 26 $/MWh earns 20,800 $ in 8,000 h;
    # the price was held at 0 or more, so a credit counted as nothing and
    # heat taken from the steam cost nothing (R-PAY-2).
    result = compute_annual_energy_cost(100.0, -26.0, 8000.0)

    assert result.value == pytest.approx(-20_800.0)


def test_a_utilitys_effective_price_adds_its_carbon_cost():
    # Decided 2026-12-14: price + carbon price x emission factor. A factor in
    # kg/kWh is t/MWh, so 50 $/t x 0.2 kg/kWh adds 10 $/MWh. A zero factor or
    # carbon price leaves the price exactly as it was.
    from OpenPinch.analysis.economics import effective_price

    assert effective_price(100.0, 0.2, 50.0) == 110.0
    assert effective_price(73.1, 0.0, 50.0) == 73.1
    assert effective_price(73.1, 0.2, 0.0) == 73.1


def test_a_payback_is_the_same_for_a_period_and_for_its_two_equal_halves():
    # One period's payback added its penalty as years, and a shared machine's
    # took it off the saving, so one year split in two halves paid back
    # otherwise (C-13). Both are the capital over what the penalty leaves.
    from OpenPinch.analysis.economics import simple_payback

    halves = [(600.0 - 100.0), (600.0 - 100.0)]

    assert simple_payback(5000.0, 600.0 - 100.0) == 10.0
    assert simple_payback(5000.0, sum(halves) / 2.0) == 10.0
    assert simple_payback(5000.0, 100.0 - 100.0) == math.inf
