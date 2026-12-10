"""The result contracts' value-with-unit models validate one way."""

import math

import pytest
from pydantic import ValidationError

from OpenPinch.contracts.common import FiniteQuantity
from OpenPinch.contracts.heat_recovery_dt_min import HeatRecoveryQuantity
from OpenPinch.contracts.hpr_refrigerant_screen import RefrigerantScreenQuantity
from OpenPinch.contracts.utility_placement import QuantityValue


@pytest.mark.parametrize(
    "model", [QuantityValue, HeatRecoveryQuantity, RefrigerantScreenQuantity]
)
def test_result_quantities_share_one_finite_quantity(model):
    # Their names stay, as published schema definitions; the rules are one.
    assert issubclass(model, FiniteQuantity)

    quantity = model(value=-0.0, unit=" kW ")
    assert (quantity.value, quantity.unit) == (0.0, "kW")
    assert math.copysign(1.0, quantity.value) == 1.0
    for value, unit in ((True, "kW"), (math.inf, "kW"), (1.0, "  ")):
        with pytest.raises(ValidationError):
            model(value=value, unit=unit)
