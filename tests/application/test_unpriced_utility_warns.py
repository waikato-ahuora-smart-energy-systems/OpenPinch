"""A utility given no price warns once, naming the price it is given.

Review 2026-12-16 answer 6 (row R5.5): a utility with no price took
``COSTING_UTILITY_PRICE`` without a word.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

from OpenPinch import PinchProblem

_CASES = Path(__file__).parents[2] / "OpenPinch" / "tutorials" / "sample_cases"


def test_a_utility_with_no_price_warns_once_naming_the_price_used():
    source = json.loads((_CASES / "basic_pinch.json").read_text())
    source["utilities"][0].pop("price")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        PinchProblem(source).target.direct_heat_integration()

    named = [
        str(w.message)
        for w in caught
        if "HU" in str(w.message) and "COSTING_UTILITY_PRICE" in str(w.message)
    ]
    assert len(named) == 1
    assert "100 $/MWh" in named[0]
