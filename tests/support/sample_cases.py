"""Packaged sample cases without their cooling water.

A refrigerator rejects what it can to a case's cooling water before air, so a
test of the heat that air takes needs a case that has none.
"""

from __future__ import annotations

import json

from OpenPinch.resources import read_sample_case

__all__ = ["without_cooling_water"]


def without_cooling_water(name: str = "basic_pinch.json") -> dict:
    """The sample case ``name`` with only its hot utilities."""
    case = json.loads(read_sample_case(name))
    hot = [utility for utility in case["utilities"] if utility["type"] == "Hot"]
    return case | {"utilities": hot}
