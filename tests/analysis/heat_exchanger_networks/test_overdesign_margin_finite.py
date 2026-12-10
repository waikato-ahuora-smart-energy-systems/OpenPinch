"""An infinite overdesign margin is refused before synthesis.

Review finding 76 (G-HENR-7): ``overdesign_percentage=inf`` passed the
margin's check and failed only after synthesis, as no network "could be
fitted to every period and rated".
"""

from __future__ import annotations

import pytest

from OpenPinch.analysis.heat_exchanger_networks.overdesign import validate_margin


def test_an_infinite_margin_is_refused():
    with pytest.raises(ValueError, match="finite"):
        validate_margin(float("inf"))
