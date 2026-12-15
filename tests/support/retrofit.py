"""Stand-ins for retrofit search results in tests that stub the search."""

from __future__ import annotations

from OpenPinch.contracts.synthesis.retrofit import HeatExchangerNetworkRetrofitResult


def empty_retrofit_result() -> HeatExchangerNetworkRetrofitResult:
    """A retrofit result with no frontier, for a stubbed search whose test
    checks only what the search was given: ``design.retrofit`` still copies
    the result to set each design's emissions."""
    return HeatExchangerNetworkRetrofitResult.model_construct(
        frontier=(), evaluated_designs=0, failed_solves=()
    )
