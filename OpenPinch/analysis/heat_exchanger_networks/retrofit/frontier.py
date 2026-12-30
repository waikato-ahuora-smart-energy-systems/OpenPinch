"""Retrofit frontier over the number of search steps."""

from __future__ import annotations

from collections.abc import Sequence

from ....contracts.synthesis.retrofit import HeatExchangerNetworkRetrofitDesign


def mark_dominated(
    designs: Sequence[HeatExchangerNetworkRetrofitDesign],
) -> tuple[HeatExchangerNetworkRetrofitDesign, ...]:
    """``designs`` (in order of search steps, one per step unless they hold
    their ``steps``) with dominated ones marked.

    A design is dominated when one from an earlier step has at least its net
    annual benefit. Steps, not modification records, count: a structural
    step can keep several area additions.
    """
    steps = [
        place if design.steps is None else design.steps
        for place, design in enumerate(designs)
    ]
    return tuple(
        design.model_copy(
            update={
                "dominated": any(
                    before < step
                    and earlier.net_annual_benefit >= design.net_annual_benefit
                    for before, earlier in zip(steps, designs, strict=True)
                )
            }
        )
        for step, design in zip(steps, designs, strict=True)
    )
