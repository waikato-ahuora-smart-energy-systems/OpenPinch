"""A stand-in cascade for the kink search tests."""

from __future__ import annotations

from OpenPinch.analysis.heat_pumps.cycles.linear_segments import LinearSegments
from OpenPinch.analysis.heat_pumps.kink_search.costs import KinkCosts
from OpenPinch.analysis.heat_pumps.kink_search.designs import CascadeMachine
from OpenPinch.analysis.heat_pumps.kink_search.duty import DutyLimits
from OpenPinch.analysis.heat_pumps.targeting.cascade_vapour_compression import (
    _cascade_layout,
    _parse_cascade_hp_state_variables,
)


def cascade_machine(args) -> CascadeMachine:
    return CascadeMachine(
        args, _cascade_layout(args), _parse_cascade_hp_state_variables
    )


def stand_in_streams(x, args, *, source_share: float) -> LinearSegments | None:
    """Takes ``source_share`` of its duty at 40 degC, gives the duty at 90;
    ``None`` with no duty, as a cycle that does not solve."""
    duty = _parse_cascade_hp_state_variables(x, args).Q_heat_base
    if duty < 1e-3:
        return None
    streams = LinearSegments()
    streams.add_profile(profile=[[duty, 90.0], [0.0, 89.9]], is_hot_stream=True)
    streams.add_profile(
        profile=[[0.0, 40.0], [source_share * duty, 40.1]], is_hot_stream=False
    )
    return streams


def stand_in_costs(args, *, source_share: float, cost, every_kink=False) -> KinkCosts:
    """The machine of ``stand_in_streams`` for ``cost(state)`` of its decoded
    design vector."""
    return KinkCosts(
        cascade_machine(args),
        DutyLimits(
            args, lambda x: stand_in_streams(x, args, source_share=source_share)
        ),
        lambda x: cost(_parse_cascade_hp_state_variables(x, args)),
        **({"every_kink": True} if every_kink else {}),
    )
