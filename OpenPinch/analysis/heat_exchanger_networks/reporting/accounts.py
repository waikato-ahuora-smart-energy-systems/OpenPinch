"""What a synthesised network adds up to, counted once for every report."""

from __future__ import annotations

from ....domain.enums import HeatExchangerKind


def network_units(network) -> int:
    """A network's units: its exchangers with duty in any period."""
    return sum(
        1
        for exchanger in network.exchangers
        if any(state.duty > 0.0 for state in exchanger.period_states)
    )


def _streams_of(network, machine) -> set[str]:
    """One machine's streams as the network's exchangers name them
    (``"<zone>.<stream>"``, the zone being the one directly under the root):
    those its record holds, or, for a machine on the utility system, whose
    record holds none, those in its own condenser and evaporator zones."""
    names = set()
    for stream in machine.streams:
        zones = str(stream["zone"]).split("/")
        names.add(f"{zones[min(1, len(zones) - 1)]}.{stream['name']}")
    if names:
        return names
    own = tuple(f"{machine.machine} {part}." for part in ("condenser", "evaporator"))
    return {
        stream
        for exchanger in network.exchangers
        for stream in (exchanger.source_stream, exchanger.sink_stream)
        if stream.startswith(own)
    }


def machine_streams(network) -> frozenset[str]:
    """The streams of a network's machines, as its exchangers name them: the
    condensers, the evaporators and the air they draw on or reject to."""
    return frozenset(
        stream
        for machine in network.heat_pumps
        for stream in _streams_of(network, machine)
    )


def exchangers_on_machine(network, machine) -> tuple:
    """The network's exchangers on ``machine``'s streams, each once also where
    both of its streams are the machine's."""
    streams = _streams_of(network, machine)
    return tuple(
        exchanger
        for exchanger in network.exchangers
        if streams & {exchanger.source_stream, exchanger.sink_stream}
    )


def machine_heat_recovery(network, period_id: str | None) -> float | None:
    """The duty (kW) of the recovery exchangers on a machine's streams in one
    period: heat given to an evaporator or taken from a condenser. ``None``
    when a machine's streams are not known, so the network cannot tell."""
    if not all(_streams_of(network, machine) for machine in network.heat_pumps):
        return None
    streams = machine_streams(network)
    return sum(
        (
            float(exchanger.state(period_id).duty)
            for exchanger in network.exchangers
            if exchanger.kind is HeatExchangerKind.RECOVERY
            and exchanger.state(period_id).active
            and streams & {exchanger.source_stream, exchanger.sink_stream}
        ),
        0.0,
    )


def ranking_entry(rank: int, outcome, emissions=None) -> dict:
    """One ranked network as the row every ranking shows: its method, the
    dt_cont multiplier it was designed at, its total annual cost and the
    parts of it (the exchangers' capital, the machines' and the utilities',
    $/y), its utility emissions (t/y, ``None`` without ``emissions``, a
    ``NetworkEmissions``) and its units."""
    network = outcome.network
    # The network's own method: a seed ranked among a method's networks
    # keeps its label (review G-HENS-6).
    method = getattr(network, "method", None) or outcome.task.method
    # A task solving a network's duties again runs at the multiplier times
    # the share, and a freed heat pump network keeps its call's beside that
    # (review G-HENS-4).
    metrics = getattr(network, "summary_metrics", None) or {}
    multiplier = (getattr(network, "source_metadata", None) or {}).get(
        "design_dt_cont_multiplier",
        metrics.get("dt_cont_multiplier", outcome.task.dt_cont_multiplier),
    )
    return {
        "rank": rank,
        "method": str(getattr(method, "value", method)),
        "dt_cont_multiplier": float(multiplier),
        "total_annual_cost": network.total_annual_cost,
        "capital_cost": network.capital_cost,
        "machine_capital_cost": sum(
            (machine.annual_capital_cost for machine in network.heat_pumps), 0.0
        ),
        "utility_cost": network.utility_cost,
        "utility_emissions": None if emissions is None else emissions.of(network),
        "unit_count": network_units(network),
    }


__all__ = ["network_units", "ranking_entry"]
