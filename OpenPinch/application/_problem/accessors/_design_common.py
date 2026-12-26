"""Helpers that several of the design accessor's mixins share.

A leaf beside ``design.py``: the mixins and ``design.py`` import it, and it
imports none of them.
"""

from __future__ import annotations

import warnings

# Design bases synthesised on a derived case, whose networks are then fitted
# to every period.
_FITTED_BASES = ("median", "period")


def _warn_of_forbidden_units(problem, network, pairs, tool: str) -> None:
    """Warn once, naming them, when ``network`` has units on ``pairs`` of
    ``HENS_FORBIDDEN_MATCHES``: the option keeps new units off a pair, and
    leaves what is installed. For a method of the design accessor, whose
    caller the warning points at."""
    from ....analysis.heat_exchanger_networks.forbidden_units import forbidden_units

    named = ", ".join(
        f"{unit.exchanger_id} ({unit.source_stream} to {unit.sink_stream})"
        for unit in forbidden_units(problem, network, pairs)
    )
    if named:
        warnings.warn(
            f"the network given to {tool} has units on pairs "
            f"HENS_FORBIDDEN_MATCHES names, which stay in use: {named}.",
            UserWarning,
            stacklevel=3,
        )


def _with_released_levels(view, levels, *, held: bool):
    """``view`` with its network recording ``levels`` when the fit released
    them: ``holds_utility_levels`` then checks the levels the design held
    against what the fit carries, rather than finding no targets to miss."""
    network = getattr(view, "selected_network", None)
    if levels and not held and network is not None:
        network.source_metadata["utility_level_targets"] = {
            name: list(duties) for name, duties in levels.items()
        }
    return view


def _refuse_site_network(network, tool: str) -> None:
    """Raise ``ValueError`` for a total site network.

    A site network carries the site utility balance or site cost (the
    designed network) or ``site_processes`` (a site seed). The fixed-structure
    tools neither hold each process's utility levels nor keep the site
    utility balance, so they would re-price it unit by unit.
    """
    metadata = network.source_metadata or {}
    if (
        "site_processes" in metadata
        or "site_utility_balance" in metadata
        or "site_total_annual_cost" in (network.summary_metrics or {})
    ):
        raise ValueError(
            f"{tool} does not take a site network: the fixed-structure model "
            "neither holds each process's utility levels nor keeps the site "
            "utility balance. Use each process's own network, which "
            "design.retrofit and design.retrofit_heat_pumps take with zone=."
        )


# The area tolerance a network that records no design rule (written by
# hand, its areas rounded from elsewhere) is rated and retrofitted with; a
# designed network's areas are exact (review finding 76).
_HAND_WRITTEN_AREA_TOLERANCE = 0.02


def _default_area_tolerance(network) -> float:
    """The area tolerance ``network`` is rated and retrofitted with unless
    one is given: the one it records (``summary_metrics["area_tolerance"]``,
    which a retrofit's networks carry, review finding 27), else 0.02 for a
    network written by hand and 0 for a designed one."""

    recorded = (network.summary_metrics or {}).get("area_tolerance")
    if recorded is not None:
        return float(recorded)
    return _HAND_WRITTEN_AREA_TOLERANCE if _records_no_rule(network) else 0.0


def _records_no_rule(network) -> bool:
    """Whether ``network`` records no design rule: no method, no approach it
    was solved at and no dt_cont multiplier (a network written by hand)."""

    metrics = network.summary_metrics or {}
    metadata = network.source_metadata or {}
    return (
        network.method is None
        and metrics.get("approach_temperature") is None
        and metrics.get("dt_cont_multiplier") is None
        and metadata.get("dt_cont_multiplier") is None
    )


def _held_to_the_guard(network) -> bool:
    """Whether ``network``'s units are held only to the 0.1 K guard: it
    records no design rule (written by hand), or it is a retrofit design of
    such a network, whose recorded approach is marked as that guard."""

    metrics = network.summary_metrics or {}
    return _records_no_rule(network) or bool(metrics.get("approach_is_guard"))
