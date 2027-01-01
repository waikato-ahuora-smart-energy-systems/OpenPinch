"""Helpers that several of the design accessor's mixins share.

A leaf beside ``design.py``: the mixins and ``design.py`` import it, and it
imports none of them.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from ..arguments import (
    split_runtime_and_configuration_options,
    temporary_zone_configuration,
)

# The duty (kW) on a default utility a design is quiet about.
_DEFAULT_DUTY_TOL = 1e-3

# Whether a public design call is running others for itself.
_INNER_RUN: ContextVar[bool] = ContextVar("OpenPinch_inner_design_run", default=False)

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


@contextmanager
def inner_design_runs():
    """Keep the design runs made inside quiet about default utilities: the
    public call that makes them warns of the network it returns."""
    token = _INNER_RUN.set(True)
    try:
        yield
    finally:
        _INNER_RUN.reset(token)


def default_utilities_beside_given(zone) -> tuple[dict, ...]:
    """Each default utility of ``zone`` with a given one on its side: its
    name in a network (``key``), its own, its side, its price ($/MWh) in each
    period and the names of the given ones."""
    from ....analysis.targeting.utilities import is_default_utility

    found = []
    for side in ("hot", "cold"):
        utilities = getattr(zone, f"{side}_utilities")
        given = [u.name for u in utilities if not is_default_utility(u)]
        for key, utility in utilities.items():
            if given and is_default_utility(utility):
                prices = np.atleast_1d(np.asarray(utility.price.value, dtype=float))
                found.append(
                    {
                        "zone": zone.name,
                        "side": side,
                        "key": key,
                        "name": utility.name,
                        "prices": tuple(prices.tolist()),
                        "given": tuple(given),
                    }
                )
    return tuple(found)


def warned_of_default_utilities(view):
    """``view``, after a warning of the duty its selected network takes from
    each default utility beside a given one of its side, in the period it
    takes the most: a backup at ``COSTING_UTILITY_PRICE`` the user did not
    ask for. For a public method of the design accessor, whose caller the
    warning points at; quiet inside ``inner_design_runs``."""
    if _INNER_RUN.get():
        return view
    for default in getattr(view, "_default_utilities", ()):
        duties = [
            sum(states)
            for states in zip(
                *(
                    [state.duty for state in e.period_states]
                    for e in view.selected_network.exchangers
                    if default["key"] in (e.source_stream, e.sink_stream)
                )
            )
        ]
        duty = max(duties, default=0.0)
        if duty <= _DEFAULT_DUTY_TOL:
            continue
        side, prices = default["side"], default["prices"]
        warnings.warn(
            f"{default['zone']}: the design takes {duty:.6g} kW from the default "
            f"{side} utility {default['name']} at "
            f"{prices[min(duties.index(duty), len(prices) - 1)]:g} $/MWh beside "
            f"the {side} utilities given ({', '.join(default['given'])}).",
            UserWarning,
            stacklevel=3,
        )
    return view


def warn_of_a_utility_in_segments(problem, view, options) -> None:
    """Warn, naming both, when the selected network takes duty from a utility
    dearer than one in segments that has heat to spare and starts far enough
    from the stream: it may stand at the end of a stream only, over its whole
    range, so a design can miss a cheaper network with it. The prices hold
    their carbon, as the design's do, and a pair in ``HENS_FORBIDDEN_MATCHES``
    is passed over, both at the call's ``options``. For a public method of the
    design accessor, whose caller the warning points at; quiet inside
    ``inner_design_runs``."""
    if _INNER_RUN.get():
        return
    from ....analysis.heat_exchanger_networks.forbidden_units import forbidden_units
    from ....analysis.targeting.utilities import price_at

    zone = problem.master_zone
    _runtime, configuration = split_runtime_and_configuration_options(options)
    with temporary_zone_configuration(zone, configuration):
        carbon = zone.config.costing.carbon_price
        forbidden = zone.config.hens.forbidden_matches
        sides = {
            side: dict(getattr(zone, f"{side}_utilities").items())
            for side in ("hot", "cold")
        }
    with_carbon = ", each with its carbon," if carbon else ""

    def barred(unit, end: str, key: str) -> bool:
        """Whether utility ``key`` may not stand in the place of ``unit``."""
        moved = [unit.model_copy(update={end: key})]
        there = view.selected_network.model_copy(update={"exchangers": moved})
        return bool(forbidden_units(problem, there, forbidden))

    for side, utility_end, stream_end, sign in (
        ("hot", "source_stream", "sink_outlet_temperature", 1.0),
        ("cold", "sink_stream", "source_outlet_temperature", -1.0),
    ):
        utilities = sides[side]
        if not any(utility.has_segments for utility in utilities.values()):
            continue
        units = {
            key: [
                unit
                for unit in view.selected_network.exchangers
                if getattr(unit, utility_end) == key
            ]
            for key in utilities
        }
        for key, cheap in utilities.items():
            if not cheap.has_segments:
                continue
            found = []
            for other, dear in utilities.items():
                for unit in units[other]:
                    if barred(unit, utility_end, key):
                        continue
                    for n, state in enumerate(unit.period_states):
                        own, price = (price_at(u, n, carbon) for u in (cheap, dear))
                        most = _in_period(cheap.maximum_heat_flow, n)
                        carried = sum(u.period_states[n].duty for u in units[key])
                        start = _in_period(cheap.supply_temperature.to("K"), n)
                        end = getattr(state, stream_end)
                        if (
                            own < price
                            and state.duty > _DEFAULT_DUTY_TOL
                            and (most is None or carried < 0.99 * most)
                            and end is not None
                            and sign * (start - end) > 0.0
                        ):
                            found.append((state.duty, dear.name, price, own))
            if not found:
                continue
            duty, name, price, own = max(found)
            warnings.warn(
                f"{zone.name}: the design takes {duty:.6g} kW from {name} at "
                f"{price:g} $/MWh, and {cheap.name}, given in segments, is "
                f"cheaper at {own:g} $/MWh{with_carbon} and has more to give. "
                "A utility in segments stands only at the end of a stream, over "
                "its whole range, so the design may have missed a cheaper "
                "network: compare it with the utility given in one line from its "
                "supply to its return.",
                UserWarning,
                stacklevel=3,
            )


def _in_period(value, n: int) -> float | None:
    if value is None:
        return None
    values = np.atleast_1d(np.asarray(value.value, dtype=float))
    return float(values[min(n, len(values) - 1)])


def _warn_of_pooling(problem, method: str) -> None:
    """Warn when ``method`` pools the streams of several processes. For a
    method of the design accessor, whose caller the warning points at."""
    from ....analysis.heat_exchanger_networks.execution.executor import (
        holds_one_process,
    )

    if holds_one_process(problem.master_zone):
        return
    warnings.warn(
        f"{method}() pools the streams of every process zone, so it allows any "
        "inter-process match with no piping cost and holds utilities, if at "
        "all, at the target of the pooled streams, even when it is given a "
        "site network. Use "
        "design.total_site_heat_exchanger_network() for a network that "
        "recovers heat within each process and pays only for the site's net "
        "utility use.",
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


def component_electricity(problem, costing, *, period_id=None) -> dict[str, float]:
    """The process components' ``work`` (kW) in ``period_id``, or with none
    the mean over the periods by their weights, and its ``electricity_cost``
    ($/y) at ``costing``, as a heat pump's machine is priced."""
    from ....analysis.economics import effective_electricity_price
    from ..targeting.execution import (
        process_component_work_for_zone,
        warn_compressor_capital_not_priced,
    )

    zone = problem._master_zone
    periods = dict(problem.period_ids)
    if period_id is not None:
        periods = {period_id: periods[period_id]}
    weights = [float(zone.weights[index]) for index in periods.values()]
    works = [
        process_component_work_for_zone(
            problem, zone, period_id=period, period_idx=index
        )
        for period, index in periods.items()
    ]
    work = sum(w * kw for w, kw in zip(weights, works, strict=True)) / sum(weights)
    if work > 0.0:
        warn_compressor_capital_not_priced(problem)
    price = effective_electricity_price(costing)
    hours = float(costing.annual_op_time)
    return {"work": work, "electricity_cost": work * price * hours / 1000.0}


def with_component_electricity(result, *, work: float, electricity_cost: float):
    """``result`` with the process components' work and electricity on every
    network it holds (``network_with_component_electricity``). It is the same
    for each, so their ranking stands."""
    from ....analysis.heat_exchanger_networks.heat_pump_cost import (
        network_with_component_electricity,
    )

    electricity = {"work": work, "electricity_cost": electricity_cost}
    result.ranked_networks = tuple(
        outcome_with_component_electricity(outcome, **electricity)
        for outcome in result.ranked_networks
    )
    result.network = network_with_component_electricity(result.network, **electricity)
    for name in ("utility_cost", "total_annual_cost"):
        if name in result.objective_values:
            result.objective_values[name] = getattr(result.network, name)
    return result


def outcome_with_component_electricity(
    outcome, *, work: float, electricity_cost: float
):
    """``outcome`` with the process components' work and electricity on its
    network, and in its objective where that is the network's total."""
    from ....analysis.heat_exchanger_networks.heat_pump_cost import (
        network_with_component_electricity,
    )

    if outcome.network is None:
        return outcome
    network = network_with_component_electricity(
        outcome.network, work=work, electricity_cost=electricity_cost
    )
    update = {"network": network}
    if outcome.objective_value == outcome.network.total_annual_cost:
        update["objective_value"] = network.total_annual_cost
    return outcome.model_copy(update=update)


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
