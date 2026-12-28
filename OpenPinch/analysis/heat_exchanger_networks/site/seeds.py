"""Seeds for a site network from each process's pinch design networks.

A site network serves several processes. Each process is designed alone,
holding its utility levels at their targets; a seed then takes one network
per process at a dt_cont multiplier, joins their recovery matches and staged
heaters and coolers (which hold a stream's levels between its matches), and
records each process's level duties (``source_metadata["site_processes"]``)
so the evolution that refines it matches streams only within a process and
holds the duties as ``HENS_SITE_LEVEL_HOLDS`` says (not at all when relaxed,
the default) (``models/_stagewise/level_targets.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ....domain.enums import HeatExchangerKind
from ....domain.heat_exchanger_network import HeatExchangerNetwork
from ..indexing import ordered_mapping_keys
from ..reporting.ranking import holds_utility_levels
from .sales import utility_loads


class NoSiteRecoveryError(ValueError):
    """No process network recovers heat: the processes are linked only
    through utilities, and there is no site network to evolve."""


def process_level_duties(network: HeatExchangerNetwork) -> dict[str, list[float]]:
    """The duty per period of each utility a process's network holds.

    Its level targets when it holds them; otherwise (a network without
    targets, or one that fell back to levels chosen by price) its own
    heater and cooler duties, by utility name.
    """

    targets = (network.source_metadata or {}).get("utility_level_targets")
    if targets and holds_utility_levels(network):
        return {
            name: [float(duty) for duty in duties] for name, duties in targets.items()
        }
    periods = len(network.exchangers[0].period_states) if network.exchangers else 1
    duties: dict[str, list[float]] = {}
    for exchanger in network.exchangers:
        if exchanger.kind is HeatExchangerKind.HOT_UTILITY:
            name = exchanger.source_stream
        elif exchanger.kind is HeatExchangerKind.COLD_UTILITY:
            name = exchanger.sink_stream
        else:
            continue
        by_period = duties.setdefault(name, [0.0] * periods)
        for state in exchanger.period_states:
            if state.active:
                by_period[state.period_idx] += float(state.duty)
    return duties


def site_seeds(
    pools: Mapping[str, Sequence[HeatExchangerNetwork]],
    *,
    level_held: Mapping[str, Sequence[HeatExchangerNetwork]] | None = None,
) -> tuple[HeatExchangerNetwork, ...]:
    """Seeds per dt_cont multiplier, in ascending order of multiplier.

    ``pools`` maps each process (its stream-key prefix) to the networks of
    its pinch design with levels chosen by price; ``level_held`` to those of
    its pinch design holding its utility level targets. A process with no
    network raises ``ValueError``. Seeds are made at each multiplier every
    process has a network at or above (all of them when there is none).
    At each multiplier (or, for a process without one, its nearest above)
    a ``"lowest_cost"`` seed takes each
    process's network with the fewest units, then the lowest total annual
    cost, from ``pools``; a ``"level_held"`` seed takes the same from the
    networks of ``level_held`` that hold their targets, and a process
    without one there at or above the multiplier takes its lowest-cost
    network. ``summary_metrics``
    record the kind as ``"site_seed"``; a seed equal to another is dropped.
    """

    seeds = _from_each_choice(pools, level_held, _seed)
    if not any(_recovery(seed) for seed in seeds):
        raise NoSiteRecoveryError(
            "no process network recovers heat, so there is no site network to "
            "evolve; design each process with heat_exchanger_network(zone=...)."
        )
    return tuple(seed for seed in seeds if _recovery(seed))


def joined_process_networks(
    pools: Mapping[str, Sequence[HeatExchangerNetwork]],
    *,
    level_held: Mapping[str, Sequence[HeatExchangerNetwork]] | None = None,
) -> tuple[HeatExchangerNetwork, ...]:
    """Each seed's process networks, whole, as one site network.

    A seed takes only what evolution refines: recovery matches and staged
    heaters and coolers. A joined network keeps every exchanger of the same
    process networks, end heaters and coolers included, with their capital
    cost added up, and records what the seed records. A site design returns
    these when its evolution fails. The utility cost is left to the site
    utility balance (``utility_system.balance_of_loads``).
    """

    return tuple(_from_each_choice(pools, level_held, _joined))


_ADDED_METRICS = (
    "total_units",
    "recovery_units",
    "hot_utility_load",
    "cold_utility_load",
)


def _joined(
    networks: Mapping[str, HeatExchangerNetwork], m: float, kind: str
) -> HeatExchangerNetwork:
    seed = _seed(networks, m, kind)
    metrics = dict(seed.summary_metrics or {})
    for key in _ADDED_METRICS:
        values = [
            (network.summary_metrics or {}).get(key) for network in networks.values()
        ]
        # Only when every process network reports it: a part sum would read
        # as the whole site's.
        if values and all(isinstance(v, int | float) for v in values):
            metrics[key] = sum(values)
    axes, stream_data = _joined_stream_data(networks)
    return seed.model_copy(
        update={
            "summary_metrics": metrics,
            "source_metadata": {**seed.source_metadata, **stream_data},
            "solver_axis_metadata": {"axis_maps": axes} if axes else {},
            "exchangers": tuple(
                exchanger
                for network in networks.values()
                for exchanger in network.exchangers
                if any(state.active for state in exchanger.period_states)
            ),
            "capital_cost": sum(
                float(network.capital_cost or 0.0) for network in networks.values()
            ),
        }
    )


# The process stream axes a joined network's stream data run along.
_STREAM_AXES = {"hot": "hot_process_streams", "cold": "cold_process_streams"}


def _joined_stream_data(
    networks: Mapping[str, HeatExchangerNetwork],
) -> tuple[dict, dict]:
    """The process stream axes and stream data of ``networks``, one after
    another, so verification checks a joined network's streams as it does
    each process's (review finding 76).

    A key is kept only when every process network records it, and the
    axes only when no stream is named twice: a part would misalign the
    data. Utility data and approach matrices, whose axes the processes
    share, are left out.
    """

    axes: dict[str, dict[str, int]] = {}
    for side, axis in _STREAM_AXES.items():
        names: list[str] = []
        for network in networks.values():
            order = (network.solver_axis_metadata or {}).get("axis_maps", {}).get(axis)
            if not order:
                return {}, {}
            names.extend(ordered_mapping_keys(order))
        if len(set(names)) != len(names):
            return {}, {}
        axes[axis] = {name: index for index, name in enumerate(names)}
    keys = set.intersection(
        *(
            {
                key
                for key in (network.source_metadata or {})
                if key.startswith(("hot_stream_", "cold_stream_"))
            }
            for network in networks.values()
        )
    )
    data = {}
    # A pinch design (or thermal derivative) network's stage-boundary
    # temperatures are not each match's outlets: with one such process the
    # joined network skips the per-exchanger checks as that network does;
    # its streams' balances are still checked.
    isothermal = [
        network.source_metadata
        for network in networks.values()
        if (network.source_metadata or {}).get("solver_non_isothermal_model", True)
        is False
        and (network.source_metadata or {}).get("solver_framework") in {"PDM", "TDM"}
    ]
    if isothermal:
        data["solver_framework"] = isothermal[0]["solver_framework"]
        data["solver_non_isothermal_model"] = False
    for key in sorted(keys):
        parts = [network.source_metadata[key] for network in networks.values()]
        if key.endswith("_by_period"):
            if len({len(part) for part in parts}) != 1:
                continue
            data[key] = [
                [value for part in parts for value in part[period]]
                for period in range(len(parts[0]))
            ]
        else:
            data[key] = [value for part in parts for value in part]
    return axes, data


def _from_each_choice(pools, level_held, build) -> list[HeatExchangerNetwork]:
    """``build(networks, multiplier, kind)`` for each choice of one network
    per process (see ``site_seeds``), without repeats."""

    for process, pool in pools.items():
        if not pool:
            raise ValueError(
                f"process {process!r} has no network to seed the site network; "
                "its pinch design found none."
            )
    level_held = level_held or {}
    held = {
        process: tuple(network for network in pool if _holds_targets(network))
        for process, pool in level_held.items()
    }
    multipliers = sorted(
        {
            _multiplier(network)
            for family in (pools, held)
            for pool in family.values()
            for network in pool
        }
    )
    # A network designed at a smaller multiplier can need more recovery
    # than a larger one's approach allows: no seed where a process has
    # nothing at or above its multiplier (unless that leaves none).
    covered = [m for m in multipliers if all(_covers(p, m) for p in pools.values())]
    seeds: list[HeatExchangerNetwork] = []
    seen: set[tuple] = set()
    for m in covered or multipliers:
        cheapest = {process: _fewest_units(pool, m) for process, pool in pools.items()}
        kinds = [("lowest_cost", cheapest)]
        if any(held.values()):
            kinds.insert(
                0,
                (
                    "level_held",
                    {
                        process: _fewest_units(held[process], m)
                        if _covers(held.get(process, ()), m)
                        else network
                        for process, network in cheapest.items()
                    },
                ),
            )
        for kind, networks in kinds:
            seed = build(networks, m, kind)
            # Seeds of one structure and level duties are one starting
            # point; joined networks of different capital cost are not one
            # design (a seed has no capital cost of its own).
            key = (
                tuple(sorted(e.exchanger_id for e in seed.exchangers)),
                # A joined network is all of each process's exchangers: the
                # same exchangers and duties are one network, whichever level
                # duties its processes record (review finding 76).
                repr(seed.source_metadata["site_processes"])
                if build is _seed
                else tuple(
                    sorted(
                        (e.exchanger_id, tuple(s.duty for s in e.period_states))
                        for e in seed.exchangers
                    )
                ),
                seed.capital_cost,
            )
            if key not in seen:
                seen.add(key)
                seeds.append(seed)
    return seeds


def _holds_targets(network: HeatExchangerNetwork) -> bool:
    targets = (network.source_metadata or {}).get("utility_level_targets")
    return bool(targets) and holds_utility_levels(network)


def _covers(pool: Sequence[HeatExchangerNetwork], m: float) -> bool:
    """Whether ``pool`` has a network at the multiplier ``m`` or above."""
    return any(_multiplier(network) >= m for network in pool)


def _fewest_units(
    pool: Sequence[HeatExchangerNetwork], m: float
) -> HeatExchangerNetwork:
    """At the multiplier nearest ``m`` at or above it (or nearest at all when
    there is none above): the network with the fewest units, then the
    lowest total annual cost (the first on a tie)."""
    candidates = [network for network in pool if _multiplier(network) >= m] or list(
        pool
    )
    distance = min(abs(_multiplier(network) - m) for network in candidates)
    nearest = [
        network for network in candidates if abs(_multiplier(network) - m) == distance
    ]
    return min(nearest, key=lambda network: (_units(network), _cost(network)))


def _units(network: HeatExchangerNetwork) -> int:
    units = (network.summary_metrics or {}).get("total_units")
    if isinstance(units, int | float) and not isinstance(units, bool):
        return int(units)
    return sum(
        1
        for exchanger in network.exchangers
        if any(state.active for state in exchanger.period_states)
    )


def _cost(network: HeatExchangerNetwork) -> float:
    tac = network.total_annual_cost
    return float("inf") if tac is None else float(tac)


def _seed(
    networks: Mapping[str, HeatExchangerNetwork], m: float, kind: str
) -> HeatExchangerNetwork:
    recovery = [
        exchanger for network in networks.values() for exchanger in _recovery(network)
    ]
    staged = [
        exchanger for network in networks.values() for exchanger in _staged(network)
    ]
    stages = [
        network.stage_count
        if network.stage_count is not None
        else max((exchanger.stage for exchanger in _recovery(network)), default=0)
        for network in networks.values()
    ]
    return HeatExchangerNetwork(
        exchangers=tuple(recovery + staged),
        run_id="site-seed",
        method="site_pinch_design",
        stage_count=max(stages, default=None) or None,
        summary_metrics={"dt_cont_multiplier": m, "site_seed": kind},
        source_metadata={
            "site_processes": {
                process: process_level_duties(network)
                for process, network in networks.items()
            },
            # What tells the heat the site has left to sell (``sales.py``):
            # the seed keeps no heater or cooler at a stream's end.
            "site_loads": [
                load for network in networks.values() for load in utility_loads(network)
            ],
        },
    )


def _recovery(network: HeatExchangerNetwork) -> list:
    return [
        exchanger
        for exchanger in network.exchangers
        if exchanger.kind is HeatExchangerKind.RECOVERY
        and exchanger.stage is not None
        and any(state.active for state in exchanger.period_states)
    ]


def _staged(network: HeatExchangerNetwork) -> list:
    """The network's heaters and coolers between stages."""
    return [
        exchanger
        for exchanger in network.exchangers
        if exchanger.kind is not HeatExchangerKind.RECOVERY
        and exchanger.stage is not None
        and any(state.active for state in exchanger.period_states)
    ]


def _multiplier(network: HeatExchangerNetwork) -> float:
    for metadata in (network.summary_metrics, network.source_metadata):
        value = (metadata or {}).get("dt_cont_multiplier")
        if isinstance(value, int | float):
            return float(value)
    return 1.0


__all__ = ["process_level_duties", "site_seeds"]
