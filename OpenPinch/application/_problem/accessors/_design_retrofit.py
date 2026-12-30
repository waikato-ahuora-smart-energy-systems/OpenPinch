"""Retrofit and hand-written networks. The DesignAccessor methods that retrofit
an existing network (with or without a heat pump) and read a network written
as a mapping of matches.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from ..arguments import (
    restore_zone_settings,
    stored_zone_settings,
    temporary_zone_configuration,
)
from ._design_common import (
    _default_area_tolerance,
    _held_to_the_guard,
    _refuse_site_network,
    _warn_of_forbidden_units,
    component_electricity,
)

if TYPE_CHECKING:
    from ....analysis.heat_exchanger_networks.retrofit.search import RetrofitSettings
    from ....contracts.synthesis.retrofit import (
        HeatExchangerNetworkRetrofitResult,
        RetrofitHeatPumpTargets,
    )
    from ....domain.heat_exchanger_network import HeatExchangerNetwork
    from ....domain.zone import Zone


# The vapour compression retrofit's levels unless told: on a
# low-temperature retrofit the zone's default three condensers and two
# evaporators found no machine where two and one netted 59,000 $/y
# (2026-12-23).
_RETROFIT_VAPOUR_COMPRESSION_LEVELS = {"HPR_N_COND": 2, "HPR_N_EVAP": 1}


class UtilityChoiceError(ValueError):
    """A heater or cooler names no utility, and its side has several to choose from."""

    def __init__(self, side: str, utilities: Sequence[str]) -> None:
        super().__init__(
            f"pass {side}_utility explicitly; the problem defines "
            f"{len(utilities)} {side} utilities ({', '.join(utilities)})."
        )
        self.side = side
        self.utilities = tuple(utilities)


_RECOVERY_ENTRY_KEYS = frozenset({"hot", "cold", "stage", "area", "id"})


_UTILITY_ENTRY_KEYS = frozenset({"stream", "utility", "stage", "area", "id"})


def _entry_extra(entry: Mapping[str, Any], allowed, kind: str) -> dict[str, Any]:
    unknown = sorted(str(key) for key in entry if key not in allowed)
    if unknown:
        raise ValueError(
            f"a {kind} entry accepts {', '.join(sorted(allowed))}; got "
            + ", ".join(unknown)
            + "."
        )
    extra: dict[str, Any] = {}
    if entry.get("area") is not None:
        extra["area"] = float(entry["area"])
    if entry.get("id") is not None:
        extra["exchanger_id"] = str(entry["id"])
    return extra


def _recovery_entry(entry) -> tuple[Any, dict[str, Any]]:
    """A recovery entry as a ``(hot, cold, stage)`` placement and extras."""

    if not isinstance(entry, Mapping):
        return entry, {}
    extra = _entry_extra(entry, _RECOVERY_ENTRY_KEYS, "recovery")
    return (entry["hot"], entry["cold"], entry["stage"]), extra


def _utility_entry(entry, default: str | None, side: str) -> tuple[Any, dict]:
    """A heater or cooler entry as a placement and extras."""

    if not isinstance(entry, Mapping):
        return entry, {}
    extra = _entry_extra(entry, _UTILITY_ENTRY_KEYS, side[:-1])
    utility = entry.get("utility") or default
    if entry.get("stage") is None:
        return (entry["stream"], utility), extra
    return (entry["stream"], utility, entry["stage"]), extra


def _names_no_utility(entries) -> bool:
    """Whether a heater or cooler entry leaves its utility to the default."""

    return any(
        isinstance(entry, str)
        or (isinstance(entry, Mapping) and entry.get("utility") is None)
        for entry in entries
    )


def _with_component_electricity_on_designs(result, *, work, electricity_cost):
    """``result`` with the process components' electricity ($/y) in each
    frontier design's utility cost and on its network. It is the same for
    each and for the network as built, so no saving moves."""
    from ....analysis.heat_exchanger_networks.heat_pump_cost import (
        network_with_component_electricity,
    )

    return result.model_copy(
        update={
            "frontier": tuple(
                design.model_copy(
                    update={
                        "utility_cost": design.utility_cost + electricity_cost,
                        "network": network_with_component_electricity(
                            design.network,
                            work=work,
                            electricity_cost=electricity_cost,
                        ),
                    }
                )
                for design in result.frontier
            )
        }
    )


def _with_emissions(result, emissions):
    """``result`` with each frontier design's utility emissions (t/y), its
    network's at ``emissions`` (the call's factors and hours), beside its
    utility cost (adoption plan row 14)."""
    return result.model_copy(
        update={
            "frontier": tuple(
                design.model_copy(
                    update={"utility_emissions": emissions.of(design.network)}
                )
                for design in result.frontier
            )
        }
    )


def _free_machine_name(existing) -> str:
    """The name of a retrofit's own heat pump: ``HP``, or the first of
    ``HP2``, ``HP3``, ... that no machine of ``existing`` holds and that
    no stream of one starts with (``<name>_``): a machine labelled ``HP2``
    can hold streams named ``HP_H1``, which a new ``HP`` would take."""
    held = {machine.machine for machine in existing.heat_pumps}
    streams = [
        record["name"]
        for machine in existing.heat_pumps
        for record in getattr(machine, "streams", ())
    ]

    def taken(name: str) -> bool:
        return name in held or any(s.startswith(f"{name}_") for s in streams)

    number = 1
    while taken(name := "HP" if number == 1 else f"HP{number}"):
        number += 1
    return name


class _RetrofitDesign:
    """DesignAccessor's retrofit methods and its reader of hand-written networks."""

    def _network_from_structure(
        self, structure: Mapping[str, Any]
    ) -> "HeatExchangerNetwork":
        from ....domain.heat_exchanger_network import HeatExchangerNetwork

        unknown = sorted(
            str(key) for key in structure if key not in self._STRUCTURE_KEYS
        )
        if unknown:
            raise ValueError(
                "network structure accepts recovery, heaters, coolers, "
                "hot_utility, cold_utility and stage_count; got "
                + ", ".join(unknown)
                + "."
            )
        if "recovery" not in structure:
            raise ValueError("network structure needs a 'recovery' list.")
        hot_utility = structure.get("hot_utility")
        cold_utility = structure.get("cold_utility")
        if hot_utility is None and _names_no_utility(structure.get("heaters", ())):
            hot_utility = self._only_utility("Hot")
        if cold_utility is None and _names_no_utility(structure.get("coolers", ())):
            cold_utility = self._only_utility("Cold")
        recovery = [_recovery_entry(entry) for entry in structure["recovery"]]
        heaters = [
            _utility_entry(entry, hot_utility, "heaters")
            for entry in structure.get("heaters", ())
        ]
        coolers = [
            _utility_entry(entry, cold_utility, "coolers")
            for entry in structure.get("coolers", ())
        ]
        network = HeatExchangerNetwork.from_structure(
            recovery=tuple(placement for placement, _ in recovery),
            heaters=tuple(placement for placement, _ in heaters),
            coolers=tuple(placement for placement, _ in coolers),
            hot_utility=hot_utility,
            cold_utility=cold_utility,
            stage_count=structure.get("stage_count"),
        )
        # from_structure keeps the order: recovery, heaters, then coolers.
        extras = [extra for _, extra in recovery + heaters + coolers]
        return network.model_copy(
            update={
                "exchangers": tuple(
                    exchanger.model_copy(update=extra) if extra else exchanger
                    for exchanger, extra in zip(network.exchangers, extras, strict=True)
                )
            }
        )

    def _network_argument(
        self, value: "HeatExchangerNetwork | Mapping[str, Any]"
    ) -> "HeatExchangerNetwork":
        """A network, a network's JSON (a mapping with ``exchangers``, as a
        design command returns it) or a structure mapping."""
        from ....domain.heat_exchanger_network import HeatExchangerNetwork

        if not isinstance(value, Mapping):
            return value
        if "exchangers" in value:
            return HeatExchangerNetwork.model_validate(value)
        return self._network_from_structure(value)

    def _held_as(
        self,
        existing: "HeatExchangerNetwork",
        options,
        *,
        min_approach_temperature: float | None = None,
        area_tolerance: float | None = None,
    ) -> "RetrofitSettings":
        """How ``existing`` is held when it is rated as a retrofit's base,
        by ``retrofit`` and ``retrofit_heat_pumps`` alike."""
        from ....analysis.heat_exchanger_networks.retrofit.search import (
            RetrofitSettings,
        )

        if area_tolerance is None:
            # A designed network's areas are exact, so it is rated at its
            # design point; hand-written areas come rounded from elsewhere
            # (review finding 76, decided 2026-12-07).
            area_tolerance = _default_area_tolerance(existing)
        # The approach the network records: the floor it was solved at, or
        # the multiplier it was designed at (times its approach share for an
        # evolved one); a network that records neither has a multiplier of
        # 1. A given approach replaces the contributions, so nothing is
        # scaled.
        design = (
            self._design_approach(existing, self._effective_hens(options))
            if min_approach_temperature is None
            else {"min_approach_temperature": min_approach_temperature}
        )
        return RetrofitSettings(
            approach=design.get("min_approach_temperature"),
            # A hand-written network's guard (or a retrofit design's of one,
            # which records it) holds its installed units; the heat pump
            # step keeps the contributions.
            approach_is_guard=(
                min_approach_temperature is None and _held_to_the_guard(existing)
            ),
            dt_cont_multiplier=float(design.get("dt_cont_multiplier", 1.0)),
            area_tolerance=area_tolerance,
        )

    def retrofit(
        self,
        existing: "HeatExchangerNetwork | Mapping[str, Any]",
        *,
        max_modifications: int = 3,
        beam_width: int = 3,
        new_match_candidates: int = 4,
        area_tolerance: float | None = None,
        max_added_area_fraction: float | None = None,
        min_approach_temperature: float | None = None,
        new_unit_cost: float | None = None,
        area_addition_cost: float = 0.0,
        split_cost: float = 0.0,
        relocation_cost: float | None = None,
        relocation_candidates: int = 8,
        new_utility_units: bool = False,
        strategy: str = "structure",
        ceiling_candidates: int = 12,
        ceiling_relocations: int = 400,
        enhancement_factors: Mapping[str, float] | None = None,
        enhancement_cost: float = 0.0,
        enhancement_area_cost: float = 0.0,
        enhancement_pressure_drops: Mapping[str, tuple[str, float]] | None = None,
        pressure_drop_allowances: Mapping[str, float] | None = None,
        repiping_cost: float = 0.0,
        heat_pump_cycle: str | None = None,
        heat_pump_cost: float = 0.0,
        heat_pump_sizes: Sequence[float] = (1.0, 0.75, 0.5),
        heat_pump_search: Mapping[str, int] | None = None,
        heat_recovery_loop_cost: float = 0.0,
        utility_switch_cost: float | None = None,
        options: Mapping[str, Any] | None = None,
        solver=None,
        solve_tolerance=None,
        zone: "str | Zone | None" = None,
    ) -> "HeatExchangerNetworkRetrofitResult":
        """Find cost-effective modifications of an existing network.

        ``existing`` is the network as built: a ``HeatExchangerNetwork``, its
        JSON, or a mapping as for ``optimise_duties``, in which entries may be
        mappings
        carrying the installed ``area`` (m2) and an ``id``::

            {
                "recovery": [
                    {"hot": "H1", "cold": "C1", "stage": 1, "area": 120.0,
                     "id": "E1"},
                ],
                "heaters": [{"stream": "C1", "area": 30.0}],
                "coolers": [{"stream": "H1", "utility": "CW", "area": 60.0}],
            }

        Every exchanger needs its installed area. The existing network is
        rated at its areas (widened by ``area_tolerance``), then changed one
        structural step at a time, up to ``max_modifications``: a new match
        (screened by the utility it could cut where it sits) or, optionally,
        a relocated exchanger, with the added area each structure needs
        sized in the same solve. Each step keeps the ``beam_width`` designs
        with the best net annual benefit. With ``zone``, a process of a site
        is retrofitted on its own case, as ``heat_exchanger_network(zone=
        ...)`` designs it: ``existing`` is that process's network, and the
        other processes' streams are left out. When the existing network's
        streams span several process zones (a site's network given as this
        mapping), new matches and relocations join only streams of one
        process, and a ``UserWarning`` says the site utility balance is not
        modelled: utilities are priced unit by unit. With
        ``HENS_RETROFIT_LOOPS`` (in ``options``; on by default) such a step
        may instead link two processes through a new heat recovery loop, the
        only link between processes: an intermediate fluid at one temperature,
        midway between a hot stream's target in one process and a cold
        stream's in another (at least twice ``min_approach_temperature`` and
        1 K apart), heated by a loop cooler at the end of the hot stream and
        giving the same heat, in every period and with no loss, to a loop
        heater at the end of the cold stream. The loop's two exchangers cost
        two ``new_unit_cost`` and their area, plus ``heat_recovery_loop_cost``
        ($ per loop, its pump and piping) and ``repiping_cost`` for each of
        the two streams; the loop's heat is not counted as utility.

        Added area costs ``COSTING_HX_AREA_COEFF * area **
        COSTING_HX_AREA_EXP``; a new exchanger adds ``new_unit_cost`` (default
        ``COSTING_HX_UNIT_COST``) and ``split_cost`` per stream it splits, and
        added area on an existing exchanger adds ``area_addition_cost``, all
        in $ and annualised with the capital recovery factor. A call that
        prices new units but leaves ``area_addition_cost``, ``split_cost``
        and ``repiping_cost`` at 0 warns, since the search then favours
        those modifications. Every exchanger keeps at least
        ``min_approach_temperature`` (default: the sum of its two sides'
        temperature contributions, per-stream ``dt_cont`` and zone
        multipliers included; new matches and heat pumps are screened at
        twice ``THERMAL_DT_CONT``). With that default a designed
        ``existing`` keeps the approach it was designed to: the
        contributions and the screen are scaled by the dt_cont multiplier
        the network records, times its approach share for a thermal
        derivative or evolution network. A network that records no
        design rule (written by hand) is held only to the 0.1 K guard, so
        its installed areas decide; a heat pump step is not: its as-piped
        target and the machine's matches keep each process stream's
        contribution plus ``HPR_DT_CONT`` (the air ``HPR_DT_ENV_CONT``
        plus ``HPR_DT_CONT``), as with a designed network.
        ``max_added_area_fraction`` caps the added area on an existing
        exchanger at that fraction of its installed area (None: no cap).
        With ``relocation_cost`` ($ per move, plus ``split_cost`` per new
        split) a step may also move an existing recovery exchanger, with its
        installed area, to a screened match that shares one of its streams
        (None, the default: no relocations). The default search ranks up to
        ``ceiling_relocations`` such moves per design (default 400, the best
        scored first) by their ceiling; the stepwise search tries the
        ``relocation_candidates`` with the most heat potential at the match
        less the unit's present duty. With ``utility_switch_cost`` ($ per
        switch; None, the default: no switches) a step may serve an existing
        heater or cooler by another utility of its kind, once, keeping the
        unit and its installed area (a ``"utility_switch"`` modification;
        any area it then needs is an area addition of its own).
        With ``new_utility_units`` each new match and
        relocation is also tried together with a new end heater or cooler on
        a stream that has none, which can free the units a move needs; the
        pair is one modification, costing one more ``new_unit_cost`` and the
        utility exchanger's area. ``enhancement_factors`` (existing exchanger
        id to the factor its heat transfer coefficient can be raised by, with
        tube inserts for example; None, the default: no enhancement) lets a
        step enhance an exchanger, at ``enhancement_cost`` ($) plus
        ``enhancement_area_cost`` ($ per m2 of its installed area).
        ``enhancement_pressure_drops`` (exchanger id to the stream its insert
        is on and the pressure drop, kPa, it adds) and
        ``pressure_drop_allowances`` (stream to the extra pressure drop, kPa,
        it can take) keep the inserts of every design within each stream's
        allowance. ``repiping_cost`` ($ per stream) adds the cost of each
        stream whose piping a new match, relocation or new end heater or
        cooler changes: both streams of a new match, the streams a relocated
        exchanger leaves and joins (not one it stays on in the same stage),
        and the stream of a new heater or cooler. A relocated exchanger may
        also take added area, as an area addition.

        With ``heat_pump_cycle`` ("carnot" or "vapour_compression"; None, the
        default: no heat pump) the retrofit tries the existing network's
        as-piped heat pump target, as one machine of that size (with
        "carnot" the HPR service's Carnot cascade, ``HPR_ETA_II_CARNOT``;
        with "vapour_compression" a
        cascade of vapour compression cycles on ``HPR_REFRIGERANTS``, with
        two condenser levels and one evaporator level unless the problem's
        options or ``options`` set ``HPR_N_COND`` or ``HPR_N_EVAP`` (the
        zone's default three and two found no machine where two and one
        did), its condensers each one stream with their desuperheating,
        condensing and subcooling segments): its condensers
        and evaporators, placed along
        the heaters' and coolers' own temperatures, join the case as
        streams, and a second search starts from the existing network with
        the matches that serve them (each evaporator on every hot stream
        whose cooler starts hot enough, each condenser on every cold stream
        whose heater starts cold enough, and the air an evaporator draws on
        to the evaporators). One machine can so serve several exchangers
        at several levels. That step is one modification of kind
        ``"heat_pump"``, which holds the compressor at ``heat_pump_cost``
        per kW of condenser capacity (a "vapour_compression" machine at the
        HPR service's installed capital without its process and air
        exchangers: compressors, motors, cascade exchangers and IHXs;
        ``heat_pump_cost`` unused), followed by its exchangers as new
        matches; the machine's electricity is in the design's utility
        cost and its network records the machine in ``heat_pumps``. The
        machine is tried at each of ``heat_pump_sizes`` (shares of the
        heaters' load: ``HPR_LOAD_FRACTION`` of the target), one search per
        size, and records its share in ``load_fraction``; each step of the
        result holds the best design of the plain search and every size's.
        Within one search the machine's size is fixed, not traded against
        exchanger area. The work costs ``COSTING_HPR_ELE_PRICE``; the heat
        pump's duties are not counted as utility. ``heat_pump_search``
        bounds each size's target search (``maximum_iterations``,
        ``maximum_evaluations``), by default at 2000 evaluations; ``{}``
        asks for the full search, which can take more than a minute per
        size. The plain search the step is joined with offers no heat pump
        of its own: the linked heat pump move it once offered was retired
        on 2026-11-24. The step is left out, with a ``UserWarning`` giving the
        reason, on a problem with process components or a site of several
        process zones, when the target finds no machine the cycle can
        model that pays, and when the network cannot serve the machine's
        duties; it is not built when ``max_modifications`` is 0. On a
        problem with several periods the machine is one shared design
        over all of them.

        ``strategy`` "structure" (the default) makes one structural change
        per step: ``ceiling_candidates`` screened changes are ranked
        by the utility cost their structure reaches with unlimited area (its
        network pinch), the ``new_match_candidates`` best are solved with
        every existing exchanger free to grow, and an exchanger keeps added
        area of at least 1 % of its installed area, as an area addition, so
        the frontier counts structural changes. "stepwise" instead makes one
        modification per step, an area addition being one. With
        ``HENS_MAX_PARALLEL`` (in ``options``) above 1 each step's solves
        run on that many threads; the result is the same.

        Returns a ``HeatExchangerNetworkRetrofitResult``: ``frontier`` holds
        the best design after each number of steps (0 is the existing
        network; a step is a structural change with the area additions it
        keeps, or with "stepwise" one modification) with its savings,
        capital, payback and modifications, and ``selected`` the one with
        the best net annual benefit. The problem's cached design is not
        changed. An ``existing`` heat pump network (or its JSON) is
        retrofitted on the case it was designed on, built again from this
        problem and the streams its machine carries: every design's network
        keeps that machine and its ``utility_cost`` includes the machine's
        electricity, priced with the machine's capital at this call's
        settings, not at those it was designed at. Requires the optional
        synthesis dependencies and the ``HENS_SOLVER_EVM`` solver (Ipopt by
        default).
        """

        from functools import partial

        from ....analysis.heat_exchanger_networks.costing import (
            priced_heat_pumps,
            rejected_heat_on,
        )
        from ....analysis.heat_exchanger_networks.heat_pump_cost import (
            network_with_component_electricity,
            network_with_heat_pumps,
        )
        from ....analysis.heat_exchanger_networks.reporting.emissions import (
            NetworkEmissions,
        )
        from ....analysis.heat_exchanger_networks.retrofit.search import (
            RetrofitSettings,
            run_retrofit_search,
        )
        from ...workflows.heat_pump_design import (
            ambient_year,
            heat_pump_network_case,
        )
        from ...workflows.heat_pump_retrofit import retrofit_with_heat_pump
        from ..targeting.state import commit_problem, snapshot_problem

        if zone is not None:
            target = self._problem._resolve_target_zone(zone)
            if target.address != self._problem._require_prepared_root_zone().address:
                from ...workflows.case_derivation import _zone_case, zone_options

                # One process of a site: its own network on its own case.
                case = _zone_case(self._problem, target)
                return case.design.retrofit(
                    existing,
                    max_modifications=max_modifications,
                    beam_width=beam_width,
                    new_match_candidates=new_match_candidates,
                    area_tolerance=area_tolerance,
                    max_added_area_fraction=max_added_area_fraction,
                    min_approach_temperature=min_approach_temperature,
                    new_unit_cost=new_unit_cost,
                    area_addition_cost=area_addition_cost,
                    split_cost=split_cost,
                    relocation_cost=relocation_cost,
                    relocation_candidates=relocation_candidates,
                    new_utility_units=new_utility_units,
                    strategy=strategy,
                    ceiling_candidates=ceiling_candidates,
                    ceiling_relocations=ceiling_relocations,
                    enhancement_factors=enhancement_factors,
                    enhancement_cost=enhancement_cost,
                    enhancement_area_cost=enhancement_area_cost,
                    enhancement_pressure_drops=enhancement_pressure_drops,
                    pressure_drop_allowances=pressure_drop_allowances,
                    repiping_cost=repiping_cost,
                    heat_pump_cycle=heat_pump_cycle,
                    heat_pump_cost=heat_pump_cost,
                    heat_pump_sizes=heat_pump_sizes,
                    heat_pump_search=heat_pump_search,
                    heat_recovery_loop_cost=heat_recovery_loop_cost,
                    utility_switch_cost=utility_switch_cost,
                    options=zone_options(self._problem, case, options),
                    solver=solver,
                    solve_tolerance=solve_tolerance,
                )
        # Searched on its utilities alone, as the networks the search solves:
        # every design gets the process components' electricity afterwards.
        existing = network_with_component_electricity(
            self._network_argument(existing), work=0.0, electricity_cost=0.0
        )
        _refuse_site_network(existing, "retrofit")
        held = self._held_as(
            existing,
            options,
            min_approach_temperature=min_approach_temperature,
            area_tolerance=area_tolerance,
        )
        outside = [s for s in heat_pump_sizes if not 0.0 <= float(s) <= 1.0]
        # A heat pump enters as streams: the linked move is retired.
        streams = heat_pump_cycle in ("carnot", "vapour_compression")
        if streams and outside:
            raise ValueError(
                "heat_pump_sizes are shares of the existing heaters' load, "
                f"between 0 and 1; got {', '.join(repr(s) for s in outside)}."
            )
        _runtime, configuration = self._arguments(
            options=options, period_id=None, solve_tolerance=solve_tolerance
        )
        if solver is not None:
            configuration["HENS_SOLVER_EVM"] = solver
        if streams and heat_pump_cycle == "vapour_compression":
            # The problem's own options name only the keys the user set.
            named = self._problem.to_problem_json().get("options") or {}
            for key, level in _RETROFIT_VAPOUR_COMPRESSION_LEVELS.items():
                if key not in named:
                    configuration.setdefault(key, level)
        # A heat pump network is retrofitted on the case it was designed on,
        # which holds its machine's streams.
        problem = heat_pump_network_case(self._problem, existing) or self._problem
        isolated = snapshot_problem(problem)
        root = isolated._build_execution_master_zone()
        stored = stored_zone_settings(root)
        with temporary_zone_configuration(root, configuration):
            # Its machines at the annual cost they have at the call's
            # settings, as its exchangers and utilities are rated.
            machine_costing = isolated.master_zone.config.costing
            year = ambient_year(isolated)
            machines = priced_heat_pumps(
                existing.heat_pumps, machine_costing, *year, existing
            )
            existing = existing.model_copy(update={"heat_pumps": machines})
            _warn_of_forbidden_units(
                isolated,
                existing,
                isolated.master_zone.config.hens.forbidden_matches,
                "retrofit",
            )
            unit_cost = (
                isolated.master_zone.config.costing.hx_unit_cost
                if new_unit_cost is None
                else new_unit_cost
            )
            if unit_cost > 0 and not (
                area_addition_cost or split_cost or repiping_cost
            ):
                warnings.warn(
                    "retrofit prices each new unit at new_unit_cost but area "
                    "additions, splits and repiping at nothing; set "
                    "area_addition_cost, split_cost and repiping_cost so the "
                    "search does not favour them.",
                    UserWarning,
                    stacklevel=2,
                )
            if heat_pump_cycle == "carnot" and not heat_pump_cost:
                warnings.warn(
                    "retrofit prices a Carnot heat pump's compressor at "
                    "heat_pump_cost, which is 0: the machine costs only its "
                    "two exchangers, so the search favours it. Set "
                    "heat_pump_cost ($ per kW of condenser capacity).",
                    UserWarning,
                    stacklevel=2,
                )
            search = run_retrofit_search
            if streams:
                # The as-piped heat pump added as streams, at each size.
                search = partial(
                    retrofit_with_heat_pump,
                    configuration=configuration,
                    # 2000 evaluations unless told: on the guide's case the
                    # full search took 14 times as long for a machine
                    # netting 1.6 % less (2026-12-23).
                    limits=(
                        {"maximum_evaluations": 2000}
                        if heat_pump_search is None
                        else heat_pump_search
                    ),
                    sizes=tuple(float(size) for size in heat_pump_sizes),
                    # A name no machine of the existing network holds.
                    machine=_free_machine_name(existing),
                    # The call's HPR_OBJECTIVE and HPR_CAPITAL_BUDGET, else
                    # the problem's (adoption row 5).
                    objective=isolated.master_zone.config.hpr.objective,
                    capital_budget=isolated.master_zone.config.hpr.capital_budget,
                )
            result = search(
                isolated,
                existing,
                RetrofitSettings(
                    max_modifications=max_modifications,
                    beam_width=beam_width,
                    new_match_candidates=new_match_candidates,
                    area_tolerance=held.area_tolerance,
                    max_added_area_fraction=max_added_area_fraction,
                    approach=held.approach,
                    approach_is_guard=held.approach_is_guard,
                    dt_cont_multiplier=held.dt_cont_multiplier,
                    new_unit_cost=float(unit_cost),
                    area_addition_cost=float(area_addition_cost),
                    split_cost=float(split_cost),
                    relocation_cost=(
                        None if relocation_cost is None else float(relocation_cost)
                    ),
                    relocation_candidates=relocation_candidates,
                    new_utility_units=new_utility_units,
                    strategy=strategy,
                    ceiling_candidates=ceiling_candidates,
                    ceiling_relocations=ceiling_relocations,
                    enhancement_factors=(
                        None
                        if enhancement_factors is None
                        else {k: float(v) for k, v in enhancement_factors.items()}
                    ),
                    enhancement_cost=float(enhancement_cost),
                    enhancement_area_cost=float(enhancement_area_cost),
                    enhancement_pressure_drops=(
                        None
                        if enhancement_pressure_drops is None
                        else {
                            k: (str(stream), float(drop))
                            for k, (stream, drop) in enhancement_pressure_drops.items()
                        }
                    ),
                    pressure_drop_allowances=(
                        None
                        if pressure_drop_allowances is None
                        else {k: float(v) for k, v in pressure_drop_allowances.items()}
                    ),
                    repiping_cost=float(repiping_cost),
                    heat_pump_cycle=heat_pump_cycle,
                    heat_pump_cost=float(heat_pump_cost),
                    heat_recovery_loops=bool(
                        isolated.master_zone.config.hens.retrofit_loops
                    ),
                    heat_recovery_loop_cost=float(heat_recovery_loop_cost),
                    # A heat pump step keeps to the cap a design keeps to.
                    heat_pump_stream_exchangers=int(
                        isolated.master_zone.config.hens.heat_pump_stream_exchangers
                    ),
                    utility_switch_cost=(
                        None
                        if utility_switch_cost is None
                        else float(utility_switch_cost)
                    ),
                ),
            )
            # The call's own costing, which its emissions are reported at.
            emissions = NetworkEmissions.of_zone(isolated.master_zone)
            if isolated._process_components:
                costing = isolated.master_zone.config.costing
                result = _with_component_electricity_on_designs(
                    result, **component_electricity(isolated, costing)
                )
        restore_zone_settings(isolated._master_zone, stored)
        commit_problem(problem, isolated)
        if not existing.heat_pumps:
            return _with_emissions(result, emissions)
        # Every design serves the existing network's heat pump: its network
        # keeps the machine, and its streams with it, ahead of any machine
        # the retrofit's own heat pump step recorded. Its utility cost
        # includes the machine's electricity and heat to air, as a heat pump
        # step's does: that air at what it costs beside the design's coolers,
        # whose difference the search has in the design's utility cost.
        bought = sum(machine.operating_cost for machine in existing.heat_pumps)

        def kept(network):
            return rejected_heat_on(
                network, existing.heat_pumps, machine_costing, *year
            )

        pumped = result.model_copy(
            update={
                "frontier": tuple(
                    design.model_copy(
                        update={
                            "utility_cost": design.utility_cost + bought,
                            "network": network_with_heat_pumps(
                                design.network, kept(design.network)
                            ).model_copy(
                                update={
                                    "heat_pumps": kept(design.network)
                                    + design.network.heat_pumps
                                }
                            ),
                        }
                    )
                    for design in result.frontier
                )
            }
        )
        # On the network with its machines, so their work counts.
        return _with_emissions(pumped, emissions)

    def retrofit_heat_pumps(
        self,
        existing: "HeatExchangerNetwork | Mapping[str, Any]",
        *,
        cycle: str = "carnot",
        topology: str | None = None,
        maximum_iterations: int | None = None,
        maximum_evaluations: int | None = None,
        options: Mapping[str, Any] | None = None,
        zone: "str | Zone | None" = None,
    ) -> "RetrofitHeatPumpTargets":
        """The ideal and the as-piped heat pump target of ``existing``.

        With ``zone``, a process of a site is targeted on its own case, as
        ``retrofit(zone=...)`` retrofits it: ``existing`` is that process's
        network, and the other processes' streams are left out. A network
        that leaves a process stream without an exchanger is refused, so one
        process's network is not compared with the whole site's target. For
        a network over several processes the ideal is the sum of what each
        process still needs after its own heat recovery, since a retrofit
        adds matches only within a process.

        ``existing`` is a network, its JSON or, as for ``retrofit``, a mapping
        of its
        recovery matches, heaters and coolers with their installed areas. One
        that has not been solved is rated first as ``retrofit`` rates its
        existing network by default: at its installed areas, held to the
        approach rule it records, or to a 0.1 K guard when it records none
        (one written by hand).

        Both come from the HPR service with the ``cycle`` (``"carnot"`` or
        ``"vapour_compression"``) and ``topology`` (``"cascade"`` or
        ``"parallel"``, the cycle's own by default) of
        ``target.heat_pump_and_refrigeration``, and with any ``HPR_*``
        settings in ``options`` (``HPR_LOAD_FRACTION``, ``HPR_N_COND``,
        ``HPR_REFRIGERANTS`` as a list of fluids, and so on).
        ``maximum_iterations`` and ``maximum_evaluations`` bound each
        target's search. The ideal target serves the process's heating
        target from its cooling target, as a new design could; the as-piped
        target serves only ``existing``'s heaters from only its coolers, at
        their solved temperatures and duties, so it needs no process-side
        repiping.

        With several periods each target is one machine shared by every
        period, as the retrofit's heat pump step installs it: ``periods``
        holds each period's operation at that period's prices, and the
        targets on top are the year, each period's at its weight (its
        objective the shared design's over the year).

        Returns a ``RetrofitHeatPumpTargets``: each target's heat, work,
        levels and operating cost before and after, at ``COSTING_HPR_ELE_PRICE``
        and, on each side, at the price of the utility the heat pump relieves.
        The as-piped heat pump is sized first at the blend of the heaters'
        (or coolers') utility prices, weighted by their duties (each
        period's own),
        then again at the price of the heaters (coolers) its levels reach,
        dearest first, until the two agree within 1 % (three passes at most);
        a side it relieves nothing on keeps the blend. The HPR search sizes
        each heat pump at those prices, in place of
        ``COSTING_HPR_PRICE_RATIO_*``. The gap between the targets is split
        into the network's (``network_gap``) and the heat pump's
        (``heat_pump_gap``). The ideal target keeps every contribution, so
        ``network_gap`` is negative for a network whose exchangers run
        closer than that. The problem's cached design is not changed.
        """

        from ....analysis.heat_exchanger_networks.context import (
            ensure_target_results,
        )
        from ....analysis.heat_exchanger_networks.retrofit.heat_pump_targets import (
            retrofit_heat_pumps,
        )
        from ....analysis.heat_pumps.cycles.registry import (
            cycle_spec,
            family_value,
        )
        from ..targeting.state import commit_problem, snapshot_problem

        if zone is not None:
            target = self._problem._resolve_target_zone(zone)
            if target.address != self._problem._require_prepared_root_zone().address:
                from ...workflows.case_derivation import _zone_case, zone_options

                # One process of a site, as ``retrofit`` takes it: its own
                # network against its own targets.
                case = _zone_case(self._problem, target)
                return case.design.retrofit_heat_pumps(
                    existing,
                    cycle=cycle,
                    topology=topology,
                    maximum_iterations=maximum_iterations,
                    maximum_evaluations=maximum_evaluations,
                    options=zone_options(self._problem, case, options),
                )
        existing = self._network_argument(existing)
        _refuse_site_network(existing, "retrofit_heat_pumps")
        spec = cycle_spec(cycle)
        _runtime, configuration = self._arguments(options=options, period_id=None)
        configuration["HPR_TYPE"] = family_value(
            spec.topologies[topology or spec.default_topology]
        )
        args = {
            key: value
            for key, value in (
                ("maximum_iterations", maximum_iterations),
                ("maximum_evaluations", maximum_evaluations),
            )
            if value is not None
        }
        isolated = snapshot_problem(self._problem)
        root = isolated._build_execution_master_zone()
        stored = stored_zone_settings(root)
        # The first period's direct target, whose period the as-piped
        # profiles and prices take, not whichever period was targeted last.
        first_period = min(isolated.period_ids.items(), key=lambda item: item[1])[0]
        with temporary_zone_configuration(root, configuration):
            ensure_target_results(isolated, {"period_id": first_period}, first_period)
            result = retrofit_heat_pumps(
                isolated,
                existing,
                args=args,
                settings=self._held_as(existing, options),
            )
        restore_zone_settings(isolated._master_zone, stored)
        commit_problem(self._problem, isolated)
        return result

    def _only_utility(self, kind: str) -> str:
        data = self._problem._validated_data
        names = [
            utility.name
            for utility in getattr(data, "utilities", None) or ()
            if getattr(utility.type, "value", utility.type) == kind
        ]
        if len(names) != 1:
            raise UtilityChoiceError(kind.lower(), names)
        return names[0]
