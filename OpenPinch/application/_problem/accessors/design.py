"""Descriptive heat-exchanger-network design workflows and result views."""

from __future__ import annotations

import json
import threading
import time
import warnings
from copy import copy, deepcopy
from typing import TYPE_CHECKING, Any, Mapping, Sequence, overload

from ..arguments import (
    split_runtime_and_configuration_options,
    temporary_zone_configuration,
)

if TYPE_CHECKING:
    from ....contracts.synthesis.basis import HenDesignBasis
    from ....contracts.synthesis.result import HeatExchangerNetworkSynthesisResult
    from ....contracts.synthesis.retrofit import (
        HeatExchangerNetworkRetrofitResult,
        RetrofitHeatPumpTargets,
    )
    from ....contracts.synthesis.task import HeatExchangerNetworkSynthesisTaskOutcome
    from ....contracts.synthesis.view import (
        HeatExchangerNetworkGridLayout,
        HeatExchangerNetworkView,
    )
    from ....domain.heat_exchanger_network import HeatExchangerNetwork
    from ....domain.zone import Zone
    from ....presentation.network_grid.results import HeatExchangerNetworkGridDiagram
    from ...problem import PinchProblem


# Options a search level sets when they are unset (execution/search.py).
_WIDTH_OPTIONS = ("HENS_DT_CONT_MULTIPLIERS",)
# Ranked networks each process offers a site design: enough to hold its best
# at every multiplier of the widest search.
_SITE_POOL = 50
_DEPTH_OPTIONS = (
    "HENS_HEURISTIC_PDM_NETWORKS",
    "HENS_HEURISTIC_PDM_EVOLUTION_SEEDS",
    "HENS_PDM_MILP",
    "HENS_EVM_N_AD_BRANCHES",
    "HENS_EVM_N_RM_BRANCHES",
)
# Design bases synthesised on a derived case, whose networks are then fitted
# to every period.
_FITTED_BASES = ("median", "period")
# The smallest dt_cont multiplier a fit is asked for. With a share of 0 every
# contribution scales to nothing and each pair is held to its 0.1 K floor;
# the arrays need a positive multiplier to say so.
_LEAST_MULTIPLIER = 1e-6
# The vapour compression retrofit's levels unless told: on a
# low-temperature retrofit the zone's default three condensers and two
# evaporators found no machine where two and one netted 181,000 $/y.
_RETROFIT_VAPOUR_COMPRESSION_LEVELS = {"HPR_N_COND": 2, "HPR_N_EVAP": 1}


def _rounded(value):
    if isinstance(value, float):
        return float(f"{value:.9g}")
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    return value


def _finalise_key(network, approach=None) -> str:
    """What fitting and rating ``network`` depend on, as a lookup key.

    The task labels (``task_id`` and the ``dt_cont_multiplier`` summary
    metric) are left out; in their place is ``approach``, the design
    approach fit and rating keep (``_design_approach``), which the
    multiplier sets for a pinch design network only. The level targets stay
    in: the fit holds them. Values are
    rounded to 9 significant digits, since solves of one network in
    different tasks agree to about 1e-15 relative, not bit for bit.
    """
    data = network.model_dump(mode="json")
    data.pop("task_id", None)
    data.get("summary_metrics", {}).pop("dt_cont_multiplier", None)
    data["design_approach"] = approach
    data["utility_level_targets"] = (network.source_metadata or {}).get(
        "utility_level_targets"
    )
    return json.dumps(_rounded(data), sort_keys=True)


def _fit_key(network, approach=None) -> str:
    """What fitting ``network`` to every period depends on, as a lookup key.

    The fit sets every duty and area afresh, so of the network it reads only
    the structure: each exchanger's kind, streams and stage, the slice of
    its utility a heater or cooler draws on (named in its id,
    ``slice_label``; the fit holds that slice's temperatures), and the
    stage count (``period_fit.py``). An exchanger idle in the basis case
    counts, as it may carry duty in another period. With these go
    ``approach``, the design approach the fit holds (``_design_approach``),
    the level targets it holds and, for a network that holds levels, its
    dt_cont multiplier, at which the fit may target them again
    (``_period_level_targets``). Networks that share all of it have one fit.
    """
    from ....analysis.heat_exchanger_networks.solver.utility_slices import (
        slice_label,
    )

    exchangers = sorted(
        (
            exchanger.kind.value,
            str(exchanger.source_stream),
            str(exchanger.sink_stream),
            repr(exchanger.stage),
            slice_label(exchanger) or "",
        )
        for exchanger in network.exchangers
    )
    levels = (network.source_metadata or {}).get("utility_level_targets")
    return json.dumps(
        {
            "exchangers": exchangers,
            "stage_count": network.stage_count,
            "design_approach": approach,
            "utility_level_targets": levels,
            # Held levels that do not cover every period are targeted again
            # at the network's own multiplier (``_period_level_targets``).
            "level_multiplier": (
                (network.summary_metrics or {}).get("dt_cont_multiplier", 1.0)
                if levels
                else None
            ),
        },
        sort_keys=True,
        default=repr,
    )


class UtilityChoiceError(ValueError):
    """A heater or cooler names no utility, and its side has several to choose from."""

    def __init__(self, side: str, utilities: Sequence[str]) -> None:
        super().__init__(
            f"pass {side}_utility explicitly; the problem defines "
            f"{len(utilities)} {side} utilities ({', '.join(utilities)})."
        )
        self.side = side
        self.utilities = tuple(utilities)


def _set_if_supplied(values: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        values[key] = value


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


class HeatExchangerNetworkDesignView:
    """Explicit application behavior around one serializable HEN result."""

    def __init__(
        self,
        result: "HeatExchangerNetworkSynthesisResult",
        *,
        utility_names: Sequence[str] | None = None,
        period_weights: Mapping[str, float] | None = None,
    ) -> None:
        self._result = result
        # Each period's share of the year, by period id, for the totals of a
        # design over several periods; equal shares when not given.
        self._period_weights = dict(period_weights or {})
        # The problem's utilities as the network names them ("Hot Utility.HPS"),
        # so ``utility`` can resolve a utility's own name and reject others.
        self._utility_names = None if utility_names is None else tuple(utility_names)

    @property
    def result(self) -> "HeatExchangerNetworkSynthesisResult":
        """Return the complete serializable synthesis result."""
        return self._result

    @property
    def selected_network(self) -> "HeatExchangerNetwork":
        """Return the network selected by the synthesis service."""
        return self.result.network

    def top(self, n: int) -> tuple[HeatExchangerNetworkSynthesisTaskOutcome, ...]:
        """Return the first ``n`` ranked successful outcomes.

        Uses the same ranking as ``network(rank=)`` and ``grid(rank=)``, so
        ``top(n)[k - 1]`` is the outcome at rank ``k``: a
        ``HeatExchangerNetworkSynthesisTaskOutcome``, whose ``network`` is
        ``network(rank=k)``.
        """
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer.")
        from ....analysis.heat_exchanger_networks.results.selection import (
            ranked_networks,
        )

        return ranked_networks(self.result, n)

    def network(self, *, rank: int = 1) -> "HeatExchangerNetwork":
        """Return one ranked network using a one-based rank."""
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive one-based integer.")
        from ....analysis.heat_exchanger_networks.results.selection import (
            network_for_rank,
        )

        return network_for_rank(self.result, rank)

    def grid(
        self,
        *,
        rank: int = 1,
        period_id: str | None = None,
        temperature_scaled: bool = False,
    ) -> HeatExchangerNetworkGridDiagram | tuple[HeatExchangerNetworkGridDiagram, ...]:
        """Lazily render one ranked network as a grid diagram."""
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive one-based integer.")
        from ....presentation.network_grid.results import build_result_grid_diagram

        return build_result_grid_diagram(
            self.result,
            solution_rank=rank,
            period_id=period_id,
            temperature_scaled=temperature_scaled,
        )

    def grid_layout(
        self,
        *,
        rank: int = 1,
        period_id: str | None = None,
    ) -> "HeatExchangerNetworkGridLayout":
        """Return one ranked network's grid topology as data (no plotting)."""
        from ....presentation.network_grid.layout import build_grid_layout

        return build_grid_layout(self.network(rank=rank), period_id=period_id)

    def view(
        self,
        *,
        rank: int = 1,
        period_id: str | None = None,
    ) -> "HeatExchangerNetworkView":
        """Return the ranking, and one ranked network's totals, duties and grid."""
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive one-based integer.")
        from ....presentation.network_grid.view import build_network_view

        return build_network_view(self.result, rank=rank, period_id=period_id)

    def views(self, *, rank: int = 1) -> tuple["HeatExchangerNetworkView", ...]:
        """Return ``view`` for each period of one ranked network, in period order.

        A single-period network has one view; a shared multiperiod network
        has one per period, each naming its ``period_id``.
        """
        period_ids = self.network(rank=rank).period_ids or (None,)
        return tuple(
            self.view(rank=rank, period_id=period_id) for period_id in period_ids
        )

    @property
    def total_heat_recovery(self) -> float:
        from ....domain.enums import HeatExchangerKind

        return self._total_duty(HeatExchangerKind.RECOVERY)

    @property
    def total_hot_utility(self) -> float:
        from ....domain.enums import HeatExchangerKind

        return self._total_duty(HeatExchangerKind.HOT_UTILITY)

    @property
    def total_cold_utility(self) -> float:
        from ....domain.enums import HeatExchangerKind

        return self._total_duty(HeatExchangerKind.COLD_UTILITY)

    def _total_duty(self, kind) -> float:
        """The selected network's duty of ``kind`` (kW): over several
        periods, the mean by each period's share of the year."""
        network = self.selected_network
        periods = network.period_ids
        if len(periods) <= 1:
            return network.total_duty(kind=kind)
        weights = [float(self._period_weights.get(p, 1.0)) for p in periods]
        total = sum(weights)
        return sum(
            w * network.total_duty(kind=kind, period_id=p)
            for w, p in zip(weights, periods)
        ) / (total if total > 0.0 else 1.0)

    def _network_utility_name(self, name: str) -> str:
        """The network's stream name for ``name``, a utility or stream name."""
        if self._utility_names is None or name in self._utility_names:
            return name
        matches = [
            utility
            for utility in self._utility_names
            if utility.split(".", 1)[-1] == name
        ]
        if len(matches) > 1:
            raise ValueError(
                f"Utility {name!r} is both a hot and a cold utility; ask for "
                + " or ".join(repr(match) for match in matches)
                + "."
            )
        if not matches:
            raise ValueError(
                f"Unknown utility {name!r}. The problem's utilities are "
                f"{', '.join(self._utility_names)}."
            )
        return matches[0]

    def utility(self, name: str, *, period_id: str | None = None) -> float:
        """Return selected-network utility duty for one named utility."""
        from ....domain.enums import HeatExchangerKind

        if not isinstance(name, str) or not name.strip():
            raise ValueError("utility name must be a non-empty string")
        utility_name = self._network_utility_name(name.strip())
        network = self.selected_network
        resolved_period_id = network.resolve_period_id(period_id)
        total = 0.0
        for exchanger in network.exchangers:
            if exchanger.kind is HeatExchangerKind.HOT_UTILITY:
                stream = exchanger.source_stream
            elif exchanger.kind is HeatExchangerKind.COLD_UTILITY:
                stream = exchanger.sink_stream
            else:
                continue
            if stream == utility_name:
                state = exchanger.state(resolved_period_id)
                if state.active:
                    total += float(state.duty)
        return total


class DesignAccessor:
    """Explicit HEN design workflows rooted in one problem."""

    def __init__(self, problem: "PinchProblem") -> None:
        self._problem = problem

    def _arguments(
        self,
        *,
        options: Mapping[str, Any] | None,
        period_id: str | None,
        width=None,
        depth=None,
        dt_cont_multipliers=None,
        derivative_thresholds=None,
        stages=None,
        pack_stages: bool | None = None,
        solver=None,
        max_parallel=None,
        best_solutions=None,
        solve_tolerance=None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if options is not None and not isinstance(options, Mapping):
            raise TypeError("design options must be supplied as a mapping.")
        runtime, configuration = split_runtime_and_configuration_options(options)
        named: dict[str, Any] = {}
        for key, value in (
            ("HENS_SEARCH_WIDTH", width),
            ("HENS_SEARCH_DEPTH", depth),
            ("HENS_DT_CONT_MULTIPLIERS", dt_cont_multipliers),
            ("HENS_DERIVATIVE_THRESHOLDS", derivative_thresholds),
            ("HENS_STAGE_SELECTION", stages),
            ("HENS_MAX_PARALLEL", max_parallel),
            ("HENS_BEST_SOLUTIONS_TO_SAVE", best_solutions),
            ("HENS_SOLVE_TOLERANCE", solve_tolerance),
        ):
            _set_if_supplied(named, key, value)
        if pack_stages is not None:
            if not isinstance(pack_stages, bool):
                raise TypeError("pack_stages must be a bool when supplied.")
            named["HENS_STAGE_PACKING"] = "all" if pack_stages else "none"
        if solver is not None:
            for key in ("HENS_SOLVER_PDM", "HENS_SOLVER_TDM", "HENS_SOLVER_EVM"):
                named[key] = solver
        configuration.update(named)
        # A level asked for in the call, as an argument or in its options,
        # sets the options it governs over the stored ones, unless the call
        # sets them too.
        for level, governed in (
            ("HENS_SEARCH_WIDTH", _WIDTH_OPTIONS),
            ("HENS_SEARCH_DEPTH", _DEPTH_OPTIONS),
        ):
            if level in configuration:
                for key in governed:
                    configuration.setdefault(key, None)
        if period_id is not None:
            runtime["period_id"] = period_id
        return runtime, configuration

    def _run(
        self, service, *, surface, runtime, configuration, **service_kwargs
    ) -> HeatExchangerNetworkDesignView:
        from ....domain.enums import StreamLoc
        from ..targeting.execution import walk_zone_tree
        from ..targeting.provenance import make_provenance
        from ..targeting.state import commit_problem, snapshot_problem

        isolated = snapshot_problem(self._problem)
        root = isolated._build_execution_master_zone()
        stored_configs = {zone.address: zone.config for zone in walk_zone_tree(root)}
        with temporary_zone_configuration(root, configuration):
            result = service(isolated, options=runtime, **service_kwargs)
        # A specialized service may prepare thermal targets transactionally and
        # replace the tree. Restore stored configuration on the committed tree too.
        for zone in walk_zone_tree(isolated._master_zone):
            zone.config = stored_configs[zone.address]
        if hasattr(result, "provenance"):
            period_ids = (
                (runtime["period_id"],)
                if runtime.get("period_id") is not None
                else tuple(root.period_ids)
            )
            settings = {**root.config._values, **configuration, **runtime}
            result.provenance = make_provenance(
                isolated,
                "design." + surface,
                isolated._master_zone,
                period_ids=period_ids,
                settings=settings,
            )
            if isolated._results is not None:
                isolated._results.design = result
        view = HeatExchangerNetworkDesignView(
            deepcopy(result),
            utility_names=[
                f"{location.value}.{utility.name}"
                for location, utilities in (
                    (StreamLoc.HotU, self._problem.hot_utilities),
                    (StreamLoc.ColdU, self._problem.cold_utilities),
                )
                for utility in utilities
            ],
            period_weights=self._period_weights(),
        )
        commit_problem(self._problem, isolated)
        return view

    def _period_weights(self) -> dict[str, float]:
        """Each period's share of the year, by period id, as the zone
        resolved them (one weight given for every period holds for each)."""
        root = self._problem._require_prepared_root_zone()
        return {
            period: float(root.weights[index])
            for period, index in self._problem.period_ids.items()
        }

    def heat_exchanger_network(
        self,
        *,
        zone: "str | Zone | None" = None,
        width: int | None = None,
        depth: int | None = None,
        options: Mapping[str, Any] | None = None,
        period_id: str | None = None,
        design_basis: str | None = None,
        basis_clusters: int | None = None,
        overdesign_percentage=None,
        dt_cont_multipliers=None,
        derivative_thresholds=None,
        stages=None,
        pack_stages: bool | None = None,
        solver=None,
        max_parallel=None,
        best_solutions=None,
        solve_tolerance=None,
        record=None,
        heat_pump=None,
        heat_pump_cost: float = 0.0,
    ) -> HeatExchangerNetworkDesignView:
        """Run HEN synthesis at a search width and depth.

        On a multiperiod case the network serves every operating period;
        ``design_basis`` (``HENS_DESIGN_BASIS``) is what it is synthesised
        from. ``"median"`` (the default) synthesises on a case of each
        stream's period-weighted median over the operating periods, or over
        the heaviest of ``basis_clusters`` clusters of them (weighted
        k-medoids); ``design_basis()`` previews it. ``"period"`` synthesises
        on ``period_id`` alone. Both then fit the network to every period:
        each exchanger gets one area, with bypass where a period needs less,
        and a heater or cooler is added at a stream end where a period needs
        one. ``"all"`` designs over every period at once, after all-period
        targeting when there is none. Passing ``period_id`` implies
        ``"period"``. On a single-period case the basis changes nothing.

        ``overdesign_percentage`` (``HENS_OVERDESIGN_PERCENTAGE``) enlarges
        every heat-recovery area by that margin and rates the network over
        every period at those areas: each period's duties are re-optimised
        for the least utility cost, with bypass where a period needs less.
        ``"optimise"`` picks the margin, up to ``HENS_OVERDESIGN_MAX`` per
        cent, for the least total annual cost. The result's
        ``selected_network.overdesign`` (``NetworkOverdesign``) reports it.

        ``width`` (``HENS_SEARCH_WIDTH``, 0 to 3, default 1) picks the dt_cont
        multipliers: 1.0; 0.75, 1.0 and 1.5; then five and seven values from
        0.5 to 2.0. ``depth`` (``HENS_SEARCH_DEPTH``, 0 to 4, default 1) picks
        the stages and their effort: 0 is the heuristic pinch design method
        alone, 1 adds network evolution, 2 adds the MILP pinch design method
        and the thermal derivative method, and 3 and 4 add more networks and
        wider evolution. An option set explicitly, such as
        ``dt_cont_multipliers`` or ``HENS_HEURISTIC_PDM_NETWORKS``, overrides
        the level.

        Each multiplier scales every stream's and utility's ΔT contribution as
        a zone dt_cont multiplier does in targeting, so 1.0 designs at the
        targeting contributions. The pinch design step keeps those
        contributions; the later thermal derivative and evolution steps choose
        each exchanger's approach by total annual cost, down to 0.1 K, or down
        to ``HENS_MIN_EXCHANGER_APPROACH_SHARE`` (in ``options``) times twice
        the scaled ``THERMAL_DT_CONT`` if that is larger.

        ``record``, a ``HeatExchangerNetworkRecord``, receives every network
        as soon as it is verified and costed in its final form (fitted to
        every period and rated at the margin where the design calls for it),
        so another thread can poll it while the design runs. The result ranks
        exactly the record's networks. A record collects one call.

        ``zone`` is one zone, by name or address as targeting takes it
        (``"Hospital[S]"``) or as a ``Zone`` such as
        ``problem.master_zone.subzones["Hospital[S]"]``; the network then
        serves that zone's streams alone, with every utility of the problem.
        It is designed on a case derived from the zone, so the problem's
        stored results are not changed. The root zone (the default) designs
        on every stream.

        ``heat_pump`` designs with a heat pump as well as without. It is a
        cycle name (``"carnot"``) or a mapping with ``cycle`` and any of
        ``load``, ``levels``, ``cycle_options``, ``search`` and ``options``
        as ``target.heat_pump_and_refrigeration`` takes them. At each
        dt_cont multiplier the heat pump is targeted with every
        contribution at that multiplier, its condenser and evaporator join
        the case as streams (``problem.with_heat_pump_streams``) and a
        network is designed around them. Each such network records the
        machine (``network.heat_pumps``) and counts its electricity
        (``COSTING_HPR_ELE_PRICE`` over ``COSTING_ANNUAL_OP_TIME``) and
        its compressor, at ``heat_pump_cost`` $ per kW of condenser
        capacity, annualised, in its total annual cost. The result ranks
        them with the networks designed without a heat pump, so the
        selected network says whether the heat pump pays, and at what
        size: without a ``load`` every load fraction at a kink of the net
        load profile (``target.hpr_load_kinks``), and the full load, is
        designed at each multiplier, and ``NetworkHeatPump.load_fraction``
        names each network's; with one, that size alone. A multiplier and
        size with no heat pump target, or no network around its streams,
        is left out with a warning, as is a network that puts more than
        ``HENS_HEAT_PUMP_STREAM_EXCHANGERS`` exchangers (2 by default) on
        one heat pump stream. The problem's stored design is the one
        without a heat pump. ``record`` is not available with it. On a
        problem with several periods the heat pump is solved as one
        machine over all of them (a shared design), its streams vary by
        period, its electricity is weighted by the period weights and its
        compressor sized on its largest condenser duty; the sizes tried
        are the load kinks of every period.
        """
        if heat_pump is not None:
            if record is not None:
                raise ValueError(
                    "record= is not available with heat_pump=: a record collects "
                    "one synthesis run, and a design with a heat pump is several."
                )
            from ....analysis.heat_exchanger_networks.execution.search import (
                resolve_search,
            )
            from ...heat_pump_design import design_with_heat_pump

            arguments = dict(
                width=width,
                depth=depth,
                options=options,
                period_id=period_id,
                design_basis=design_basis,
                basis_clusters=basis_clusters,
                overdesign_percentage=overdesign_percentage,
                dt_cont_multipliers=dt_cont_multipliers,
                derivative_thresholds=derivative_thresholds,
                stages=stages,
                pack_stages=pack_stages,
                solver=solver,
                max_parallel=max_parallel,
                best_solutions=best_solutions,
                solve_tolerance=solve_tolerance,
            )
            problem = self._problem
            if zone is not None:
                target = problem._resolve_target_zone(zone)
                if target.address != problem._require_prepared_root_zone().address:
                    from ...case_derivation import _zone_case

                    # The zone's own case: its heat pump is targeted there.
                    return _zone_case(problem, target).design.heat_exchanger_network(
                        heat_pump=heat_pump, heat_pump_cost=heat_pump_cost, **arguments
                    )
            _runtime, configuration = self._arguments(
                options=options,
                period_id=period_id,
                width=width,
                depth=depth,
                dt_cont_multipliers=dt_cont_multipliers,
            )
            hens = self._effective_hens(configuration)
            search = resolve_search(hens)
            root = problem._require_prepared_root_zone()
            with temporary_zone_configuration(root, configuration):
                # The prices and annualisation this call costs its networks
                # with, for the heat pump's electricity and compressor.
                costing = copy(root.config.costing)
            return design_with_heat_pump(
                problem,
                heat_pump,
                cost_per_kw=heat_pump_cost,
                costing=costing,
                max_exchangers=hens.heat_pump_stream_exchangers,
                multipliers=search.dt_cont_multipliers,
                arguments=arguments,
            )
        if zone is not None:
            target = self._problem._resolve_target_zone(zone)
            if target.address != self._problem._require_prepared_root_zone().address:
                from ...case_derivation import _zone_case

                return _zone_case(self._problem, target).design.heat_exchanger_network(
                    width=width,
                    depth=depth,
                    options=options,
                    period_id=period_id,
                    design_basis=design_basis,
                    basis_clusters=basis_clusters,
                    overdesign_percentage=overdesign_percentage,
                    dt_cont_multipliers=dt_cont_multipliers,
                    derivative_thresholds=derivative_thresholds,
                    stages=stages,
                    pack_stages=pack_stages,
                    solver=solver,
                    max_parallel=max_parallel,
                    best_solutions=best_solutions,
                    solve_tolerance=solve_tolerance,
                    record=record,
                )
        from ....analysis.heat_exchanger_networks.utility_only import is_one_sided

        if len(self._process_zones()) > 1:
            warnings.warn(
                "heat_exchanger_network() pools the streams of every process "
                "zone, so it allows any inter-process match with no piping "
                "cost and places utilities by temperature for the site. Use "
                "design.total_site_heat_exchanger_network() for a network that "
                "recovers heat within each process and pays only for the "
                "site's net utility use.",
                UserWarning,
                stacklevel=2,
            )
        hens = self._effective_hens(options)
        margin = self._overdesign_margin(overdesign_percentage, hens)
        basis = self._design_basis(design_basis, period_id, hens)
        if is_one_sided(self._problem._require_prepared_root_zone()):
            # Utility exchangers alone need no fit: design over every period.
            if margin is not None:
                raise ValueError(
                    "overdesign is not available for a network of only hot or "
                    "only cold streams."
                )
            basis, period_id = "all", None
        arguments = dict(
            width=width,
            depth=depth,
            options=options,
            dt_cont_multipliers=dt_cont_multipliers,
            derivative_thresholds=derivative_thresholds,
            stages=stages,
            pack_stages=pack_stages,
            solver=solver,
            max_parallel=max_parallel,
            best_solutions=best_solutions,
            solve_tolerance=solve_tolerance,
        )
        if margin is None and basis not in _FITTED_BASES:
            return self._synthesise(
                basis=basis, period_id=period_id, record=record, **arguments
            )
        return self._design_finalised(
            record,
            basis=basis,
            margin=margin,
            hens=hens,
            period_id=period_id,
            basis_clusters=basis_clusters,
            arguments=arguments,
        )

    def total_site_heat_exchanger_network(
        self,
        *,
        width: int | None = None,
        depth: int | None = None,
        options: Mapping[str, Any] | None = None,
        levels: str | None = None,
        level_counts: Sequence[int] | None = None,
        placement: Mapping[str, Any] | None = None,
        heat_pump: str | Mapping[str, Any] | None = None,
        heat_pump_cost: float = 0.0,
    ) -> HeatExchangerNetworkDesignView:
        """Design one network for a site of several process zones.

        Each process zone (an immediate subzone of type ``Process Zone``) is
        designed alone with the pinch design method at the search width's
        dt_cont multipliers twice: with its utility levels chosen by price,
        and held at the duties targeting gives them. At each multiplier the
        fewest-unit network of each run (then the lowest total annual cost)
        is joined, one per process, into a lowest-cost and a level-held site
        seed, and network evolution refines the seeds as one problem: heat
        is recovered only between streams of one process, and the model
        carries the site utility balance, so the site pays only for its net
        utility use. By default (``HENS_SITE_LEVEL_HOLDS`` ``"relaxed"``) no
        process's utility levels are held, and the balance prices what each
        process takes; ``"fixed"`` keeps each level at its seed's duty and
        ``"at_least"`` at or above it. The joined process networks are
        ranked with the evolved ones. There is no thermal derivative step.

        ``depth`` sets the evolution's breadth as in
        ``heat_exchanger_network``, and at 2 and above the MILP pinch
        design method joins the heuristic for the process networks.

        On a multiperiod site each process is designed over every period at
        once (design basis ``"all"``), so its levels carry their targeted
        duty in each period, and the evolution holds them per period with
        one area per exchanger over all periods; no fit to the periods
        follows.

        ``levels`` (``HENS_SITE_LEVELS``) ``"given"`` designs with the case's
        utilities. ``"placed"`` places the site's levels by utility placement
        (``placement`` holds its options) once per count in ``level_counts``
        (``HENS_SITE_LEVEL_COUNTS``, default 2 to 5), each level serving
        heating and cooling, designs the site with each set, and selects the
        cheapest design. A count whose placement is infeasible or whose
        design fails is skipped. The result ranks every network of each
        designed count by site cost, each tagged
        ``summary_metrics["utility_level_count"]``, and its provenance
        records every count (``HENS_SITE_LEVEL_SWEEP``).
        ``HENS_SITE_LEVEL_EARLY_STOP`` ends the sweep once two designed
        counts in a row cost more than the cheapest before them. The
        cheapest count's design is then refined by level-temperature moves:
        each placed level (a main, its hot and cold utility of one name)
        moves up or down by ``HENS_SITE_LEVEL_STEP`` (default 5 K) within
        the levels' order and the streams' temperatures, the site is evolved
        again with each process's levels re-targeted, and a move is kept
        only on a lower site cost; the step halves down to
        ``HENS_SITE_LEVEL_STEP_MIN`` (1 K); each set of level positions is
        designed once. The moves are recorded as
        ``HENS_SITE_LEVEL_MOVES``. ``HENS_SITE_TIME_LIMIT`` (seconds, default
        none) bounds the call: once it runs out no further count, move or
        given-levels design is started, every network evolution it started
        keeps the best network it has found, and the cheapest design so far
        is returned; the first count is always designed. A ``"given"``
        design ignores ``level_counts`` and ``placement`` and warns when
        either is set. ``HENS_SITE_LETDOWN_PRICE`` ($/MWh, default
        0) prices heat the site balance lets down to a colder level.

        ``heat_pump`` (a cycle name or a mapping as for
        ``heat_exchanger_network``) adds a utility heat pump, one that heats
        and cools the site's utility levels, never process streams: the
        site is designed without it and, at each dt_cont multiplier and
        load (1.0, 0.75 and 0.5 of its full load unless ``load`` is given),
        at ``levels``' ``minimum_approach_temperature``, else
        ``HPR_DT_CONT``, with its condenser and evaporator as zones of the site
        (``with_heat_pump_streams``), and every network is ranked by its
        site cost with the machine's electricity and compressor
        (``heat_pump_cost``, $ per kW of condenser capacity). On a site with
        several periods the machine is a shared design, its zones written
        per period.
        """
        from ....domain.configuration_fields import _site_level_counts
        from ...site_level_moves import move_seed, refine_selected
        from ...site_levels import (
            given_levels_run,
            level_sweep_view,
            run_level_counts,
            select_level_count,
        )

        processes = self._process_zones()
        if len(processes) < 2:
            raise ValueError(
                "a site network needs more than one process zone; design a "
                "single process with heat_exchanger_network()."
            )
        from ....analysis.heat_exchanger_networks.execution.executor import (
            current_evolution_deadline,
            evolution_deadline,
        )

        # Every evolution the call starts stops at the limit (review
        # finding 49); a wall-clock time, as worker processes read it. A
        # call made within another's (a heat pump design's variants) keeps
        # the earlier deadline, so the limit bounds the outer call.
        limit = self._effective_hens(options).site_time_limit
        wall_deadline = min(
            (
                deadline
                for deadline in (
                    current_evolution_deadline(),
                    None if limit is None else time.time() + limit,
                )
                if deadline is not None
            ),
            default=None,
        )
        if heat_pump is not None:
            from ....analysis.heat_exchanger_networks.execution.search import (
                resolve_search,
            )
            from ...heat_pump_design import design_with_heat_pump

            _runtime, configuration = self._arguments(
                options=options, period_id=None, width=width, depth=depth
            )
            hens = self._effective_hens(configuration)
            root = self._problem._require_prepared_root_zone()
            with temporary_zone_configuration(root, configuration):
                # The prices and annualisation this call costs its networks
                # with, for the heat pump's electricity and compressor.
                costing = copy(root.config.costing)
            with evolution_deadline(wall_deadline):
                return design_with_heat_pump(
                    self._problem,
                    heat_pump,
                    cost_per_kw=heat_pump_cost,
                    costing=costing,
                    max_exchangers=hens.heat_pump_stream_exchangers,
                    multipliers=resolve_search(hens).dt_cont_multipliers,
                    arguments=dict(
                        width=width,
                        depth=depth,
                        options=options,
                        levels=levels,
                        level_counts=level_counts,
                        placement=placement,
                    ),
                    placement="utility",
                )
        hens = self._effective_hens(options)
        levels = hens.site_levels if levels is None else levels
        if levels == "given":
            ignored = [
                name
                for name, value in (
                    ("level_counts", level_counts),
                    ("placement", placement),
                )
                if value is not None
            ]
            if ignored:
                warnings.warn(
                    'levels="given" designs with the case\'s utilities in one '
                    "design and ignores "
                    + ", ".join(ignored)
                    + '; use levels="placed".',
                    UserWarning,
                    stacklevel=2,
                )
            with evolution_deadline(wall_deadline):
                return self._site_design(width=width, depth=depth, options=options)
        if levels != "placed":
            raise ValueError('levels must be "given" or "placed".')
        deadline = (
            None
            if wall_deadline is None
            else time.monotonic() + (wall_deadline - time.time())
        )

        def expired() -> bool:
            return time.monotonic() >= deadline

        counts = tuple(
            hens.site_level_counts
            if level_counts is None
            else _site_level_counts("level_counts", level_counts)
        )
        # Every evolution started below stops at the limit too.
        with evolution_deadline(wall_deadline):
            runs = run_level_counts(
                self._problem,
                counts,
                design=lambda case: case.design._site_design(
                    width=width, depth=depth, options=options
                ),
                early_stop=hens.site_level_early_stop,
                placement=placement,
                expired=None if deadline is None else expired,
            )
            runs, moves = refine_selected(
                runs,
                evaluate=lambda case, view: case.design.network_evolution(
                    [move_seed(case, view.selected_network)],
                    options=options,
                    width=width,
                    depth=depth,
                ),
                step=hens.site_level_step,
                step_min=hens.site_level_step_min,
                expired=None if deadline is None else expired,
            )
            # The case's own levels are a candidate too; their design is the
            # problem's own, kept as its design only if it wins.
            before = self._problem._results
            previous = None if before is None else before.design
            given = given_levels_run(
                lambda: self._site_design(width=width, depth=depth, options=options),
                expired=None if deadline is None else expired,
            )
        runs = (*runs, given)
        # The given design may have made the problem's results.
        results = self._problem._results
        if results is not None:
            winner = select_level_count(runs)
            # The sweep's result gathers every count's networks; the cache
            # keeps the given design as designed, or the previous one.
            results.design = (
                winner.view.result.model_copy(deep=True) if winner.given else previous
            )
        return level_sweep_view(
            self._problem,
            runs,
            settings={
                **dict(options or {}),
                "HENS_SITE_LEVELS": "placed",
                "HENS_SITE_LEVEL_COUNTS": list(counts),
                "placement": dict(placement or {}),
                "HENS_SITE_LEVEL_MOVES": [move.row() for move in moves],
            },
        )

    def _site_design(self, *, width, depth, options) -> HeatExchangerNetworkDesignView:
        """The site design with the case's utilities (``levels="given"``)."""
        from ....analysis.heat_exchanger_networks.errors import WorkflowContractError
        from ....analysis.heat_exchanger_networks.execution.search import (
            resolve_search,
        )
        from ....analysis.heat_exchanger_networks.site import site_seeds
        from ....analysis.heat_exchanger_networks.solver.dependencies import (
            MissingSynthesisDependencyError,
            MissingSynthesisSolverError,
        )

        processes = self._process_zones()
        _runtime, configuration = self._arguments(
            options=options, period_id=None, width=width, depth=depth
        )
        search = resolve_search(self._effective_hens(configuration))
        process_options = {
            **configuration,
            "HENS_SEARCH_DEPTH": 0,
            "HENS_PDM_MILP": search.milp,
            # Over every period, so each level holds its duty per period.
            "HENS_DESIGN_BASIS": "all",
            # Rating at a margin re-prices the network and drops its levels.
            "HENS_OVERDESIGN_PERCENTAGE": None,
        }

        # A process outcome, kept as the pattern for a joined network's
        # outcome should the site evolution fail.
        templates: list = []

        def pool(name: str, placement: str):
            outcomes = self.heat_exchanger_network(
                zone=name,
                options=process_options | {"HENS_UTILITY_PLACEMENT": placement},
            ).top(_SITE_POOL)
            templates.extend(outcomes[:1])
            return tuple(outcome.network for outcome in outcomes)

        # Levels chosen by price (the lowest cost) and held at their
        # targets: evolution starts from both. A process whose design fails
        # one way takes the other way's networks for it, with a warning.
        ways = {
            "price": "with levels chosen by price",
            "temperature": "with its levels held at their targets",
        }
        priced, held = {}, {}
        for name in processes:
            failure = None
            for designs, placement in ((priced, "price"), (held, "temperature")):
                try:
                    designs[name] = pool(name, placement)
                except (
                    MissingSynthesisDependencyError,
                    MissingSynthesisSolverError,
                ):
                    raise
                except (ValueError, RuntimeError) as exc:
                    failure = (placement, exc)
            if name not in priced and name not in held:
                # The process's own error need not name it (review finding
                # 52); the type is kept for callers that catch it.
                exc = failure[1]
                raise type(exc)(
                    f"The design of process {name} failed by price and by "
                    f"temperature: {exc}"
                ) from exc
            if failure is not None:
                failed, exc = failure
                other = "temperature" if failed == "price" else "price"
                warnings.warn(
                    f"The design of process {name} {ways[failed]} failed "
                    f"({exc}); its design {ways[other]} stands in for it, "
                    "and the site network may cost more.",
                    UserWarning,
                    stacklevel=2,
                )
            priced.setdefault(name, held.get(name))
            held.setdefault(name, priced[name])
        from ....analysis.heat_exchanger_networks.site.seeds import (
            NoSiteRecoveryError,
        )

        try:
            seeds = site_seeds(priced, level_held=held)
        except NoSiteRecoveryError:
            # Linked only through utilities: nothing for evolution to refine.
            return self._joined_process_design(
                priced,
                held,
                None,
                templates,
                configuration,
                message=(
                    "no process recovers heat within itself, so the site is "
                    "linked only through its utilities and there is nothing "
                    "for the site evolution to refine: each process's own "
                    "network is returned, joined into one site network and "
                    "costed by the site utility balance of their utility use."
                ),
            )
        try:
            view = self.network_evolution(
                seeds, options=options, width=width, depth=depth
            )
        except WorkflowContractError as failure:
            # Every evolution task failed. The process networks are verified
            # designs of their own: they are returned, not thrown away.
            return self._joined_process_design(
                priced, held, failure, templates, configuration
            )
        return self._with_joined_networks(view, priced, held, templates, configuration)

    def _with_joined_networks(self, view, priced, held, templates, configuration):
        """The site design with its joined process networks ranked beside
        what the evolution made: they start as the best networks, and an
        evolution that ends dearer than one of them does not replace it."""
        from ....analysis.heat_exchanger_networks.reporting.ranking import (
            rank_unique_network_outcomes,
        )
        from ....analysis.heat_exchanger_networks.results.selection import (
            select_network,
        )

        result = view.result
        result.ranked_networks = (
            *result.ranked_networks,
            *self._joined_outcomes(
                priced,
                held,
                templates,
                configuration,
                run_id=result.run_id,
                skip_unbalanced=True,
            ),
        )
        result.ranked_networks = rank_unique_network_outcomes(result)
        select_network(result)
        if self._problem._results is not None:
            self._problem._results.design = result
        return view

    def _joined_outcomes(
        self,
        priced,
        held,
        templates,
        configuration,
        run_id=None,
        *,
        skip_unbalanced=False,
    ):
        """Each seed's process networks joined into one site network, costed
        by the site utility balance of their own utility use at the call's
        options (``configuration``), as outcomes. Each network takes
        ``run_id`` (the enclosing result's, when given) and the task of the
        outcome it is recorded under, so a result that selects it verifies.
        With ``skip_unbalanced``, a network the site balance cannot close
        (``ValueError``: a level beyond its import capacity) is left out
        rather than raised, as an evolved result stands without it."""
        from ....analysis.heat_exchanger_networks.execution.executor import (
            _site_letdown_price,
        )
        from ....analysis.heat_exchanger_networks.site import joined_process_networks
        from ....analysis.heat_exchanger_networks.site.levels import (
            priced_by_site_balance,
            site_utility_system,
            utility_capacities,
        )
        from ....analysis.heat_exchanger_networks.solver.arrays import (
            nominal_approach_temperature,
            problem_to_solver_arrays,
        )

        root = self._problem.master_zone
        outcomes = []
        for network in joined_process_networks(priced, level_held=held):
            with temporary_zone_configuration(root, configuration):
                config = root.config
                arrays = problem_to_solver_arrays(
                    self._problem,
                    nominal_approach_temperature(
                        config, network.summary_metrics["dt_cont_multiplier"]
                    ),
                )
                system = site_utility_system(
                    arrays,
                    capacities=utility_capacities(root),
                    letdown_price=_site_letdown_price(config),
                )
            try:
                priced_network = priced_by_site_balance(network, system)
            except ValueError:
                if skip_unbalanced:
                    continue
                raise
            # A task of its own: an export writes each outcome to
            # results/<task_id>.json.
            task = templates[0].task.model_copy(
                update={
                    "task_id": f"{templates[0].task.task_id}-joined-{len(outcomes)}",
                    "run_id": run_id or templates[0].task.run_id,
                }
            )
            network = priced_network.model_copy(
                update={"run_id": run_id or network.run_id, "task_id": task.task_id}
            )
            outcomes.append(
                templates[0].model_copy(
                    update={
                        "task": task,
                        "network": network,
                        "objective_value": network.total_annual_cost,
                    }
                )
            )
        return tuple(outcomes)

    def _joined_process_design(
        self, priced, held, failure, templates, configuration, *, message=None
    ):
        """The site design when its evolution failed, or ``message`` says
        why there was none: each seed's process networks joined into one
        site network, costed by the site utility balance of their own
        utility use, with a warning."""
        from ....analysis.heat_exchanger_networks.results.selection import (
            select_network,
        )
        from ....contracts.synthesis.result import HeatExchangerNetworkSynthesisResult
        from ....domain.enums import StreamLoc
        from ..targeting.provenance import make_provenance

        root = self._problem.master_zone
        outcomes = self._joined_outcomes(priced, held, templates, configuration)
        result = HeatExchangerNetworkSynthesisResult(
            network=outcomes[0].network,
            run_id=outcomes[0].network.run_id,
            ranked_networks=outcomes,
        )
        select_network(result)
        result.provenance = make_provenance(
            self._problem,
            "design.total_site_heat_exchanger_network",
            root,
            period_ids=tuple(root.period_ids),
            settings={**root.config._values, **configuration},
        )
        if self._problem._results is not None:
            self._problem._results.design = result
        warnings.warn(
            message
            or (
                "the site evolution failed, so each process's own pinch design "
                "network is returned, joined into one site network and costed "
                "by the site utility balance of their utility use; nothing was "
                f"refined across the site ({str(failure)[:300]})."
            ),
            UserWarning,
            stacklevel=4,
        )
        return HeatExchangerNetworkDesignView(
            result,
            utility_names=[
                f"{location.value}.{utility.name}"
                for location, utilities in (
                    (StreamLoc.HotU, self._problem.hot_utilities),
                    (StreamLoc.ColdU, self._problem.cold_utilities),
                )
                for utility in utilities
            ],
            period_weights=self._period_weights(),
        )

    def _process_zones(self) -> list[str]:
        """The master zone's immediate subzones of type ``Process Zone``."""
        from ....domain.enums import ZoneType

        return [
            name
            for name, zone in (self._problem.master_zone.subzones or {}).items()
            if str(getattr(zone, "type", "")) == ZoneType.P.value
        ]

    def _design_approach(self, network, hens) -> dict[str, Any]:
        """The minimum approach ``network``'s method designed it to, as
        duty optimisation arguments. A network that records no design rule
        (no method, no solved approach, no multiplier: one written by hand)
        is held to the 0.1 K guard, so its areas decide.

        Every network keeps each stream's own contribution, as synthesis
        does: a pinch design (or a network of unknown method) scaled by its
        dt_cont multiplier, a thermal derivative or evolution network by
        that multiplier times ``hens``'s ``min_exchanger_approach_share``.
        The fixed-structure model floors each pair at 0.1 K. A network that
        records the minimum approach it was solved at (its
        ``approach_temperature`` summary metric) keeps that instead, on
        every exchanger: ``exchanger_approach_temperatures`` given to that
        solve are not recorded.
        """
        from ....analysis.heat_exchanger_networks.duty_optimisation import (
            DEFAULT_FEASIBILITY_APPROACH,
        )
        from ....domain.enums import HeatExchangerNetworkDesignMethod

        # A network solved at a given minimum approach records it. It does
        # not record that solve's per-exchanger approaches, which no later
        # solve has read: they are given again where they are wanted.
        floor = (network.summary_metrics or {}).get("approach_temperature")
        if floor is not None:
            return {"min_approach_temperature": float(floor)}
        recorded_multiplier = (network.summary_metrics or {}).get(
            "dt_cont_multiplier"
        ) or (network.source_metadata or {}).get("dt_cont_multiplier")
        if _records_no_rule(network):
            # A network that records no design rule (written by hand) is
            # limited by its installed areas, with only the guard to keep
            # each end apart (review finding 43).
            return {"min_approach_temperature": DEFAULT_FEASIBILITY_APPROACH}
        multiplier = float(recorded_multiplier or 1.0)
        if network.method in {
            "TDM",
            "ESM",
            HeatExchangerNetworkDesignMethod.ThermalDerivative.value,
            HeatExchangerNetworkDesignMethod.NetworkEvolution.value,
        }:
            # Each pair's contributions at multiplier x share, floored on the
            # pair at 0.1 K, as the step that designed the network held them.
            # The share the network records it was designed with; one that
            # records none takes the configuration's.
            recorded = (network.source_metadata or {}).get(
                "min_exchanger_approach_share",
                (network.summary_metrics or {}).get("min_exchanger_approach_share"),
            )
            share = float(
                hens.min_exchanger_approach_share if recorded is None else recorded
            )
            return {
                "problem_approach": True,
                "dt_cont_multiplier": max(multiplier * share, _LEAST_MULTIPLIER),
            }
        return {"problem_approach": True, "dt_cont_multiplier": multiplier}

    def _effective_hens(self, options):
        """The HENS configuration a call runs with: its options over the stored."""
        from copy import copy

        if options is not None and not isinstance(options, Mapping):
            raise TypeError("design options must be supplied as a mapping.")
        _runtime, configuration = split_runtime_and_configuration_options(options)
        root = self._problem._require_prepared_root_zone()
        with temporary_zone_configuration(root, configuration):
            return copy(root.config.hens)

    def _design_finalised(
        self, record, *, basis, margin, hens, period_id, basis_clusters, arguments
    ) -> HeatExchangerNetworkDesignView:
        """Synthesise, admitting each network once fitted and rated.

        On a derived basis every network is fitted to every period; with a
        margin it is then rated at it. The fitted, rated networks make up
        ``record`` and the result, whose first is selected.
        """
        from ....analysis.heat_exchanger_networks.errors import WorkflowContractError
        from ....analysis.heat_exchanger_networks.results.record import (
            HeatExchangerNetworkRecord,
            running,
        )
        from ....analysis.heat_exchanger_networks.results.selection import (
            select_network,
        )
        from ....analysis.heat_exchanger_networks.solver.dependencies import (
            MissingSynthesisDependencyError,
            MissingSynthesisSolverError,
        )

        record = HeatExchangerNetworkRecord() if record is None else record
        fit = basis in _FITTED_BASES
        call = {key: arguments[key] for key in ("options", "solver", "solve_tolerance")}
        # What the networks admitted now were synthesised from; a derived
        # basis replaces it for each case it synthesises.
        source: dict[str, Any] = {"current": {}}
        finalised: dict[int, tuple] = {}
        failures: list[Exception] = []
        # Each distinct network is fitted and rated once: searches offer the
        # same network again from other tasks. ``None`` marks a failed one.
        finished: dict[str, tuple | None] = {}
        # Pooled runs offer networks from a hand-off thread and the calling
        # thread at once; one finalises at a time so each key is done once.
        finishing = threading.Lock()

        def finalise(outcome):
            approach = self._design_approach(outcome.network, hens)
            # A fit sets duties and areas afresh, so networks of one
            # structure share it; a rating alone keeps each network's areas.
            key = (
                _fit_key(outcome.network, approach)
                if fit
                else _finalise_key(outcome.network, approach)
            )
            with finishing:
                if key not in finished:
                    try:
                        finished[key] = self._finalise_network(
                            outcome.network, fit=fit, margin=margin, hens=hens, **call
                        )
                    except (
                        MissingSynthesisDependencyError,
                        MissingSynthesisSolverError,
                    ):
                        raise
                    except (ValueError, RuntimeError) as exc:
                        failures.append(exc)
                        finished[key] = None
                done = finished[key]
            if done is None:
                return None
            view, fitted = done
            # The fit and rating are fixed-structure solves, run as network
            # evolution tasks; the network stays the design of the method
            # that made it, at the multiplier and approach share it was
            # designed with, which a later rating reads (_design_approach).
            designed = outcome.network
            recorded = designed.source_metadata or {}
            metadata = dict(view.selected_network.source_metadata or {})
            multiplier = (designed.summary_metrics or {}).get(
                "dt_cont_multiplier"
            ) or recorded.get("dt_cont_multiplier")
            # Both also go in the summary metrics, which a network's JSON
            # keeps; source_metadata is left out of it.
            metrics = dict(view.selected_network.summary_metrics or {})
            if multiplier is not None:
                metadata["dt_cont_multiplier"] = float(multiplier)
                metrics["dt_cont_multiplier"] = float(multiplier)
            else:
                metadata.pop("dt_cont_multiplier", None)
                metrics.pop("dt_cont_multiplier", None)
            if recorded.get("min_exchanger_approach_share") is not None:
                share = recorded["min_exchanger_approach_share"]
                metadata["min_exchanger_approach_share"] = share
                metrics["min_exchanger_approach_share"] = share
            else:
                # The fit records the share it held (1, at the design's
                # multiplier times its share); the design's own is read again.
                metadata.pop("min_exchanger_approach_share", None)
                metrics.pop("min_exchanger_approach_share", None)
            network = view.selected_network.model_copy(
                update={
                    "method": designed.method,
                    "source_metadata": metadata,
                    "summary_metrics": metrics,
                }
            )
            final = outcome.model_copy(
                update={
                    "network": network,
                    "objective_value": network.total_annual_cost,
                }
            )
            finalised[id(final)] = (final, view, fitted, source["current"])
            return final

        with running(record, finalise=finalise):
            if basis == "period":
                self._design_on_basis_period(period_id, source=source, **arguments)
            elif basis == "median":
                self._design_on_median_basis(
                    basis_clusters, hens, source=source, **arguments
                )
            else:
                synthesis = self._synthesise(
                    basis=basis, period_id=period_id, **arguments
                )
                source["current"]["synthesis"] = synthesis
            ranked = record.outcomes()
            if not ranked:
                raise WorkflowContractError(
                    "no synthesised heat exchanger network could be fitted to "
                    "every period and rated."
                ) from (failures[-1] if failures else None)
            if failures:
                count = len(failures)
                warnings.warn(
                    f"{count} synthesised network{'s' if count > 1 else ''} "
                    "could not be fitted to every period and rated, and "
                    f"{'were' if count > 1 else 'was'} dropped ({failures[0]}); "
                    "the selected network is the cheapest of the rest.",
                    UserWarning,
                    stacklevel=4,
                )
            _final, view, fitted, origin = finalised[id(ranked[0])]
            view.result.provenance = self._finalised_provenance(
                view, fitted, origin, margin=margin
            )
            # The search the call asked for, not the fit's or rating's.
            view.result.manifest = origin["synthesis"].result.manifest
            view.result.ranked_networks = ranked
            select_network(view.result)
            self._problem._results.design = view.result
        return view

    def _finalise_network(
        self, network, *, fit, margin, hens, options, solver, solve_tolerance
    ):
        """``network`` in its final form: fitted to every period, then rated.

        The one fit and rating path: every network a fitted or overdesigned
        design admits goes through it. The rating holds the approach the fit
        held: the design's, or the fallback's after a fit that warned.
        Returns the final view and the fit's view (``None`` without a fit).
        """
        view = fitted = None
        # Read before the fit: its result is labelled a duty optimisation.
        approach = self._design_approach(network, hens)
        if fit:
            view = fitted = self._fit_to_all_periods(
                network,
                options=options,
                solver=solver,
                solve_tolerance=solve_tolerance,
            )
            network = view.selected_network
            # A fit at a floor (the design's, or the fallback's when the
            # design approach could not be kept) sized the areas for it: the
            # rating holds the same floor.
            floor = (network.summary_metrics or {}).get("approach_temperature")
            if floor is not None:
                approach = {"min_approach_temperature": float(floor)}
        if margin is not None:
            view = self._overdesigned(
                network,
                margin,
                hens=hens,
                options=options,
                solver=solver,
                solve_tolerance=solve_tolerance,
                approach=approach,
            )
        return view, fitted

    def _finalised_provenance(self, view, fitted, origin, *, margin):
        """The final view's provenance: the synthesis settings it came from."""
        from ..targeting.provenance import canonical_json

        synthesis = origin["synthesis"].result.provenance
        if fitted is not None:
            fitted = fitted.result.provenance
            settings = (
                dict(fitted.effective_settings)
                | dict(synthesis.effective_settings)
                | origin["basis_settings"]
            )
            synthesis = fitted.model_copy(
                update={
                    "method_id": "design.heat_exchanger_network",
                    "period_ids": tuple(self._problem.period_ids),
                    "effective_settings_json": canonical_json(settings),
                }
            )
        if margin is None:
            return synthesis
        settings = dict(synthesis.effective_settings) | {
            "HENS_OVERDESIGN_PERCENTAGE": margin
        }
        return view.result.provenance.model_copy(
            update={
                "method_id": synthesis.method_id,
                "effective_settings_json": canonical_json(settings),
            }
        )

    def _synthesise(
        self,
        *,
        basis,
        period_id,
        width,
        depth,
        options,
        dt_cont_multipliers,
        derivative_thresholds,
        stages,
        pack_stages,
        solver,
        max_parallel,
        best_solutions,
        solve_tolerance,
        record=None,
    ) -> HeatExchangerNetworkDesignView:
        """Synthesise on this problem: one period, or over every period."""
        from ....analysis.heat_exchanger_networks.service import (
            heat_exchanger_network_open_hens_method_service,
        )

        if basis == "all" and not self._problem.period_results:
            self._problem.target.all_periods.all_heat_integration()
        runtime, configuration = self._arguments(
            options=options,
            period_id=period_id,
            width=width,
            depth=depth,
            dt_cont_multipliers=dt_cont_multipliers,
            derivative_thresholds=derivative_thresholds,
            stages=stages,
            pack_stages=pack_stages,
            solver=solver,
            max_parallel=max_parallel,
            best_solutions=best_solutions,
            solve_tolerance=solve_tolerance,
        )
        return self._run(
            heat_exchanger_network_open_hens_method_service,
            surface="heat_exchanger_network",
            runtime=runtime,
            configuration=configuration,
            workspace_variant=None,
            record=record,
        )

    def _overdesign_margin(self, overdesign_percentage, hens):
        from ....analysis.heat_exchanger_networks.overdesign import validate_margin

        if overdesign_percentage is None:
            overdesign_percentage = hens.overdesign_percentage
        return validate_margin(overdesign_percentage)

    def _apply_overdesign(
        self,
        network,
        margin,
        *,
        basis=None,
        hens=None,
        options=None,
        solver=None,
        solve_tolerance=None,
    ):
        """Rate ``network`` with its recovery areas enlarged by ``margin``.

        The rating solves run with the call's ``options``, ``solver`` and
        ``solve_tolerance``; ``hens`` (default: the stored configuration)
        gives the margin limit.
        """
        from ....analysis.heat_exchanger_networks.overdesign import validate_margin
        from ..targeting.provenance import canonical_json

        margin = validate_margin(margin)
        if hens is None:
            hens = self._effective_hens(options)
        view = self._overdesigned(
            network,
            margin,
            hens=hens,
            options=options,
            solver=solver,
            solve_tolerance=solve_tolerance,
        )
        settings = dict((basis or view).result.provenance.effective_settings) | {
            "HENS_OVERDESIGN_PERCENTAGE": margin
        }
        provenance = view.result.provenance.model_copy(
            update={
                "method_id": (basis or view).result.provenance.method_id,
                "effective_settings_json": canonical_json(settings),
            }
        )
        view.result.provenance = provenance
        self._problem._results.design = view.result
        return view

    def _overdesigned(
        self, network, margin, *, hens, options, solver, solve_tolerance, approach=None
    ):
        """The rating of ``network`` at ``margin``, its metrics on the network.

        ``approach`` is the design approach to rate at (``_design_approach``
        of the synthesised network); by default ``network``'s own.
        """
        from ....analysis.heat_exchanger_networks.overdesign import apply_overdesign

        view, metrics = apply_overdesign(
            network,
            margin,
            maximum=float(hens.overdesign_max),
            # At the approach the network was designed to, not the 1 K
            # rating default: evolution designs down to 0.1 K.
            rate=lambda installed: self._optimise_duties(
                installed,
                objective="rating",
                options=options,
                solver=solver,
                solve_tolerance=solve_tolerance,
                **(approach or self._design_approach(network, hens)),
            ),
        )
        view.selected_network.overdesign = metrics
        # Rating does not hold the levels: the rated network keeps the ones
        # its design held, to be checked against.
        return _with_released_levels(
            view,
            (network.source_metadata or {}).get("utility_level_targets"),
            held=False,
        )

    def _design_basis(self, design_basis: str | None, period_id: str | None, hens=None):
        """The basis a multiperiod design is synthesised from; None for one period.

        ``hens`` is the call's configuration (default: the stored one).
        """
        from ....domain.configuration_fields import HENS_DESIGN_BASIS_VALUES

        if design_basis is not None and design_basis not in HENS_DESIGN_BASIS_VALUES:
            raise ValueError(
                "design_basis must be one of "
                + ", ".join(repr(value) for value in sorted(HENS_DESIGN_BASIS_VALUES))
                + f"; got {design_basis!r}."
            )
        if design_basis == "all" and period_id is not None:
            raise ValueError(
                "design_basis='all' designs over every period; drop period_id, "
                "or pass design_basis='period' to design on that period."
            )
        if len(self._problem.period_ids) <= 1:
            return None
        if hens is None:
            hens = self._problem._require_prepared_root_zone().config.hens
        basis = design_basis or (
            "period" if period_id is not None else hens.design_basis
        )
        if basis == "period" and period_id is None:
            raise ValueError("design_basis='period' needs a period_id to design on.")
        return basis

    def design_basis(
        self, *, design_basis="median", basis_clusters=None
    ) -> HenDesignBasis:
        """Preview the median design basis without synthesising a network.

        Returns the clusters of operating periods (members, weights, weight
        shares and medoids) and the synthetic stream table of the heaviest
        cluster: each stream's period-weighted medians, and whether it runs
        in enough of the cluster's weight to be in.
        """
        from ....contracts.synthesis.basis import (
            HenBasisCluster,
            HenBasisStream,
            HenDesignBasis,
        )

        if design_basis != "median":
            raise ValueError(
                f"only the 'median' design basis has a preview; got {design_basis!r}."
            )
        basis, clusters = self._median_basis(basis_clusters)
        total = sum(cluster.weight for cluster in basis.clusters)
        return HenDesignBasis(
            design_basis="median",
            basis_clusters=clusters,
            clusters=tuple(
                HenBasisCluster(
                    period_ids=tuple(basis.period_ids[i] for i in cluster.members),
                    weights=cluster.weights,
                    weight_share=cluster.weight / total,
                    medoid=basis.period_ids[cluster.medoid],
                )
                for cluster in basis.clusters
            ),
            basis_cluster=basis.basis_cluster,
            streams=tuple(
                HenBasisStream(
                    name=stream.name,
                    zone=stream.zone,
                    included=stream.included,
                    active_share=stream.active_share,
                    quantities=stream.quantities,
                    units=stream.units,
                )
                for stream in basis.streams[basis.basis_cluster]
            ),
        )

    def _median_basis(self, basis_clusters, hens=None):
        import warnings

        from ....analysis.heat_exchanger_networks.basis.synthetic_case import (
            median_basis,
        )

        if hens is None:
            hens = self._problem._require_prepared_root_zone().config.hens
        clusters = int(
            hens.basis_clusters if basis_clusters is None else basis_clusters
        )
        basis = median_basis(
            self._with_prepared_heat_flows(self._problem.to_problem_json()),
            tuple(self._problem.period_ids),
            tuple(self._problem.master_zone.weights),
            clusters=clusters,
            active_share=float(hens.basis_active_share),
        )
        lone = [
            basis.period_ids[cluster.members[0]]
            for cluster in basis.clusters
            if len(cluster.members) == 1
        ]
        if clusters > 1 and lone:
            warnings.warn(
                "median design basis clusters with one period: "
                + ", ".join(lone)
                + "; their basis is that period alone.",
                RuntimeWarning,
                stacklevel=3,
            )
        # A stream that runs in the year but is not in a basis case the
        # design is made on is left out: the fit can only add a heater or
        # cooler at its end. The designed cases are the dominant cluster's,
        # or every cluster's with HENS_BASIS_CANDIDATES "all"; a stream's
        # share is of the year, each cluster's share by its weight.
        designed = (
            range(len(basis.clusters))
            if hens.basis_candidates == "all"
            else (basis.basis_cluster,)
        )
        year = sum(cluster.weight for cluster in basis.clusters) or 1.0
        runs: dict[tuple[str, str], float] = {}
        for cluster, rows in zip(basis.clusters, basis.streams):
            for row in rows:
                key = (row.zone, row.name)
                runs[key] = (
                    runs.get(key, 0.0) + row.active_share * cluster.weight / year
                )
        left_out = {
            key: runs[key]
            for k in designed
            for row in basis.streams[k]
            if not row.included and runs[(key := (row.zone, row.name))] > 0.0
        }
        if left_out:

            def percent(share: float) -> str:
                return f"{100.0 * share:.0f} %"

            warnings.warn(
                "the median design basis leaves out streams that run under "
                f"{percent(float(hens.basis_active_share))} of the year "
                "(HENS_BASIS_ACTIVE_SHARE): "
                + ", ".join(
                    f"{name} in {zone} (runs {percent(share)} of the year)"
                    for (zone, name), share in left_out.items()
                )
                + ". The design fits them with a heater or cooler at their "
                "end only; design_basis='all' designs them in.",
                UserWarning,
                stacklevel=3,
            )
        return basis, clusters

    def _with_prepared_heat_flows(self, source: dict) -> dict:
        """``source`` with each stream's heat flow given.

        A stream given by its heat capacity flowrate has no ``heat_flow`` in
        the source; the prepared stream's heat flow (per period) is used,
        matched in the stream's own zone by its full ``<zone path>.<name>``.
        """
        zone = self._problem.master_zone
        for record in source.get("streams", []):
            if record.get("heat_flow") is not None:
                continue
            owner = zone.get_subzone(record.get("zone"))
            if owner is None:
                continue
            key = f"{owner.address}.{record.get('name')}"
            matches = [
                stream
                for collection in (owner.hot_streams, owner.cold_streams)
                for k, stream in collection.items()
                if k == key
            ]
            if len(matches) != 1:
                continue
            value = matches[0].heat_flow
            record["heat_flow"] = {
                "values": [abs(float(v)) for v in value.period_values],
                "unit": str(value.unit),
            }
        return source

    def _design_on_median_basis(self, basis_clusters, hens, *, source, **arguments):
        """Synthesise on each candidate cluster's median case.

        Every case's fitted networks join one record, so the cheapest fitted
        network over all of them is selected.
        """
        basis, clusters = self._median_basis(basis_clusters, hens)
        candidates = (
            range(len(basis.clusters))
            if hens.basis_candidates == "all"
            else (basis.basis_cluster,)
        )
        for n in candidates:
            cluster = basis.clusters[n]
            case = type(self._problem)(
                basis.sources[n], project_name=self._problem.project_name
            )
            self._design_on_derived_basis(
                case,
                {
                    "HENS_DESIGN_BASIS": "median",
                    "HENS_BASIS_CLUSTERS": clusters,
                    "basis_period_ids": [basis.period_ids[i] for i in cluster.members],
                    "basis_medoid": basis.period_ids[cluster.medoid],
                },
                source=source,
                **arguments,
            )

    def _design_on_basis_period(self, period_id: str, *, source, **arguments):
        """Synthesise on ``period_id`` alone."""
        from ...case_derivation import single_period_case

        self._design_on_derived_basis(
            single_period_case(self._problem, period_id),
            {"HENS_DESIGN_BASIS": "period", "basis_period_id": str(period_id)},
            source=source,
            **arguments,
        )

    def _design_on_derived_basis(self, case, basis_settings, *, source, **arguments):
        """Synthesise on a derived single-period ``case``.

        Each network it admits is fitted to every period (and rated) on its
        way into the run's record; ``source`` tells the fit which case and
        settings the network came from, for the provenance.
        """
        origin = {"basis_settings": basis_settings}
        source["current"] = origin
        # The margin is applied once, to the fitted network, never to the
        # basis design.
        basis_options = dict(arguments["options"] or {}) | {
            "HENS_OVERDESIGN_PERCENTAGE": None
        }
        origin["synthesis"] = case.design.heat_exchanger_network(
            **(arguments | {"options": basis_options})
        )

    def _refuse_period_scope(self, period_id, tool: str) -> None:
        """Raise for a ``period_id`` on a multiperiod case: the standalone
        methods design over every period."""
        if period_id is None or len(self._problem.period_ids) <= 1:
            return
        raise ValueError(
            f"{tool} designs over every period; to design on period "
            f"{period_id!r}, use heat_exchanger_network(design_basis='period', "
            f"period_id={period_id!r}), or {tool} on "
            f"single_period_case(problem, {period_id!r})."
        )

    def pinch_design(
        self, *, options=None, period_id=None, **kwargs
    ) -> HeatExchangerNetworkDesignView:
        """Run the pinch design method only.

        The heuristic (Linnhoff rules) method makes up to
        ``HENS_HEURISTIC_PDM_NETWORKS`` networks per dt_cont multiplier. The
        MILP method adds its networks from search depth 2 or with
        ``HENS_PDM_MILP``, and runs in the heuristic's place at any multiplier
        where the heuristic realises no network.
        """
        from ....analysis.heat_exchanger_networks.service import (
            heat_exchanger_network_pinch_design_method_service,
        )

        runtime, configuration = self._arguments(
            options=options, period_id=period_id, **kwargs
        )
        # The call's period, as an argument or in its options.
        self._refuse_period_scope(runtime.get("period_id"), "pinch_design")
        return self._run(
            heat_exchanger_network_pinch_design_method_service,
            surface="pinch_design",
            runtime=runtime,
            configuration=configuration,
            workspace_variant=None,
        )

    def thermal_derivative(
        self,
        initial_networks=None,
        *,
        options=None,
        period_id=None,
        **kwargs,
    ) -> HeatExchangerNetworkDesignView:
        """Run seeded thermal derivative synthesis only.

        The step minimises hot utility (the utilities' cost where a side has
        a choice of utility), not total annual cost, so its seeds are ranked
        alongside its networks and it returns none dearer than they are.
        Follow it with ``network_evolution``, which searches for cheaper
        networks by total annual cost, as the full workflow does.
        """
        from ....analysis.heat_exchanger_networks.service import (
            heat_exchanger_network_thermal_derivative_method_service,
        )

        runtime, configuration = self._arguments(
            options=options, period_id=period_id, **kwargs
        )
        # The call's period, as an argument or in its options.
        self._refuse_period_scope(runtime.get("period_id"), "thermal_derivative")
        return self._run(
            heat_exchanger_network_thermal_derivative_method_service,
            surface="thermal_derivative",
            runtime=runtime,
            configuration=configuration,
            initial_networks=initial_networks,
            workspace_variant=None,
        )

    def network_evolution(
        self,
        initial_networks=None,
        *,
        options=None,
        period_id=None,
        **kwargs,
    ) -> HeatExchangerNetworkDesignView:
        """Run seeded network evolution synthesis only."""
        from ....analysis.heat_exchanger_networks.service import (
            heat_exchanger_network_evolution_method_service,
        )

        runtime, configuration = self._arguments(
            options=options, period_id=period_id, **kwargs
        )
        # The call's period, as an argument or in its options.
        self._refuse_period_scope(runtime.get("period_id"), "network_evolution")
        # A site seed records its processes (``site_processes``) and is
        # evolved within each; a site network does not, and is pooled. One
        # network, or the JSON of one, is a seed as a sequence's item is.
        from ....domain.heat_exchanger_network import HeatExchangerNetwork

        if isinstance(initial_networks, HeatExchangerNetwork | Mapping):
            seeds = (initial_networks,)
        else:
            seeds = tuple(initial_networks or ())

        def metadata(seed) -> Mapping:
            found = (
                seed.get("source_metadata")
                if isinstance(seed, Mapping)
                else getattr(seed, "source_metadata", None)
            )
            return found or {}

        pooled = not seeds or any(
            not metadata(seed).get("site_processes") for seed in seeds
        )
        if pooled and len(self._process_zones()) > 1:
            warnings.warn(
                "network_evolution() pools the streams of every process zone, "
                "so it allows any inter-process match with no piping cost and "
                "does not hold each process's utility levels, even when it is "
                "given a site network. Use "
                "design.total_site_heat_exchanger_network() to design the site.",
                UserWarning,
                stacklevel=2,
            )
        return self._run(
            heat_exchanger_network_evolution_method_service,
            surface="network_evolution",
            runtime=runtime,
            configuration=configuration,
            initial_networks=initial_networks,
            workspace_variant=None,
        )

    _STRUCTURE_KEYS = frozenset(
        {"recovery", "heaters", "coolers", "hot_utility", "cold_utility", "stage_count"}
    )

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

    def retrofit(
        self,
        existing: "HeatExchangerNetwork | Mapping[str, Any]",
        *,
        max_modifications: int = 3,
        beam_width: int = 3,
        new_match_candidates: int = 4,
        area_tolerance: float = 0.02,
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
        derivative or evolution network (1 for a network that records
        none).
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
        electricity. Requires the optional synthesis
        dependencies and the ``HENS_SOLVER_EVM`` solver (Ipopt by default).
        """

        from functools import partial

        from ....analysis.heat_exchanger_networks.heat_pump_cost import (
            network_with_heat_pumps,
        )
        from ....analysis.heat_exchanger_networks.retrofit.search import (
            RetrofitSettings,
            run_retrofit_search,
        )
        from ...heat_pump_design import heat_pump_network_case
        from ...heat_pump_retrofit import retrofit_with_heat_pump
        from ..targeting.execution import walk_zone_tree
        from ..targeting.state import commit_problem, snapshot_problem

        if zone is not None:
            target = self._problem._resolve_target_zone(zone)
            if target.address != self._problem._require_prepared_root_zone().address:
                from ...case_derivation import _zone_case

                # One process of a site: its own network on its own case.
                return _zone_case(self._problem, target).design.retrofit(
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
                    options=options,
                    solver=solver,
                    solve_tolerance=solve_tolerance,
                )
        existing = self._network_argument(existing)
        _refuse_site_network(existing, "retrofit")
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
        recorded = float(design.get("dt_cont_multiplier", 1.0))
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
        stored_configs = {zone.address: zone.config for zone in walk_zone_tree(root)}
        with temporary_zone_configuration(root, configuration):
            if isolated.master_zone.config.hens.forbidden_matches:
                warnings.warn(
                    "HENS_FORBIDDEN_MATCHES is not applied by retrofit: a new "
                    "match or a heat pump step may pair streams it names. "
                    "Check the designs returned against it.",
                    UserWarning,
                    stacklevel=2,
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
                    # full search found the same machine ten times slower.
                    limits=(
                        {"maximum_evaluations": 2000}
                        if heat_pump_search is None
                        else heat_pump_search
                    ),
                    sizes=tuple(float(size) for size in heat_pump_sizes),
                    # A name no machine of the existing network holds.
                    machine=_free_machine_name(existing),
                )
            result = search(
                isolated,
                existing,
                RetrofitSettings(
                    max_modifications=max_modifications,
                    beam_width=beam_width,
                    new_match_candidates=new_match_candidates,
                    area_tolerance=area_tolerance,
                    max_added_area_fraction=max_added_area_fraction,
                    approach=design.get("min_approach_temperature"),
                    dt_cont_multiplier=recorded,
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
                    utility_switch_cost=(
                        None
                        if utility_switch_cost is None
                        else float(utility_switch_cost)
                    ),
                ),
            )
        for zone in walk_zone_tree(isolated._master_zone):
            zone.config = stored_configs[zone.address]
        commit_problem(problem, isolated)
        if not existing.heat_pumps:
            return result
        # Every design serves the existing network's heat pump: its network
        # keeps the machine, and its streams with it, ahead of any machine
        # the retrofit's own heat pump step recorded. Its utility cost
        # includes the machine's electricity, as a heat pump step's does.
        electricity = sum(machine.electricity_cost for machine in existing.heat_pumps)
        return result.model_copy(
            update={
                "frontier": tuple(
                    design.model_copy(
                        update={
                            "utility_cost": design.utility_cost + electricity,
                            "network": network_with_heat_pumps(
                                design.network, existing.heat_pumps
                            ).model_copy(
                                update={
                                    "heat_pumps": existing.heat_pumps
                                    + design.network.heat_pumps
                                }
                            ),
                        }
                    )
                    for design in result.frontier
                )
            }
        )

    def retrofit_heat_pumps(
        self,
        existing: "HeatExchangerNetwork | Mapping[str, Any]",
        *,
        cycle: str = "carnot",
        topology: str | None = None,
        maximum_iterations: int | None = None,
        maximum_evaluations: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> "RetrofitHeatPumpTargets":
        """The ideal and the as-piped heat pump target of ``existing``.

        ``existing`` is a network, its JSON or, as for ``retrofit``, a mapping
        of its
        recovery matches, heaters and coolers with their installed areas. One
        that has not been solved is rated first as ``retrofit`` rates its
        existing network by default, each exchanger held to its two streams'
        temperature contributions.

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
        their solved temperatures and duties (first period), so it needs no
        process-side repiping.

        Returns a ``RetrofitHeatPumpTargets``: each target's heat, work,
        levels and operating cost before and after, each side priced at the
        utilities the network's heaters (or coolers) use, weighted by their
        first-period duties, and at ``COSTING_HPR_ELE_PRICE``; the HPR search
        sizes each heat pump at those same prices, in place of
        ``COSTING_HPR_PRICE_RATIO_*``; and the gap between
        them split into the network's (``network_gap``) and the heat
        pump's (``heat_pump_gap``). The problem's cached design is not
        changed.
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
        from ..targeting.execution import walk_zone_tree
        from ..targeting.state import commit_problem, snapshot_problem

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
        stored_configs = {zone.address: zone.config for zone in walk_zone_tree(root)}
        # The first period's direct target, whose period the as-piped
        # profiles and prices take, not whichever period was targeted last.
        first_period = min(isolated.period_ids.items(), key=lambda item: item[1])[0]
        with temporary_zone_configuration(root, configuration):
            ensure_target_results(isolated, {"period_id": first_period}, first_period)
            result = retrofit_heat_pumps(isolated, existing, args=args)
        for zone in walk_zone_tree(isolated._master_zone):
            zone.config = stored_configs[zone.address]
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

    def optimise_duties(
        self,
        network: "HeatExchangerNetwork | Mapping[str, Any]",
        *,
        objective: str = "utility",
        min_approach_temperature: float | None = None,
        exchanger_approach_temperatures: Mapping[str, float] | None = None,
        max_hot_utility: float | None = None,
        max_cold_utility: float | None = None,
        options: Mapping[str, Any] | None = None,
        period_id: str | None = None,
        solver=None,
        solve_tolerance=None,
        area_tolerance: float | None = None,
    ) -> HeatExchangerNetworkDesignView:
        """Optimise exchanger duties on a fixed, user-defined network structure.

        ``network`` lists every exchanger: recovery matches with a stage, plus
        heaters and coolers. Pass a ``HeatExchangerNetwork`` (for example a
        previous design's ``selected_network``), its JSON (a mapping with
        ``exchangers``, as a design command returns it) or a mapping::

            {
                "recovery": [("H1", "C1", 1), ("H2", "C1", 1), ("H1", "C2", 2)],
                "heaters": ["C1", ("C2", "LP steam", 2)],
                "coolers": ["H1", ("H2", "Cooling water"), ("H2", "Chilled water")],
            }

        Recovery entries are ``(hot_stream, cold_stream, stage)`` with
        one-based stages. A heater (cold stream) or cooler (hot stream) entry is
        a stream name, ``(stream, utility)`` or ``(stream, utility, stage)``. A
        stream may have several utility exchangers, one per utility and
        position. Without a stage the exchanger sits at the stream end; with a
        stage it sits just after the stream leaves that stage (a heater with
        stage 2 heats the cold stream between stages 2 and 1). Exchangers at
        the same position run in series, heaters from the coldest utility up,
        coolers from the warmest down. Bare stream names use ``hot_utility`` /
        ``cold_utility`` keys, defaulting to the problem's only hot and cold
        utility; ``stage_count`` is optional.

        Duties and stream split fractions are optimised for one of four
        objectives; matches stay fixed:

        * ``"utility"``: minimise total utility use. Each exchanger keeps at
          least ``min_approach_temperature`` (or its entry in
          ``exchanger_approach_temperatures``; stream temperature
          contributions apply when neither is given) at both ends.
        * ``"area"``: minimise total heat-transfer area with utility capped by
          ``max_hot_utility`` and/or ``max_cold_utility`` (kW, every period).
          Each exchanger has one area shared by all operating periods: the
          largest area any period needs. Periods needing less run with a
          bypass, so every period's duties are achievable with that area.
        * ``"cost"``: minimise total annual cost: exchanger capital on the
          common areas (``COSTING_HX_*`` settings) plus utility cost. Only a
          positive approach is required at both ends of each exchanger,
          ``min_approach_temperature`` defaulting to the 0.1 K guard.
        * ``"rating"``: minimise utility cost with every exchanger's area,
          recovery exchangers, heaters and coolers alike, fixed at the
          network's ``area`` (each needs one). Every period's duty must fit
          that area, widened by ``area_tolerance`` (a share, default 0); a
          period needing less runs with a bypass. A network that records no
          design rule (one written by hand) is held to the 0.1 K guard, so
          its areas decide. Otherwise ``min_approach_temperature`` defaults
          to the approach the network was designed to, exchanger by
          exchanger: the sum of its two
          streams' temperature contributions, scaled by the network's
          dt_cont multiplier and, for a thermal derivative or evolution
          network, by the ``HENS_MIN_EXCHANGER_APPROACH_SHARE`` it was
          designed with (the configured one when it records none), and at
          least 0.1 K.

        An exchanger left at zero duty in every period is removed, with its
        approach constraint, and the problem is solved again until every
        remaining exchanger carries duty. The result names removed exchangers
        in ``selected_network.summary_metrics["removed_exchangers"]``.

        A heat pump network (one a design with ``heat_pump=`` or a retrofit
        with ``heat_pump_cycle`` returned, or its JSON) is solved on the
        case it was designed on, built again from this problem and the
        streams its machine carries; the networks returned keep the machine
        and its annual cost, and this problem's stored design is unchanged.

        On a multiperiod case the duties are optimised over every period;
        ``period_id`` (as an argument or in ``options``) raises
        ``ValueError``, as for the synthesis calls.

        Requires the optional synthesis dependencies (Pyomo and the configured
        ``HENS_SOLVER_EVM`` solver).
        """
        from ...heat_pump_design import heat_pump_network_case, with_heat_pumps

        self._refuse_period_scope(
            period_id if period_id is not None else (options or {}).get("period_id"),
            "optimise_duties",
        )
        network = self._network_argument(network)
        case = heat_pump_network_case(self._problem, network)
        if case is not None:
            # A heat pump network: the case it was designed on holds its
            # machine's streams.
            return case.design.optimise_duties(
                network,
                objective=objective,
                min_approach_temperature=min_approach_temperature,
                exchanger_approach_temperatures=exchanger_approach_temperatures,
                max_hot_utility=max_hot_utility,
                max_cold_utility=max_cold_utility,
                options=options,
                period_id=period_id,
                solver=solver,
                solve_tolerance=solve_tolerance,
                area_tolerance=area_tolerance,
            )
        # Rating holds the approach the network was designed to, as
        # overdesign does: evolution designs down to 0.1 K.
        design = (
            self._design_approach(network, self._effective_hens(options))
            if objective == "rating" and min_approach_temperature is None
            else {"min_approach_temperature": min_approach_temperature}
        )
        if (
            objective == "rating"
            and area_tolerance is None
            and _records_no_rule(network)
        ):
            # A hand-written network's areas come from elsewhere, rounded, as
            # a retrofit's existing units' do: it is rated as a retrofit
            # rates its base case.
            area_tolerance = _HAND_WRITTEN_AREA_TOLERANCE
        view = self._optimise_duties(
            network,
            objective=objective,
            **design,
            exchanger_approach_temperatures=exchanger_approach_temperatures,
            max_hot_utility=max_hot_utility,
            max_cold_utility=max_cold_utility,
            options=options,
            period_id=period_id,
            solver=solver,
            solve_tolerance=solve_tolerance,
            area_tolerance=area_tolerance,
        )
        # The solve returns networks of exchangers alone: a heat pump
        # network's keep its machines and their annual cost.
        return with_heat_pumps(view, network.heat_pumps) if network.heat_pumps else view

    def _optimise_duties(
        self,
        network: "HeatExchangerNetwork",
        *,
        objective: str,
        min_approach_temperature: float | None = None,
        exchanger_approach_temperatures: Mapping[str, float] | None = None,
        max_hot_utility: float | None = None,
        max_cold_utility: float | None = None,
        options: Mapping[str, Any] | None = None,
        period_id: str | None = None,
        solver=None,
        solve_tolerance=None,
        problem_approach: bool = False,
        level_targets: Mapping[str, Sequence[float]] | None = None,
        dt_cont_multiplier: float | None = None,
        area_tolerance: float | None = None,
    ) -> HeatExchangerNetworkDesignView:
        """``optimise_duties`` on a network; ``problem_approach`` keeps the
        ``"cost"`` objective at the case's minimum approach, not 1 K, and
        ``level_targets`` (utility name to per-period duty) holds each
        utility's exchangers at its level."""
        from ....analysis.heat_exchanger_networks.duty_optimisation import (
            heat_exchanger_network_duty_optimisation_service,
        )

        _refuse_site_network(network, "optimise_duties")
        runtime, configuration = self._arguments(
            options=options,
            period_id=period_id,
            solve_tolerance=solve_tolerance,
        )
        if solver is not None:
            configuration["HENS_SOLVER_EVM"] = solver
        return self._run(
            heat_exchanger_network_duty_optimisation_service,
            surface="optimise_duties",
            runtime=runtime,
            configuration=configuration,
            network=network,
            objective=objective,
            min_approach_temperature=min_approach_temperature,
            exchanger_approach_temperatures=exchanger_approach_temperatures,
            max_hot_utility=max_hot_utility,
            max_cold_utility=max_cold_utility,
            workspace_variant=None,
            problem_approach=problem_approach,
            level_targets=level_targets,
            dt_cont_multiplier=dt_cont_multiplier,
            area_tolerance=area_tolerance,
        )

    def _fit_to_all_periods(
        self,
        network: "HeatExchangerNetwork",
        *,
        options=None,
        solver=None,
        solve_tolerance=None,
    ):
        """Fit a network designed on one basis to every operating period.

        Every exchanger keeps the approach the network was designed to
        (``_design_approach``): a pinch design network its streams'
        temperature contributions at its own dt_cont multiplier, an evolved
        network the evolution floor (0.1 K by default). Each stream without
        a utility at its end every period can use gets the cheapest one that
        can serve it there at that approach; the fixed-structure cost fit,
        with the call's ``options``, ``solver`` and ``solve_tolerance``, then
        gives every exchanger one area over all periods, with bypass where a
        period needs less, and removes the exchangers no period uses. A
        network that holds its utility levels is first fitted holding them;
        when that fails, a ``UserWarning`` says so and the levels are
        released. When the fit cannot keep the approach, a ``UserWarning``
        says so and the fit is repeated at the 0.1 K guard
        (``DEFAULT_FEASIBILITY_APPROACH``).
        """
        from ....analysis.heat_exchanger_networks.duty_optimisation import (
            DEFAULT_FEASIBILITY_APPROACH,
        )
        from ....analysis.heat_exchanger_networks.period_fit import (
            with_stream_end_utilities,
        )
        from ....analysis.heat_exchanger_networks.solver.dependencies import (
            MissingSynthesisDependencyError,
            MissingSynthesisSolverError,
        )

        arguments = {
            "objective": "cost",
            "options": options,
            "solver": solver,
            "solve_tolerance": solve_tolerance,
        }
        design = self._design_approach(network, self._effective_hens(options))
        # The padding keeps the approach the fit solves at: the network's
        # own floor, or each pair's contributions at its multiplier.
        approach = {
            "approach": design.get("min_approach_temperature"),
            "dt_cont_multiplier": float(design.get("dt_cont_multiplier", 1.0)),
        }
        levels = self._period_level_targets(network)
        held = frozenset(name for name, duties in (levels or {}).items() if any(duties))
        attempts = [
            *(
                [(approach, held, design | {"level_targets": levels}, "hold")]
                if levels
                else []
            ),
            (approach, frozenset(), design, "approach"),
        ]
        for pad, placed, extra, kept in attempts:
            try:
                start = with_stream_end_utilities(
                    self._problem, network, **pad, levels=placed
                )
                view = self._optimise_duties(start, **extra, **arguments)
            except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
                raise
            except (ValueError, RuntimeError) as exc:
                released = (
                    "hold the design's utility levels in every period"
                    if kept == "hold"
                    else "keep the approach the network was designed to"
                )
                fallback = (
                    "the levels are released"
                    if kept == "hold"
                    else f"it is fitted at {DEFAULT_FEASIBILITY_APPROACH:g} K instead"
                )
                warnings.warn(
                    f"the fit to every period cannot {released} ({exc}); {fallback}.",
                    UserWarning,
                    stacklevel=3,
                )
                continue
            return _with_released_levels(view, levels, held=kept == "hold")
        padded = with_stream_end_utilities(
            self._problem, network, approach=DEFAULT_FEASIBILITY_APPROACH
        )
        return _with_released_levels(
            self._optimise_duties(padded, **arguments), levels, held=False
        )

    def _period_level_targets(self, network) -> dict[str, list[float]] | None:
        """Each utility level's targeted duty in every period of the case.

        Only for a network that holds its levels (``utility_level_targets``):
        the network's own when they cover every period, else the case
        targeted at the network's dt_cont multiplier, as the pinch design
        targets the levels it holds.
        """
        from ....analysis.heat_exchanger_networks.site.levels import (
            COLD_PREFIX,
            HOT_PREFIX,
        )
        from ....analysis.heat_exchanger_networks.solver import (
            pinch_design_decomposition as decomposition,
        )
        from ....analysis.heat_exchanger_networks.solver.arrays import (
            nominal_approach_temperature,
        )

        held = (network.source_metadata or {}).get("utility_level_targets")
        if not held:
            return None
        periods = len(self._problem.period_ids)
        if all(len(duties) == periods for duties in held.values()):
            return {name: list(duties) for name, duties in held.items()}
        multiplier = (network.summary_metrics or {}).get("dt_cont_multiplier", 1.0)
        root = self._problem._require_prepared_root_zone()
        hot = tuple(HOT_PREFIX + utility.name for utility in root.hot_utilities)
        cold = tuple(COLD_PREFIX + utility.name for utility in root.cold_utilities)
        targets = decomposition._calculate_openpinch_targets(
            self._problem,
            dTmin=nominal_approach_temperature(root.config, float(multiplier)),
            hot_utilities=hot,
            cold_utilities=cold,
        )
        levels: dict[str, list[float]] = {}
        for names, field_name in (
            (hot, "hot_utility_level_targets"),
            (cold, "cold_utility_level_targets"),
        ):
            for u, name in enumerate(names):
                levels[name] = [
                    float(getattr(target, field_name)[u]) for target in targets
                ]
        return levels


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
            "utility balance. Use each process's own network."
        )


class _DesignAccessorDescriptor:
    """Non-data descriptor exposing design workflows on problem instances."""

    @overload
    def __get__(
        self, obj: None, owner: type | None = None
    ) -> _DesignAccessorDescriptor: ...
    @overload
    def __get__(
        self, obj: PinchProblem, owner: type | None = None
    ) -> DesignAccessor: ...
    def __get__(
        self, obj: PinchProblem | None, owner: type | None = None
    ) -> DesignAccessor | _DesignAccessorDescriptor:
        if obj is None:
            return self
        return DesignAccessor(obj)


__all__ = ["HeatExchangerNetworkDesignView"]


# The area tolerance a rating gives a network that records no design rule,
# the retrofit's default for its existing units.
_HAND_WRITTEN_AREA_TOLERANCE = 0.02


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
