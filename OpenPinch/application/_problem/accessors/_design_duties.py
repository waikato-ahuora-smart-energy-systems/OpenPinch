"""Duty optimisation of a fixed network. The DesignAccessor methods that
optimise or rate a given network's duties, and fit a designed network to
every period.
"""

from __future__ import annotations

import warnings
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from ..arguments import (
    split_runtime_and_configuration_options,
    temporary_zone_configuration,
)
from ..output.design_view import HeatExchangerNetworkDesignView
from ._design_common import (
    _default_area_tolerance,
    _held_to_the_guard,
    _refuse_site_network,
    _warn_of_forbidden_units,
    _warn_of_pooling,
    _with_released_levels,
    warned_of_default_utilities,
)

if TYPE_CHECKING:
    from ....domain.heat_exchanger_network import HeatExchangerNetwork


def _with_guard_marked(view):
    """``view`` with every network it holds marking the approach it records
    as a hand-written network's guard (``approach_is_guard``), for a rating
    held to that guard: a later retrofit of it holds its units to the guard
    and keeps the guard off a heat pump step."""

    from ....analysis.heat_exchanger_networks.results.selection import (
        ranked_networks,
        select_network,
    )

    def marked(network):
        return network.model_copy(
            update={
                "summary_metrics": dict(network.summary_metrics or {})
                | {"approach_is_guard": True}
            }
        )

    result = view.result
    ranked = ranked_networks(result)
    if not ranked:
        result.network = marked(result.network)
        return view
    result.ranked_networks = tuple(
        outcome.model_copy(update={"network": marked(outcome.network)})
        for outcome in ranked
    )
    select_network(result)
    return view


@dataclass(frozen=True)
class UnfittedNetwork:
    """A network whose fit to every period could not keep its design
    approach: the network synthesis returned, the network the fit started
    from (padded with stream-end utilities, with the network's method,
    source metadata and summary metrics, which its design approach is read
    from) and that approach as duty optimisation arguments."""

    network: "HeatExchangerNetwork"
    start: "HeatExchangerNetwork"
    approach: dict[str, Any]


class _DutyDesign:
    """DesignAccessor's duty optimisation and period-fit methods."""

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
        streams its machine carries; the networks returned keep the machine,
        its work and capital priced at this call's settings, not at those it
        was designed at, and this problem's stored design is unchanged.

        On a multiperiod case the duties are optimised over every period;
        ``period_id`` (as an argument or in ``options``) raises
        ``ValueError``, as for the synthesis calls.

        Requires the optional synthesis dependencies (Pyomo and the configured
        ``HENS_SOLVER_EVM`` solver).
        """
        from ....analysis.heat_exchanger_networks.costing import priced_heat_pumps
        from ....analysis.targeting.utilities import ambient_rates
        from ...workflows.heat_pump_design import (
            heat_pump_network_case,
            with_heat_pumps,
        )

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
        _warn_of_pooling(self._problem, "optimise_duties")
        _warn_of_forbidden_units(
            self._problem,
            network,
            self._effective_hens(options).forbidden_matches,
            "optimise_duties",
        )
        # Rating holds the approach the network was designed to, as
        # overdesign does: evolution designs down to 0.1 K.
        design = (
            self._design_approach(network, self._effective_hens(options))
            if objective == "rating" and min_approach_temperature is None
            else {"min_approach_temperature": min_approach_temperature}
        )
        if objective == "rating" and area_tolerance is None:
            # A hand-written network's areas come from elsewhere, rounded, as
            # a retrofit's existing units' do: it is rated as a retrofit
            # rates its base case, and a retrofit's network at the widening
            # it records.
            area_tolerance = _default_area_tolerance(network)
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
        if (
            objective == "rating"
            and min_approach_temperature is None
            and _held_to_the_guard(network)
        ):
            # Rated at the guard alone: the approach it records says so.
            view = _with_guard_marked(view)
        warned_of_default_utilities(view)
        if not network.heat_pumps:
            return view
        # The solve returns networks of exchangers alone: a heat pump
        # network's keep its machines, at the annual cost they have at the
        # call's settings, as its exchangers and utilities have.
        _runtime, configuration = split_runtime_and_configuration_options(options)
        root = self._problem._require_prepared_root_zone()
        with temporary_zone_configuration(root, configuration):
            costing = copy(root.config.costing)
            machines = priced_heat_pumps(
                network.heat_pumps,
                costing,
                dict(zip(self._problem.period_ids, root.weights, strict=True)),
                ambient_rates(root.cold_utilities, root.config, len(root.weights)),
            )
            return with_heat_pumps(
                view, machines, costing=costing, problem=self._problem
            )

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
        released. When the fit cannot keep the approach it raises (no
        fallback to a smaller approach, W12 row 12.0b), recording the
        network first on a problem that collects ``_period_fit_failures``.
        """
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
        levels = self._period_level_targets(network, options)
        if levels:
            held = frozenset(name for name, duties in levels.items() if any(duties))
            try:
                start = self._at_options(
                    options, with_stream_end_utilities, network, **approach, levels=held
                )
                view = self._optimise_duties(
                    start, **design, level_targets=levels, **arguments
                )
            except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
                raise
            except (ValueError, RuntimeError) as exc:
                warnings.warn(
                    "the fit to every period cannot hold the design's utility "
                    f"levels in every period ({exc}); the levels are released.",
                    UserWarning,
                    stacklevel=3,
                )
            else:
                return _with_released_levels(view, levels, held=True)
        # No fallback to a smaller approach (W12 row 12.0b): a network that
        # cannot keep its design approach in every period raises, and the
        # design leaves it out. A heat pump design case collects it, for the
        # free heat pump to move its machine until it fits (row 12.0).
        start = self._at_options(
            options, with_stream_end_utilities, network, **approach
        )
        try:
            view = self._fit_with_given_utilities_first(
                start, approach, **design, **arguments
            )
        except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
            raise
        except (ValueError, RuntimeError):
            failures = getattr(self._problem, "_period_fit_failures", None)
            if failures is not None:
                failures.append(
                    UnfittedNetwork(
                        network=network,
                        start=start.model_copy(
                            update={
                                "method": network.method,
                                "source_metadata": network.source_metadata,
                                "summary_metrics": network.summary_metrics,
                            }
                        ),
                        approach=design,
                    )
                )
            raise
        # A network that was not held to its targets keeps its record of them.
        recorded = (network.source_metadata or {}).get("utility_level_targets")
        return _with_released_levels(view, levels or recorded, held=False)

    def _at_options(self, options, step, network, **arguments):
        """``step`` of the fit on ``network``, which reads the problem's
        utilities and their prices, at the call's ``options``."""
        _runtime, configuration = split_runtime_and_configuration_options(options)
        root = self._problem._require_prepared_root_zone()
        with temporary_zone_configuration(root, configuration):
            return step(self._problem, network, **arguments)

    def _fit_with_given_utilities_first(self, start, approach, **arguments):
        """The fit of ``start`` to every period. Where that fails or takes
        more from a default utility than the given ones leave it, the fit of
        ``start`` with a given utility on each stream that has none.

        A given utility that stops short of a stream's end stands before its
        last match (``with_given_utilities_beside_defaults``).
        """
        from ....analysis.heat_exchanger_networks.period_fit import (
            exceeds_default_limits,
            with_given_utilities_beside_defaults,
        )
        from ....analysis.heat_exchanger_networks.solver.dependencies import (
            MissingSynthesisDependencyError,
            MissingSynthesisSolverError,
        )

        options = arguments["options"]
        view = failure = None
        try:
            view = self._optimise_duties(start, **arguments)
        except (MissingSynthesisDependencyError, MissingSynthesisSolverError):
            raise
        except (ValueError, RuntimeError) as exc:
            failure = exc
        if failure is None and not self._at_options(
            options, exceeds_default_limits, view.selected_network, **approach
        ):
            return view
        beside = self._at_options(
            options, with_given_utilities_beside_defaults, start, **approach
        )
        if beside is not None:
            try:
                return self._optimise_duties(beside, **arguments)
            except (ValueError, RuntimeError):
                # The utility holds the match after it below its own reach in
                # every period, which not every network can keep.
                if failure is not None:
                    raise
        if failure is not None:
            raise failure
        return view

    def _period_level_targets(
        self, network, options=None
    ) -> dict[str, list[float]] | None:
        """Each utility level's targeted duty in every period of the case.

        Only for a network that holds its levels: one that meets the
        ``utility_level_targets`` it records (``holds_utility_levels``). An
        evolved network records its seed's, which evolution need not meet
        unless ``HENS_EVOLUTION_LEVEL_HOLDS`` is ``"fixed"``.
        They are the network's own when they cover every period, else the
        case targeted at the network's dt_cont multiplier with the design
        call's ``options``, as the pinch design targets the levels it holds.
        """
        from ....analysis.heat_exchanger_networks.reporting.ranking import (
            holds_utility_levels,
        )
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
        if (
            not holds_utility_levels(network)
            and self._effective_hens(options).evolution_level_holds != "fixed"
        ):
            return None
        periods = len(self._problem.period_ids)
        if all(len(duties) == periods for duties in held.values()):
            return {name: list(duties) for name, duties in held.items()}
        multiplier = (network.summary_metrics or {}).get("dt_cont_multiplier", 1.0)
        root = self._problem._require_prepared_root_zone()
        _runtime, configuration = split_runtime_and_configuration_options(options)
        with temporary_zone_configuration(root, configuration):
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
