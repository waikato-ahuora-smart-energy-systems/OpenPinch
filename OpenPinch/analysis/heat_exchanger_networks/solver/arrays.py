"""Private adapter from prepared :class:`PinchProblem` state to solver arrays."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np

from ....domain.configuration import tol
from ....domain.enums import StreamType
from ....domain.stream import Stream
from ....domain.stream_value_state import resolve_period_weights
from ....domain.value import Value
from ....domain.zone import Zone
from ...economics import compute_capital_recovery_factor
from ...targeting.utilities import (
    _UNMET_DEMAND_ABS_TOL,
    CHILLER,
    _outside_air_duty,
    accounted_emission_factor,
    ambient_rates,
    is_default_utility,
)
from ..indexing import ordered_mapping_keys
from ..prepared_problem import PreparedProblem

_PreparedItem = tuple[str, Stream, Any | None]
SEGMENT_PROFILE_VERSION = 2
# No match is held to a smaller approach than this, K. It is a floor on the
# pair, not on a stream, and the dt_cont multiplier does not scale it.
MINIMUM_PAIR_APPROACH = 0.1


def sides_with_a_stream_out_of_reach(arrays: PreparedSolverArrays) -> frozenset[str]:
    """The sides of the pinch, ``above`` and ``below``, with a stream that no
    utility can finish in some period at the arrays' approach. Such a stream
    takes its utility before its last match, if at all."""

    values = arrays.arrays
    sides = set()
    for side, utility, stream, sign in (
        ("above", "hu", "c", 1.0),
        ("below", "cu", "h", -1.0),
    ):
        ends = values[f"T_{stream}_out_period"]
        runs = np.abs(ends - values[f"T_{stream}_in_period"]) > 0.0
        approach = sign * (
            values[f"T_{utility}_in_period"][:, :, None] - ends[:, None, :]
        )
        least = np.maximum(
            values[f"T_{utility}_cont_period"][:, :, None]
            + values[f"T_{stream}_cont_period"][:, None, :],
            MINIMUM_PAIR_APPROACH,
        )
        reached = np.any(approach >= least - tol, axis=1)
        if np.any(runs & ~reached):
            sides.add(side)
    return frozenset(sides)


def pair_minimum_approach(
    source_contribution: float,
    sink_contribution: float,
    *,
    share: float = 1.0,
) -> float:
    """Return the minimum approach temperature of one match, K.

    ``source_contribution`` and ``sink_contribution`` are the two sides'
    temperature contributions, already scaled by the task's dt_cont
    multiplier. Pinch design holds their sum (``share`` 1); the thermal
    derivative and evolution steps hold ``share`` of it. A pair whose value
    falls below ``MINIMUM_PAIR_APPROACH`` is held to that floor, so a stream
    with a zero contribution adds nothing to a partner that already supplies
    an approach.
    """

    held = (float(source_contribution) + float(sink_contribution)) * float(share)
    return max(held, MINIMUM_PAIR_APPROACH)


def nominal_approach_temperature(config: Any, dt_cont_multiplier: float) -> float:
    """Return the internal approach temperature of one synthesis multiplier, K.

    Synthesis is keyed on a dt_cont multiplier ``m``. Where the solver layer
    needs one scalar temperature (the model's ``dTmin`` for big-M bounds and
    the evolution approach floor, the pinch decomposition and
    :func:`problem_to_solver_arrays`), it uses ``2 * THERMAL_DT_CONT * m``;
    :func:`problem_to_solver_arrays` recovers ``m`` from it. The value is
    internal and never reported in synthesis results.
    """
    multiplier = float(dt_cont_multiplier)
    if not np.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError("dt_cont_multiplier must be finite and positive.")
    reference = float(config.thermal.dt_cont)
    if not np.isfinite(reference) or reference <= tol:
        raise ValueError(
            "HEN synthesis scales THERMAL_DT_CONT by its dt_cont multipliers, "
            "so THERMAL_DT_CONT must be positive."
        )
    return 2.0 * reference * multiplier


def annual_cost_scales(costing: Any) -> tuple[float, float]:
    """Return the factors that put HEN costs on a $/y basis.

    The first turns a price in $/MWh times a duty in kW into $/y over
    ``COSTING_ANNUAL_OP_TIME``; the second annualises installed exchanger
    capital (``COSTING_HX_*``, in $) with the capital recovery factor, as area
    targeting does. Benchmark problems quoted in $/kW/y and $/y set 1000 h/y,
    a zero discount rate and a one-year life, so both factors are 1.
    """
    price_scale = float(costing.annual_op_time) / 1000.0
    capital_scale = compute_capital_recovery_factor(
        costing.discount_rate, costing.service_life
    )
    return price_scale, float(capital_scale)


@dataclass(frozen=True)
class PreparedSolverArrays:
    """Immutable private solver-array data for migrated equation models."""

    arrays: dict[str, np.ndarray]
    axis_maps: dict[str, dict[str, int]]
    unit_conventions: dict[str, str]
    stream_identities: dict[str, list[str]]
    utility_identities: dict[str, list[str]]
    configuration: dict[str, Any]
    preparation: dict[str, Any]

    @property
    def array_shapes(self) -> dict[str, list[int]]:
        """Return JSON-compatible shapes for each private array."""
        return {name: list(values.shape) for name, values in self.arrays.items()}

    def to_json_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""
        return {
            "arrays": {
                name: self.arrays[name].tolist() for name in sorted(self.arrays)
            },
            "array_shapes": {
                name: self.array_shapes[name] for name in sorted(self.array_shapes)
            },
            "axis_maps": self.axis_maps,
            "configuration": self.configuration,
            "preparation": self.preparation,
            "stream_identities": self.stream_identities,
            "unit_conventions": self.unit_conventions,
            "utility_identities": self.utility_identities,
        }


def problem_to_solver_arrays(
    problem: PreparedProblem,
    dTmin: float,
    *,
    target_approach: float | None = None,
    keep: Collection[str] = (),
    taken: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
    chilled: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
) -> PreparedSolverArrays:
    """Build the private solver-array data from a prepared ``PinchProblem``.

    ``dTmin`` scales the contributions. A default utility is offered beside
    the given ones where the target at ``target_approach`` (``dTmin`` when it
    is ``None``) puts duty on it: a step at a smaller approach passes that of
    the pinch design it starts from. ``keep`` names default utilities offered
    whatever the target says: a network at hand runs on them, as a site's may
    on one that only a process of it needs. ``taken`` holds the duty (kW) per
    period that the network at hand takes from a default on each stream, by
    the default's key and the stream's; it may keep them. ``chilled`` holds the
    same for its chillers.

    The adapter intentionally accepts only a live ``PinchProblem`` so raw fixture
    rows, raw ``TargetInput`` dictionaries, heat exchanger network schemas, cached
    array dictionaries, and standalone DTOs cannot bypass OpenPinch validation
    and preparation.
    """

    if not isinstance(problem, PreparedProblem):
        raise TypeError(
            "problem_to_solver_arrays requires a prepared PinchProblem; "
            f"got {type(problem).__name__}."
        )
    if not isinstance(problem.master_zone, Zone):
        raise RuntimeError(
            "problem_to_solver_arrays requires PinchProblem.load(...) and "
            "prepare_problem(...) to create a prepared root Zone first."
        )
    if not np.isfinite(dTmin) or dTmin <= 0.0:
        raise ValueError("dTmin must be finite and positive.")

    zone = problem.master_zone
    # A process component (a process MVR) leaves the stream it replaces in the
    # zone, switched off; targeting skips inactive streams, and so does this.
    hot_items = _ordered_stream_items(problem, _active_items(zone.hot_streams))
    cold_items = _ordered_stream_items(problem, _active_items(zone.cold_streams))
    default_duties = _default_duties(
        problem, dTmin if target_approach is None else target_approach
    )
    offered = {*default_duties, *keep, *(taken or {})}
    hot_utility_items = _ordered_utility_items(
        problem, zone.hot_utilities.items(), offered
    )
    cold_utility_items = _ordered_utility_items(
        problem, zone.cold_utilities.items(), offered
    )

    if not hot_items or not cold_items:
        raise ValueError("prepared PinchProblem must contain hot and cold streams.")
    if not hot_utility_items or not cold_utility_items:
        raise ValueError("prepared PinchProblem must contain hot and cold utilities.")

    config = zone.config
    costing = config.costing
    hens = config.hens
    period_ids, period_weights = _period_ids_and_weights(zone)
    num_periods = len(period_ids)
    hot_utility_items = _with_idle_profiles(hot_utility_items, cold_items, num_periods)
    cold_utility_items = _with_idle_profiles(cold_utility_items, hot_items, num_periods)
    arrays = _solver_array_mapping(
        cold_items=cold_items,
        cold_utility_items=cold_utility_items,
        costing=costing,
        dTmin=dTmin,
        hot_items=hot_items,
        hot_utility_items=hot_utility_items,
        num_periods=num_periods,
        period_ids=period_ids,
        period_weights=period_weights,
        zone=zone,
    )
    for name, items in (("hu", hot_utility_items), ("cu", cold_utility_items)):
        rests = _backup_limits(problem, items, default_duties, num_periods)
        arrays[f"Q_{name}_backup_period"] = rests
        if np.isfinite(rests).any():
            hot = name == "hu"
            if taken is not None:
                # A network at hand: its streams are held one by one.
                arrays["default_per_stream"] = np.ones(1, dtype=int)
            given = [u for _key, u, _record in items if not is_default_utility(u)]
            arrays[f"default_{'heater' if hot else 'cooler'}_period"] = (
                _heat_beyond_reach(
                    lambda _n, _s, given=given: given,
                    cold_items if hot else hot_items,
                    num_periods,
                    approach=dTmin if target_approach is None else target_approach,
                    zone=zone,
                    taken=taken or {},
                    sign=1.0 if hot else -1.0,
                )
            )
    reference_dt_cont = config.thermal.dt_cont
    for prefix, items in (
        ("hot", hot_items),
        ("cold", cold_items),
        ("hot_utility", hot_utility_items),
        ("cold_utility", cold_utility_items),
    ):
        arrays.update(
            _segment_profile_arrays(
                prefix,
                items,
                num_periods,
                dTmin,
                reference_dt_cont,
                price_scale=annual_cost_scales(costing)[0],
                carbon_price=float(getattr(costing, "carbon_price", 0.0)),
            )
        )
    for side in ("hot", "cold"):
        _rest_idle_segments(arrays, side)
    arrays.update(
        _forbidden_match_arrays(
            [
                *hens.forbidden_matches,
                *_heat_pump_match_rules(
                    heat_pump_stream_roles(problem),
                    duties=heat_pump_stream_duties(problem),
                    hot=[key for key, _, _ in hot_items],
                    cold=[key for key, _, _ in cold_items],
                    hot_utilities=[key for key, _, _ in hot_utility_items],
                    cold_utilities=[key for key, _, _ in cold_utility_items],
                ),
            ],
            hot=[key for key, _, _ in hot_items],
            cold=[key for key, _, _ in cold_items],
            hot_utilities=[key for key, _, _ in hot_utility_items],
            cold_utilities=[key for key, _, _ in cold_utility_items],
        )
    )
    arrays.update(
        _chiller_arrays(
            problem,
            cold_utility_items,
            hot_items,
            num_periods,
            # Cold enough at the case's own contributions is cold enough: a
            # larger multiplier does not hand the heat to the chiller.
            approach=min(
                dTmin if target_approach is None else target_approach,
                nominal_approach_temperature(config, 1.0),
            ),
            forbidden=arrays.get("forbidden_cu"),
            taken=chilled or {},
        )
    )

    axis_maps = {
        "cold_process_streams": {
            key: index for index, (key, _, _) in enumerate(cold_items)
        },
        "cold_utilities": {
            key: index for index, (key, _, _) in enumerate(cold_utility_items)
        },
        "hot_process_streams": {
            key: index for index, (key, _, _) in enumerate(hot_items)
        },
        "hot_utilities": {
            key: index for index, (key, _, _) in enumerate(hot_utility_items)
        },
        "stages": {
            str(stage): index for index, stage in enumerate(hens.stage_selection)
        },
        "periods": {period_id: index for index, period_id in enumerate(period_ids)},
        "hot_segments": _segment_axis_map(hot_items),
        "cold_segments": _segment_axis_map(cold_items),
        "cold_utility_segments": _segment_axis_map(cold_utility_items),
        "hot_utility_segments": _segment_axis_map(hot_utility_items),
    }

    return PreparedSolverArrays(
        arrays=arrays,
        axis_maps=axis_maps,
        configuration={
            "HENS_BEST_SOLUTIONS_TO_SAVE": hens.best_solutions_to_save,
            "HENS_DERIVATIVE_THRESHOLDS": list(hens.derivative_thresholds),
            "HENS_SEARCH_WIDTH": hens.search_width,
            "HENS_SEARCH_DEPTH": hens.search_depth,
            "HENS_DT_CONT_MULTIPLIERS": (
                None
                if hens.dt_cont_multipliers is None
                else list(hens.dt_cont_multipliers)
            ),
            "HENS_MIN_EXCHANGER_APPROACH_SHARE": hens.min_exchanger_approach_share,
            "HENS_PDM_STAGE_PAIR_LIMIT": hens.pdm_stage_pair_limit,
            "HENS_TDM_PARENT_LIMIT": hens.tdm_parent_limit,
            "HENS_STAGE_PACKING": hens.stage_packing,
            "HENS_LOG_LEVEL": hens.log_level,
            "HENS_MAX_PARALLEL": hens.max_parallel,
            "HENS_EVM_N_AD_BRANCHES": hens.evm_n_ad_branches,
            "HENS_EVM_N_RM_BRANCHES": hens.evm_n_rm_branches,
            "HENS_EVM_BEAM_WIDTH": hens.evm_beam_width,
            "HENS_OUTPUT_FOLDER": hens.output_folder,
            "HENS_OUTPUT_FORMATS": list(hens.output_formats),
            "HENS_RUN_ID": hens.run_id,
            "HENS_SOLVE_TOLERANCE": hens.solve_tolerance,
            "HENS_SOLVER_EVM": hens.solver_evm,
            "HENS_SOLVER_OPTIONS_EVM": dict(hens.solver_options_evm),
            "HENS_SOLVER_OPTIONS_PDM": dict(hens.solver_options_pdm),
            "HENS_SOLVER_OPTIONS_TDM": dict(hens.solver_options_tdm),
            "HENS_SOLVER_PDM": hens.solver_pdm,
            "HENS_SOLVER_TDM": hens.solver_tdm,
            "HENS_STAGE_SELECTION": list(hens.stage_selection),
            "active_dt_cont_multiplier": _array_dt_cont_multiplier(
                dTmin, reference_dt_cont
            ),
            "segment_profile_version": SEGMENT_PROFILE_VERSION,
            "period_ids": list(period_ids),
            "period_weights": [float(weight) for weight in period_weights],
            # What a machine's heat to outside air costs in each period
            # ($/MWh before carbon, kg CO2/kWh).
            "ambient_rates": ambient_rates(zone.cold_utilities, config, num_periods),
            "costing": {
                "COSTING_HX_AREA_COEFF": costing.hx_area_coeff,
                "COSTING_HX_AREA_EXP": costing.hx_area_exp,
                "COSTING_HX_UNIT_COST": costing.hx_unit_cost,
                "COSTING_ANNUAL_OP_TIME": costing.annual_op_time,
                "COSTING_DISCOUNT_RATE": costing.discount_rate,
                "COSTING_SERVICE_LIFE": costing.service_life,
            },
        },
        preparation={
            "pinch_problem_class": type(problem).__name__,
            "prepared_zone_class": type(zone).__name__,
            "process_stream_collection_class": type(zone.process_streams).__name__,
            "stream_class": Stream.__name__,
            "zone_name": zone.name,
        },
        stream_identities={
            "cold_process_streams": [key for key, _, _ in cold_items],
            "hot_process_streams": [key for key, _, _ in hot_items],
            "cold_segments": _segment_identity_list(cold_items),
            "hot_segments": _segment_identity_list(hot_items),
            "cold_utility_segments": _segment_identity_list(cold_utility_items),
            "hot_utility_segments": _segment_identity_list(hot_utility_items),
        },
        unit_conventions={
            "cost_coefficients": (
                "$/y: installed COSTING_HX_UNIT_COST and COSTING_HX_AREA_COEFF "
                "times the capital recovery factor (COSTING_DISCOUNT_RATE, "
                "COSTING_SERVICE_LIFE); COSTING_HX_AREA_EXP unchanged"
            ),
            "heat_capacity_flowrate": "kW/K",
            "heat_transfer_coefficient": "kW/m^2/K",
            "temperature": "K",
            "temperature_contribution": (
                "K, effective_delta_t_contribution times the dt_cont multiplier "
                "dTmin / (2 * THERMAL_DT_CONT), unscaled for a stream whose "
                "multiplier is locked; a zero stays zero, and the 0.1 K floor "
                "is on each pair (pair_minimum_approach)"
            ),
            "utility_price": (
                "$/kW/y: price in $/MWh times COSTING_ANNUAL_OP_TIME / 1000, "
                "so price times duty (kW) is $/y"
            ),
        },
        utility_identities={
            "cold_utilities": [key for key, _, _ in cold_utility_items],
            "hot_utilities": [key for key, _, _ in hot_utility_items],
        },
    )


def _heat_pump_match_rules(
    roles: dict[str, str],
    *,
    hot: Sequence[str],
    cold: Sequence[str],
    hot_utilities: Sequence[str],
    cold_utilities: Sequence[str],
    duties: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    """The pairs, by key, that the streams' heat pump roles rule out.

    A condenser may not heat an evaporator: the pair is feasible and would
    hand the machine's output back to its input. No cold utility may cool
    a heat pump's condenser: its heat is the machine's product; a
    refrigerator's condenser (``duties``, row 10.8) may reject its heat to
    cold utility, the process or air, as synthesis chooses. No hot utility may heat
    an evaporator: it is there to take waste heat. An ambient source (the
    air an evaporator draws on) meets evaporators only: it is not heat for
    the process, nor heat to cool away. An ambient sink (the air a
    condenser rejects to, row 10.7) meets condensers only: a process stream
    cooled into it would be cooled for free, and no hot utility heats it.
    """

    condensers = [key for key in hot if roles.get(key) == "condenser"]
    evaporators = [key for key in cold if roles.get(key) == "evaporator"]
    air = [key for key in hot if roles.get(key) == "ambient_source"]
    sinks = [key for key in cold if roles.get(key) == "ambient_sink"]
    others = [key for key in cold if roles.get(key) != "evaporator"]
    # Process hot streams: the air an evaporator draws on is ruled out of
    # every non-evaporator above.
    process_hot = [
        key for key in hot if roles.get(key) not in ("condenser", "ambient_source")
    ]
    return (
        [(hot, cold) for hot in condensers for cold in evaporators]
        + [
            (hot, utility)
            for hot in condensers
            if (duties or {}).get(hot) != "refrigeration"
            for utility in cold_utilities
        ]
        # The air an evaporator draws on meets no cold utility, whatever its
        # machine's duty (Codex review of #713).
        + [(hot, utility) for hot in air for utility in cold_utilities]
        + [(utility, cold) for utility in hot_utilities for cold in evaporators]
        + [(hot, cold) for hot in air for cold in others]
        + [(hot, cold) for hot in process_hot for cold in sinks]
        + [(utility, cold) for utility in hot_utilities for cold in sinks]
    )


def check_forbidden_matches(problem, pairs=None) -> list[list[str]]:
    """Raise ``ValueError`` when a ``HENS_FORBIDDEN_MATCHES`` pair names no
    stream or utility of its side of ``problem``, as building its arrays
    would, so the run refuses it before any task (review finding 76).

    ``pairs`` stand in for the problem's own option. Returns them with each
    name as its full key, ordered by match.
    """

    if pairs is None:
        pairs = problem.master_zone.config.hens.forbidden_matches
    if not pairs:
        return []
    keys, masks = forbidden_match_masks(problem, pairs)
    recovery, heaters, coolers = (
        np.argwhere(masks[f"forbidden_{kind}"]) for kind in ("recovery", "hu", "cu")
    )
    return [
        *([keys["hot"][i], keys["cold"][j]] for i, j in recovery),
        *([keys["hot_utilities"][u], keys["cold"][j]] for u, j in heaters),
        *([keys["hot"][i], keys["cold_utilities"][u]] for u, i in coolers),
    ]


def forbidden_match_masks(
    problem, pairs: Sequence[Sequence[str]]
) -> tuple[dict[str, list[str]], dict[str, np.ndarray]]:
    """The keys of ``problem``'s ``hot`` and ``cold`` streams and
    ``hot_utilities`` and ``cold_utilities``, and the masks along them of the
    forbidden ``pairs`` (``_forbidden_match_arrays``)."""

    zone = problem.master_zone
    axes = {
        "hot": _ordered_stream_items(problem, _active_items(zone.hot_streams)),
        "cold": _ordered_stream_items(problem, _active_items(zone.cold_streams)),
        "hot_utilities": _ordered_utility_items(problem, zone.hot_utilities.items()),
        "cold_utilities": _ordered_utility_items(problem, zone.cold_utilities.items()),
    }
    keys = {name: [key for key, _, _ in items] for name, items in axes.items()}
    return keys, _forbidden_match_arrays(pairs, **keys)


def _forbidden_match_arrays(
    pairs: Sequence[Sequence[str]],
    *,
    hot: Sequence[str],
    cold: Sequence[str],
    hot_utilities: Sequence[str],
    cold_utilities: Sequence[str],
) -> dict[str, np.ndarray]:
    """``HENS_FORBIDDEN_MATCHES`` as masks by index (1 forbids), or nothing
    when there are no pairs.

    Each pair names the hot side then the cold side, either a process stream
    or a utility, by its key (``Plant.H1``, ``Hot Utility.HPS``) or the tail
    of it (``H1``, ``HPS``): a recovery match (``forbidden_recovery``,
    hot by cold), a heater (``forbidden_hu``, hot utility by cold stream) or
    a cooler (``forbidden_cu``, cold utility by hot stream). The two utility
    masks run along the utility axis first and carry ``hu`` or ``cu`` in
    their names, as ``utility_slices`` needs to give a utility's slices
    their parent's row.
    """

    if not pairs:
        return {}

    def index(name: str, keys: Sequence[str]) -> int | None:
        found = [
            n for n, key in enumerate(keys) if key == name or key.endswith("." + name)
        ]
        if len(found) > 1:
            raise ValueError(
                f"HENS_FORBIDDEN_MATCHES: {name!r} names more than one of "
                f"{[keys[n] for n in found]}; give its full key."
            )
        return found[0] if found else None

    def side(name: str, streams: Sequence[str], utilities: Sequence[str], kind: str):
        stream, utility = index(name, streams), index(name, utilities)
        if stream is not None and utility is not None:
            raise ValueError(
                f"HENS_FORBIDDEN_MATCHES: {name!r} is both a {kind} stream and "
                f"a {kind} utility; give its full key."
            )
        if stream is None and utility is None:
            raise ValueError(
                f"HENS_FORBIDDEN_MATCHES: {name!r} is not a {kind} stream or "
                f"{kind} utility of this problem."
            )
        return stream, utility

    masks = {
        "forbidden_recovery": np.zeros((len(hot), len(cold)), dtype=int),
        "forbidden_hu": np.zeros((len(hot_utilities), len(cold)), dtype=int),
        "forbidden_cu": np.zeros((len(cold_utilities), len(hot)), dtype=int),
    }
    for hot_name, cold_name in pairs:
        i, hot_utility = side(hot_name, hot, hot_utilities, "hot")
        j, cold_utility = side(cold_name, cold, cold_utilities, "cold")
        if i is not None and j is not None:
            masks["forbidden_recovery"][i][j] = 1
        elif j is not None:
            masks["forbidden_hu"][hot_utility][j] = 1
        elif i is not None:
            masks["forbidden_cu"][cold_utility][i] = 1
        else:
            raise ValueError(
                f"HENS_FORBIDDEN_MATCHES: {hot_name!r} and {cold_name!r} are "
                "two utilities; a pair needs a process stream."
            )
    return masks


# fmt: off
def _solver_array_mapping(
    *,
    cold_items: list[_PreparedItem],
    cold_utility_items: list[_PreparedItem],
    costing: Any,
    dTmin: float,
    hot_items: list[_PreparedItem],
    hot_utility_items: list[_PreparedItem],
    num_periods: int,
    period_ids: tuple[str, ...],
    period_weights: tuple[float, ...],
    zone: Zone,
) -> dict[str, np.ndarray]:
    temp_unit = "K"
    price_unit = "$/MW/h"
    htc_unit = "kW/m^2/delta_degC"
    periods = range(num_periods)

    def period_values(items: list[_PreparedItem], getter) -> np.ndarray:
        return _state_float_matrix(
            (getter(stream, record, n) for _, stream, record in items)
            for n in periods
        )

    def stream_attr(attr: str, unit: str):
        def getter(stream: Stream, _record, n: int) -> float:
            return _value(getattr(stream, attr), unit, period_idx=n)

        return getter

    price_scale, capital_scale = annual_cost_scales(costing)

    carbon_price = float(getattr(costing, "carbon_price", 0.0))

    def annual_price(stream: Stream, _record, n: int) -> float:
        price = _value(stream.price, price_unit, period_idx=n)
        if carbon_price:
            # Its effective price: kg/kWh times $/t is $/MWh. At no carbon
            # price the price, and so every solver model, is unchanged.
            price += carbon_price * accounted_emission_factor(stream, n)
        return price * price_scale

    area_coeff = float(costing.hx_area_coeff) * capital_scale
    unit_cost = float(costing.hx_unit_cost) * capital_scale

    def temperature_contribution(stream: Stream, _record, n: int) -> float:
        return _temperature_contribution(
            stream,
            dTmin,
            period_idx=n,
            reference_dt_cont=zone.config.thermal.dt_cont,
            locked=stream.delta_t_contribution_multiplier_locked,
        )

    def utility_solver_target(stream: Stream, _record, n: int) -> float:
        return _utility_solver_target(stream, zone, period_idx=n)

    def placed_contribution(stream: Stream, n: int) -> float:
        # The effective contribution already holds the zone's multiplier, so
        # it is the one preparation used as it is (review of #609).
        return _value(
            stream.effective_delta_t_contribution, "delta_degC", period_idx=n
        )

    def process_end(items, n: int, *, hottest: bool, task: bool) -> float:
        """The process's hottest shifted cold end or coldest shifted hot
        end, at the task's contributions or at the placed ones."""
        ends = []
        for _, stream, record in items:
            cont = (
                temperature_contribution(stream, record, n)
                if task
                else placed_contribution(stream, n)
            )
            for attr in ("supply_temperature", "target_temperature"):
                t = _value(getattr(stream, attr), temp_unit, period_idx=n)
                ends.append(t + cont if hottest else t - cont)
        if not ends:
            return 0.0
        return max(ends) if hottest else min(ends)

    hot_utility_ids = {id(stream) for _, stream, _ in hot_utility_items}

    def default_shift(stream: Stream, n: int) -> float:
        """How far a default utility moves at this task's multiplier (old
        P13): it was placed one contribution beyond the shifted process
        end when prepared, so it follows that end's move and its own
        contribution's growth (raised by the review of #609)."""
        if not is_default_utility(stream):
            return 0.0
        own = temperature_contribution(stream, None, n) - placed_contribution(
            stream, n
        )
        if id(stream) in hot_utility_ids:
            moved = process_end(
                cold_items, n, hottest=True, task=True
            ) - process_end(cold_items, n, hottest=True, task=False)
        else:
            moved = process_end(
                hot_items, n, hottest=False, task=False
            ) - process_end(hot_items, n, hottest=False, task=True)
        return own + moved

    def shifted(getter, sign: float):
        return lambda stream, record, n: (
            getter(stream, record, n) + sign * default_shift(stream, n)
        )

    def utility_cap(stream: Stream, _record, n: int) -> float:
        """A utility's ``maximum_heat_flow`` in the period (kW), infinite
        when it has none: synthesis holds the utility to it (review finding
        53)."""
        cap = _optional_value(stream.maximum_heat_flow, "kW", period_idx=n)
        return float("inf") if cap is None or not np.isfinite(cap) else float(cap)

    def heat_capacity_flowrate(stream: Stream, record, n: int) -> float:
        return _stream_heat_capacity_flowrate(stream, record, period_idx=n)

    cu = cold_utility_items
    hu = hot_utility_items

    return {
        "A_coeff": _float_array([area_coeff]),
        "A_exp": _float_array([costing.hx_area_exp]),
        "period_ids": _str_array(period_ids),
        "period_weights": _float_array(period_weights),
        "T_c_cont_period": period_values(cold_items, temperature_contribution),
        "T_c_in_period": period_values(
            cold_items, stream_attr("supply_temperature", temp_unit)
        ),
        "T_c_out_period": period_values(
            cold_items, stream_attr("target_temperature", temp_unit)
        ),
        "T_cu_in_period": period_values(
            cu, shifted(stream_attr("supply_temperature", temp_unit), -1.0)
        ),
        "T_cu_out_period": period_values(
            cold_utility_items, shifted(utility_solver_target, -1.0)
        ),
        "T_cu_cont_period": period_values(cold_utility_items, temperature_contribution),
        "T_h_cont_period": period_values(hot_items, temperature_contribution),
        "T_h_in_period": period_values(
            hot_items, stream_attr("supply_temperature", temp_unit)
        ),
        "T_h_out_period": period_values(
            hot_items, stream_attr("target_temperature", temp_unit)
        ),
        "Q_hu_max_period": period_values(hot_utility_items, utility_cap),
        "Q_cu_max_period": period_values(cold_utility_items, utility_cap),
        "T_hu_in_period": period_values(
            hu, shifted(stream_attr("supply_temperature", temp_unit), 1.0)
        ),
        "T_hu_out_period": period_values(
            hot_utility_items, shifted(utility_solver_target, 1.0)
        ),
        "T_hu_cont_period": period_values(hot_utility_items, temperature_contribution),
        "c_cost_period": period_values(cold_items, annual_price),
        "cold_names": _str_array(stream.name for _, stream, _ in cold_items),
        "cu_coeff": _float_array([area_coeff]),
        "cu_cost_period": period_values(cu, annual_price),
        "cu_exp": _float_array([costing.hx_area_exp]),
        "cu_unit_cost": _float_array([unit_cost]),
        "f_c_period": period_values(cold_items, heat_capacity_flowrate),
        "f_h_period": period_values(hot_items, heat_capacity_flowrate),
        "h_cost_period": period_values(hot_items, annual_price),
        "hot_names": _str_array(stream.name for _, stream, _ in hot_items),
        "htc_c_period": period_values(
            cold_items, stream_attr("heat_transfer_coefficient", htc_unit)
        ),
        "htc_cu_period": period_values(
            cold_utility_items, stream_attr("heat_transfer_coefficient", htc_unit)
        ),
        "htc_h_period": period_values(
            hot_items, stream_attr("heat_transfer_coefficient", htc_unit)
        ),
        "htc_hu_period": period_values(
            hot_utility_items, stream_attr("heat_transfer_coefficient", htc_unit)
        ),
        "hu_coeff": _float_array([area_coeff]),
        "hu_cost_period": period_values(hu, annual_price),
        "hu_exp": _float_array([costing.hx_area_exp]),
        "hu_unit_cost": _float_array([unit_cost]),
        "unit_cost": _float_array([unit_cost]),
    }
# fmt: on


def _segment_profile_arrays(
    prefix: str,
    items: list[_PreparedItem],
    num_periods: int,
    dTmin: float,
    reference_dt_cont: float | None = None,
    *,
    price_scale: float = 1.0,
    carbon_price: float = 0.0,
) -> dict[str, np.ndarray]:
    """Build padded segment tensors while keeping the solver parent axes intact.

    Segment prices are effective prices, their carbon at ``carbon_price``
    priced in, scaled by ``price_scale`` so price times duty is $/y.
    """
    segment_rows = [_segments_for_solver(stream) for _, stream, _ in items]
    max_segments = max(len(row) for row in segment_rows)
    shape = (num_periods, len(items), max_segments)
    temperatures_in = np.zeros(shape, dtype=float)
    temperatures_out = np.zeros(shape, dtype=float)
    duties = np.zeros(shape, dtype=float)
    heat_capacity_flowrates = np.zeros(shape, dtype=float)
    heat_transfer_coefficients = np.zeros(shape, dtype=float)
    prices = np.zeros(shape, dtype=float)
    temperature_contributions = np.zeros(shape, dtype=float)
    mask = np.zeros(shape, dtype=bool)
    cumulative_duties = np.zeros(
        (num_periods, len(items), max_segments + 1), dtype=float
    )
    identities = np.full((len(items), max_segments), "", dtype=object)

    for parent_index, ((parent_key, parent, _record), segments) in enumerate(
        zip(items, segment_rows)
    ):
        for segment_index, segment in enumerate(segments):
            identities[parent_index, segment_index] = _segment_identity(
                parent_key,
                segment_index,
            )
            for period_index in range(num_periods):
                mask[period_index, parent_index, segment_index] = True
                temperatures_in[period_index, parent_index, segment_index] = _value(
                    segment.supply_temperature, "K", period_idx=period_index
                )
                temperatures_out[period_index, parent_index, segment_index] = _value(
                    segment.target_temperature, "K", period_idx=period_index
                )
                duties[period_index, parent_index, segment_index] = _value(
                    segment.heat_flow, "kW", period_idx=period_index
                )
                heat_capacity_flowrates[period_index, parent_index, segment_index] = (
                    _value(
                        segment.heat_capacity_flowrate,
                        "kW/delta_degC",
                        period_idx=period_index,
                    )
                )
                heat_transfer_coefficients[
                    period_index, parent_index, segment_index
                ] = _value(
                    segment.heat_transfer_coefficient,
                    "kW/m^2/delta_degC",
                    period_idx=period_index,
                )
                price = _value(segment.price, "$/MW/h", period_idx=period_index)
                if carbon_price:
                    # The parent's accounted factor: a repriced utility's
                    # segments take its price, and so its carbon.
                    price += carbon_price * accounted_emission_factor(
                        parent, period_index
                    )
                prices[period_index, parent_index, segment_index] = price * price_scale
                temperature_contributions[period_index, parent_index, segment_index] = (
                    _temperature_contribution(
                        segment,
                        dTmin,
                        period_idx=period_index,
                        reference_dt_cont=reference_dt_cont,
                        locked=parent.delta_t_contribution_multiplier_locked,
                    )
                )
        cumulative_duties[:, parent_index, 1:] = np.cumsum(
            duties[:, parent_index, :], axis=1
        )

    return {
        f"{prefix}_segment_count": np.array(
            [len(row) for row in segment_rows], dtype=int
        ),
        f"{prefix}_segment_mask_period": mask,
        f"{prefix}_segment_t_in_period": temperatures_in,
        f"{prefix}_segment_t_out_period": temperatures_out,
        f"{prefix}_segment_duty_period": duties,
        f"{prefix}_segment_cp_period": heat_capacity_flowrates,
        f"{prefix}_segment_htc_period": heat_transfer_coefficients,
        f"{prefix}_segment_price_period": prices,
        f"{prefix}_segment_dt_cont_period": temperature_contributions,
        f"{prefix}_segment_cumulative_duty_period": cumulative_duties,
        f"{prefix}_segment_identities": identities,
        f"{prefix}_parent_segmented": np.asarray(
            [stream.has_segments for _, stream, _ in items],
            dtype=bool,
        ),
    }


def _rest_idle_segments(arrays: dict[str, np.ndarray], side: str) -> None:
    """Take the segments of a process stream that carry no heat in a period
    out of its line there: the stream runs from its first segment with heat
    to its last, and one before a gap reaches over it, which gives a hot
    stream's heat no hotter, and a cold stream's no colder, than it is. A
    stream off in the period keeps its line."""
    ends = [f"T_{side[0]}_{end}_period" for end in ("in", "out")]
    lines = [f"{side}_segment_{end}_period" for end in ("t_in", "t_out")]
    duties = arrays[f"{side}_segment_duty_period"]
    given = arrays[f"{side}_segment_mask_period"]
    for n, s in np.ndindex(duties.shape[:2]):
        runs = np.flatnonzero(given[n, s] & (duties[n, s] > tol))
        if len(runs) in (0, np.count_nonzero(given[n, s])):
            continue
        starts, stops = (arrays[line][n, s] for line in lines)
        stops[runs[:-1]] = starts[runs[1:]]
        arrays[f"{side}_segment_cp_period"][n, s, runs] = duties[n, s, runs] / np.abs(
            stops[runs] - starts[runs]
        )
        arrays[ends[0]][n, s] = starts[runs[0]]
        arrays[ends[1]][n, s] = stops[runs[-1]]


def _with_idle_profiles(
    utilities: list[_PreparedItem], streams: list[_PreparedItem], num_periods: int
) -> list[_PreparedItem]:
    """``utilities``, each one in segments that the target leaves unused in
    some period replaced by a copy that carries a duty there.

    A segmented utility's price, film coefficient and profile are weighted by
    its segments' duties, so without any it would be free and have no shape.
    The copy keeps its segments' own shares, and carries all the heat of the
    ``streams`` it could serve, so that its profile bounds no exchanger.
    """
    shaped = []
    for key, utility, record in utilities:
        idle = [
            n
            for n in range(num_periods)
            if utility.has_segments
            and _value(utility.heat_flow, "kW", period_idx=n) <= tol
        ]
        if idle:
            utility = deepcopy(utility)
        for n in idle:
            duty = sum(_value(s.heat_flow, "kW", period_idx=n) for _, s, _ in streams)
            # Any duty gives the shape where none of the streams run.
            utility._set_segmented_total_heat_flow_at_idx(max(duty, 1.0), idx=n)
        shaped.append((key, utility, record))
    return shaped


def _segments_for_solver(stream: Stream) -> tuple[Stream, ...]:
    return stream.segments if stream.has_segments else (stream,)


def _segment_axis_map(items: list[_PreparedItem]) -> dict[str, int]:
    return {
        identity: flat_index
        for flat_index, identity in enumerate(_segment_identity_list(items))
    }


def _segment_identity_list(items: list[_PreparedItem]) -> list[str]:
    identities = []
    for parent_key, stream, _record in items:
        identities.extend(
            _segment_identity(parent_key, segment_index)
            for segment_index in range(len(_segments_for_solver(stream)))
        )
    return identities


def _segment_identity(parent_key: str, segment_index: int) -> str:
    """Return a canonical collision-free identity stable across periods."""
    return f"{parent_key}.S{segment_index + 1}"


def _period_ids_and_weights(zone: Zone) -> tuple[tuple[str, ...], tuple[float, ...]]:
    period_lookup = zone.period_ids or {"0": 0}
    ordered_period_ids = ordered_mapping_keys(period_lookup)
    period_weights = tuple(
        float(weight)
        for weight in resolve_period_weights(
            ordered_period_ids,
            getattr(zone, "weights", None),
        )
    )
    return ordered_period_ids, period_weights


def _array_dt_cont_multiplier(dTmin: float, reference_dt_cont: float | None) -> float:
    """The dt_cont multiplier the arrays scale unlocked contributions by."""
    if reference_dt_cont is None or reference_dt_cont <= tol:
        return 1.0
    return float(dTmin) / (2.0 * float(reference_dt_cont))


def _temperature_contribution(
    stream: Stream,
    dTmin: float,
    *,
    period_idx: int = 0,
    reference_dt_cont: float | None = None,
    locked: bool = False,
) -> float:
    """Return a stream's temperature contribution for one synthesis task.

    With ``reference_dt_cont`` (THERMAL_DT_CONT), the task's dt_cont
    multiplier is ``dTmin / (2 * reference_dt_cont)`` (``dTmin`` being the
    nominal approach of :func:`nominal_approach_temperature`), and every
    effective contribution is scaled by it, as targeting scales them with a
    zone multiplier; a ``locked`` stream keeps its effective contribution. A
    zero contribution stays zero: the 0.1 K floor is on a pair of streams
    (:func:`pair_minimum_approach`), not on one stream.
    """
    contribution = _value(
        stream.effective_delta_t_contribution, "delta_degC", period_idx=period_idx
    )
    multiplier = 1.0 if locked else _array_dt_cont_multiplier(dTmin, reference_dt_cont)
    return contribution * multiplier


def _utility_solver_target(
    stream: Stream,
    zone: Zone,
    *,
    period_idx: int = 0,
) -> float:
    supply = _value(stream.supply_temperature, "K", period_idx=period_idx)
    target = _value(stream.target_temperature, "K", period_idx=period_idx)
    if abs(supply - target) <= zone.config.thermal.dt_phase_change + tol:
        return supply
    return target


def _stream_heat_capacity_flowrate(
    stream: Stream,
    record,
    *,
    period_idx: int = 0,
) -> float:
    if getattr(stream, "segment_count", 0) > 1:
        # Parent axes require this placeholder to preserve the current equation
        # shape. A zero sentinel directs segmented equations to the authoritative
        # segment-profile tensors instead of the parent's effective flowrate.
        # A stream with one segment is not segmented to the models (they read
        # ``segment_count > 1``), so it keeps its own flowrate.
        return 0.0
    prepared = _value(
        stream.heat_capacity_flowrate, "kW/delta_degC", period_idx=period_idx
    )
    raw_flowrate = getattr(record, "heat_capacity_flowrate", None)
    if raw_flowrate is not None:
        given = _optional_value(raw_flowrate, "kW/delta_degC", period_idx=period_idx)
        # The prepared flowrate is duty over temperature change, so it differs
        # from the number given by rounding: in the last digits, or by the 1e-4
        # that input accepts between a given flowrate and heat flow. The number
        # given is used then. A larger difference means that the record, which
        # is paired by name, is another stream's.
        if given is not None and np.isclose(prepared, given, rtol=1e-4, atol=0.0):
            return given
    return prepared


def _active_items(streams) -> list[tuple[str, Stream]]:
    """The ``(key, stream)`` items of the streams that are switched on."""
    return [(key, stream) for key, stream in streams.items() if stream.is_active]


def heat_pump_stream_keys(problem: PreparedProblem) -> frozenset[str]:
    """Keys of the process streams whose input record is marked as one side
    of a heat pump (``heat_pump``): its condensers, evaporators and ambient
    sources."""
    return frozenset(heat_pump_stream_roles(problem))


def heat_pump_stream_roles(
    problem: PreparedProblem, placements: tuple[str, ...] = ("process",)
) -> dict[str, str]:
    """The heat pump role of each marked process stream, by its key in the
    problem's master zone.

    A record is found by its own zone and name, where its key is the zone's
    address and the name, and followed to the master zone by the stream
    object the zones share. Matching by name alone would put the mark on a
    namesake in another branch of the zone tree.

    By default only a heat pump placed on the process has a role here. The
    streams of one placed on the utility system exchange with utility
    levels, which the rules written from these roles forbid; a caller that
    wants them too names both ``placements``.
    """

    return _marked(problem, "role", placements)


def heat_pump_stream_duties(
    problem: PreparedProblem, placements: tuple[str, ...] = ("process",)
) -> dict[str, str]:
    """The duty (``heat_pump`` or ``refrigeration``) of the machine each
    marked process stream belongs to, by its key in the master zone, found
    as ``heat_pump_stream_roles`` finds roles (row 10.8)."""
    return _marked(problem, "duty", placements)


def heat_pump_stream_levels(
    problem: PreparedProblem, placements: tuple[str, ...] = ("process",)
) -> dict[str, int]:
    """The level each marked process stream is in its side's levels of the
    target's design point, by its key in the master zone, found as
    ``heat_pump_stream_roles`` finds roles; a mark without one (air, or
    written without it) is left out (W12 row 12.1)."""
    return {
        key: int(level)
        for key, level in _marked(problem, "level", placements).items()
        if level is not None
    }


def heat_pump_stream_machines(
    problem: PreparedProblem, placements: tuple[str, ...] = ("process",)
) -> dict[str, str]:
    """The machine each marked process stream belongs to, by its key in the
    master zone, found as ``heat_pump_stream_roles`` finds roles."""
    return _marked(problem, "machine", placements)


def _marked(
    problem: PreparedProblem, attribute: str, placements: tuple[str, ...]
) -> dict[str, str]:
    """``attribute`` of each marked process stream's ``heat_pump`` mark, by
    its key in the master zone (see ``heat_pump_stream_roles``)."""
    records = getattr(getattr(problem, "_validated_data", None), "streams", None)
    marked = {
        f"{record.zone}.{record.name}": getattr(record.heat_pump, attribute)
        for record in records or ()
        if getattr(record, "heat_pump", None) is not None
        and record.heat_pump.placement in placements
    }
    if not marked:
        return {}
    master = problem.master_zone
    value_of: dict[int, str] = {}
    pending = [master]
    while pending:
        zone = pending.pop()
        pending.extend(zone.subzones.values())
        for streams in (zone.hot_streams, zone.cold_streams):
            for key, stream in streams.items():
                if key in marked:
                    value_of[id(stream)] = marked[key]
    return {
        key: value_of[id(stream)]
        for streams in (master.hot_streams, master.cold_streams)
        for key, stream in streams.items()
        if id(stream) in value_of
    }


def _ordered_stream_items(problem: PreparedProblem, items) -> list[_PreparedItem]:
    item_list = list(items)
    input_streams = getattr(getattr(problem, "_validated_data", None), "streams", ())
    return _items_in_input_order(item_list, input_streams)


def named_streams(*networks) -> frozenset[str]:
    """Every stream and utility the ``networks`` name at an exchanger."""
    return frozenset(
        name
        for network in networks
        for e in network.exchangers
        for name in (e.source_stream, e.sink_stream)
    )


def default_duties_of(
    problem: PreparedProblem, network
) -> dict[str, dict[str, tuple[float, ...]]]:
    """The duty (kW) per period each default utility of ``problem`` gives each
    stream of ``network``, by the utility's name and the stream's."""
    return _duties_of(problem, network, is_default_utility)


def chiller_duties_of(
    problem: PreparedProblem, network
) -> dict[str, dict[str, tuple[float, ...]]]:
    """``default_duties_of`` for the chillers of ``problem``."""
    return _duties_of(problem, network, lambda u: bool(getattr(u, CHILLER, ())))


def _duties_of(
    problem: PreparedProblem, network, wanted: Callable[[Stream], bool]
) -> dict[str, dict[str, tuple[float, ...]]]:
    zone = problem.master_zone
    names = {
        key
        for utilities in (zone.hot_utilities, zone.cold_utilities)
        for key, utility in utilities.items()
        if wanted(utility)
    }
    duties: dict[str, dict[str, tuple[float, ...]]] = {}
    for e in network.exchangers:
        for utility, stream in (
            (e.source_stream, e.sink_stream),
            (e.sink_stream, e.source_stream),
        ):
            if utility in names:
                own = tuple(float(state.duty) for state in e.period_states)
                before = duties.setdefault(utility, {}).get(stream, (0.0,) * len(own))
                duties[utility][stream] = tuple(a + b for a, b in zip(before, own))
    return duties


def _default_duties(
    problem: PreparedProblem, approach: float
) -> dict[str, list[float]]:
    """The duty (kW) per period that the given utilities leave of the target
    at ``approach`` to the default beside them, by the default's key; nothing
    where they leave none, or one of them is capped.

    Outside air a heat pump leaves unused lands on the default cold utility
    though nothing has to cool it, so it does not count.
    """

    from .pinch_design_decomposition import _calculate_openpinch_targets

    zone = problem.master_zone
    sides = {
        "hot": list(zone.hot_utilities.items()),
        "cold": list(zone.cold_utilities.items()),
    }
    backups = {
        side: [n for n, (_key, u) in enumerate(items) if is_default_utility(u)]
        for side, items in sides.items()
    }
    for side, items in sides.items():
        given = [u for _key, u in items if not is_default_utility(u)]
        if not given or any(_has_binding_cap(problem, u) for u in given):
            backups[side] = []
    if not any(backups.values()):
        return {}
    targets = _calculate_openpinch_targets(
        problem,
        dTmin=approach,
        hot_utilities=tuple(key for key, _u in sides["hot"]),
        cold_utilities=tuple(key for key, _u in sides["cold"]),
    )
    duties = {}
    for side, indices in backups.items():
        by_period = []
        for target in targets:
            # All the given utilities leave, not the default's own level: at
            # another multiplier the default moves to reach every stream,
            # and the target's stays where it was placed.
            left = getattr(target, f"{side}_utility_target") - sum(
                duty
                for n, duty in enumerate(
                    getattr(target, f"{side}_utility_level_targets")
                )
                if n not in indices
            )
            if side == "cold":
                left -= _outside_air_duty(zone, target.period_idx)
            by_period.append(left if left > _UNMET_DEMAND_ABS_TOL else 0.0)
        if any(by_period):
            duties.update({sides[side][n][0]: by_period for n in indices})
    return duties


def _backup_limits(
    problem: PreparedProblem,
    items: list[_PreparedItem],
    default_duties: dict[str, list[float]],
    periods: int,
) -> np.ndarray:
    """Each period's most duty (kW) on each utility as a backup: what the
    target leaves a default beside given utilities that no cap holds back
    (``_default_duties``), nothing where only a network at hand needs one,
    and no limit on the others."""
    limits = np.full((periods, len(items)), np.inf)
    given = [stream for _key, stream, _r in items if not is_default_utility(stream)]
    if not given or any(_has_binding_cap(problem, stream) for stream in given):
        return limits
    for u, (key, stream, _record) in enumerate(items):
        if is_default_utility(stream):
            limits[:, u] = default_duties.get(key, 0.0)
    return limits


def _chiller_arrays(
    problem: PreparedProblem,
    utilities: list[_PreparedItem],
    streams: list[_PreparedItem],
    periods: int,
    *,
    approach: float,
    forbidden: np.ndarray | None,
    taken: Mapping[str, Mapping[str, Sequence[float]]],
) -> dict[str, np.ndarray]:
    """The chillers that stand beside a cooler with a limit, and the most heat
    (kW) each hot stream may give them, by period; nothing without any.

    A chiller does not take over from a cooler at its limit (the user,
    2026-12-27): it takes what no other given cooler reaches on the stream, or
    what a network at hand already gives it (``taken``). Where the target
    leaves the chillers more than that comes to, a cooler's outlet is in the
    way, and the streams share the target's duty (``chiller_rest_period``).
    """

    from .pinch_design_decomposition import _calculate_openpinch_targets

    chills = np.zeros((periods, len(utilities)), dtype=int)
    for n in range(periods):
        row = [n in getattr(u, CHILLER, ()) for _key, u, _record in utilities]
        if any(
            _has_binding_cap(problem, u, periods=(n,))
            for (_key, u, _record), chiller in zip(utilities, row, strict=True)
            if not chiller
        ):
            chills[n] = row
    if not chills.any():
        return {}

    def others(n: int, s: int) -> list[Stream]:
        return [
            stream
            for u, (_key, stream, _record) in enumerate(utilities)
            if not chills[n, u]
            and not is_default_utility(stream)
            and not (forbidden is not None and forbidden[u][s])
        ]

    heat = _heat_beyond_reach(
        others,
        streams,
        periods,
        approach=approach,
        zone=problem.master_zone,
        taken=taken,
        sign=-1.0,
        by_outlet=False,
    )
    keys = [key for key, _u, _record in utilities]
    rest = np.full(periods, np.inf)
    for target in _calculate_openpinch_targets(
        problem,
        dTmin=approach,
        hot_utilities=tuple(
            key for key, _u in problem.master_zone.hot_utilities.items()
        ),
        cold_utilities=tuple(keys),
    ):
        n = target.period_idx
        duty = float(np.dot(chills[n], target.cold_utility_level_targets))
        if duty > heat[n].sum() + _UNMET_DEMAND_ABS_TOL:
            rest[n] = duty
    heat[~chills.any(axis=1)] = np.inf
    return {
        "cu_chiller_period": chills,
        "chiller_heat_period": heat,
        "chiller_rest_period": rest,
    }


def _heat_beyond_reach(
    given: Callable[[int, int], Sequence[Stream]],
    streams: list[_PreparedItem],
    periods: int,
    *,
    approach: float,
    zone: Zone,
    taken: Mapping[str, Mapping[str, Sequence[float]]],
    sign: float,
    by_outlet: bool = True,
) -> np.ndarray:
    """``[period][stream]``: the heat (kW) of each process stream that none of
    the utilities ``given`` for it (period, stream index) serves at
    ``approach``, or what a network at hand already gives the utilities held
    to it (``taken``) where that is more.

    A given utility serves a stream up to its supply temperature less the
    pair's approach, and not at all where its outlet does not clear the
    stream's supply (unless ``by_outlet`` is off). ``sign`` is 1 for hot
    utilities on cold streams and -1 for cold ones on hot streams, so that
    heat is hard to reach at the high end of either.
    """

    def contribution(stream, parent, n):
        return _temperature_contribution(
            stream,
            approach,
            period_idx=n,
            reference_dt_cont=zone.config.thermal.dt_cont,
            locked=parent.delta_t_contribution_multiplier_locked,
        )

    def level(value, n):
        return sign * _value(value, "K", period_idx=n)

    heat = np.zeros((periods, len(streams)))
    for s, (key, stream, _record) in enumerate(streams):
        for n in range(periods):
            for piece in _segments_for_solver(stream):
                duty = _value(piece.heat_flow, "kW", period_idx=n)
                if duty <= tol:
                    continue
                reach = -np.inf
                for utility in given(n, s):
                    least = pair_minimum_approach(
                        contribution(piece, stream, n),
                        contribution(utility, utility, n),
                    )
                    outlet = sign * _utility_solver_target(utility, zone, period_idx=n)
                    clears = outlet - level(stream.supply_temperature, n) >= least - tol
                    if clears or not by_outlet:
                        supply = level(utility.supply_temperature, n)
                        reach = max(reach, supply - least)
                start = level(piece.supply_temperature, n)
                end = level(piece.target_temperature, n)
                if end > reach + tol:
                    heat[n, s] += duty * min(1.0, (end - reach) / max(end - start, tol))
        for by_stream in taken.values():
            if key in by_stream:
                heat[:, s] = np.maximum(heat[:, s], by_stream[key])
    return heat


def _ordered_utility_items(
    problem: PreparedProblem, items, used_defaults: Collection[str] = ()
) -> list[_PreparedItem]:
    item_list = list(items)
    input_utilities = getattr(
        getattr(problem, "_validated_data", None), "utilities", ()
    )
    ordered = _items_in_input_order(item_list, input_utilities)
    if len(ordered) <= 1:
        return ordered
    # Input preparation adds a default HU or CU as a backup where the given
    # utilities fall short; synthesis uses it when it is the only one, when
    # the target puts duty on it (``used_defaults``), or when a cap can hold
    # back a given utility, since the backup then takes what the capped ones
    # cannot (review finding 53).
    given = [item for item in ordered if not is_default_utility(item[1])]
    if not given or any(
        _has_binding_cap(problem, stream) for _key, stream, _record in given
    ):
        return ordered
    # A user's network may name a utility without its zone.
    return [
        item
        for item in ordered
        if not is_default_utility(item[1])
        or any(f".{item[0]}".endswith(f".{name}") for name in used_defaults)
    ]


def _has_binding_cap(
    problem: PreparedProblem, utility: Stream, periods: Iterable[int] | None = None
) -> bool:
    """Whether a utility's ``maximum_heat_flow`` is, in some period (of
    ``periods``), below all the heat of the streams it could serve. A larger
    one holds nothing."""
    if getattr(utility, "maximum_heat_flow", None) is None:
        return False
    zone = problem.master_zone
    hot = utility.stream_type == StreamType.Hot.value
    streams = zone.cold_streams if hot else zone.hot_streams
    for n in periods or range(len(zone.period_ids or {"0": 0})):
        cap = _optional_value(utility.maximum_heat_flow, "kW", period_idx=n)
        heat = sum(
            _value(stream.heat_flow, "kW", period_idx=n)
            for _key, stream in _active_items(streams)
        )
        if cap is not None and np.isfinite(cap) and cap < heat - tol:
            return True
    return False


def _items_in_input_order(
    items: list[tuple[str, Stream]],
    input_records,
) -> list[_PreparedItem]:
    if not input_records:
        return [(key, stream, None) for key, stream in items]

    remaining = list(items)
    ordered: list[_PreparedItem] = []
    for record in input_records:
        match_index = _matching_item_index(remaining, record)
        if match_index is None:
            continue
        key, stream = remaining.pop(match_index)
        ordered.append((key, stream, record))
    ordered.extend((key, stream, None) for key, stream in remaining)
    return ordered


def _matching_item_index(
    items: list[tuple[str, Stream]],
    record,
) -> int | None:
    record_name = str(getattr(record, "name", "") or "").strip()
    record_zone = str(getattr(record, "zone", "") or "").strip()
    zone_leaf = record_zone.split("/")[-1] if record_zone else ""
    for index, (key, stream) in enumerate(items):
        if stream.name != record_name:
            continue
        if not zone_leaf or key.startswith(f"{zone_leaf}."):
            return index
    for index, (_key, stream) in enumerate(items):
        if stream.name == record_name:
            return index
    return None


def _value(value: Any, unit: str, *, period_idx: int = 0) -> float:
    parsed = _optional_value(value, unit, period_idx=period_idx)
    if parsed is None:
        return 0.0
    return parsed


def _optional_value(value: Any, unit: str, *, period_idx: int = 0) -> float | None:
    if value is None:
        return None
    if hasattr(value, "to"):
        converted = value.to(unit)
        if getattr(converted, "num_periods", 1) > 1:
            return float(converted[period_idx].value)
        return float(converted.value)
    if hasattr(value, "values"):
        raw_values = getattr(value, "values")
        if raw_values is None:
            return None
        raw_value = raw_values[period_idx] if len(raw_values) > 1 else raw_values[0]
        raw_unit = getattr(value, "unit", None)
        if raw_unit:
            return float(Value(raw_value, raw_unit).to(unit).value)
        return float(raw_value)
    if hasattr(value, "value"):
        raw_value = getattr(value, "value")
        if raw_value is None:
            return None
        if isinstance(raw_value, (list, tuple, np.ndarray)):
            raw_value = raw_value[period_idx]
        raw_unit = getattr(value, "unit", None)
        if raw_unit:
            return float(Value(raw_value, raw_unit).to(unit).value)
        return float(raw_value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return float(value[period_idx])
    return float(value)


def _float_array(values) -> np.ndarray:
    return np.array(list(values), dtype=float)


def _state_float_matrix(rows) -> np.ndarray:
    return np.array([list(row) for row in rows], dtype=float)


def _str_array(values) -> np.ndarray:
    return np.array(list(values), dtype=str)


__all__ = [
    "SEGMENT_PROFILE_VERSION",
    "MINIMUM_PAIR_APPROACH",
    "PreparedSolverArrays",
    "check_forbidden_matches",
    "heat_pump_stream_keys",
    "heat_pump_stream_machines",
    "heat_pump_stream_roles",
    "nominal_approach_temperature",
    "pair_minimum_approach",
    "problem_to_solver_arrays",
]
