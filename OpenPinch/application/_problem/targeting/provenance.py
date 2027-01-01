"""Build application-owned contexts and validate references to prior analyses."""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from typing import Any

from ....contracts.input import _is_missing_value
from ....domain.analysis import AnalysisProvenance
from .execution import resolve_runtime_period_options, walk_zone_tree


def _json_default(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "value"):
        return value.value
    raise TypeError(f"Cannot fingerprint {type(value).__name__}")


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, default=_json_default, allow_nan=False)


def _absent_as_none(value):
    """The input with each value the contract takes as not given (NaN, or a
    value object whose magnitude is NaN) as ``None``: a blank table cell
    arrives as NaN, which JSON cannot hold (review finding 55)."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        if _is_missing_value(value) and "value" in value:
            return None
        return {key: _absent_as_none(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_absent_as_none(item) for item in value]
    return value


def _plain_inputs(data):
    """The stored input as plain JSON types, NaN kept for ``_absent_as_none``."""
    return json.loads(json.dumps(data, default=_json_default))


def input_fingerprint(problem) -> str:
    root = problem._master_zone
    payload = {
        "inputs": _absent_as_none(_plain_inputs(problem._problem_data)),
        "project_name": problem.project_name,
        "zones": []
        if root is None
        else [(z.address, z.type, z.dt_cont_multiplier) for z in walk_zone_tree(root)],
        "components": [
            (
                key,
                c.component_type,
                c.active,
                getattr(c, "settings", None),
                [
                    (
                        r.original_stream.name,
                        [(m.zone.address, m.key) for m in r.original_memberships],
                    )
                    for r in getattr(c, "stream_records", ())
                ],
            )
            for key, c in sorted(problem._process_components.items())
        ],
    }
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def make_provenance(
    problem,
    method_id,
    zone,
    *,
    period_ids,
    settings=None,
    prerequisites=(),
    cold_utilities=None,
) -> AnalysisProvenance:
    """The record of a calculation on ``zone``; ``cold_utilities`` are those it
    was made with, where the zone's own have been put back since."""
    from ..input.utilities import ambient_sinks

    settings = dict(settings or zone.config._values)
    # The utility the costs took as rejecting heat to ambient, per period.
    sinks = ambient_sinks(cold_utilities or zone.cold_utilities)
    indices = problem.period_ids
    named = {
        str(period): sinks[indices[period]]
        for period in period_ids
        if indices.get(period) in sinks
    }
    if named:
        settings["AMBIENT_SINK"] = named
    return AnalysisProvenance(
        owner_id=problem._analysis_owner_id,
        method_id=method_id,
        zone_address=zone.address,
        period_ids=tuple(period_ids),
        input_fingerprint=input_fingerprint(problem),
        effective_settings_json=canonical_json(settings),
        prerequisite_ids=tuple(prerequisites),
    )


def resolve_target_selection(
    problem, target, *, zone=None, period_id=None, options=None
):
    """Infer omitted scalar selectors and reject contradictory explicit scope."""
    provenance = getattr(target, "provenance", None)
    if provenance is None or len(provenance.period_ids) != 1:
        raise ValueError("base_target requires a solved scalar target with one period.")
    selected = problem._resolve_target_zone(
        provenance.zone_address if zone is None else zone
    )
    if selected.address != provenance.zone_address:
        raise ValueError("base_target does not match the requested zone.")
    if period_id is None:
        period_id = (options or {}).get("period_id")
    selected_period = provenance.period_ids[0]
    if period_id is not None and period_id != selected_period:
        raise ValueError("base_target does not match the requested period.")
    return selected, selected_period


def resolve_hpr_residual_case(
    problem,
    target,
    *,
    zone=None,
    period_id=None,
    period_ids=None,
    include_subzones=False,
    options=None,
):
    """Select a frozen scalar HPR basis before entering a derived transaction."""
    from ...workflows.hpr_selection import validate_hpr_target

    validate_hpr_target(problem, target)
    selected, sid = resolve_target_selection(
        problem, target, zone=zone, period_id=period_id, options=options
    )
    if include_subzones:
        raise ValueError("A scalar base_target cannot include subzones.")
    if period_ids is not None and tuple(period_ids) != (sid,):
        raise ValueError("base_target requires exactly its selected period.")
    if options:
        raise ValueError(
            "base_target uses a frozen basis; thermal overrides are unsupported."
        )
    return problem.residual_utility(base_target=target)


def validate_base_target(
    problem, target, *, zone, period_id, options=None, current_only=False
):
    """Reject foreign, stale, and mismatched references before any calculation.
    With ``current_only``, an earlier result of its type is one of them."""
    selected, period_id = resolve_target_selection(
        problem, target, zone=zone, period_id=period_id, options=options
    )
    runtime, sid = resolve_runtime_period_options(
        {**dict(options or {}), **({"period_id": period_id} if period_id else {})},
        zone=selected,
    )
    provenance = getattr(target, "provenance", None)
    current = selected.targets.get(getattr(target, "type", None))
    if (
        provenance is None
        or provenance.owner_id != problem._analysis_owner_id
        or provenance.input_fingerprint != input_fingerprint(problem)
        or provenance.zone_address != selected.address
        or getattr(target, "period_idx", None) != runtime["period_idx"]
        or not (
            # An earlier result of its type, which the problem still holds.
            (
                not current_only
                and provenance.identity
                in getattr(problem, "_retained_base_targets", {})
            )
            or (
                current is not None
                and _is_or_derives_from(current.provenance, provenance)
            )
        )
    ):
        raise ValueError(
            "base_target must reference a current local target for this zone and period"
        )
    made_with = provenance.effective_settings
    for key, value in (options or {}).items():
        if key.startswith("DIRECT_") and made_with.get(key) != value:
            raise ValueError(
                f"base_target was made with {key} {made_with.get(key)!r} and is "
                f"used as it was made; make the base with {value!r} instead."
            )
    return target.type


def restore_base_target(problem, target, *, zone, period_id, options=None) -> None:
    """Validate ``target`` and put a copy of it back as its zone's target of
    its type.

    A post-processing call on a base (cogeneration, exergy) leaves its own
    result as that target, so the next call on the base would start from
    the result (review finding 60). Only the target transaction does this,
    on its isolated problem before it records the targets there, so the
    copy is not stamped again; validation itself changes nothing (review of
    #614).
    """
    validate_base_target(
        problem, target, zone=zone, period_id=period_id, options=options
    )
    selected, _period = resolve_target_selection(problem, target, zone=zone)
    # The problem's own copy, not the caller's object: a returned target is
    # detached and may have been edited since (raised by the review of #614).
    owned = getattr(problem, "_retained_base_targets", {}).get(
        target.provenance.identity
    )
    if owned is not None:
        restored = deepcopy(owned)
        restored.parent_zone = selected.parent_zone
        selected.targets[target.type] = restored
    elif selected.targets[target.type].provenance != target.provenance:
        raise ValueError(
            "base_target must reference a current local target for this zone and period"
        )


def retain_base_target(problem, target) -> None:
    """Keep the problem's own copy of a returned target, by its provenance
    identity, for a later call that builds on it as a base. The copy leaves
    out the parent zone, which would bring the whole zone tree with it;
    ``restore_base_target`` gives it the zone's own."""
    provenance = getattr(target, "provenance", None)
    if provenance is None:
        return
    registry = dict(getattr(problem, "_retained_base_targets", {}))
    registry[provenance.identity] = deepcopy(target, {id(target.parent_zone): None})
    problem._retained_base_targets = registry


# Calls that build on a base_target's zone target of its type.
BUILDS_ON_BASE_TARGET = frozenset(
    {
        "exergy",
        "energy_transfer",
        "cogeneration",
        "sun_smith_cogeneration",
        "varbanov_small_turbine_cogeneration",
        "varbanov_large_turbine_cogeneration",
        "isentropic_cogeneration",
    }
)


def _is_or_derives_from(current, base) -> bool:
    """Whether ``current`` is ``base`` or a result computed from it."""
    return current == base or base.identity in current.prerequisite_ids


def stamp_targets(problem, surface: str, previous: dict[int, Any]) -> None:
    """Stamp newly created/enriched targets with their effective calculation inputs."""
    # Children and same-zone prerequisites precede their dependent results.
    old_by_key = {(t.scope, t.type, t.period_idx): t for t in previous.values()}
    for zone in reversed(list(walk_zone_tree(problem._master_zone))):
        pending = [t for t in zone.targets.values() if id(t) not in previous]
        while pending:
            ready = next(
                (
                    t
                    for t in pending
                    if not any(
                        dependency.type in t.prerequisite_types()
                        for dependency in pending
                    )
                ),
                pending[0],
            )
            pending = [target for target in pending if target is not ready]
            sid = ready.period_id
            if sid is None and ready.period_idx is not None:
                sid = next(
                    (s for s, i in zone.period_ids.items() if i == ready.period_idx),
                    None,
                )
            candidates = [
                t
                for t in zone.targets.values()
                if t.type in ready.prerequisite_types() and t is not ready
            ]
            if ready.prerequisite_types():
                candidates.extend(
                    t
                    for child in zone.subzones.values()
                    for t in child.targets.values()
                    if t.type in ready.prerequisite_types()
                )
            if surface in {
                "exergy",
                "cogeneration",
                "sun_smith_cogeneration",
                "varbanov_small_turbine_cogeneration",
                "varbanov_large_turbine_cogeneration",
                "isentropic_cogeneration",
                "heat_exchanger_area_and_cost",
            }:
                old = old_by_key.get((ready.scope, ready.type, ready.period_idx))
                if old is not None:
                    candidates.append(old)
            prerequisites = tuple(
                dict.fromkeys(
                    t.provenance.identity
                    for t in candidates
                    if t.provenance is not None and t.period_idx == ready.period_idx
                )
            )
            basis = getattr(problem._validated_data, "residual_basis", None)
            if basis is not None:
                prerequisites = tuple(
                    dict.fromkeys((*prerequisites, basis.source_identity))
                )
            ready.provenance = make_provenance(
                problem,
                "target." + surface,
                zone,
                period_ids=() if sid is None else (sid,),
                settings=ready.provenance_settings(),
                prerequisites=prerequisites,
                cold_utilities=getattr(ready, "cold_utilities", None),
            )
